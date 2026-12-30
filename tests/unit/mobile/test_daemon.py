"""End-to-end over the real sockets: a fake registrant publishes a record,
the daemon adopts it, projections flow, control requests round-trip, and the
HTTP gate holds. These tests use the repo's config-dir isolation (conftest
sets LOCAL_OPERATOR_CONFIG_DIR to a tmp path)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.mobile.daemon import (
    MobileDaemon,
    SessionEntry,
    SessionTable,
    _dial,
    build_app,
)
from local_operator.mobile.types import (
    PROJECTION_TRANSCRIPT_LIMIT,
    SessionProjection,
    SessionRecord,
    SubagentRow,
    TodoItem,
    TodoPhase,
    TranscriptEntry,
)
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import RuntimeServer


class FakeHandle:
    """The minimal SessionHandle: static projection, echo answers."""

    def __init__(self) -> None:
        self._projection = SessionProjection(
            session_id="s1",
            pid=0,
            kind="tui",
            conversation_name="fake session",
            cwd="/tmp",
            model_label="anthropic/claude-opus-5",
        )
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    @property
    def session_projection_seed(self) -> SessionProjection:
        return self._projection

    def subscribe(self, on_projection):  # noqa: ANN001, ANN202
        return lambda: None

    async def _record(self, name: str, *args, **kwargs) -> str:  # noqa: ANN202
        self.calls.append((name, args, kwargs))
        return f"{name} ok"

    async def prompt(self, text, images=None, command_id=None):  # noqa: ANN001, ANN202
        return await self._record("prompt", text)

    async def steer(self, text, images=None, command_id=None):  # noqa: ANN001  # noqa: ANN202
        return await self._record("steer", text, command_id=command_id)

    async def abort(self):  # noqa: ANN202
        return await self._record("abort")

    async def set_model(self, provider, model_id):  # noqa: ANN001, ANN202
        return await self._record("set_model", provider, model_id)

    async def set_effort(self, effort):  # noqa: ANN001, ANN202
        return await self._record("set_effort", effort)

    async def slash(self, command, args):  # noqa: ANN001, ANN202
        return await self._record("slash", command, args)

    async def new_conversation(self):  # noqa: ANN202
        return await self._record("new_conversation")

    async def resume_session(self, session_id):  # noqa: ANN001, ANN202
        return await self._record("resume_session", session_id)

    async def approval_answer(self, request_id, approved, remember):  # noqa: ANN001, ANN202
        return await self._record("approval_answer", request_id, approved, remember)

    async def ask_answer(self, request_id, value, question_index=None):  # noqa: ANN001, ANN202
        return await self._record("ask_answer", request_id, value)

    async def refresh(self) -> None:
        pass


@pytest.mark.asyncio
async def test_registrant_publishes_and_daemon_adopts() -> None:
    handle = FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    try:
        # Wait for the record to appear.
        deadline = asyncio.get_running_loop().time() + 5
        record = None
        while asyncio.get_running_loop().time() < deadline:
            found = registry.scan()
            if found:
                record, state = found[0]
                if state == "live":
                    break
            await asyncio.sleep(0.1)
        assert record is not None
        assert record.control_port > 0

        daemon = MobileDaemon(port=0, password="pw")
        entry = SessionEntry(record)
        daemon.table.entries[record.pid] = entry
        dial = asyncio.ensure_future(_dial(daemon, entry))
        try:
            for _ in range(50):
                if entry.projection is not None:
                    break
                await asyncio.sleep(0.1)
            assert entry.projection is not None
            assert entry.projection.conversation_name == "fake session"

            reply = await daemon.request(record.pid, "prompt", text="hello")
            assert reply["op"] == "ack"
            assert handle.calls[-1][0] == "prompt"

            command_id = "12345678-1234-4678-9234-567812345678"
            reply = await daemon.request(
                record.pid,
                "steer",
                command_id=command_id,
                text="parent instruction",
            )
            # Field-wise rather than whole-frame: ack frames gain additive
            # fields over time (``duplicate`` for command idempotency), and an
            # equality assertion here would fail every such addition while
            # claiming to test the steer receipt.
            assert reply["op"] == "ack"
            assert reply["detail"] == "steer ok"
            assert handle.calls[-1] == (
                "steer",
                ("parent instruction",),
                {"command_id": command_id},
            )

            reply = await daemon.request(record.pid, "set_effort", effort="high")
            assert "set_effort ok" in reply["detail"]
        finally:
            dial.cancel()
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_dial_skips_oversized_frame_and_delivers_the_next() -> None:
    """An oversized control frame must degrade to "drop this one frame", not
    wedge the session on the durable fold forever.

    ``StreamReader.readline`` DRAINS an over-limit line (clears the buffer)
    before raising ``ValueError``, so ``_dial``'s ``except ValueError: continue``
    already recovers — this pins that contract. The real guard against ever
    reaching this path is fix #1 (subagent transcripts no longer ride the wire),
    but a single future oversized frame must still leave the connection usable so
    the NEXT normal projection lands and the phone keeps updating live. A
    regression that reintroduced huge frames, OR a swap to ``readuntil`` (which
    would NOT drain and would re-raise on the same bytes forever), fails here.
    """

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Consume the daemon's auth line, then push one frame past the 1 MB
        # limit followed by a valid projection the daemon must still adopt.
        await reader.readline()
        writer.write(b"{" + b"x" * (2 << 20) + b"}\n")
        good = {
            "op": "projection",
            "data": {"session_id": "s-oversize", "pid": 4321, "conversation_name": "recovered"},
        }
        writer.write(json.dumps(good).encode() + b"\n")
        await writer.drain()
        # Close the fixture's side explicitly: the daemon never closes
        # mid-stream, and a writer left open keeps the handler's socket
        # transport alive after the test body finishes — Python 3.12's
        # teardown then waits on that leaked transport forever (3.13+
        # reap it, which is why only the 3.12 CI job hung).
        writer.close()
        with contextlib.suppress(ConnectionResetError):
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    record = SessionRecord(
        pid=4321,
        kind="tui",
        session_id="s-oversize",
        conversation_name="recovered",
        cwd="/tmp",
        model_label="test/model",
        control_port=port,
        control_key="secret",
    )
    daemon = MobileDaemon(port=0, password="pw")
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    dial = asyncio.ensure_future(_dial(daemon, entry))
    try:
        # Poll is bounded (50 x 0.05 s = 2.5 s), so a functional regression
        # here fails the asserts instead of hanging the suite; the historical
        # 3.12 hang was teardown, below, not this wait.
        for _ in range(50):
            if entry.projection is not None:
                break
            await asyncio.sleep(0.05)
        # The oversized frame was skipped; the following normal frame arrived.
        assert entry.projection is not None
        assert entry.projection.conversation_name == "recovered"
    finally:
        dial.cancel()
        # A cancelled task that is never awaited leaves the dial's reader/
        # socket transport un-reaped; Python 3.12's asyncio teardown waits on
        # it forever (3.13+ tolerate the leak). Await the cancellation to
        # completion before tearing the server down.
        with contextlib.suppress(asyncio.CancelledError):
            await dial
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_wrong_key_is_rejected_silently() -> None:
    handle = FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    try:
        deadline = asyncio.get_running_loop().time() + 5
        record = None
        while asyncio.get_running_loop().time() < deadline:
            found = registry.scan()
            if found:
                record = found[0][0]
                break
            await asyncio.sleep(0.1)
        assert record is not None

        reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
        writer.write(json.dumps({"key": "wrong"}).encode() + b"\n")
        await writer.drain()
        # The registrant closes without a reply: reading yields EOF.
        data = await asyncio.wait_for(reader.read(), timeout=5)
        assert data == b""
        writer.close()
    finally:
        registrant.close()


def test_http_gate_and_login_flow() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    app = build_app(daemon)
    client = TestClient(app, follow_redirects=False)

    assert client.get("/healthz").status_code == 200
    assert client.get("/api/sessions").status_code == 401
    root = client.get("/")
    assert root.status_code == 303
    assert root.headers["location"] == "/login"

    bad = client.post("/login", data={"password": "nope"})
    assert bad.status_code == 401
    # U3 (batch 2): the refusal is a live region, so assistive tech hears the
    # failed attempt — the field refocuses and clears, and before this the
    # page said nothing.
    assert 'role="alert"' in bad.text
    assert "Wrong password." in bad.text

    good = client.post("/login", data={"password": "pw123"})
    assert good.status_code == 303
    assert "lop_mobile" in good.headers["set-cookie"]

    authed = client.get("/api/sessions")
    assert authed.status_code == 200
    # The listing carries the durable-read marker beside the rows (present on
    # every frame, empty when everything was read), the badge block (push/ack
    # S1: ``unread`` -- see ``test_attention_unread.py`` for its population),
    # and the capabilities block the phone renders the voice mic from (mobile
    # STT) — the same builder serves both transports, so its keys are asserted
    # in full here. The top level is asserted BY KEY so a field appearing there
    # is a decision this test sees; `features` is a build fact (an object), and
    # `stt` is the availability probe, pinned to the isolated fixture's answer
    # (no credentials are stored there).
    payload = authed.json()
    # ``notifications`` is the inbox badge block (docs/design/notifications-
    # inbox.md §5.4), a SIBLING of ``unread`` for that block's own reason: an
    # absent key must read as "this relay has no inbox", never as a zero.
    assert sorted(payload) == [
        "capabilities",
        "degraded",
        "notifications",
        "sessions",
        "unread",
    ]
    assert payload["sessions"] == [] and payload["degraded"] == []
    # No store exists in this fixture, which is an EMPTY pile, not an
    # unreadable one: the healthy shape with a zero count — proof the degraded
    # branch is not the default.
    assert payload["unread"] == {"count": 0, "revision": [0, 0, 0], "degraded": []}
    capabilities = payload["capabilities"]
    # ``library`` is conditional on the module being importable and IS in this
    # tree; the capability is how the phone knows to offer the destination.
    # NOT an exact key set: capabilities are additive (the Librarian will add
    # its own key), so a new key must not fail this relay's contract test.
    for key in ("features", "i18n", "stt", "library", "session_tags", "skill_invocation"):
        assert key in capabilities
    assert capabilities["library"] == 1
    # The relay capability says these routes exist in THIS build; it is a
    # sibling of, and not a substitute for, the core feature flag (asserted
    # as the untouched build fact it is).
    assert capabilities["session_tags"] == {"available": True}
    assert capabilities["features"].get("session_tags") == 1
    # Per-device push preferences: the app sends ``preferences`` on register
    # only to a relay advertising this, because the register body refuses
    # unknown fields (an older relay would refuse the whole registration).
    assert capabilities["push_preferences"] == {"available": True}
    # ``preferences.previews`` (descriptive banners) is accepted: a SEPARATE
    # capability because a push_preferences-only daemon refuses the key.
    assert capabilities["push_previews"] == {"available": True}
    # ADR 0009: ``preferences.completions_scope``/``attention`` are accepted; the
    # app sends them only to a relay advertising this (an older one refuses).
    assert capabilities["push_routing"] == {"available": True}
    assert capabilities["i18n"] == {"catalogues": 1}
    assert isinstance(capabilities["features"], dict)
    stt = capabilities["stt"]
    assert sorted(stt) == ["available", "path", "reason"]
    assert stt["available"] is False, "the isolated fixture stores no credentials"
    assert stt["path"] is None
    assert isinstance(stt["reason"], str)

    logout = client.get("/logout")
    assert logout.status_code == 303
    assert logout.headers["location"] == "/login"
    assert logout.headers["clear-site-data"] == '"storage"'
    assert "lop_mobile=" in logout.headers["set-cookie"]


def test_the_remote_compute_bit_follows_a_live_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1-1: a phone must see the consent switch, not a memoised verdict.

    The daemon's memo now holds ``static_feature_flags`` only. This toggles
    ``remote_compute.enabled`` in a private config root between two capability
    reads and requires the key to appear and then disappear. The withdrawal is
    the direction that matters: a stale ON offers to send work off the device
    after the operator turned the switch off, and the switch IS the consent
    gate. ``features.py`` promises exactly this per-negotiation reading.
    """
    from local_operator.config import ConfigManager
    from local_operator.mobile import daemon as daemon_module
    from local_operator.server.features import feature_flags

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # The memo is deliberately NOT reset: the static half is config-independent,
    # and a memo populated by an earlier test must not be able to mask a stale
    # ``remote_compute`` bit.
    assert "remote_compute" not in daemon_module._feature_flags()

    ConfigManager(tmp_path).set_config_value("remote_compute", {"enabled": True})
    on = daemon_module._feature_flags()
    assert on.get("remote_compute") == 1
    # The same reading the HTTP capabilities route serves, not a second one.
    assert on["remote_compute"] == feature_flags()["remote_compute"]

    ConfigManager(tmp_path).set_config_value("remote_compute", {"enabled": False})
    assert "remote_compute" not in daemon_module._feature_flags()


def test_login_page_clears_private_storage_without_relying_on_header() -> None:
    """U2: the WebKit-safe cleanup path. Every logout/401/expiry lands on the
    server-rendered login page, whose inline script clears the private storage
    prefixes in the page's own engine — so cleanup does not depend on the
    ``Clear-Site-Data`` header that WebKit may ignore."""
    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    body = client.get("/login").text
    # The script must remove exactly the two private prefixes and nothing else
    # (theme and other preferences survive), matching web/src/private-storage.ts.
    assert "localStorage.removeItem(key)" in body
    assert '"lo-mobile-command:"' in body
    assert '"lo-mobile-draft:"' in body
    # It must not blanket-clear storage, which would wipe non-private prefs.
    assert "localStorage.clear()" not in body


def test_subagent_summary_detail_and_child_history_are_isolated(tmp_path, monkeypatch) -> None:
    """Root repaints stay light while the selected child pages its own file."""
    from local_operator.harness.types import Message
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    root_dir = cfg / "sessions" / "root-session"
    child_dir = cfg / "sessions" / "child-session"
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    asyncio.run(Transcript(root_dir).append_message(Message.user("root-only", id="root-row")))
    asyncio.run(Transcript(child_dir).append_message(Message.user("child-only", id="child-row")))

    daemon = MobileDaemon(port=0, password="pw123")
    projection = SessionProjection(session_id="root-session", pid=9, version=7)
    projection.subagents = [
        SubagentRow(
            job_id="child-job",
            label="child",
            session_id="child-session",
            transcript=[TranscriptEntry(id="child-row", kind="user", text="child-only")],
            todos=[TodoPhase(name="Todos", items=[TodoItem(text="verify")])],
        )
    ]
    summary = daemon.capture_subagent_details(projection)
    assert projection.subagents[0].transcript[0].text == "child-only"
    assert projection.subagents[0].todos[0].items[0].text == "verify"
    assert summary.subagents[0].transcript == []
    assert summary.subagents[0].todos == []

    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    detail = client.get("/api/sessions/root-session/agents/child-job")
    assert detail.status_code == 200
    assert detail.json()["version"] == 7
    assert [entry["text"] for entry in detail.json()["transcript"]] == ["child-only"]
    history = client.get(
        "/api/sessions/root-session/agents/child-job/history", params={"limit": 10}
    )
    assert history.status_code == 200
    assert [entry["id"] for entry in history.json()["entries"]] == ["child-row"]
    assert "root-row" not in str(history.json())
    assert client.get("/api/sessions/root-session/agents/not-related").status_code == 404


def test_runtime_hosted_roster_routes_the_child_history_end_to_end(tmp_path, monkeypatch) -> None:
    """A runtime-hosted session must publish its children's session dirs.

    ``/agents/{job}/history`` resolves a child through the folded roster's
    ``session_id``, and the ONLY writer of that field is
    ``ProjectionFold.set_subagent_details``. Since the viewer/runtime split the
    phone's sessions are hosted by ``ServingSessionHandle``, which mirrored the
    TUI handle's state push but not its roster push -- and the event path can
    never learn a child's session dir (``SubagentStartEvent`` carries no session
    id), so every runtime-hosted session published ``session_id: null`` for
    every child and the route 404'd for all of them. The summary/detail test
    above HAND-BUILDS that row, which is why nothing caught it; this drives the
    real producer and walks it out to the HTTP route.
    """
    from local_operator.harness.comms import SubagentComms
    from local_operator.harness.types import Message, SubagentStartEvent
    from local_operator.mobile.daemon import _projection_frame
    from local_operator.mobile.types import _projection_from_json
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.transcript import Transcript
    from tests.unit.harness.test_comms import FakeChild, FakeJobs, FakeParent
    from tests.unit.session.runtime.test_serving import FakeSession

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    child_dir = cfg / "sessions" / "child-session"
    grandchild_dir = cfg / "sessions" / "grandchild-session"
    for directory, text, row_id in (
        (child_dir, "child-only", "child-row"),
        (grandchild_dir, "grandchild-only", "grandchild-row"),
    ):
        directory.mkdir(parents=True)
        asyncio.run(Transcript(directory).append_message(Message.user(text, id=row_id)))

    jobs = FakeJobs()
    jobs.add("child-job", status="running")
    jobs.add("grandchild-job", status="running")
    comms = SubagentComms(FakeParent(jobs))  # type: ignore[arg-type]
    comms.record_launch("child-job", "child", prompt="Inspect it.")
    comms.attach("child-job", FakeChild(), child_dir)  # type: ignore[arg-type]
    comms.record_launch("grandchild-job", "grandchild", parent_job_id="child-job")
    comms.attach("grandchild-job", FakeChild(), grandchild_dir)  # type: ignore[arg-type]

    async def build() -> tuple[SessionProjection, FakeSession]:
        session = FakeSession()
        session.session_id = "root-session"
        session._subagent_comms = comms  # type: ignore[attr-defined]
        handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
        handle.subscribe(lambda: None)
        # The attach seed alone must publish the roster: a settled child sends
        # no further event, so an event-only push leaves it unroutable for as
        # long as the session stays quiet.
        return handle.session_projection_seed, session

    projection, session = asyncio.run(build())
    rows = {row.job_id: row.session_id for row in projection.subagents}
    # Nested children live only in the shared registry, so the walk must reach
    # them too -- the phone opens a grandchild from the roster's Children.
    assert rows == {"child-job": "child-session", "grandchild-job": "grandchild-session"}

    record = SessionRecord(
        pid=9,
        kind="daemon",
        session_id="root-session",
        conversation_name="root",
        cwd=str(tmp_path),
        model_label="",
        control_port=1,
        control_key="k",
        started_at=0.0,
        heartbeat_at=0.0,
    )
    # The same boundary the daemon's dial loop crosses: the registrant
    # serializes the frame and the daemon rebuilds it before capturing.
    incoming = _projection_from_json(json.loads(json.dumps(_projection_frame(projection))), record)
    daemon = MobileDaemon(port=0, password="pw123")
    daemon.capture_subagent_details(incoming, record=record)

    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    history = client.get(
        "/api/sessions/root-session/agents/child-job/history", params={"limit": 10}
    )
    assert history.status_code == 200
    assert [entry["text"] for entry in history.json()["entries"]] == ["child-only"]
    nested = client.get(
        "/api/sessions/root-session/agents/grandchild-job/history", params={"limit": 10}
    )
    assert nested.status_code == 200
    assert [entry["text"] for entry in nested.json()["entries"]] == ["grandchild-only"]

    # A live child announcing itself through the root event stream must keep
    # the same row (the event path rebuilds it without a session id).
    session.emit(SubagentStartEvent(job_id="child-job", label="child"))
    assert {row.job_id: row.session_id for row in projection.subagents} == rows


def test_retained_summary_recapture_preserves_rich_detail_and_monotonic_version() -> None:
    """Wake/reconnect may recapture only the already-stripped retained summary."""
    daemon = MobileDaemon(port=0, password="pw123")
    projection = SessionProjection(session_id="root-session", pid=9, version=7)
    projection.subagents = [
        SubagentRow(
            job_id="child-job",
            label="child",
            prompt="secret prompt",
            launch_message_id="subagent-launch:child-job",
            status="completed",
            result_text="full result",
            transcript=[TranscriptEntry(id="child-row", kind="assistant", text="full reply")],
            todos=[TodoPhase(name="Work", items=[TodoItem(text="ship", status="done")])],
        )
    ]

    summary = daemon.capture_subagent_details(projection)
    assert summary is daemon.session_projections["root-session"]
    assert summary is not projection
    assert summary.subagents[0].prompt == ""

    # The exact retained object is reused by wake and reconnect paths. Repeated
    # capture must be idempotent instead of treating stripped empties as updates.
    recaptured = daemon.capture_subagent_details(summary)
    stale = SessionProjection(session_id="root-session", pid=9, version=5)
    stale.subagents = [SubagentRow(job_id="child-job", label="stale child")]
    recaptured = daemon.capture_subagent_details(stale)
    detail = daemon.subagent_details[("root-session", "child-job")]
    assert recaptured.version == 7
    assert detail["version"] == 7
    assert detail["prompt"] == "secret prompt"
    assert detail["launch_message_id"] == "subagent-launch:child-job"
    assert detail["result_text"] == "full result"
    assert detail["transcript"][0]["text"] == "full reply"
    assert detail["todos"][0]["items"][0]["text"] == "ship"


def test_new_process_generation_supersedes_high_version_and_rejects_late_old_frame() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    old_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="old",
        cwd="/tmp",
        model_label="old-model",
        control_port=4101,
        control_key="old-registration",
        started_at=100.0,
        heartbeat_at=101.0,
    )
    old = SessionProjection(
        session_id="root-session",
        pid=101,
        version=40,
        transcript=[TranscriptEntry(id="old-root", kind="assistant", text="old root")],
        todos=[TodoPhase(name="Old", items=[TodoItem(text="old todo")])],
    )
    old.subagents = [
        SubagentRow(
            job_id="child-job",
            label="old child",
            status="running",
            prompt="old prompt",
            transcript=[TranscriptEntry(id="old-child", kind="assistant", text="old child")],
            todos=[TodoPhase(name="Old child", items=[TodoItem(text="old child todo")])],
        )
    ]
    assert daemon.capture_subagent_details(old, record=old_record).version == 40

    # started_at + registration key distinguishes process birth even if the OS
    # reuses the PID; its low ProjectionFold counter must still advance the
    # daemon epoch and rematerialize every detail-only field from this owner.
    new_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="new",
        cwd="/tmp",
        model_label="new-model",
        control_port=4202,
        control_key="new-registration",
        started_at=200.0,
        heartbeat_at=201.0,
    )
    new = SessionProjection(
        session_id="root-session",
        pid=101,
        version=1,
        transcript=[TranscriptEntry(id="new-root", kind="assistant", text="new root")],
        todos=[TodoPhase(name="New", items=[TodoItem(text="new todo", status="done")])],
    )
    new.subagents = [
        SubagentRow(
            job_id="child-job",
            label="new child",
            status="completed",
            prompt="new prompt",
            result_text="new result",
            transcript=[TranscriptEntry(id="new-child", kind="assistant", text="new child")],
            todos=[TodoPhase(name="New child", items=[TodoItem(text="new child todo")])],
        )
    ]
    current = daemon.capture_subagent_details(new, record=new_record)
    assert current.version == 41
    assert [row.id for row in current.transcript] == ["new-root"]
    assert current.todos[0].items[0].text == "new todo"
    detail = daemon.subagent_details[("root-session", "child-job")]
    assert detail["version"] == 41
    assert detail["label"] == "new child"
    assert detail["status"] == "completed"
    assert detail["prompt"] == "new prompt"
    assert detail["result_text"] == "new result"
    assert detail["transcript"][0]["id"] == "new-child"
    assert detail["todos"][0]["items"][0]["text"] == "new child todo"

    late = daemon.capture_subagent_details(old, record=old_record)
    assert late is current
    assert daemon.subagent_details[("root-session", "child-job")]["label"] == "new child"


def test_scan_replaces_process_state_when_registration_reuses_pid(monkeypatch) -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    old_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="old",
        cwd="/tmp",
        model_label="old-model",
        control_port=4101,
        control_key="old-registration",
        started_at=100.0,
    )
    old_entry = SessionEntry(old_record)
    old_entry.ended = True
    old_entry.degraded = True
    daemon.table.entries[101] = old_entry
    new_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="new",
        cwd="/tmp",
        model_label="new-model",
        control_port=4202,
        control_key="new-registration",
        started_at=200.0,
    )
    monkeypatch.setattr(registry, "scan", lambda: [(new_record, "live")])
    dialed: list[SessionEntry] = []

    async def fake_dial(_daemon, entry):  # noqa: ANN001, ANN202
        dialed.append(entry)

    monkeypatch.setattr("local_operator.mobile.daemon._dial", fake_dial)
    asyncio.run(daemon._scan_once())

    replacement = daemon.table.entries[101]
    assert replacement is not old_entry
    assert replacement.record.control_key == "new-registration"
    assert replacement.ended is False
    assert replacement.degraded is False
    assert dialed == [replacement]


def test_terminal_fold_advances_epoch_and_blocks_late_live_frame() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="live",
        cwd="/tmp",
        model_label="model",
        control_port=4101,
        control_key="registration",
        started_at=100.0,
    )
    live = SessionProjection(session_id="root-session", pid=101, version=40, streaming=True)
    daemon.capture_subagent_details(live, record=record)
    durable = SessionProjection(
        session_id="root-session",
        pid=0,
        version=1,
        ended=True,
        transcript=[TranscriptEntry(id="durable", kind="assistant", text="settled")],
    )
    terminal = daemon.capture_subagent_details(durable, record=record, terminal=True)
    assert terminal.version == 41
    assert terminal.ended is True
    assert daemon.capture_subagent_details(live, record=record) is terminal


def test_live_generation_epoch_survives_payload_eviction_pressure() -> None:
    """A browser-observed epoch must outlive bounded route payload eviction."""
    from local_operator.mobile.daemon import (
        MAX_RETAINED_SESSION_PROJECTIONS,
        SessionEntry,
    )

    daemon = MobileDaemon(port=0, password="pw123")
    old_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        cwd="/tmp",
        model_label="old",
        conversation_name="root",
        heartbeat_at=10,
        control_port=4101,
        control_key="old-key",
        started_at=10,
    )
    new_record = SessionRecord(
        pid=102,
        kind="tui",
        session_id="root-session",
        cwd="/tmp",
        model_label="new",
        conversation_name="root",
        heartbeat_at=20,
        control_port=4102,
        control_key="new-key",
        started_at=20,
    )
    daemon.table.entries[new_record.pid] = SessionEntry(new_record)

    old = SessionProjection(session_id="root-session", pid=101, version=40)
    assert daemon.capture_subagent_details(old, record=old_record).version == 40
    replacement = SessionProjection(session_id="root-session", pid=102, version=1)
    assert daemon.capture_subagent_details(replacement, record=new_record).version == 41

    for index in range(MAX_RETAINED_SESSION_PROJECTIONS):
        daemon.capture_subagent_details(
            SessionProjection(session_id=f"pressure-{index:03d}", pid=200 + index, version=1)
        )
    assert "root-session" not in daemon.session_projections
    assert daemon._projection_generations["root-session"].epoch == 41

    next_replacement = SessionProjection(session_id="root-session", pid=102, version=2)
    assert daemon.capture_subagent_details(next_replacement, record=new_record).version == 42
    late_old = SessionProjection(session_id="root-session", pid=101, version=999)
    assert (
        daemon.capture_subagent_details(late_old, record=old_record)
        is daemon.session_projections["root-session"]
    )
    assert daemon.session_projections["root-session"].version == 42

    daemon.session_projections.pop("root-session")
    from local_operator.mobile.daemon import _StaleProjection

    with pytest.raises(_StaleProjection):
        daemon.capture_subagent_details(late_old, record=old_record)
    daemon.table.entries[new_record.pid].ended = True
    daemon._prune_projection_generation("root-session")
    assert "root-session" not in daemon._projection_generations


def test_evicted_payload_reconstructs_under_epoch_while_late_old_frame_stays_fenced(
    tmp_path, monkeypatch
) -> None:
    """The lifecycle contract's hardest case, end to end.

    A high daemon epoch is superseded by a low-version replacement owner; the
    only route payload is then evicted under cache pressure while a live SSE
    subscriber keeps the generation ledger alive. Detail and history must still
    reconstruct from durable disk (re-admitted at the retained monotonic epoch,
    NOT fenced to HTTP 500), and a genuine late frame from the OLD process must
    still be fenced. This is the single documented reconciliation the R9 pass
    replaced case-by-case eviction patches with.
    """
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import MAX_RETAINED_SESSION_PROJECTIONS
    from local_operator.session.session import SUBAGENT_ROSTER_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    root_dir = cfg / "sessions" / "root-session"
    child_dir = cfg / "sessions" / "child-session"
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    (child_dir / "origin.json").write_text('{"origin":"subagent"}')
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="root-row")))
    asyncio.run(Transcript(child_dir).append_message(Message.assistant("reply", id="child-row")))
    asyncio.run(
        Transcript(root_dir).append_custom(
            SUBAGENT_ROSTER_CUSTOM_TYPE,
            {
                "jobs": [{"id": "child-job", "status": "completed", "label": "child"}],
                "records": [
                    {
                        "job_id": "child-job",
                        "label": "child",
                        "prompt": "durable prompt",
                        "session_dir": str(child_dir),
                        "outcome": "completed",
                        "result_text": "done",
                    }
                ],
            },
        )
    )

    daemon = MobileDaemon(port=0, password="pw123")
    old_record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="root-session",
        conversation_name="root",
        cwd="/tmp",
        model_label="old",
        control_port=4101,
        control_key="old-key",
        started_at=10.0,
    )
    new_record = SessionRecord(
        pid=102,
        kind="tui",
        session_id="root-session",
        conversation_name="root",
        cwd="/tmp",
        model_label="new",
        control_port=4102,
        control_key="new-key",
        started_at=20.0,
    )
    # A live SSE subscriber is the route owner that intentionally keeps the
    # generation ledger alive past payload eviction (the F1 scenario).
    daemon.table.session_subscribers["root-session"] = {asyncio.Queue()}

    # High epoch, then a low-version replacement owner supersedes it.
    high = SessionProjection(session_id="root-session", pid=101, version=50)
    assert daemon.capture_subagent_details(high, record=old_record).version == 50
    replacement = SessionProjection(session_id="root-session", pid=102, version=1)
    assert daemon.capture_subagent_details(replacement, record=new_record).version == 51

    # Evict the route payload under pressure; the subscriber keeps the ledger.
    for index in range(MAX_RETAINED_SESSION_PROJECTIONS):
        daemon.capture_subagent_details(
            SessionProjection(session_id=f"pressure-{index:03d}", pid=200 + index, version=1)
        )
    assert "root-session" not in daemon.session_projections
    assert daemon._projection_generations["root-session"].epoch == 51

    # Durable detail/history now rebuild instead of fencing to a 500, and the
    # rematerialized payload carries the retained monotonic epoch.
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    detail = client.get("/api/sessions/root-session/agents/child-job")
    assert detail.status_code == 200
    assert detail.json()["prompt"] == "durable prompt"
    assert detail.json()["version"] == 51
    history = client.get(
        "/api/sessions/root-session/agents/child-job/history", params={"limit": 10}
    )
    assert history.status_code == 200
    assert [row["id"] for row in history.json()["entries"]] == ["child-row"]

    # A genuine late frame from the OLD process is still fenced: reconstruction
    # rebuilt the payload but never reopened the superseded generation.
    late_old = SessionProjection(session_id="root-session", pid=101, version=999)
    assert (
        daemon.capture_subagent_details(late_old, record=old_record)
        is daemon.session_projections["root-session"]
    )
    assert daemon.session_projections["root-session"].version == 51


def test_subagent_detail_merge_accepts_lifecycle_updates_and_terminal_clearing() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    first = SessionProjection(session_id="root-session", pid=9, version=2)
    first.subagents = [
        SubagentRow(
            job_id="child-job",
            label="child",
            status="failed",
            error_text="first failure",
            prompt="original prompt",
            transcript=[TranscriptEntry(id="old", kind="assistant", text="old reply")],
        )
    ]
    daemon.capture_subagent_details(first)

    resumed = SessionProjection(session_id="root-session", pid=9, version=3)
    resumed.subagents = [
        SubagentRow(
            job_id="child-job",
            label="child renamed",
            status="running",
            progress="trying again",
            transcript=[TranscriptEntry(id="new", kind="assistant", text="new reply")],
        )
    ]
    daemon.capture_subagent_details(resumed)
    detail = daemon.subagent_details[("root-session", "child-job")]
    assert detail["version"] == 3
    assert detail["label"] == "child renamed"
    assert detail["status"] == "running"
    assert detail["progress"] == "trying again"
    assert detail["error_text"] == ""
    assert detail["prompt"] == "original prompt"
    assert [row["id"] for row in detail["transcript"]] == ["new"]

    completed = SessionProjection(session_id="root-session", pid=9, version=4)
    completed.subagents = [
        SubagentRow(job_id="child-job", label="child renamed", status="completed")
    ]
    daemon.capture_subagent_details(completed)
    detail = daemon.subagent_details[("root-session", "child-job")]
    assert detail["version"] == 4
    assert detail["status"] == "completed"
    assert detail["result_text"] == ""
    assert detail["error_text"] == ""
    assert [row["id"] for row in detail["transcript"]] == ["new"]


def test_every_published_subagent_resolves_beyond_legacy_256_limit() -> None:
    """A rendered roster row must never lead to a deterministic detail 404."""
    daemon = MobileDaemon(port=0, password="pw123")
    projection = SessionProjection(session_id="root-session", pid=9, version=11)
    projection.subagents = [
        SubagentRow(job_id=f"job-{index:03d}", label=f"child {index}") for index in range(300)
    ]
    daemon.capture_subagent_details(projection)

    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    assert len(projection.subagents) == 300
    assert client.get("/api/sessions/root-session/agents/job-000").status_code == 200
    assert client.get("/api/sessions/root-session/agents/job-256").status_code == 200
    assert client.get("/api/sessions/root-session/agents/job-299").status_code == 200


def test_retained_projection_routes_survive_more_than_16_root_sessions() -> None:
    """Projection and detail ownership cannot diverge at the old cache boundary."""
    daemon = MobileDaemon(port=0, password="pw123")
    for index in range(20):
        projection = SessionProjection(session_id=f"root-{index:02d}", pid=index, version=index)
        projection.subagents = [
            SubagentRow(job_id="child", label=f"child {index}", session_id=f"child-{index:02d}")
        ]
        daemon.capture_subagent_details(projection)

    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    assert "root-00" in daemon.session_projections
    assert "root-19" in daemon.session_projections
    assert client.get("/api/sessions/root-00/agents/child").status_code == 200
    assert client.get("/api/sessions/root-19/agents/child").status_code == 200


def test_projection_and_detail_evict_as_one_bounded_unit() -> None:
    """The only allowed dead route is one no retained projection advertises."""
    from local_operator.mobile.daemon import MAX_RETAINED_SESSION_PROJECTIONS

    daemon = MobileDaemon(port=0, password="pw123")
    for index in range(MAX_RETAINED_SESSION_PROJECTIONS + 1):
        projection = SessionProjection(session_id=f"root-{index:03d}", pid=index)
        projection.subagents = [SubagentRow(job_id="child", label="child")]
        daemon.capture_subagent_details(projection)

    assert len(daemon.session_projections) == MAX_RETAINED_SESSION_PROJECTIONS
    # Unowned generation entries leave with their payload cache unit; active or
    # subscribed routes are the only entries allowed to outlive this bound.
    assert len(daemon._projection_generations) == MAX_RETAINED_SESSION_PROJECTIONS
    assert "root-000" not in daemon.session_projections
    assert "root-000" not in daemon._projection_generations
    assert ("root-000", "child") not in daemon.subagent_details
    for session_id, projection in daemon.session_projections.items():
        assert all(
            (session_id, row.job_id) in daemon.subagent_details for row in projection.subagents
        )


def test_durable_subagent_routes_reconstruct_after_daemon_restart(tmp_path, monkeypatch) -> None:
    """Restart/reconnect rebuilds detail and child history from durable lineage."""
    from local_operator.harness.types import Message
    from local_operator.session.session import SUBAGENT_ROSTER_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    root_dir = cfg / "sessions" / "root-session"
    child_dir = cfg / "sessions" / "child-session"
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    (child_dir / "origin.json").write_text('{"origin":"subagent"}')
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="root-row")))
    asyncio.run(Transcript(child_dir).append_message(Message.user("oldest", id="child-oldest")))
    asyncio.run(
        Transcript(child_dir).append_message(Message.assistant("newest", id="child-newest"))
    )
    asyncio.run(
        Transcript(root_dir).append_custom(
            SUBAGENT_ROSTER_CUSTOM_TYPE,
            {
                "jobs": [{"id": "child-job", "status": "completed", "label": "child"}],
                "records": [
                    {
                        "job_id": "child-job",
                        "label": "child",
                        "prompt": "inspect durable state",
                        "session_dir": str(child_dir),
                        "outcome": "completed",
                        "result_text": "done",
                    }
                ],
            },
        )
    )

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    detail = client.get("/api/sessions/root-session/agents/child-job")
    assert detail.status_code == 200
    assert detail.json()["prompt"] == "inspect durable state"
    # The detail payload no longer embeds the child transcript — it is fetched
    # lazily from the /history route below so a full repaint never carries an
    # unbounded child transcript past the daemon's 1 MB control-frame limit.
    assert detail.json()["transcript"] == []
    history = client.get("/api/sessions/root-session/agents/child-job/history", params={"limit": 1})
    assert history.status_code == 200
    assert [row["id"] for row in history.json()["entries"]] == ["child-newest"]
    # The full child transcript is still reachable through paging.
    full = client.get("/api/sessions/root-session/agents/child-job/history", params={"limit": 10})
    assert [row["id"] for row in full.json()["entries"]] == ["child-oldest", "child-newest"]

    restarted = MobileDaemon(port=0, password="pw123")
    restarted_client = TestClient(build_app(restarted), follow_redirects=False)
    restarted_client.post("/login", data={"password": "pw123"})
    assert restarted_client.get("/api/sessions/root-session/agents/child-job").status_code == 200
    assert (
        restarted_client.get(
            "/api/sessions/root-session/agents/child-job/history",
            params={"before": "child-newest", "limit": 1},
        ).json()["entries"][0]["id"]
        == "child-oldest"
    )


def test_durable_fold_bounds_prompt_and_outcome_on_the_wire(tmp_path, monkeypatch) -> None:
    """A durable rebuild must not reintroduce the unbounded frame the live caps
    prevent. ``_durable_projection`` rebuilds a roster from the persisted record,
    whose prompt/result/error fields are unbounded on disk; the wire row must
    compact them the same way the live fold does, or a restart/reconnect of a
    deep-roster session re-wedges with the identical oversized-frame symptom.
    """
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import _durable_projection
    from local_operator.mobile.projection import (
        SUBAGENT_OUTCOME_CHARS,
        SUBAGENT_PROMPT_PREVIEW_CHARS,
    )
    from local_operator.session.session import SUBAGENT_ROSTER_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    root_dir = cfg / "sessions" / "root-session"
    child_dir = cfg / "sessions" / "child-session"
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="root-row")))
    asyncio.run(
        Transcript(root_dir).append_custom(
            SUBAGENT_ROSTER_CUSTOM_TYPE,
            {
                "jobs": [{"id": "child-job", "status": "completed", "label": "child"}],
                "records": [
                    {
                        "job_id": "child-job",
                        "label": "child",
                        "prompt": "P" * 50_000,
                        "session_dir": str(child_dir),
                        "outcome": "completed",
                        "result_text": "R" * 50_000,
                    }
                ],
            },
        )
    )

    projection = _durable_projection("root-session")
    assert projection is not None
    row = projection.subagents[0]
    assert len(row.prompt) <= SUBAGENT_PROMPT_PREVIEW_CHARS
    assert len(row.result_text) <= SUBAGENT_OUTCOME_CHARS


def test_durable_fold_keeps_failed_child_error_text_generous(tmp_path, monkeypatch) -> None:
    """A FAILED child's ``error_text`` must survive to the phone in full.

    ``error_text`` is ``str(exc)`` from the parent runner and is NEVER written
    into the child transcript, so the phone's lazy /history fetch cannot recover
    it: the durable wire value is the only copy the Outcome panel can render.
    Capping it at the 200-char ``result_text`` preview would truncate the
    failure tail everywhere on the phone with no recovery path (F1), so the
    durable fold must carry it generously (``SUBAGENT_ERROR_CHARS``). This pins
    that the error tail is not clipped to the result preview length, and that a
    multi-line trace keeps its line breaks.
    """
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import _durable_projection
    from local_operator.mobile.projection import (
        SUBAGENT_ERROR_CHARS,
        SUBAGENT_OUTCOME_CHARS,
    )
    from local_operator.session.session import SUBAGENT_ROSTER_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    root_dir = cfg / "sessions" / "root-session"
    child_dir = cfg / "sessions" / "child-session"
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    # A realistic multi-line provider failure well past the 200-char result cap.
    error = "Traceback (most recent call last):\n" + "\n".join(
        f"  frame {i}: boom in module_{i}" for i in range(60)
    )
    assert len(error) > SUBAGENT_OUTCOME_CHARS
    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="root-row")))
    asyncio.run(
        Transcript(root_dir).append_custom(
            SUBAGENT_ROSTER_CUSTOM_TYPE,
            {
                "jobs": [{"id": "child-job", "status": "failed", "label": "child"}],
                "records": [
                    {
                        "job_id": "child-job",
                        "label": "child",
                        "session_dir": str(child_dir),
                        "outcome": "failed",
                        "error_text": error,
                    }
                ],
            },
        )
    )

    projection = _durable_projection("root-session")
    assert projection is not None
    row = projection.subagents[0]
    assert row.status == "failed"
    # NOT truncated to the 200-char result preview: the whole failure tail rides.
    assert len(row.error_text) > SUBAGENT_OUTCOME_CHARS
    assert len(row.error_text) <= SUBAGENT_ERROR_CHARS
    assert row.error_text.count("\n") > 1  # multi-line structure preserved
    assert "frame 59" in row.error_text  # the tail survives, not just the head


def test_http_command_requires_auth_and_rejects_empty_steer_before_dispatch() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=123,
        kind="tui",
        session_id="root-session",
        conversation_name="root",
        cwd="/tmp",
        model_label="fixture",
        control_port=1,
        control_key="fixture",
    )
    daemon.table.entries[record.pid] = SessionEntry(record)
    client = TestClient(build_app(daemon), follow_redirects=False)
    payload = {
        "op": "steer",
        "command_id": "12345678-1234-4678-9234-567812345678",
        "text": "parent instruction",
    }
    unauthorized = client.post("/api/sessions/root-session/command", json=payload)
    assert unauthorized.status_code == 401

    client.post("/login", data={"password": "pw123"})
    empty = client.post(
        "/api/sessions/root-session/command",
        json={**payload, "text": "   "},
    )
    assert empty.status_code == 422
    assert empty.json() == {"error": "text must be a non-empty string"}


def test_unknown_session_command_is_a_409() -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    app = build_app(daemon)
    client = TestClient(app, follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    reply = client.post("/api/sessions/424242/command", json={"op": "abort"})
    assert reply.status_code == 409
    # A prompt to an unknown/malformed route must not reach continuation child
    # construction; only a proven durable user conversation can wake a host.
    prompt = {"op": "prompt", "command_id": "unknown-1", "text": "hello"}
    assert client.post("/api/sessions/424242/command", json=prompt).status_code == 409
    assert client.post("/api/sessions/%2E%2E%2Foutside/command", json=prompt).status_code in (
        404,
        409,
    )


def test_spawn_dir_gate_allows_home_and_tmp_only(tmp_path, monkeypatch) -> None:
    """The phone may start a session anywhere under home or in the system temp
    dir (a common scratch root), and nowhere else — the gate guards against a
    fat-fingered/traversed path, not against the owner."""
    from pathlib import Path

    from local_operator.mobile import daemon as daemon_mod
    from local_operator.mobile.daemon import _spawn_dir_allowed

    # pytest's tmp_path already lives UNDER the real system temp dir, so pin an
    # explicit fake tmp and home under it and assert against those bounds —
    # otherwise "outside" would still be a child of the real /tmp and allowed.
    home = tmp_path / "home"
    home.mkdir()
    fake_tmp = tmp_path / "scratch"
    fake_tmp.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setattr(daemon_mod, "_tmp_dir", lambda: str(fake_tmp.resolve()))

    # Under home: allowed. Home itself: allowed.
    sub = home / "projects"
    sub.mkdir()
    assert _spawn_dir_allowed(home.resolve())
    assert _spawn_dir_allowed(sub.resolve())

    # The (fake) temp dir and a child of it: allowed.
    assert _spawn_dir_allowed(fake_tmp.resolve())
    child = fake_tmp / "work"
    child.mkdir()
    assert _spawn_dir_allowed(child.resolve())

    # Somewhere neither under home nor tmp: refused.
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert not _spawn_dir_allowed(outside.resolve())


def test_spawn_dir_gate_admits_cloud_workspace_only_in_cloud_runner(tmp_path, monkeypatch) -> None:
    """Inside the cloud runner's daemon the desktop starts sessions in the
    runner's workspace root (``/workspace``), which is neither HOME
    (``/workspace/home``) nor TMPDIR (``/workspace/tmp``). The gate admits it —
    and only its subtree — when the cloud-runner marker env is set; a plain
    local daemon keeps the home/tmp gate even with LOP_CLOUD_WORKSPACE set."""
    from pathlib import Path

    from local_operator.mobile import daemon as daemon_mod
    from local_operator.mobile.daemon import _spawn_dir_allowed

    home = tmp_path / "home"
    home.mkdir()
    fake_tmp = tmp_path / "scratch"
    fake_tmp.mkdir()
    workspace = tmp_path / "workspace"
    (workspace / "repo").mkdir(parents=True)
    sibling = tmp_path / "workspace2"
    sibling.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setattr(daemon_mod, "_tmp_dir", lambda: str(fake_tmp.resolve()))

    # Not the cloud runner: LOP_CLOUD_WORKSPACE alone is just a string in the
    # environment and must not widen the gate.
    monkeypatch.delenv("LOP_CLOUD_SESSION_ID", raising=False)
    monkeypatch.setenv("LOP_CLOUD_WORKSPACE", str(workspace))
    assert not _spawn_dir_allowed(workspace.resolve())
    assert not _spawn_dir_allowed((workspace / "repo").resolve())

    # Cloud runner daemon: the workspace root and everything under it, and
    # nothing beside it (a sibling sharing the string prefix stays refused).
    monkeypatch.setenv("LOP_CLOUD_SESSION_ID", "cloud-session-abc")
    assert _spawn_dir_allowed(workspace.resolve())
    assert _spawn_dir_allowed((workspace / "repo").resolve())
    assert not _spawn_dir_allowed(sibling.resolve())
    assert not _spawn_dir_allowed(elsewhere.resolve())
    # The home/tmp bounds still apply beside the cloud root.
    assert _spawn_dir_allowed(home.resolve())
    assert _spawn_dir_allowed(fake_tmp.resolve())

    # Marker present with LOP_CLOUD_WORKSPACE unset falls back to the cloud
    # workspace default (/workspace), not to whichever root the host happens to
    # have: assert against the constant's own resolved path, never the host's.
    monkeypatch.delenv("LOP_CLOUD_WORKSPACE", raising=False)
    assert daemon_mod._CLOUD_WORKSPACE_DEFAULT == "/workspace"
    default_root = daemon_mod._cloud_spawn_root()
    assert default_root is not None
    assert default_root == Path(daemon_mod._CLOUD_WORKSPACE_DEFAULT).expanduser().resolve()
    assert _spawn_dir_allowed(default_root / "repo")


def test_directories_endpoint_offers_tmp(monkeypatch) -> None:
    daemon = MobileDaemon(port=0, password="pw123")
    app = build_app(daemon)
    client = TestClient(app, follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    body = client.get("/api/directories").json()
    assert "home" in body
    assert "recent" in body
    # /tmp is offered as a scratch start dir beside home.
    assert body.get("tmp")


def test_previous_command_validation_is_bounded_without_side_effects(tmp_path, monkeypatch) -> None:
    """Malformed authenticated continuation input never reaches child startup."""
    import asyncio as _asyncio

    from local_operator.harness.types import Message
    from local_operator.mobile import attach_client
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    directory = cfg / "sessions" / "previous-invalid"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    _asyncio.run(transcript.append_message(Message.user("existing", id="existing")))
    called = False

    async def should_not_start(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        nonlocal called
        called = True
        raise AssertionError("invalid input spawned a continuation")

    monkeypatch.setattr(attach_client, "continue_command", should_not_start)
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    client.post("/login", data={"password": "pw123"})
    invalid = [
        {"op": "prompt", "command_id": "not-a-uuid", "text": "hello"},
        {"op": "prompt", "text": "hello"},
        {"op": "prompt", "command_id": "12345678-1234-5678-1234-567812345678", "text": []},
        {
            "op": "prompt",
            "command_id": "12345678-1234-5678-1234-567812345678",
            "text": "hello",
            "images": {},
        },
    ]
    for payload in invalid:
        response = client.post("/api/sessions/previous-invalid/command", json=payload)
        assert response.status_code in (400, 422)
        assert response.headers["content-type"].startswith("application/json")
        assert "error" in response.json()
    assert not called
    assert [message.id for message in transcript.build_llm_history()] == ["existing"]


def test_failed_wake_recapture_preserves_cached_child_detail(tmp_path, monkeypatch) -> None:
    """A retained summary may be republished before wake construction fails."""
    import asyncio as _asyncio

    from local_operator.harness.types import Message
    from local_operator.mobile import attach_client
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    directory = cfg / "sessions" / "previous-rich"
    directory.mkdir(parents=True)
    _asyncio.run(Transcript(directory).append_message(Message.user("existing", id="existing")))

    daemon = MobileDaemon(port=0, password="pw123")
    projection = SessionProjection(session_id="previous-rich", pid=9, version=7, ended=True)
    projection.subagents = [
        SubagentRow(
            job_id="child-job",
            label="child",
            prompt="secret prompt",
            result_text="full result",
            transcript=[TranscriptEntry(id="child-row", kind="assistant", text="full reply")],
            todos=[TodoPhase(name="Work", items=[TodoItem(text="verify", status="done")])],
        )
    ]
    daemon.capture_subagent_details(projection)

    async def fail(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise ConnectionError("daemon restarted")

    monkeypatch.setattr(attach_client, "continue_command", fail)
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    response = client.post(
        "/api/sessions/previous-rich/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-5678-1234-567812345678",
            "text": "wake again",
        },
    )
    assert response.status_code == 502
    detail = client.get("/api/sessions/previous-rich/agents/child-job")
    assert detail.status_code == 200
    assert detail.json()["prompt"] == "secret prompt"
    assert detail.json()["result_text"] == "full result"
    assert detail.json()["transcript"][0]["text"] == "full reply"
    assert detail.json()["todos"][0]["items"][0]["text"] == "verify"
    assert daemon.session_projections["previous-rich"].ended is False


def test_previous_continuation_transport_failure_is_non_2xx(tmp_path, monkeypatch) -> None:
    """Provider/child/socket failures return an error and never a false ACK."""
    import asyncio as _asyncio

    from local_operator.harness.types import Message
    from local_operator.mobile import attach_client
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    directory = cfg / "sessions" / "previous-failure"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    _asyncio.run(transcript.append_message(Message.user("existing", id="existing")))

    async def fail(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise ConnectionError("daemon restarted")

    monkeypatch.setattr(attach_client, "continue_command", fail)
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    client.post("/login", data={"password": "pw123"})
    response = client.post(
        "/api/sessions/previous-failure/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-5678-1234-567812345678",
            "text": "retry me",
        },
    )
    assert response.status_code == 502
    assert response.json() == {"error": "daemon restarted"}
    history = transcript.build_llm_history()
    assert [message.id for message in history] == ["existing"]


def test_previous_history_pages_full_durable_transcript_once(tmp_path, monkeypatch) -> None:
    """A Previous route pages beyond the projection cap without a live host.

    The first request anchors at the retained tail's oldest row, then each
    cursor walks backwards. Concatenating the pages with that tail must recover
    every folded row exactly once and in chronological order.
    """
    import asyncio as _asyncio

    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import _durable_projection
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    session_id = "durable-history"
    directory = cfg / "sessions" / session_id
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    expected_ids: list[str] = []
    for turn in range(PROJECTION_TRANSCRIPT_LIMIT + 25):
        user = Message.user(f"user {turn}", id=f"u-{turn:03d}")
        assistant = Message.assistant(f"answer {turn}", id=f"a-{turn:03d}")
        _asyncio.run(transcript.append_message(user))
        _asyncio.run(transcript.append_message(assistant))
        expected_ids.extend([user.id, assistant.id])

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    projection = _durable_projection(session_id)
    assert projection is not None
    tail_ids = [entry.id for entry in projection.transcript]
    assert len(tail_ids) == PROJECTION_TRANSCRIPT_LIMIT

    pages: list[list[str]] = []
    # The projection pins the opener at index 0 and keeps the chronological tail
    # after it; the web view therefore anchors history at the first tail row.
    before = tail_ids[1]
    while True:
        response = client.get(
            f"/api/sessions/{session_id}/history", params={"before": before, "limit": 17}
        )
        assert response.status_code == 200
        body = response.json()
        page = [entry["id"] for entry in body["entries"]]
        pages.insert(0, page)
        if not body["has_more"]:
            break
        assert page
        before = page[0]

    recovered = [entry_id for page in pages for entry_id in page] + tail_ids[1:]
    # The pinned opener overlaps the oldest page and is de-duplicated by the
    # web merge, exactly as it is here.
    recovered = list(dict.fromkeys([tail_ids[0], *recovered]))
    assert recovered == expected_ids
    assert len(recovered) == len(set(recovered))


@pytest.mark.parametrize("journal", [False, True], ids=["legacy", "canonical"])
def test_mobile_history_skips_internal_mcp_notice_without_losing_cursor(
    tmp_path, monkeypatch, journal
) -> None:
    from local_operator.harness.message_types import (
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
    )
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.transcript import Transcript

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    sid = "phone-mcp-fixture"
    transcript = Transcript(tmp_path / "sessions" / sid)
    text = "[session warning] MCP server 'fixture' is unavailable"

    async def seed():
        await transcript.append_message(Message.user(f"I saw {text}", id="operator-message"))
        await transcript.append_message(
            CustomMessage(
                id="warning",
                custom_type=SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
                attribution="system",
                details={"text": text},
            )
        )
        await transcript.append_message(Message.assistant("answer", id="answer"))

    asyncio.run(seed())
    before = transcript.path.read_bytes()
    params = {"limit": 1, **({"journal": 1} if journal else {})}
    path = f"/api/sessions/{sid}/history"
    daemon = MobileDaemon(port=0, password="pw123", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        assert client.get(path, params=params).status_code == 401
        client.post("/login", data={"password": "pw123"})
        latest = client.get(path, params=params)
        assert latest.status_code == 200, latest.text
        assert [row["id"] for row in latest.json()["entries"]] == ["answer"]
        assert latest.json()["has_more"] is True
        older = client.get(path, params={**params, "before": "answer"})
        assert older.status_code == 200, older.text
        assert [row["id"] for row in older.json()["entries"]] == ["operator-message"]
        assert text in older.json()["entries"][0]["text"]
        assert older.json()["has_more"] is False
    assert transcript.path.read_bytes() == before


def test_previous_history_rejects_unknown_traversal_and_subagent(tmp_path, monkeypatch) -> None:
    """Durability does not broaden the route beyond human-owned sessions."""
    import asyncio as _asyncio

    from local_operator.harness.types import Message
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    subagent = cfg / "sessions" / "subagent-session"
    subagent.mkdir(parents=True)
    _asyncio.run(Transcript(subagent).append_message(Message.user("hidden", id="hidden")))
    (subagent / "origin.json").write_text('{"origin":"subagent"}')

    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    client.post("/login", data={"password": "pw123"})
    assert client.get("/api/sessions/unknown/history").status_code == 404
    assert client.get("/api/sessions/subagent-session/history").status_code == 404
    # Encoded slash must never turn the public identifier into a filesystem path.
    assert client.get("/api/sessions/%2E%2E%2Foutside/history").status_code in (404, 400)


def test_image_bytes_reads_attachment_from_transcript(tmp_path, monkeypatch) -> None:
    """The image endpoint's helper decodes the Nth image block of a message
    from the on-disk transcript — the lazy source the phone fetches pixels
    from. Index counts IMAGE blocks only, matching _image_refs."""
    import asyncio as _asyncio
    import base64

    from local_operator.harness.types import ImageContent, Message
    from local_operator.mobile.daemon import _image_bytes
    from local_operator.mobile.types import SessionRecord
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    cfg.mkdir()
    # _image_bytes imports config_dir from local_operator.paths at call time,
    # so patching the source module is what redirects it to the fake config.
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    session_id = "sess-img"
    directory = cfg / "sessions" / session_id
    directory.mkdir(parents=True)
    raw = b"\x89PNG\r\n\x1a\nHELLO"
    message = Message.user(
        "look",
        [ImageContent(data=base64.b64encode(raw).decode(), mime_type="image/png")],
    )
    transcript = Transcript(directory)
    _asyncio.run(transcript.append_message(message))

    record = SessionRecord(
        pid=1,
        kind="daemon",
        session_id=session_id,
        conversation_name="",
        cwd=str(tmp_path),
        model_label="",
        control_port=0,
        control_key="k",
    )
    found = _image_bytes(record, message.id, 0)
    assert found is not None
    data, mime = found
    assert data == raw
    assert mime == "image/png"

    # Out-of-range index and unknown entry both miss cleanly.
    assert _image_bytes(record, message.id, 1) is None
    assert _image_bytes(record, "nope", 0) is None


def test_the_slash_sheet_offers_only_what_the_routed_seam_runs() -> None:
    """Issue #1869: the sheet must not promise a command the phone cannot execute.

    The catalogue was the whole registry minus three names, and 35 of the 46
    entries it offered were ``FRONTEND_LOCAL`` — commands whose effect belongs to
    the terminal drawing the widgets, which a phone has no handler for. The set
    the phone can run is the ``AUTHORITATIVE_SESSION`` one (the owner executes it,
    so any attached surface can), and it is read from the same capability table
    the terminal's follower routes by, so this asserts AGREEMENT with that table
    rather than a second list that would be edited by the same hand that adds a
    command.
    """
    from local_operator.session.frontend_state import CommandScope, _slash_capabilities
    from local_operator.slash_commands import SLASH_COMMANDS

    daemon = MobileDaemon(port=0, password="pw123")
    offered = {c["name"] for c in daemon.slash_commands()}
    routed = {
        cap.command
        for cap in _slash_capabilities()
        if cap.scope is CommandScope.AUTHORITATIVE_SESSION
    }
    assert offered == routed, (
        f"sheet offers {sorted(offered - routed)} the route does not run and hides "
        f"{sorted(routed - offered)} it does"
    )
    assert offered, "an empty sheet would pass the equality above for the wrong reason"
    # The commands the issue named as already working must survive the filter...
    assert {"goal", "compact", "mcp", "model", "approvals", "context"} <= offered
    # ...and the terminal-only majority must be gone, chrome included.
    for dead in ("exit", "clear", "resume", "new", "copy", "help", "theme", "usage"):
        assert dead in {c.name for c in SLASH_COMMANDS}, f"{dead} left the registry"
        assert dead not in offered, dead


def test_oversized_control_frames_report_the_rate_not_each_frame(caplog, monkeypatch) -> None:
    """One line per skipped frame buried the relay log; the RATE is the signal.

    Field measurement on the operator's machine: 6,104,351
    ``oversized control frame`` records were 78% of a 420 MB ``mobile.log``, and
    the records that mattered (a stalled runtime, the MCP client, the schedule)
    were unreadable past them. Every skipped frame does cost a session its live
    projection, so the count must not be lost — only its per-frame line.

    A single frame is still reported on its own, because a one-off is a real
    event and a reader should see it immediately. A flood collapses to one line
    per window carrying the window count and a monotonic total, so a producer
    that regresses and then stops is still accounted for by the next line.
    """
    import logging

    from local_operator.mobile import daemon as daemon_module

    clock = {"now": 1_000.0}
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock["now"])
    counter = daemon_module._OversizedControlFrames()

    with caplog.at_level(logging.WARNING, logger=daemon_module.logger.name):
        counter.note(7742)
        assert "first oversized control frame from pid 7742" in caplog.text

        caplog.clear()
        for _ in range(5_000):
            counter.note(7742)
        assert caplog.text == "", "a flood must not be one log line per frame"

        clock["now"] += daemon_module.OVERSIZED_CONTROL_WINDOW_S + 0.1
        counter.note(7742)
        assert caplog.text.count("oversized control frame") == 1, caplog.text
        assert "5001 oversized control frames from pid 7742" in caplog.text
        assert "5002 this process" in caplog.text

        # A different session's flood is accounted for separately, so one noisy
        # child cannot hide another's count.
        caplog.clear()
        counter.note(9911)
        assert "first oversized control frame from pid 9911" in caplog.text


def test_the_phone_list_carries_the_drain_so_its_row_can_say_it(tmp_path, monkeypatch) -> None:
    """UX round 2, U8: a signalled runtime also STREAMS, so the list said "busy".

    The phone's row ladder is driven by ``streaming``, which is true of a
    draining runtime exactly as it is of an ordinary working one — so the list
    the operator reads on a phone could not tell "finishing a turn somebody
    asked it to finish" from "working". The record's phrase is carried as its
    own additive field; a client that does not know it renders exactly as
    before, which is what makes this safe to ship before the card's own
    treatment of it.

    The live halves below are registry rows for sessions whose directories
    exist — a runtime materialises one before it publishes — and the merge
    checks exactly that (review round 1, MAJOR-1: a live-only id answers the
    same user-facing predicate the scan applies, and a conversation with no
    directory is not a row). An EMPTY directory is enough: with no marker the
    session reads as the user's own.
    """
    from local_operator.session.runtime.types import LEAVING_ON_SIGNAL, SessionRecord

    cfg = tmp_path / "config"
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    for session_id in ("s-drain", "s-plain", "s-old"):
        (cfg / "sessions" / session_id).mkdir(parents=True, exist_ok=True)

    def record(session_id: str = "s-drain", pid: int = 4321, **extra: Any) -> SessionRecord:
        return SessionRecord(
            pid=pid,
            kind="tui",
            session_id=session_id,
            conversation_name="draining",
            cwd="/tmp",
            model_label="test/model",
            control_port=1,
            control_key="k",
            **extra,
        )

    daemon = MobileDaemon(port=0, password="pw")
    draining = record(leaving=LEAVING_ON_SIGNAL, busy=True)
    daemon.table.entries[draining.pid] = SessionEntry(draining)
    rows = daemon.table._merge_summaries({})
    assert rows[0]["leaving"] == LEAVING_ON_SIGNAL, rows[0]

    # An ordinary busy session carries nothing, so the field means something.
    plain = record("s-plain", pid=4322, busy=True)
    daemon.table.entries[plain.pid] = SessionEntry(plain)
    daemon.table.entries.pop(draining.pid)
    rows = daemon.table._merge_summaries({})
    assert rows[0]["leaving"] == "", rows[0]

    # And a record written by an OLDER runtime (no such field) is empty rather
    # than missing: this list is served on a host mid-upgrade.
    old = record("s-old", pid=4323)
    del old.leaving  # type: ignore[attr-defined]
    daemon.table.entries.pop(plain.pid)
    daemon.table.entries[old.pid] = SessionEntry(old)
    rows = daemon.table._merge_summaries({})
    assert rows[0]["leaving"] == "", rows[0]


def test_the_phone_list_carries_the_delegated_work_from_the_record(tmp_path, monkeypatch) -> None:
    """The phone's count is the RECORD's, and a missing one is not a zero.

    Two definitions of one number used to be in play. This list counted
    ``status == "running"`` over the live projection while the record counts
    ``RUNNING_SUBAGENT_STATUSES`` — which also holds ``starting`` and
    ``pausing``, so a child spinning up was invisible on the phone — and a
    session the daemon is not relaying has no projection at all. The record is
    resident and heartbeating for every live session, so it is the one source
    that answers for all of them.

    ``None`` IS THE PART THAT MATTERS. A durable-only row has no live record,
    and a record written by an older runtime carries no field: both must reach
    the client as ``null``. Rendering either as ``0`` would tell the operator
    there are no subagents on a session the phone could not ask about, which is
    the same class of lie as an empty list standing in for an unreadable store.

    The live halves carry real session directories (a runtime materialises one
    before publishing; the merge's live-only filter is the same predicate the
    scan applies — review round 1, MAJOR-1). Empty directories are enough: no
    marker reads as the user's own.
    """
    from local_operator.session.runtime.types import SessionRecord

    cfg = tmp_path / "config"
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    for session_id in ("s-parent", "s-parked", "s-older"):
        (cfg / "sessions" / session_id).mkdir(parents=True, exist_ok=True)

    def record(session_id: str = "s-parent", pid: int = 4321, **extra: Any) -> SessionRecord:
        return SessionRecord(
            pid=pid,
            kind="daemon",
            session_id=session_id,
            conversation_name="parent",
            cwd="/tmp",
            model_label="test/model",
            control_port=1,
            control_key="k",
            **extra,
        )

    daemon = MobileDaemon(port=0, password="pw")
    parent = record(subagents_running=2, subagents_queued=1)
    daemon.table.entries[parent.pid] = SessionEntry(parent)
    rows = daemon.table._merge_summaries({})
    assert rows[0]["subagents_running"] == 2, rows[0]
    assert rows[0]["subagents_queued"] == 1, rows[0]

    # Parked-only is the state that must not read as idle, so the two counts
    # travel as a pair rather than being summed here.
    parked = record("s-parked", pid=4324, subagents_running=0, subagents_queued=2)
    daemon.table.entries.pop(parent.pid)
    daemon.table.entries[parked.pid] = SessionEntry(parked)
    rows = daemon.table._merge_summaries({})
    assert (rows[0]["subagents_running"], rows[0]["subagents_queued"]) == (0, 2), rows[0]

    # A record from an older runtime: the field is absent, and absent is None.
    old = record("s-older", pid=4325)
    del old.subagents_running  # type: ignore[attr-defined]
    del old.subagents_queued  # type: ignore[attr-defined]
    daemon.table.entries.pop(parked.pid)
    daemon.table.entries[old.pid] = SessionEntry(old)
    rows = daemon.table._merge_summaries({})
    assert rows[0]["subagents_running"] is None, rows[0]
    assert rows[0]["subagents_queued"] is None, rows[0]

    # And a durable-only row — no live entry at all — reports nothing rather
    # than zero, which is what the phone's slot mark and chip are hidden on.
    daemon.table.entries.pop(old.pid)
    rows = daemon.table._merge_summaries({"s-durable": None})
    assert rows[0]["subagents_running"] is None, rows[0]
    assert rows[0]["subagents_queued"] is None, rows[0]


def test_the_phone_list_carries_the_workstream_opener() -> None:
    """PR C: a machine-opened row reaches the phone with its opener on board.

    The phone list carried no opener/origin while the TUI and desktop both mark
    machine-opened rows — the 2026-09-18 confusion class, one surface out. The
    daemon publishes the same frozen three-key object the desktop wire does
    (``resume.OPENED_BY_KEYS``) and None on every ordinary row; the object's
    PRESENCE is the fact the phone's chip is drawn from, so a row whose opener
    could not be identified still carries it, with null members rather than no
    mark. Built through the real writers and the real scan, so the chain
    marker → durable row → merge is what is exercised, not a hand-built dict.
    """
    from local_operator.paths import config_dir
    from local_operator.resume import (
        ORIGIN_AGENT_WORKSTREAM,
        mark_session_origin,
        recent_session_rows,
        write_session_title,
    )

    daemon = MobileDaemon(port=0, password="pw")

    def seed(session_id: str, opener: dict[str, str | None] | None) -> None:
        directory = config_dir() / "sessions" / session_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
        write_session_title(directory, f"conversation {session_id}", user_set=False, past_names=[])
        if opener is not None:
            mark_session_origin(directory, ORIGIN_AGENT_WORKSTREAM, opened_by=opener)

    seed("ws0000000001", {"agent": "manager", "label": "sessions-tool", "session": "e84228882245"})
    seed("ws0000000002", {"agent": None, "label": None, "session": None})
    seed("plain0000001", None)
    durable = {row.id: row for row in recent_session_rows(config_dir(), 100, strict=True)}
    rows = {row["session_id"]: row for row in daemon.table._merge_summaries(durable)}

    assert rows["ws0000000001"]["opened_by"] == {
        "agent": "manager",
        "label": "sessions-tool",
        "session": "e84228882245",
    }
    # Presence is the fact: all-null members still mean "an agent opened this".
    assert rows["ws0000000002"]["opened_by"] == {"agent": None, "label": None, "session": None}
    # The control: an ordinary conversation carries no opener, and neither
    # does a row the durable scan could not describe.
    assert rows["plain0000001"]["opened_by"] is None
    merged = daemon.table._merge_summaries({"s-durable": None})
    assert merged[0]["opened_by"] is None, merged[0]


def test_the_phone_list_withholds_counts_the_daemon_cannot_vouch_for(tmp_path, monkeypatch) -> None:
    """U1: the phone must not advertise children the terminal calls "Leaving…".

    The summary carries no status CODE, so a client drawing a mark from the
    counts alone would keep saying "2 subagents running" about a session the
    TUI and the desktop are describing as draining or silent. The counts are a
    claim about a LIVE RUNTIME, and the daemon is the only party that can say
    whether the runtime is still there to make it — so the gate is here, at the
    source, and ``None`` is what the client hides a mark and a chip on.

    Three arms, each with the session otherwise identical (2 running, 1 parked),
    so a passing assertion is about the one condition it names: a DEGRADED dial
    (the relay cannot confirm anything), a STOPPED heartbeat (the constant the
    catalogue's own ``wedged`` verdict uses), and a runtime that is LEAVING.

    The entry's directory is real (the merge's live-only filter is the same
    predicate the scan applies — review round 1, MAJOR-1); empty reads as the
    user's own.
    """
    import time

    from local_operator.session.runtime.types import (
        HEARTBEAT_TIMEOUT_S,
        LEAVING_ON_SIGNAL,
    )

    cfg = tmp_path / "config"
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    (cfg / "sessions" / "s-fresh").mkdir(parents=True, exist_ok=True)

    def record(session_id: str = "s-fresh", pid: int = 4401) -> Any:
        return SessionRecord(
            pid=pid,
            kind="tui",
            session_id=session_id,
            conversation_name="parent",
            cwd="/tmp",
            model_label="test/model",
            control_port=1,
            control_key="fixture",
            detached=True,
            subagents_running=2,
            subagents_queued=1,
        )

    daemon = MobileDaemon(port=0, password="pw")
    fresh = record()
    daemon.table.entries[fresh.pid] = SessionEntry(fresh)
    rows = daemon.table._merge_summaries({})
    assert (rows[0]["subagents_running"], rows[0]["subagents_queued"]) == (2, 1), rows[0]

    # ...a dial that is down. The relay has confirmed nothing since it broke.
    entry = daemon.table.entries[fresh.pid]
    entry.degraded = True
    rows = daemon.table._merge_summaries({})
    assert rows[0]["subagents_running"] is None, rows[0]
    assert rows[0]["subagents_queued"] is None, rows[0]

    # ...an owner that stopped reporting, i.e. the row the catalogue calls wedged.
    entry.degraded = False
    entry.record.heartbeat_at = time.time() - HEARTBEAT_TIMEOUT_S - 1
    rows = daemon.table._merge_summaries({})
    assert rows[0]["subagents_running"] is None, rows[0]

    # ...and a runtime on its way out. Its children ARE running; the phrase is
    # what the row leads with, exactly as `SessionRow.delegating` gates on it.
    entry.record.heartbeat_at = time.time()
    entry.record.leaving = LEAVING_ON_SIGNAL
    rows = daemon.table._merge_summaries({})
    assert rows[0]["subagents_running"] is None, rows[0]
    assert rows[0]["subagents_queued"] is None, rows[0]
    assert rows[0]["leaving"] == LEAVING_ON_SIGNAL, rows[0]

    # ...and an ENDED conversation is not a live row at all: the merge skips it
    # (`if entry.ended: continue`), so it can only return through its durable row
    # — which has no live entry and therefore no counts (the arm above).
    entry.record.leaving = ""
    entry.ended = True
    assert daemon.table._merge_summaries({}) == []

    # ...and a DAMAGED count is not a count. This summary is a fourth consumer of
    # the two fields, so it applies the same rule the other three do: a float
    # would otherwise reach the wire, where the client's `typeof … === "number"`
    # accepts it and the chip prints `4.5 subagents` as measured fact (round 2,
    # MINOR 1).
    entry.ended = False
    for damaged in (4.5, True, "3", -1, [2]):
        # A FOREIGN VALUE ON PURPOSE (`# type: ignore` is the point):
        # ``from_json`` validates nothing, so this is what a damaged record hands
        # the reader — the population the rule exists for.
        entry.record.subagents_running = damaged  # type: ignore[assignment]
        rows = daemon.table._merge_summaries({})
        assert rows[0]["subagents_running"] is None, (damaged, rows[0])
    entry.record.subagents_running = 2


# --- the phone's listing: membership, so an unreadable store is not an empty one --


def _listing_rows(cfg, *session_ids: str):
    """One user-visible session per id, with the activity the scan requires.

    Built through the catalogue suite's own helpers so this file and that one
    agree about what a listable session IS, rather than this one growing a
    second opinion about it.
    """
    from tests.unit.session.test_catalog_read_failures import _store

    return _store(cfg, *session_ids)


@pytest.mark.asyncio
async def test_a_phone_listing_keeps_the_rows_it_read_when_the_store_goes_unreadable(
    tmp_path, monkeypatch
) -> None:
    """The wipe this repairs, on the surface whose client replaces the whole list.

    The phone's home screen does ``sessions = payload.sessions`` — MEMBERSHIP,
    not a merge — so a durable half that answers "zero conversations" for a
    store it could not read empties the operator's history with nothing to say
    why. The rows it already had are the true answer; they are what this serves.

    The failure is injected at the REAL seam (``os.scandir`` of the store), and
    the second read is forced through ``invalidate_summaries_cache`` — the path
    a structural change takes — because that is the state where the fresh cache
    is gone and only the last listing that was actually read can answer.
    """
    import errno
    import os

    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    real_scandir = os.scandir

    table = SessionTable()
    first = await table.summaries()
    assert {row["session_id"] for row in first} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert table.listing_degraded() == []

    _failing_open(monkeypatch, store, OSError(errno.EIO, "Input/output error"))
    table.invalidate_summaries_cache()
    second = await table.summaries()

    assert {row["session_id"] for row in second} == {
        "aaaaaaaaaaaa",
        "bbbbbbbbbbbb",
    }, "an unreadable store must not be published as an empty conversation list"
    assert table.listing_degraded() == ["sessions"]

    # And the healing is real: once the read works again the marker clears, so a
    # client keyed on it cannot latch a stale "couldn't refresh".
    #
    # The seam is healed by hand rather than with ``monkeypatch.undo()``: undo
    # drops EVERY patch on this fixture, including the config-dir isolation this
    # suite runs under, and the next read would then walk the operator's real
    # store.
    monkeypatch.setattr(os, "scandir", real_scandir)
    table.invalidate_summaries_cache()
    third = await table.summaries()
    assert {row["session_id"] for row in third} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert table.listing_degraded() == []


@pytest.mark.asyncio
async def test_a_cold_listing_against_an_unreadable_store_says_so(tmp_path, monkeypatch) -> None:
    """Nothing to serve is still not a verdict about the operator's conversations.

    A daemon that has never read the store has no rows to keep, so the frame is
    empty — but the marker rides with it, which is what lets a client say
    "couldn't read" instead of rendering "no conversations" over a read that
    never happened.
    """
    import errno

    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    _failing_open(monkeypatch, store, OSError(errno.EACCES, "Permission denied"))

    table = SessionTable()
    rows = await table.summaries()

    assert rows == []
    assert table.listing_degraded() == ["sessions"]


@pytest.mark.asyncio
async def test_the_store_failure_is_a_ttl_paced_retry_not_a_rescan_per_repaint(
    tmp_path, monkeypatch
) -> None:
    """A store that stays unreadable must not be rescanned on every repaint.

    The live-projection push path repaints the list ~30x/s. If a FAILED attempt
    left the timestamp unset, every one of those would re-walk a store that
    just failed to walk, on the single daemon loop — the starvation the TTL
    cache exists to prevent, reintroduced by the error path.
    """
    import errno

    from local_operator import resume as resume_module
    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    _failing_open(monkeypatch, store, OSError(errno.EIO, "Input/output error"))

    calls = {"n": 0}
    real_rows = resume_module.recent_session_rows

    # ``**kwargs`` forwards the listing predicates (``include_temporary``) the
    # daemon's window passes; this double only counts walks.
    def counting_rows(directory, limit=None, *, strict=False, **kwargs):
        calls["n"] += 1
        return real_rows(directory, limit, strict=strict, **kwargs)

    monkeypatch.setattr(resume_module, "recent_session_rows", counting_rows)

    table = SessionTable()
    await table.summaries()
    assert calls["n"] == 1
    calls["n"] = 0
    for _ in range(30):
        table.notify_list_changed()
        await table.summaries()
    assert calls["n"] == 0, "a failed read must back off for the TTL, not retry per repaint"


def test_the_listing_route_publishes_the_marker_beside_the_rows(tmp_path, monkeypatch) -> None:
    """The wire half: the marker and the rows travel together, on both transports.

    ``/api/sessions`` and the ``sessions`` event frame are built by ONE function
    (``_list_frame``) because the phone's home screen reads the SSE one, and a
    marker present on only one of two spellings of the same answer is a marker
    that screen never sees. Pinned on the JSON route, which is the same payload.
    """
    import errno

    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    healthy = client.get("/api/sessions").json()
    assert {row["session_id"] for row in healthy["sessions"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert healthy["degraded"] == []

    _failing_open(monkeypatch, store, OSError(errno.EMFILE, "Too many open files"))
    daemon.table.invalidate_summaries_cache()
    broken = client.get("/api/sessions").json()

    assert {row["session_id"] for row in broken["sessions"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert broken["degraded"] == ["sessions"]


@pytest.mark.asyncio
async def test_a_deferred_attention_read_degrades_the_listing_instead_of_raising(
    tmp_path, monkeypatch
) -> None:
    """The read the incident's own chain ends in, at the call site that had no arm.

    ``SessionTable._build`` reads the attention store AFTER the durable scan, and
    that read was the one listing read in the tree without an ``except`` (round-2
    review MINOR-A / round-2 QA Q-1): a lock that outlasted the store's retry
    budget raised ``AttentionReadDeferred`` straight out of ``summaries``, so the
    phone's ``GET /api/sessions`` answered 500 while its neighbours degraded. The
    arms asserted here are what make it answer: the rows are kept, their last
    truly READ marks are kept -- recency, not current truth, so a completion that
    lands or is acknowledged during the outage stays invisible to the marks until
    the next successful read, which ``degraded: ["attention"]`` is the only thing
    to disclose -- and the failure is named in the list the marker already
    travels in.

    Injected at the CLASS, which pins THIS call site rather than the store: an
    edit that removes the ``except`` re-raises out of ``summaries`` and fails
    here. The seam is the build's ONE store read (``state_many_and_revision`` --
    push/ack-sync S1 made the states and the revision token share a connection,
    see its docstring). The store's own retry and its typed verdict are pinned
    separately in ``tests/unit/session/test_attention_lock_contention.py``.
    """
    from local_operator.session.attention import AttentionReadDeferred, AttentionStore

    cfg = tmp_path / "config"
    _listing_rows(cfg, "aaaaaaaaaaaa")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    # A REAL unread completion, so "the marks were kept" below is about a mark
    # that existed rather than about a default that happens to match one.
    AttentionStore().publish("session/aaaaaaaaaaaa", str(uuid.uuid4()), "answer", "complete")

    table = SessionTable()
    healthy = await table.summaries()
    assert [row["unseen"] for row in healthy] == [True], healthy
    assert table.listing_degraded() == []

    real_read = AttentionStore.state_many_and_revision

    def defers(_store, _conversations):
        raise AttentionReadDeferred("attention store stayed busy through 2 attempts")

    monkeypatch.setattr(AttentionStore, "state_many_and_revision", defers)
    table.invalidate_summaries_cache()
    degraded = await table.summaries()

    assert [row["session_id"] for row in degraded] == ["aaaaaaaaaaaa"]
    assert [row["unseen"] for row in degraded] == [True], (
        "a deferred read must keep the marks of the last read that SUCCEEDED: "
        "this completion was unread then, and re-deriving from defaults is the "
        "``unseen: false`` the store exists to stop. The guarantee is recency, "
        "NOT current truth -- a completion landing or acked while the read is "
        "deferred stays invisible here until the next successful read, and "
        "``degraded: ['attention']`` is what discloses it"
    )
    assert table.listing_degraded() == ["attention"]

    # And the marker does not latch — the next successful read clears it, which
    # is what lets a client's "couldn't refresh" go away on its own. The seam is
    # healed by hand rather than with ``monkeypatch.undo()``, which would drop
    # the config-dir isolation patch too and walk the operator's real store.
    monkeypatch.setattr(AttentionStore, "state_many_and_revision", real_read)
    table.invalidate_summaries_cache()
    healed = await table.summaries()
    assert [row["unseen"] for row in healed] == [True]
    assert table.listing_degraded() == []


def test_the_listing_route_serves_a_deferred_attention_read(tmp_path, monkeypatch) -> None:
    """The wire half: past the budget the list route degrades instead of 500ing.

    ``GET /api/sessions`` answered 500 @10.8 s on the previous head once a lock
    outlasted the store's retry budget, because ``_list_frame`` -> ``summaries``
    let ``AttentionReadDeferred`` escape to uvicorn. A route may not lose the
    rows it DID read to a read behind them: it answers 200 with those rows and
    names the decoration, the shape the durable half already uses on this frame.
    """
    from local_operator.session.attention import AttentionReadDeferred, AttentionStore

    cfg = tmp_path / "config"
    _listing_rows(cfg, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    healthy = client.get("/api/sessions").json()
    assert healthy["degraded"] == []

    def defers(_store, _conversations):
        raise AttentionReadDeferred("attention store stayed busy through 2 attempts")

    monkeypatch.setattr(AttentionStore, "state_many_and_revision", defers)
    daemon.table.invalidate_summaries_cache()
    response = client.get("/api/sessions")

    assert response.status_code == 200
    body = response.json()
    assert {row["session_id"] for row in body["sessions"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert body["degraded"] == ["attention"]


def test_the_history_route_names_the_store_it_could_not_read(tmp_path, monkeypatch) -> None:
    """The phone's other conversation list, and the same rule.

    ``/api/sessions/past`` is a second listing of the operator's conversations,
    so a store it cannot walk may not reach it as "there are none" either. Its
    previous shape was worse than the home listing's: ``except Exception:
    return []`` laundered EVERY failure into an empty history, bugs included.

    Whose list this is, stated correctly because the first draft of this
    docstring was not: the shipped history screen is ``mobile/web/src/screens/
    past-sessions.tsx`` and it renders ``searchSessions(query)``, i.e.
    ``/api/sessions/search`` — pinned separately below. ``api.ts``'s
    ``getPastSessions`` helper has no call site anywhere in the tree, so this
    route is a listing with no shipped renderer of its own; it is still a
    listing, and the rule is about the wire, not about who reads it today.
    """
    import errno

    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    healthy = client.get("/api/sessions/past").json()
    assert {row["id"] for row in healthy["sessions"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert healthy["degraded"] == []

    _failing_open(monkeypatch, store, OSError(errno.EACCES, "Permission denied"))
    broken = client.get("/api/sessions/past").json()

    assert broken["sessions"] == []
    assert broken["degraded"] == ["sessions"]


def test_a_non_store_failure_on_the_history_route_is_not_laundered(tmp_path, monkeypatch) -> None:
    """The half of the removal that the store test above cannot pin.

    ``_past_sessions`` dropped its ``except Exception: return []`` because it
    swallowed defects along with ``EACCES``, and the test above asserts only the
    GRACEFUL half (``[], ["sessions"]``). Without this pin a future refactor can
    put the broad catch back and stay green, which is how the laundering
    returned the first time. A failure that is not the store read reaches the
    request as a failure.
    """
    cfg = tmp_path / "config"
    _listing_rows(cfg, "aaaaaaaaaaaa")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    class _NotAStoreRead(Exception):
        """A defect in the row builder: exactly what may not be laundered."""

    def exploding_recent_session_rows(config_dir, limit=None, **kwargs):
        raise _NotAStoreRead("row builder bug")

    # Patched at the module the route imports FROM at call time, so the real
    # store never has to be broken to reach this arm.
    monkeypatch.setattr("local_operator.resume.recent_session_rows", exploding_recent_session_rows)

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    with pytest.raises(_NotAStoreRead):
        client.get("/api/sessions/past")


def test_the_search_route_names_the_store_it_could_not_read(tmp_path, monkeypatch) -> None:
    """The listing the shipped history screen ACTUALLY renders, and the marker.

    ``mobile/web/src/screens/past-sessions.tsx`` runs ``searchSessions("")`` on
    mount and then replaces its whole list with ``r.sessions`` — membership, not
    a merge — so this route's empty answer is the same claim the two listing
    routes had to stop making. Round 2 found it answering ``200`` with
    ``keys=['query', 'sessions']`` and no marker at all for a store it could not
    read, which is how the screen came to say "no past sessions yet" about a
    history nobody had read.

    The marker is the phone's own ``DEGRADED_DURABLE_LISTING`` word, the same
    one the home listing and the history route use, so a renderer keys on one
    vocabulary. Recording what the SCREEN should do with it (a "couldn't load"
    state instead of that empty text) is a user-visible design round of its own
    and is deferred on the PR rather than guessed at here.
    """
    import errno

    from tests.unit.session.test_catalog_read_failures import _failing_open

    cfg = tmp_path / "config"
    store = _listing_rows(cfg, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    healthy = client.get("/api/sessions/search", params={"q": ""}).json()
    assert {row["id"] for row in healthy["sessions"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert healthy["degraded"] == []

    # A store that READS, queried for something absent: still no marker. Or the
    # marker would mean "this search found nothing", and every miss on a healthy
    # phone would render as a failed read.
    miss = client.get("/api/sessions/search", params={"q": "zzzz-no-such-session"}).json()
    assert miss["sessions"] == []
    assert miss["degraded"] == []

    _failing_open(monkeypatch, store, OSError(errno.EACCES, "Permission denied"))
    broken = client.get("/api/sessions/search", params={"q": ""}).json()

    assert broken["sessions"] == []
    assert broken["degraded"] == ["sessions"], (
        "the screen the operator actually looks at must be able to tell an "
        "unreadable store from an empty one"
    )


class _SlashHandle(FakeHandle):
    """``FakeHandle`` plus the one op the authority seam guards (issue #1310)."""

    async def run_slash_authoritative(  # noqa: ANN001, ANN202
        self, command, args, images, locality=None, consumers=None
    ):
        return await self._record("slash_result", command, args)


def test_a_failed_handshake_clears_a_standing_one_and_a_repaint_does_not() -> None:
    """The two halves of the relay's adopt rule, pinned as a FUNCTION.

    Both halves are security-relevant and only one of them was covered: every
    existing test drives the repaint half through a socket, so a mutation that
    preserved the state on ANY proof-less frame — i.e. one that treats an
    impostor's answer to our nonce as a repaint — left all 359 delta tests green
    (agent review round 3, R3-2). The impostor's shape is a frame that answers
    our nonce with a salt and no usable proof, and it has to CLEAR: a connection
    that just failed a handshake must not keep the authority of one that
    succeeded.
    """
    from types import SimpleNamespace

    from local_operator.harness.approval import (
        handshake_proof,
        mint_operator_cap,
        operator_nonce,
    )
    from local_operator.mobile.daemon import SessionEntry, _adopt_operator_handshake

    cap = mint_operator_cap()
    nonce = operator_nonce()
    salt = operator_nonce()

    def handshaken() -> Any:
        # ``Any`` rather than a real record: this test is about the ADOPT rule,
        # which reads four fields the entry owns and never touches the record.
        record: Any = SimpleNamespace(pid=4242, session_id="sess-1")
        entry = SessionEntry(record)
        entry.operator_cap = cap
        entry.operator_nonce = nonce
        entry.operator_salt = salt
        entry.authority_bearing = True
        return entry

    # A REPAINT carries neither key, and must leave the handshake standing.
    repaint = handshaken()
    _adopt_operator_handshake(repaint, {"op": "projection", "data": {"epoch": "e-2"}})
    assert repaint.authority_bearing is True
    assert repaint.operator_salt == salt

    # The WELCOME re-establishes it, from the proof this runtime can compute.
    welcome = handshaken()
    good_salt = operator_nonce()
    _adopt_operator_handshake(
        welcome,
        {
            "op": "projection",
            "operator_salt": good_salt,
            "operator_proof": handshake_proof(cap, client_nonce=nonce, server_salt=good_salt),
        },
    )
    assert welcome.authority_bearing is True
    assert welcome.operator_salt == good_salt

    # A SALT WITH NO USABLE PROOF is the impostor, whatever its shape: no proof
    # at all, a wrong-but-well-formed proof, and a salt that is not wire hex.
    for frame in (
        {"op": "projection", "operator_salt": operator_nonce()},
        {
            "op": "projection",
            "operator_salt": operator_nonce(),
            "operator_proof": handshake_proof(
                mint_operator_cap(), client_nonce=nonce, server_salt=salt
            ),
        },
        {"op": "projection", "operator_salt": "not-hex"},
        # A proof WITHOUT a salt is a handshake attempt too, and cannot verify.
        {
            "op": "projection",
            "operator_proof": handshake_proof(cap, client_nonce=nonce, server_salt=salt),
        },
    ):
        failed = handshaken()
        _adopt_operator_handshake(failed, frame)
        assert failed.authority_bearing is False, frame
        assert failed.operator_salt == "", frame


@pytest.mark.asyncio
async def test_the_relay_presents_the_capability_for_a_runtime_it_started(
    operator_cap: bytes,
) -> None:
    """THE PHONE'S HALF, and the surface table's claim made true (UX round 1, U3).

    ``MobileDaemon.request`` writes its own frames rather than going through
    ``AttachClient._present_authority``, so before this the phone could never
    loosen or approve ANYTHING — including a session whose runtime the relay
    itself had started, which is the one case the table promises works. The
    relay is a legitimate console exactly when it spawned the runtime, so the
    capability is resolved per dial (``_dial``) and the proof attached per
    request (``_operator_request_proof``).

    Three claims, and the third is what stops the first from being vacuous:

    * a relay dialling a runtime IT started completes the handshake and its
      ``/approvals auto`` reaches the sink — a receipt, not a refusal;
    * the same relay dialling a runtime another process started completes no
      handshake, so its request is refused with the typed category rather than
      a bare message (which is what the phone's HTTP layer renders as 422);
    * an ORDINARY request still works on the refused connection, because the
      seam guards one class and nothing else.
    """
    from local_operator.harness.approval import (
        OPERATOR_AUTHORITY_REQUIRED_NOTICE,
        OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE,
        reset_operator_caps_for_tests,
    )
    from local_operator.session.errors import OperatorAuthorityRequired

    handle = _SlashHandle()
    # ``operator_cap`` registers the value under THIS process's pid, which is
    # the key ``_dial`` resolves against — i.e. "this relay started it".
    registrant = RuntimeServer(handle, kind="tui", operator_cap=operator_cap)
    registrant.start()
    try:
        deadline = asyncio.get_running_loop().time() + 5
        record = None
        while asyncio.get_running_loop().time() < deadline:
            found = registry.scan()
            if found and found[0][1] == "live":
                record = found[0][0]
                break
            await asyncio.sleep(0.1)
        assert record is not None

        daemon = MobileDaemon(port=0, password="pw")
        entry = SessionEntry(record)
        daemon.table.entries[record.pid] = entry
        dial = asyncio.ensure_future(_dial(daemon, entry))
        try:
            for _ in range(50):
                if entry.authority_bearing:
                    break
                await asyncio.sleep(0.1)
            assert entry.authority_bearing, "the relay did not complete the handshake it owns"

            reply = await daemon.request(
                record.pid, "slash_result", command="approvals", args="auto", images=[]
            )
            assert reply["op"] == "result", reply
            assert handle.calls[-1][0] == "slash_result"
        finally:
            dial.cancel()

        # THE SAME RELAY, A RUNTIME IT DID NOT START: nothing to present. The
        # capability table is dropped rather than the registrant restarted,
        # because the two ends of this claim are "this process holds a value for
        # that pid" and "it does not" — which is exactly what the table is.
        reset_operator_caps_for_tests()
        entry2 = SessionEntry(record)
        daemon.table.entries[record.pid] = entry2
        dial = asyncio.ensure_future(_dial(daemon, entry2))
        try:
            for _ in range(50):
                if entry2.projection is not None:
                    break
                await asyncio.sleep(0.1)
            assert entry2.authority_bearing is False
            with pytest.raises(OperatorAuthorityRequired) as refusal:
                await daemon.request(
                    record.pid, "slash_result", command="approvals", args="auto", images=[]
                )
            # WHICH OF THE TWO REFUSALS, from the host: a runtime with no anchor to
            # verify against names the install step instead of offering two remedies
            # that cannot run (UX round 6, U1/U2). Both are the same refusal to a
            # caller keying on the base code — which is why the assertion is against
            # the pair rather than one string.
            assert str(refusal.value) in (
                OPERATOR_AUTHORITY_REQUIRED_NOTICE,
                OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE,
            ), str(refusal.value)
            # ...AND A REFUSED CARD IS REBUILT AS THE CARD'S SENTENCE (UX review
            # round 3, U11). The runtime sends the op as a token; this writer
            # dropped it, so the phone — the surface the card copy was written
            # for — read about a command its user never typed, on a question that
            # had survived. The trigger is forwarded now, and this is the
            # assertion that keeps it.
            from local_operator.harness.approval import (
                CARD_APPROVAL_REFUSED_NOTICE,
                CARD_APPROVAL_REFUSED_UNCONFIGURED_NOTICE,
            )

            with pytest.raises(OperatorAuthorityRequired) as card_refusal:
                await daemon.request(
                    record.pid,
                    "approval_answer",
                    request_id="deadbeefdeadbeef",
                    approved=True,
                )
            # Either card sentence: which one a host sends depends on whether its
            # anchor is installed (UX round 6, U1/U2), and both are the same refusal
            # to a caller keying on the code.
            assert str(card_refusal.value) in (
                CARD_APPROVAL_REFUSED_NOTICE,
                CARD_APPROVAL_REFUSED_UNCONFIGURED_NOTICE,
            ), str(card_refusal.value)
            # An ORDINARY op is unaffected on the same connection: the seam
            # guards one class, and the phone keeps everything else.
            reply = await daemon.request(record.pid, "prompt", text="hello")
            assert reply["op"] == "ack"
        finally:
            dial.cancel()
    finally:
        registrant.close()


def test_a_routed_slash_answer_carries_its_words_to_the_phone(tmp_path, monkeypatch) -> None:
    """The ``slash_result`` ack the composer now depends on: text, rows, refusal.

    ``detail`` was always ``""`` for this op (the runtime answers a typed outcome,
    not an ack), so a command that ran said nothing. Driven through the real
    ``/command`` route and the real ``daemon.request`` writer, with the runtime's
    ``result`` frame stood in for the one thing a unit cannot own: the socket.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=4343,
        kind="tui",
        session_id="slash-answer",
        conversation_name="x",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    outcomes: list[dict[str, Any]] = []

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                {"op": "result", "req": frame["req"], "data": outcomes.pop(0)}
            )

        async def drain(self) -> None:
            return None

    entry.writer = Writer()  # type: ignore[assignment]
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    def run(command: str, args: str = "") -> Any:
        return client.post(
            "/api/sessions/slash-answer/command",
            json={"op": "slash_result", "command": command, "args": args, "images": []},
        )

    # A completed mutation: the runtime NAMES it, so the receipt is a success.
    outcomes.append(
        {"kind": "notice", "text": "goal set", "style": "info", "data": {"type": "goal_set"}}
    )
    said = run("goal", "ship it")
    assert said.status_code == 200
    assert said.json() == {
        "ok": True,
        "detail": "goal set",
        "tone": "success",
        "refused": False,
    }

    # ``/context``: the two-slot shape. The rows are folded rather than dropped.
    outcomes.append(
        {"kind": "block", "text": "", "data": {"items": [["Messages", "~0"], ["Total", "~4k"]]}}
    )
    assert run("context").json()["detail"] == "Messages: ~0 · Total: ~4k"

    # ``/team``: the THREE-slot shape the real producer emits
    # (``serving.py``: ``(display, "Led by X · N members", description)``). This
    # is the cell the old fixture could not catch: a two-slot-only fold answers
    # ``ran /team`` here and drops the roster (review round 1, R1-1; QA Q1).
    outcomes.append(
        {
            "kind": "block",
            "text": "",
            "data": {
                "type": "team_list",
                "items": [("Release", "Led by manager · 2 members", "ships the thing")],
            },
        }
    )
    team = run("team").json()
    assert team["detail"] == "Release: Led by manager · 2 members", team
    assert team["tone"] == "neutral"

    # ``/mcp`` with servers: a block with NO items — the roster rides ``text``
    # (the runtime composes it, because the terminal draws its own panel).
    outcomes.append(
        {"kind": "block", "text": "2 MCP servers: alpha, beta", "data": {"type": "mcp"}}
    )
    assert run("mcp").json()["detail"] == "2 MCP servers: alpha, beta"

    # ``/agent``: the listing block the runtime now sends, same three-slot rows.
    outcomes.append(
        {
            "kind": "block",
            "text": "",
            "data": {
                "type": "agent_list",
                "items": [("reviewer", "role · proactive", "reads a diff")],
            },
        }
    )
    assert run("agent").json()["detail"] == "reviewer: role · proactive"

    # A noop (a listing the frontend owns) is not silent and claims nothing.
    outcomes.append({"kind": "noop", "text": "", "data": {"type": "agent_list"}})
    fallback = run("agent").json()
    assert fallback["detail"] == "ran /agent" and fallback["tone"] == "neutral"

    # A REFUSAL answers 200 with ``style="warning"``: the draft is kept and the
    # line paints neutral, so it does not read as a success (design round 1, D1;
    # UX round 1, U3).
    outcomes.append(
        {"kind": "notice", "text": "usage: /model <provider>/<model-id>", "style": "warning"}
    )
    refused_soft = run("model", "nope").json()
    assert refused_soft["refused"] is True and refused_soft["tone"] == "neutral"

    # A hard refusal travels as 422 carrying the typed code, like every other 422
    # on this route (review round 1, R1-3).
    outcomes.append(
        {"kind": "error", "text": "A loop is already running", "data": {"code": "loop_busy"}}
    )
    refused = run("loop", "x")
    assert refused.status_code == 422
    assert refused.json() == {"error": "A loop is already running", "code": "loop_busy"}

    # An error outcome with no code is still a 422 with the sentence.
    outcomes.append({"kind": "error", "text": "command failed", "data": {}})
    bare = run("loop", "x")
    assert bare.status_code == 422 and bare.json() == {"error": "command failed"}

    # A hundred-row roster is one bounded notice line, not a screen of text.
    outcomes.append(
        {
            "kind": "block",
            "text": "",
            "data": {
                "type": "team_list",
                "items": [(f"team-{i}", "Led by m · 1 member") for i in range(200)],
            },
        }
    )
    long_line = run("team").json()["detail"]
    assert len(long_line) <= 400 and long_line.endswith("\u2026")
    assert long_line.startswith("team-0: Led by m · 1 member")


def test_a_job_cancel_command_forwards_the_job_id_and_carries_the_receipt(
    tmp_path, monkeypatch
) -> None:
    """The relay's post-turn job rail (video programme §2.2, contract §4.1).

    The phone's rail is mechanism-only in v1 — no rendered control — but the op
    must exist end to end so the first carrier and delegated surfaces can ride
    it: the frame carries the job's own id, the runtime's receipt is the ack's
    ``detail``, and a malformed id is refused at the validator BEFORE any frame
    leaves. That the cut lands on ``AsyncJobManager.cancel`` — the same engine
    call ``jobs op='cancel'`` makes — is pinned at its own seam
    (``tests/unit/session/runtime``).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=4345,
        kind="tui",
        session_id="job-cancel",
        conversation_name="x",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    written: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            written.append(frame)
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                replies.pop(0) | {"req": frame["req"]}
            )

        async def drain(self) -> None:
            return None

    entry.writer = Writer()  # type: ignore[assignment]
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    url = "/api/sessions/job-cancel/command"

    # A cut that landed: the runtime's receipt is the answer, verbatim.
    replies.append({"op": "ack", "detail": "cancelled job job-9 (a long build)"})
    reply = client.post(url, json={"op": "job_cancel", "job_id": "job-9"})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"ok": True, "detail": "cancelled job job-9 (a long build)"}
    assert written[-1]["op"] == "job_cancel" and written[-1]["job_id"] == "job-9"

    # The refused cut (the job already settled) is the runtime's neutral
    # reading, not an error: it travels as a 200 receipt, like the tool's own.
    replies.append({"op": "ack", "detail": "job job-9 was not cancelled (status: completed)"})
    reply = client.post(url, json={"op": "job_cancel", "job_id": "job-9"})
    assert reply.status_code == 200
    assert "was not cancelled" in reply.json()["detail"]

    # An unknown job is a refusal in words, carried as a 422.
    replies.append({"op": "error", "message": "unknown job nope"})
    reply = client.post(url, json={"op": "job_cancel", "job_id": "nope"})
    assert reply.status_code == 422
    assert reply.json()["error"] == "unknown job nope"

    # A malformed id never leaves the relay: the validator refuses it at the
    # boundary, so no frame (and no runtime) is involved.
    frames_before = len(written)
    for body in (
        {"op": "job_cancel"},
        {"op": "job_cancel", "job_id": ""},
        {"op": "job_cancel", "job_id": 7},
    ):
        refused = client.post(url, json=body)
        assert refused.status_code == 422, body
        assert refused.json()["error"], body
    assert len(written) == frames_before


def _courier(daemon: MobileDaemon, record: SessionRecord) -> tuple[list[Any], list[Any]]:
    """Wire a fake owner writer that answers queued replies (the job_cancel shape)."""
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    written: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            written.append(frame)
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                replies.pop(0) | {"req": frame["req"]}
            )

        async def drain(self) -> None:
            return None

    entry.writer = Writer()  # type: ignore[assignment]
    return written, replies


def test_child_ops_ride_the_command_route_as_their_own_ops(tmp_path, monkeypatch) -> None:
    """docs/SUBAGENT_COMPOSER.md §3.7: the operator→subagent family on the relay.

    The ops are forwarded VERBATIM with ``job_id`` in the body — never as a
    ``job_id`` on ``prompt|steer`` — so the prompt-specific branches (cold wake,
    busy reconciliation) are never entered for a child, and an old runtime's
    ``unknown op`` fails closed. The ack's additive fields (``job_id`` canonical
    after the call, ``outcome``, ``resumed_from``) ride the JSON reply; a
    ``child_not_live`` refusal is a 409 carrying ``resumable``; ``unknown_job``
    is a 404; ``child_status``'s payload rides ``status``.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=4346,
        kind="tui",
        session_id="child-ops",
        conversation_name="x",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    written, replies = _courier(daemon, record)
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    url = "/api/sessions/child-ops/command"
    cmd = "12345678-1234-4678-9234-567812345678"

    replies.append({"op": "ack", "detail": "steer injected", "job_id": "j1", "outcome": "injected"})
    reply = client.post(
        url,
        json={
            "op": "child_input",
            "job_id": "j1",
            "command_id": cmd,
            "text": "hi",
            "delivery": "queue",
        },
    )
    assert reply.status_code == 200, reply.text
    assert reply.json() == {
        "ok": True,
        "detail": "steer injected",
        "job_id": "j1",
        "outcome": "injected",
    }
    frame = written[-1]
    assert frame["op"] == "child_input" and frame["job_id"] == "j1" and frame["delivery"] == "queue"
    assert "wait_for_turn" not in frame  # the prompt branch was never entered

    replies.append(
        {
            "op": "ack",
            "detail": "resumed",
            "job_id": "j9",
            "outcome": "resumed",
            "resumed_from": "j1",
        }
    )
    reply = client.post(
        url,
        json={"op": "child_input", "job_id": "j1", "command_id": cmd, "text": "go", "resume": True},
    )
    assert reply.json()["job_id"] == "j9" and reply.json()["resumed_from"] == "j1"

    replies.append(
        # The runtime's real frame shape: ``error_code`` names the family (the
        # generic decoder's key) and ``code`` the contract token.
        {
            "op": "error",
            "message": "not running",
            "error_code": "child_input_refused",
            "code": "child_not_live",
            "resumable": True,
        }
    )
    reply = client.post(
        url, json={"op": "child_input", "job_id": "j1", "command_id": cmd, "text": "x"}
    )
    assert reply.status_code == 409, reply.text
    assert reply.json()["code"] == "child_not_live" and reply.json()["resumable"] is True

    replies.append(
        {
            "op": "error",
            "message": "no subagent",
            "error_code": "child_input_refused",
            "code": "unknown_job",
        }
    )
    reply = client.post(url, json={"op": "child_pause", "job_id": "zz"})
    assert reply.status_code == 404 and reply.json()["code"] == "unknown_job"

    replies.append(
        {"op": "result", "data": {"job_id": "j1", "live": True, "effort_choices": ["low"]}}
    )
    reply = client.post(url, json={"op": "child_status", "job_id": "j1"})
    assert reply.status_code == 200 and reply.json()["status"]["effort_choices"] == ["low"]

    replies.append({"op": "ack", "detail": "steering recalled"})
    reply = client.post(url, json={"op": "child_recall", "job_id": "j1", "command_id": cmd})
    assert reply.status_code == 200 and reply.json()["detail"] == "steering recalled"

    # Malformed shapes never leave the relay.
    frames_before = len(written)
    for body in (
        {"op": "child_input", "job_id": "j1", "command_id": cmd, "text": ""},
        {"op": "child_set_model", "job_id": "j1", "provider": "anthropic"},
        {"op": "child_recall", "job_id": "j1"},
        {"op": "child_input", "command_id": cmd, "text": "x"},
    ):
        refused = client.post(url, json=body)
        assert refused.status_code == 422, (body, refused.text)
    assert len(written) == frames_before


def test_a_child_of_another_session_is_refused_before_any_frame_leaves(
    tmp_path, monkeypatch
) -> None:
    """§3.7 lineage: a job the relay can already place under ANOTHER session's
    roster never reaches this session's runtime; one the relay cannot place is
    forwarded and the runtime (``foreign_job``/``unknown_job``) decides."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    mine = SessionRecord(
        pid=4347,
        kind="tui",
        session_id="mine",
        conversation_name="a",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    theirs = SessionRecord(
        pid=4348,
        kind="tui",
        session_id="theirs",
        conversation_name="b",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    written, replies = _courier(daemon, mine)
    other = SessionEntry(theirs)
    other.projection = SessionProjection(
        pid=theirs.pid,
        session_id="theirs",
        subagents=[SubagentRow(job_id="their-job", label="w")],
    )
    daemon.table.entries[theirs.pid] = other
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    refused = client.post(
        "/api/sessions/mine/command", json={"op": "child_pause", "job_id": "their-job"}
    )
    assert refused.status_code == 404 and refused.json()["code"] == "foreign_job"
    assert written == []

    replies.append({"op": "ack", "detail": "paused", "job_id": "unplaced", "outcome": "paused"})
    forwarded = client.post(
        "/api/sessions/mine/command", json={"op": "child_pause", "job_id": "unplaced"}
    )
    assert forwarded.status_code == 200 and written[-1]["job_id"] == "unplaced"


def test_a_supplement_command_forwards_the_pair_and_carries_the_receipt(
    tmp_path, monkeypatch
) -> None:
    """The phone's route to a highlight job's controls (memo §2.7, lane R).

    The relay is a COURIER here, deliberately: the web's press rides the SAME
    session command route every other mutation uses — scoped by the session in
    the URL and the (anchor, job) pair in the frame — and the runtime's receipt
    is the ack's ``detail``. This pins that path at the relay's own seam: the
    frame leaves with the pair, the receipt (including the NEUTRAL ``already
    finished`` for a settled job) comes back as a 200, a runtime-side refusal
    travels as a 422 in its own words, and a session with no live runtime is
    refused BEFORE any frame leaves (the same 409 every op on this route
    gives). The runtime's own dispatch is pinned at its seam
    (``tests/unit/supplements``); this file owns the carrier.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=4346,
        kind="tui",
        session_id="hl-controls",
        conversation_name="x",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    written: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            written.append(frame)
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                replies.pop(0) | {"req": frame["req"]}
            )

        async def drain(self) -> None:
            return None

    entry.writer = Writer()  # type: ignore[assignment]
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    url = "/api/sessions/hl-controls/command"
    anchor = "a" * 32
    job = "3f9c1a7e5b20"

    # A cut that landed: the runtime's receipt is the answer, verbatim, and the
    # frame carried the pair the runtime's identity gate checks.
    replies.append({"op": "ack", "detail": "cancelled"})
    reply = client.post(url, json={"op": "supplement_cancel", "anchor": anchor, "job": job})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"ok": True, "detail": "cancelled"}
    assert written[-1]["op"] == "supplement_cancel"
    assert written[-1]["anchor"] == anchor and written[-1]["job"] == job

    # The NEUTRAL receipt for a settled job travels as a 200, not an error.
    replies.append({"op": "ack", "detail": "already finished"})
    reply = client.post(url, json={"op": "supplement_cancel", "anchor": anchor, "job": job})
    assert reply.status_code == 200
    assert reply.json()["detail"] == "already finished"

    # A steer carries the operator's words verbatim and answers its receipt.
    replies.append({"op": "ack", "detail": "steering"})
    reply = client.post(
        url,
        json={
            "op": "supplement_steer",
            "anchor": anchor,
            "job": job,
            "text": "label the axes",
        },
    )
    assert reply.status_code == 200
    assert reply.json()["detail"] == "steering"
    assert written[-1]["text"] == "label the axes"

    # An owner that predates the ops refuses in its own words, carried as 422.
    replies.append(
        {
            "op": "error",
            "message": "this session cannot run turn supplements; update the owner",
        }
    )
    reply = client.post(url, json={"op": "supplement_restart", "anchor": anchor, "job": job})
    assert reply.status_code == 422
    assert "update the owner" in reply.json()["error"]

    # A session with NO live runtime: refused before any frame leaves.
    frames_before = len(written)
    reply = client.post(
        "/api/sessions/hl-cold/command",
        json={"op": "supplement_cancel", "anchor": anchor, "job": job},
    )
    assert reply.status_code == 409
    assert reply.json()["error"] == "session not connected"
    assert len(written) == frames_before


def test_the_phone_catalogue_drops_terminal_only_vocabulary() -> None:
    """The sheet's copy is read on a TOUCH device (UX round 1, U5).

    The registry's descriptions are written for a terminal: ``/effort``'s
    "(shift+tab cycles)" names a key chord a phone cannot send, and ``/rename``
    teaches ``/title --refresh`` — a flag whose only reason to be spelled out is
    the terminal help table. Both are rewritten for the phone; every other row
    ships the registry's words unchanged, so this stays an exception list rather
    than a second catalogue.
    """
    from local_operator.slash_commands import SLASH_COMMANDS

    daemon = MobileDaemon(port=0, password="pw123")
    described = {row["name"]: row["description"] for row in daemon.slash_commands()}

    assert "shift+tab" not in described["effort"]
    assert "/title" not in described["rename"]
    # Everything else is still the registry's own words — the pin that keeps this
    # from quietly becoming a parallel copy.
    registry = {cmd.name: cmd.description for cmd in SLASH_COMMANDS}
    overridden = {"effort", "rename"}
    for name, description in described.items():
        expected = description if name in overridden else registry[name]
        assert description == expected, name


def test_the_phone_sheet_follows_the_language_the_request_resolved(monkeypatch) -> None:
    """A French phone sheet is French, and the two overrides stay theirs.

    Same contract as the desktop catalogue: this daemon never activates a
    locale, so the rows render through ``describe(cmd, resolve_language())`` at
    the boundary. Two assertions beyond that, both cheap and both load-bearing:
    the two terminal-shaped overrides keep their own English copy (localising
    them is a separate translated-copy change), and the per-locale cache answers
    the SECOND language from the SAME daemon — a single-language cache would
    serve whichever request arrived first for the life of the process.
    """
    from local_operator.i18n import catalogues
    from local_operator.slash_commands import SLASH_COMMANDS

    monkeypatch.setenv("LOP_LANG", "fr")
    daemon = MobileDaemon(port=0, password="pw123")
    described = {row["name"]: row["description"] for row in daemon.slash_commands()}

    french = catalogues.load_catalogue("fr", "wire.slash")
    assert described["model"] == french["wire.slash.model"]
    assert described["model"].startswith("Changer de modèle")
    # The registry is untouched in this process — the render is the boundary's.
    registry = {cmd.name: cmd.description for cmd in SLASH_COMMANDS}
    assert registry["model"] == "Switch model; /model default saves it for new sessions"
    assert described["effort"] == "Show or set this session's reasoning effort"
    assert described["rename"] == "Name this conversation"

    monkeypatch.setenv("LOP_LANG", "en")
    english = {row["name"]: row["description"] for row in daemon.slash_commands()}
    assert english["model"] == "Switch model; /model default saves it for new sessions"


def test_the_two_viewport_meta_copies_agree_and_match_the_runtime_constant() -> None:
    """Issue #1870: the viewport meta lives in TWO places that must move together.

    ``web/index.html`` (the SPA shell) and the server-rendered login page in
    ``daemon.py`` each carry a copy, and the wide-view toggle's runtime rewrite
    (``web/src/lib/viewport.ts``) restores a THIRD spelling when it is switched
    off. If any of the three differs, turning wide view off leaves a page whose
    viewport is not the one the app shipped with, and a sign-in page that renders
    at a different scale from the app it signs into. Compared as parsed text, not
    as a substring of the whole page, so a reordered attribute is still the same
    meta and a changed value is not.
    """
    import re
    from pathlib import Path

    from local_operator.mobile import daemon as daemon_module

    web = Path(daemon_module.__file__).parent / "web"

    def content_of(markup: str) -> str:
        tag = re.search(r"<meta\b[^>]*name=\"viewport\"[^>]*>", markup, re.S)
        assert tag is not None, "no viewport meta found"
        value = re.search(r"content=\"([^\"]*)\"", tag.group(0))
        assert value is not None, tag.group(0)
        return value.group(1)

    shell = content_of((web / "index.html").read_text())
    login = content_of(daemon_module._LOGIN_HTML)
    constant = re.search(
        r"DEFAULT_VIEWPORT_CONTENT\s*=\s*\"([^\"]*)\"",
        (web / "src" / "lib" / "viewport.ts").read_text(),
    )
    assert constant is not None, "DEFAULT_VIEWPORT_CONTENT not found in lib/viewport.ts"
    assert shell == login == constant.group(1), (shell, login, constant.group(1))
    # width=device-width is what makes iOS shrink the layout (not scroll it) when the
    # keyboard opens, which the --lo-vvh pin depends on; initial-scale=1 keeps the
    # default reading size. The wide mode is the only thing allowed to leave them.
    assert "width=device-width" in shell and "initial-scale=1" in shell


def test_manifest_is_served_unauthenticated_with_relative_urls() -> None:
    """The installed-app manifest: the OS fetches it WITHOUT the session cookie, so
    it must answer a cold client (like ``/mark.png``), and its URLs stay relative
    because a tunnel may mount the app under a path."""
    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)

    response = client.get("/manifest.webmanifest")  # no cookie, no login
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/manifest+json")
    assert response.headers["cache-control"] == "no-store"
    manifest = response.json()
    assert manifest["name"] == "local operator"
    assert manifest["short_name"] == "lop"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "./" and manifest["scope"] == "./"
    assert manifest["background_color"] == manifest["theme_color"] == "#14110c"
    assert manifest["icons"] == [{"src": "./mark.png", "sizes": "256x256", "type": "image/png"}]
    # The icon it names is itself reachable without a cookie.
    assert client.get("/mark.png").status_code == 200


def test_login_page_and_shell_declare_the_installed_app_identity() -> None:
    """Both entry documents (server-rendered login, SPA shell) carry the manifest
    link and the capable/title metas, so the app installs from whichever page the
    reader was on; the login page also matches the shell's status-bar style."""
    from pathlib import Path

    from local_operator.mobile import daemon as daemon_module

    shell = (Path(daemon_module.__file__).parent / "web" / "index.html").read_text()
    login = daemon_module._LOGIN_HTML
    for markup in (shell, login):
        flat = " ".join(markup.split())
        assert 'rel="manifest" href="manifest.webmanifest"' in flat
        assert 'name="mobile-web-app-capable" content="yes"' in flat
        assert 'name="apple-mobile-web-app-capable" content="yes"' in flat
        assert 'name="apple-mobile-web-app-title" content="local operator"' in flat
        assert 'name="apple-mobile-web-app-status-bar-style" content="black-translucent"' in flat
        assert 'rel="apple-touch-icon" href="mark.png"' in flat


def test_durable_projection_carries_supplement_rows_per_anchor(tmp_path, monkeypatch) -> None:
    """The cold-open half of the sibling map (memo §3.1 row 18): custom rows are
    invisible to ``fold_history`` (messages only), so the durable fold collects
    them itself -- newest version per anchor, replay-safe -- and the rebuild
    copies the map onto the projection an old app build ignores."""
    import asyncio

    from local_operator.mobile.daemon import _durable_projection
    from local_operator.session.transcript import Transcript
    from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

    cfg = tmp_path / "config"
    root_dir = cfg / "sessions" / "root-session"
    root_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    def row(anchor: str, version: int, state: str) -> dict[str, Any]:
        return {
            "anchor": anchor,
            "job": "3f9c1a7e5b20",
            "version": version,
            "state": state,
            "files": [],
            "components": [],
            "at": 1791000000.0 + version,
        }

    transcript = Transcript(root_dir)
    asyncio.run(transcript.append_custom(SUPPLEMENT_CUSTOM_TYPE, row("a" * 32, 1, "decided")))
    asyncio.run(transcript.append_custom(SUPPLEMENT_CUSTOM_TYPE, row("a" * 32, 2, "done")))
    asyncio.run(transcript.append_custom(SUPPLEMENT_CUSTOM_TYPE, row("b" * 32, 1, "queued")))

    projection = _durable_projection("root-session")
    assert projection is not None
    assert projection.supplements["a" * 32]["version"] == 2
    assert projection.supplements["a" * 32]["state"] == "done"
    assert projection.supplements["b" * 32]["state"] == "queued"


def _durable_ask_session(tmp_path, monkeypatch, session_id: str):
    """A durable user conversation with one turn and NO live runtime: the screen
    a stopped session renders (``_durable_projection``)."""
    import asyncio

    from local_operator.harness.types import Message
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    directory = cfg / "sessions" / session_id
    directory.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    asyncio.run(Transcript(directory).append_message(Message.user("ask me", id="u-1")))
    return cfg


def test_durable_projection_carries_the_stopped_session_s_asks_from_the_index(
    tmp_path, monkeypatch
) -> None:
    """A STOPPED conversation's asks reach its own screen.

    The phone's asks sheet lists only the conversation it was opened from, so a
    stopped conversation's screen is the one place its asks can be seen — and
    that screen is the durable projection, which no runtime folds. The index
    (``asks/store``) is what outlives the runtime, so the projection reads it:
    the same rows the aggregate would serve for this session (a dismissed row
    dropped), and the tally counting the outstanding ones — none here, because
    a timed-out ask is settled (#2388) while its row stays so Dismiss is still
    reachable.
    """
    import time

    from local_operator.asks import store as ask_store
    from local_operator.mobile.daemon import _durable_projection

    cfg = _durable_ask_session(tmp_path, monkeypatch, "stopped-session")
    now = int(time.time() * 1000)

    def ask(ask_id: str, status: str) -> dict[str, Any]:
        return {
            "ask_id": ask_id,
            "created_at": now - 600_000,
            "expires_at": now - 60_000,
            "timeout_s": 540,
            "urgent": False,
            "status": status,
            "delivered": False,
            "questions": [
                {
                    "id": "q1",
                    "question": "ship it?",
                    "options": [{"label": "yes", "description": ""}],
                    "multi": False,
                    "secret": False,
                    "persist": False,
                }
            ],
        }

    ask_store.write_entry(
        cfg,
        "stopped-session",
        cwd="/tmp/w",
        asks=[ask("lapsed-1", "timed_out"), ask("gone-1", "dismissed")],
    )

    from local_operator.operator import trust

    # The operator key this computer would load, never the one really installed here.
    presence: dict[str, bool | None] = {"value": True}

    def anchor(uid: Any = None) -> trust.AnchorLoad:
        if presence["value"] is None:
            raise IsADirectoryError("synthetic")
        key = trust.OperatorAnchor(
            key_id="k", spki=b"\x04" + b"\x01" * 64, backend="x", presence=presence["value"]
        )
        return trust.AnchorLoad(
            anchor=key, path=tmp_path, root_owned=True, reason="synthetic", exists=True
        )

    monkeypatch.setattr(trust, "load_anchor", anchor)
    projection = _durable_projection("stopped-session")
    assert projection is not None
    asks = projection.asks or []
    assert [row.ask_id for row in asks] == ["lapsed-1"]
    assert asks[0].status == "timed_out"
    assert projection.asks_open == 0
    # Said before the person answers, from the key itself: being stopped is no obstacle,
    # because asking for the challenge wakes the session.
    assert projection.to_json()["ask_proof"] == {"counts": True, "reason": "ok"}
    for value, reason in ((False, "operator_key_file_only"), (None, "no_operator_key")):
        presence["value"] = value
        again = _durable_projection("stopped-session")
        assert again is not None
        assert again.to_json()["ask_proof"] == {"counts": False, "reason": reason}


@pytest.mark.parametrize("include_ordinary", [False, True])
def test_durable_projection_keeps_native_requests_out_of_conversation(
    tmp_path, monkeypatch, include_ordinary: bool
) -> None:
    from local_operator.asks import policy, store
    from local_operator.mobile.daemon import _durable_projection

    session_id = "stopped-session"
    cfg = _durable_ask_session(tmp_path, monkeypatch, session_id)
    now = store.now_ms()
    native_questions = [
        {
            "id": "q1",
            "question": "Allow this teammate request?",
            "question_id": "bmsg_test",
            "bridge": {"kind": "bridge"},
        }
    ]
    asks = [
        {
            "ask_id": ask_id,
            "created_at": now - (ask_id != "a-bridge"),
            "expires_at": now + 60_000,
            "timeout_s": 60,
            "status": store.STATUS_OPEN,
            "questions": questions,
        }
        for ask_id, questions in [
            ("a-bridge", native_questions),
            ("a-ordinary", [{"id": "q1", "question": "Ship it?"}]),
        ]
        if ask_id == "a-bridge" or include_ordinary
    ]
    store.write_entry(cfg, session_id, cwd=str(tmp_path), asks=asks)
    # The newest native row would take the only slot if excluded after the cap.
    monkeypatch.setattr(policy, "PROJECTION_CAP", 1)

    projection = _durable_projection(session_id)

    assert projection is not None
    assert projection.asks_open == int(include_ordinary)
    assert projection.asks is not None, "an existing entry claims visible state"
    assert [row.ask_id for row in projection.asks] == (["a-ordinary"] if include_ordinary else [])
    if not include_ordinary:
        assert projection.pending is None


def test_durable_projection_leaves_asks_absent_without_an_index_entry(
    tmp_path, monkeypatch
) -> None:
    """No index entry is "this session has no ask record", which the wire spells
    as ABSENCE — never ``asks_open: 0``, which would claim a live empty queue."""
    from local_operator.mobile.daemon import _durable_projection

    _durable_ask_session(tmp_path, monkeypatch, "no-asks-session")
    projection = _durable_projection("no-asks-session")
    assert projection is not None
    assert projection.asks is None
    assert projection.asks_open is None


def test_durable_projection_reads_a_stale_open_ask_as_timed_out_with_no_mirror(
    tmp_path, monkeypatch
) -> None:
    """A stopped session's index row still says ``open`` past its deadline. Its
    screen must carry it as ``timed_out`` — Dismiss is then offered, the count
    stops calling it waiting — and must not publish the legacy single-slot card,
    which mirrors only open asks so it never paints "waiting for you" late."""
    import time

    from local_operator.asks import store as ask_store
    from local_operator.mobile.daemon import _durable_projection

    cfg = _durable_ask_session(tmp_path, monkeypatch, "stale-session")
    now = int(time.time() * 1000)
    ask_store.write_entry(
        cfg,
        "stale-session",
        cwd="/tmp/w",
        asks=[
            {
                "ask_id": "stale-1",
                "created_at": now - 600_000,
                "expires_at": now - 60_000,
                "timeout_s": 540,
                "urgent": False,
                "status": "open",
                "delivered": False,
                "questions": [
                    {
                        "id": "q1",
                        "question": "ship it?",
                        "options": [{"label": "yes", "description": ""}],
                        "multi": False,
                        "secret": False,
                        "persist": False,
                    }
                ],
            }
        ],
    )

    projection = _durable_projection("stale-session")
    assert projection is not None
    asks = projection.asks or []
    assert [(row.ask_id, row.status) for row in asks] == [("stale-1", "timed_out")]
    assert projection.pending is None


def test_durable_projection_hides_a_lapsed_ask_past_the_configured_window(
    tmp_path, monkeypatch
) -> None:
    """``asks.lapsed_visible_for`` reaches a STOPPED conversation's screen
    (decision D8): its lapsed ask leaves once the window passes. The daemon's
    started watcher is what follows another process's edit; the explicit poll
    here stands in for that watcher's next tick."""
    import time

    from local_operator import settings_io
    from local_operator.asks import store as ask_store
    from local_operator.config import ConfigManager
    from local_operator.config_watch import process_watcher
    from local_operator.mobile.daemon import _durable_projection

    cfg = _durable_ask_session(tmp_path, monkeypatch, "window-session")
    now = int(time.time() * 1000)
    ask_store.write_entry(
        cfg,
        "window-session",
        cwd="/tmp/w",
        asks=[
            {
                "ask_id": "lapsed-2h",
                "created_at": now - 2 * 3_600_000 - 600_000,
                "expires_at": now - 2 * 3_600_000,
                "timeout_s": 600,
                "urgent": False,
                "status": "timed_out",
                "delivered": False,
                "questions": [],
            }
        ],
    )
    before = _durable_projection("window-session")
    assert before is not None and [row.ask_id for row in before.asks or []] == ["lapsed-2h"]

    settings_io._store(ConfigManager(cfg), settings_io.BY_KEY["asks.lapsed_visible_for"].path, "1h")
    process_watcher(cfg).poll_now()
    after = _durable_projection("window-session")
    assert after is not None
    # An entry whose rows are all hidden installs an EMPTY fold (rows ``[]``,
    # tally 0) rather than absence, so the frame's version still advances past a
    # screen that was viewed with rows (QA round 1, Q1). No entry at all stays
    # absence (``test_durable_projection_leaves_asks_absent_without_an_index_entry``).
    assert after.asks == [] and after.asks_open == 0


def _seed_lapsed_stopped_screen(tmp_path, monkeypatch, session_id: str):
    """A stopped conversation whose only ask lapsed 2 h ago (index row still
    written ``open``, the stopped-runtime shape QA round 1 seeded)."""
    import time

    from local_operator.asks import store as ask_store

    cfg = _durable_ask_session(tmp_path, monkeypatch, session_id)
    now = int(time.time() * 1000)
    ask_store.write_entry(
        cfg,
        session_id,
        cwd="/tmp/w",
        asks=[
            {
                "ask_id": "stale-2h",
                "created_at": now - 2 * 3_600_000 - 600_000,
                "expires_at": now - 2 * 3_600_000,
                "timeout_s": 600,
                "urgent": False,
                "status": "open",
                "delivered": False,
                "questions": [],
            }
        ],
    )
    return cfg


def _set_window(cfg, choice: str) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager

    settings_io._store(
        ConfigManager(cfg), settings_io.BY_KEY["asks.lapsed_visible_for"].path, choice
    )


def test_a_viewed_stopped_screen_drops_its_lapsed_asks_when_the_window_hides_them_all(
    tmp_path, monkeypatch
) -> None:
    """QA round 1, Q1: through the RETAINED-projection path a phone actually
    uses. The screen was viewed (retained at version 2 with one ask); the
    window then hides every row. A re-capture must carry the empty fold — rows
    ``[]`` and tally 0 — rather than lose the version race and re-serve the
    retained four-row frame."""
    from local_operator.config_watch import process_watcher

    cfg = _seed_lapsed_stopped_screen(tmp_path, monkeypatch, "viewed-stopped")
    daemon = MobileDaemon(port=0, password="pw")
    daemon.table.session_subscribers["viewed-stopped"] = {asyncio.Queue()}

    first = asyncio.run(daemon._capture_durable_projection("viewed-stopped"))
    assert first is not None and [row.ask_id for row in first.asks or []] == ["stale-2h"]
    # The lapsed row is shown but settled (#2388), so the tally is already 0;
    # what the window change moves is the ROWS.
    assert first.asks_open == 0

    _set_window(cfg, "at_expiry")
    process_watcher(cfg).poll_now()
    second = asyncio.run(daemon._capture_durable_projection("viewed-stopped"))
    assert second is not None
    assert second.asks == [] and second.asks_open == 0
    assert daemon.session_projections["viewed-stopped"] is second


def test_the_daemon_repaints_an_open_stopped_screen_when_the_window_changes(
    tmp_path, monkeypatch
) -> None:
    """QA round 1, Q3: a phone screen already OPEN on a stopped conversation
    gets a fresh frame when ``asks.lapsed_visible_for`` changes — the daemon
    follows the key the way it follows ``display.*`` — with no reconnect."""
    from local_operator.config_watch import process_watcher

    cfg = _seed_lapsed_stopped_screen(tmp_path, monkeypatch, "open-stopped")

    async def scenario() -> list[dict[str, Any]]:
        daemon = MobileDaemon(port=0, password="pw")
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        daemon.table.session_subscribers["open-stopped"] = {queue}
        seeded = await daemon._capture_durable_projection("open-stopped")
        assert seeded is not None and [row.ask_id for row in seeded.asks or []] == ["stale-2h"]
        assert seeded.asks_open == 0  # shown, but settled (#2388)
        daemon.watch_ask_visibility()
        _set_window(cfg, "at_expiry")
        process_watcher(cfg).poll_now()
        frames = [await asyncio.wait_for(queue.get(), timeout=5)]
        while not queue.empty():
            frames.append(queue.get_nowait())
        return frames

    frames = asyncio.run(scenario())
    last = frames[-1]
    assert last.get("asks") == [] and last.get("asks_open") == 0


def test_a_stopped_screen_the_daemon_watched_end_drops_hidden_asks_on_a_window_change(
    tmp_path, monkeypatch
) -> None:
    """Review round 2, R2-1: the COMMON stopped shape is a conversation this
    daemon watched die. The scan's ``terminal=True`` capture fences every later
    non-terminal capture of the route (``state.terminal and not terminal``), so
    without dropping the retained payload a window change re-served the frame
    with the hidden rows — on the open stream AND on reopen. Both must carry
    rows ``[]``, tally 0 and keep the ended receipt."""
    from local_operator.config_watch import process_watcher

    cfg = _seed_lapsed_stopped_screen(tmp_path, monkeypatch, "ended-stopped")
    record = SessionRecord(
        pid=9_999_901,
        kind="tui",
        session_id="ended-stopped",
        conversation_name="ended",
        cwd="/tmp/w",
        model_label="m",
        control_port=4999,
        control_key="synthetic-ended-key",
        started_at=10.0,
    )

    async def scenario() -> tuple[list[dict[str, Any]], Any]:
        daemon = MobileDaemon(port=0, password="pw")
        entry = SessionEntry(record)
        entry.ended = True
        daemon.table.entries[record.pid] = entry
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        daemon.table.session_subscribers["ended-stopped"] = {queue}
        # The scan proving the pid dead: the terminal capture that sets the fence.
        dead = await daemon._capture_durable_projection(
            "ended-stopped", record=record, terminal=True, ended=True
        )
        assert dead is not None and [row.ask_id for row in dead.asks or []] == ["stale-2h"]
        assert daemon._projection_generations["ended-stopped"].terminal is True

        daemon.watch_ask_visibility()
        _set_window(cfg, "at_expiry")
        process_watcher(cfg).poll_now()
        frames = [await asyncio.wait_for(queue.get(), timeout=5)]
        while not queue.empty():
            frames.append(queue.get_nowait())
        # A reopen after the change: the SSE route's own capture for this route.
        reopened = await daemon._capture_durable_projection("ended-stopped", ended=True)
        return frames, reopened

    frames, reopened = asyncio.run(scenario())
    pushed = frames[-1]
    assert pushed.get("asks") == [] and pushed.get("asks_open") == 0
    assert pushed.get("ended") is True
    assert reopened is not None
    assert reopened.asks == [] and reopened.asks_open == 0 and reopened.ended is True


# -- the ``$skill`` relay contract (SKM-D1/D3/D4) -----------------------------


def _write_skill(
    root: Path,
    name: str,
    *,
    body: str = "Read primary sources.",
    description: str | None = None,
    hide: bool = False,
) -> Path:
    """One authored SKILL.md under a discovery root.

    ``root`` is the ``skills`` directory ITSELF (callers pass
    ``<cwd>/.local-operator/skills``), because discovery walks up from the
    session cwd and a test that placed these anywhere else would be asserting
    against the fixture's own layout rather than the route's lookup.
    """
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    front = f"---\nname: {name}\ndescription: {description or f'The {name} skill.'}\n"
    if hide:
        front += "hide: true\n"
    front += "---\n\n"
    (skill_dir / "SKILL.md").write_text(front + body)
    return skill_dir


def _hermetic_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate ``~`` so the real machine's skill libraries cannot join a test.

    ``default_skill_roots`` appends the home native root and the ecosystem
    roots unconditionally; without this the assertions would pass or fail
    depending on what the developer has installed. The packaged catalogue is
    still scanned (it is release content), so every catalogue assertion scopes
    to the names this test created.
    """
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    return home


def _skill_session(
    daemon: MobileDaemon, work: Path, session_id: str = "skills-live", *, pid: int = 5151
):
    """A live session entry whose record says it works in ``work``."""
    record = SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name="skills",
        cwd=str(work),
        model_label="fixture/model",
        control_port=1,
        control_key="k",
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    return record, entry


def _capturing_writer(daemon: MobileDaemon, record: SessionRecord, frames: list[dict[str, Any]]):
    """A writer that records every control frame and acks it immediately."""

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            frames.append(frame)
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                {"op": "ack", "req": frame["req"], "detail": "accepted"}
            )

        async def drain(self) -> None:
            return None

    return Writer()


def test_the_list_payload_advertises_the_skill_contract() -> None:
    """The phone gates ``$`` on this key, so it must be present and exact."""
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    client.post("/login", data={"password": "pw123"})
    capabilities = client.get("/api/sessions").json()["capabilities"]
    assert capabilities["skill_invocation"] == {"available": True}


def test_the_skill_catalogue_needs_auth() -> None:
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    assert client.get("/api/skills?session_id=anything").status_code == 401


def test_the_skill_catalogue_names_an_unknown_session() -> None:
    """404, not an empty list: "no such conversation" is not "no skills"."""
    client = TestClient(build_app(MobileDaemon(port=0, password="pw123")))
    client.post("/login", data={"password": "pw123"})
    answer = client.get("/api/skills?session_id=424242")
    assert answer.status_code == 404
    assert answer.json()["code"] == "unknown_session"
    assert client.get("/api/skills").status_code == 404


def test_the_catalogue_lists_hidden_skills_and_cuts_descriptions(tmp_path, monkeypatch) -> None:
    """Hidden entries are reachable by name, so the picker must offer them."""
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    root = work / ".local-operator" / "skills"
    _write_skill(root, "zz-probe-normal", description="Investigate a question.")
    _write_skill(root, "zz-probe-hidden", body="Scan for secrets.", hide=True)
    _write_skill(root, "zz-probe-long", description="L" * 200)

    daemon = MobileDaemon(port=0, password="pw123")
    _skill_session(daemon, work)
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})
    rows = client.get("/api/skills?session_id=skills-live").json()["skills"]
    mine = {row["name"]: row for row in rows if row["name"].startswith("zz-probe")}
    assert sorted(mine) == ["zz-probe-hidden", "zz-probe-long", "zz-probe-normal"]
    assert mine["zz-probe-normal"] == {
        "name": "zz-probe-normal",
        "description": "Investigate a question.",
        "hidden": False,
    }
    assert mine["zz-probe-hidden"]["hidden"] is True
    assert len(mine["zz-probe-long"]["description"]) == 160
    # Every row carries exactly the three wire fields, so a phone never has to
    # guess what a fourth key means.
    assert all(sorted(row) == ["description", "hidden", "name"] for row in rows)


def test_the_catalogue_reads_the_SESSION_cwd_not_the_relays(tmp_path, monkeypatch) -> None:
    """Two sessions in two checkouts must not share a vocabulary."""
    _hermetic_home(tmp_path, monkeypatch)
    first = tmp_path / "checkout-a"
    second = tmp_path / "checkout-b"
    _write_skill(first / ".local-operator" / "skills", "zz-only-in-a")
    _write_skill(second / ".local-operator" / "skills", "zz-only-in-b")

    daemon = MobileDaemon(port=0, password="pw123")
    _skill_session(daemon, first, session_id="in-a", pid=5151)
    _skill_session(daemon, second, session_id="in-b", pid=5252)
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    names_a = {row["name"] for row in client.get("/api/skills?session_id=in-a").json()["skills"]}
    names_b = {row["name"] for row in client.get("/api/skills?session_id=in-b").json()["skills"]}
    assert "zz-only-in-a" in names_a and "zz-only-in-a" not in names_b
    assert "zz-only-in-b" in names_b and "zz-only-in-b" not in names_a


def test_the_catalogue_is_capped(tmp_path, monkeypatch) -> None:
    """The row cap is a bound on the ANSWER, not on the tree."""
    from local_operator.mobile import daemon as daemon_module

    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    root = work / ".local-operator" / "skills"
    for index in range(3):
        _write_skill(root, f"zz-probe-{index}")
    monkeypatch.setattr(daemon_module, "_SKILL_ROWS_MAX", 2)

    daemon = MobileDaemon(port=0, password="pw123")
    _skill_session(daemon, work)
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})
    rows = client.get("/api/skills?session_id=skills-live").json()["skills"]
    assert len(rows) == 2


def test_a_flagged_prompt_reaches_the_runtime_expanded(tmp_path, monkeypatch) -> None:
    """The persisted payload IS the expanded text, and the flag never travels."""
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(work / ".local-operator" / "skills", "zz-probe", body="Read primary sources.")
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe fix the login bug",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 200
    assert answer.json()["skills"] == {"attached": ["zz-probe"], "skipped": []}
    sent = frames[-1]["text"]
    assert sent.startswith("$zz-probe fix the login bug\n\n")
    assert "<operator-skills>" in sent and "Read primary sources." in sent
    # The relay's own flag is consumed here: a runtime that has never heard of
    # it must not receive it (and no future runtime may reinterpret it).
    assert "expand_skills" not in frames[-1]


def test_the_flag_absent_sends_the_literal_text(tmp_path, monkeypatch) -> None:
    """An older phone, or one that decided not to fire: the text goes verbatim."""
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(work / ".local-operator" / "skills", "zz-probe")
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe fix the login bug",
        },
    )
    assert answer.status_code == 200
    assert frames[-1]["text"] == "$zz-probe fix the login bug"
    # No ``skills`` block: the flag never ran, so there is nothing to report.
    assert "skills" not in answer.json()


@pytest.mark.parametrize("flag", ["true", 1])
def test_only_a_literal_true_expands(tmp_path, monkeypatch, flag: object) -> None:
    """The additive-input rule: an unrecognised value changes nothing.

    A phone that sends ``"true"`` (the string) or ``1`` is not asking for an
    expansion, and the text must go out verbatim with no ``skills`` block in
    the receipt — the same treatment an older relay gives the whole key
    (agent review round 1, R-MINOR-2).
    """
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(work / ".local-operator" / "skills", "zz-probe", body="Read primary sources.")
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe fix the login bug",
            "expand_skills": flag,
        },
    )
    assert answer.status_code == 200
    assert "skills" not in answer.json()
    assert frames[-1]["text"] == "$zz-probe fix the login bug"
    # The value is popped whatever it was, so the runtime never sees the key.
    assert "expand_skills" not in frames[-1]


def test_the_flag_on_a_non_text_op_is_dropped_and_expands_nothing(tmp_path, monkeypatch) -> None:
    """Popped on EVERY op, expanded only on the two that carry user text.

    The pop is what keeps the flag the relay's own: a runtime that has never
    heard of it must not be handed one, and an ``abort`` carrying a ``$name``
    in its text is a cancellation, not a submit (agent review round 1,
    R-MINOR-2).
    """
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(work / ".local-operator" / "skills", "zz-probe", body="Read primary sources.")
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={"op": "abort", "text": "$zz-probe stop", "expand_skills": True},
    )
    assert answer.status_code == 200
    assert "skills" not in answer.json()
    assert frames[-1]["text"] == "$zz-probe stop"
    assert "expand_skills" not in frames[-1]


def test_a_flagged_steer_is_expanded_too(tmp_path, monkeypatch) -> None:
    """Steer is the same contract: a mid-turn instruction can invoke a skill."""
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(work / ".local-operator" / "skills", "zz-probe", body="Check the diff.")
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "steer",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe look again",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 200
    assert answer.json()["skills"]["attached"] == ["zz-probe"]
    assert "Check the diff." in frames[-1]["text"]


def test_a_cold_steer_refuses_before_expanding(tmp_path, monkeypatch) -> None:
    """A steer with no live entry is a 409, so no skill body may be read for it.

    Expansion is a discovery walk plus one read per body, and none of it can
    reach a runtime this relay has no entry for (agent review round 1,
    R-MINOR-4). A cold PROMPT still expands — its wake path delivers the text —
    which the test above pins.
    """
    _hermetic_home(tmp_path, monkeypatch)
    from local_operator.mobile import daemon as daemon_module

    calls: list[str] = []

    def spy(_daemon, _session_id, text):  # noqa: ANN001, ANN202
        calls.append(text)
        raise AssertionError("a cold steer must not expand")

    monkeypatch.setattr(daemon_module, "_expand_session_skills", spy)
    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/nobody-home/command",
        json={
            "op": "steer",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe look again",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 409
    assert answer.json()["error"] == "session not connected"
    assert calls == []


def test_an_empty_skill_body_skips_it_and_still_sends(tmp_path, monkeypatch) -> None:
    """SKM-D4: one unusable body costs that skill, never the message."""
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    _write_skill(
        work / ".local-operator" / "skills",
        "zz-probe-empty",
        body="",
    )
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe-empty fix the login bug",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 200
    assert answer.json()["skills"] == {"attached": [], "skipped": ["zz-probe-empty"]}
    assert frames[-1]["text"] == "$zz-probe-empty fix the login bug"


def test_an_oversized_payload_is_refused_before_the_runtime_is_touched(
    tmp_path, monkeypatch
) -> None:
    """422 ``skills_too_large``: nothing is sent, so the draft can be edited.

    TWO large bodies, not one: the ``skill://`` resolver already truncates a
    single file at 200 KiB (``skills.protocol.MAX_READ_BYTES``), so one skill
    can never reach the 384 KiB budget. The bound exists for a MESSAGE that
    carries several, which is exactly what this exercises.
    """
    from local_operator.skills.invoke import SKILL_BODY_BUDGET_BYTES

    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    root = work / ".local-operator" / "skills"
    for name in ("zz-probe-huge-a", "zz-probe-huge-b"):
        _write_skill(root, name, body="x" * (SKILL_BODY_BUDGET_BYTES + 1))
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe-huge-a $zz-probe-huge-b do both",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 422
    assert answer.json()["code"] == "skills_too_large"
    assert frames == []


def test_the_cap_weighs_the_escaped_bytes_the_frame_carries(tmp_path, monkeypatch) -> None:
    """A body the resolver truncates can still blow the budget by ITSELF.

    An emoji is four raw bytes and twelve ASCII-escaped ones, so the ~200 KiB
    the ``skill://`` read returns is ~600 KiB of frame — over 384 KiB with no
    second skill to help. The raw-byte count saw 204,800 and sent it, and the
    transport then refused with a bare ``OversizedRequest`` instead of this
    route's coded 422 (agent review round 1, R-MINOR-1).
    """
    _hermetic_home(tmp_path, monkeypatch)
    work = tmp_path / "work"
    root = work / ".local-operator" / "skills"
    _write_skill(root, "zz-probe-emoji", body="\U0001f600" * 60_000)
    daemon = MobileDaemon(port=0, password="pw123")
    record, entry = _skill_session(daemon, work)
    frames: list[dict[str, Any]] = []
    entry.writer = _capturing_writer(daemon, record, frames)  # type: ignore[assignment]
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/skills-live/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe-emoji load it",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 422
    assert answer.json()["code"] == "skills_too_large"
    assert frames == []


def test_a_cold_prompt_expands_against_the_durable_cwd(tmp_path, monkeypatch) -> None:
    """The wake path builds its command from the same body, so it expands too.

    The session's runtime is gone, so the cwd comes from the durable record —
    which is the whole point of the three-source lookup: a phone waking a
    conversation must resolve ``$name`` in the directory that conversation
    works in, not where the relay happens to run.
    """
    import asyncio as _asyncio
    from types import SimpleNamespace

    from local_operator.harness.types import Message
    from local_operator.mobile import attach_client
    from local_operator.session.transcript import Transcript

    _hermetic_home(tmp_path, monkeypatch)
    cfg = tmp_path / "config"
    work = tmp_path / "work"
    (cfg / "sessions" / "cold-skills").mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    _asyncio.run(
        Transcript(cfg / "sessions" / "cold-skills").append_message(
            Message.user("existing", id="existing")
        )
    )
    (cfg / "sessions" / "cold-skills" / "desktop.json").write_text(json.dumps({"cwd": str(work)}))
    _write_skill(work / ".local-operator" / "skills", "zz-probe", body="Read primary sources.")

    async def capture(config_root, command, *, origin="", **_kw):  # noqa: ANN001, ANN003, ANN202
        seen.append(command.text)
        origins.append(origin)
        return SimpleNamespace(close=lambda: None), "woke it"

    seen: list[str] = []
    origins: list[str] = []
    monkeypatch.setattr(attach_client, "continue_command", capture)
    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon))
    client.post("/login", data={"password": "pw123"})

    answer = client.post(
        "/api/sessions/cold-skills/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "$zz-probe fix the login bug",
            "expand_skills": True,
        },
    )
    assert answer.status_code == 200
    assert answer.json()["skills"] == {"attached": ["zz-probe"], "skipped": []}
    assert len(seen) == 1
    assert seen[0].startswith("$zz-probe fix the login bug\n\n")
    assert "Read primary sources." in seen[0]
    # ADR 0009: the phone's cold-wake prompt declares its origin.
    assert origins == ["mobile"]


def _continuation_rig(
    tmp_path, monkeypatch, *, busy: bool, capabilities: list[str] | None = None
) -> tuple[Any, list[dict[str, Any]]]:
    """A live entry whose owner answers like a serving runtime, busy or idle.

    The real ``/command`` route and the real ``daemon.request`` writer; only the
    socket's far side is stood in. A BUSY owner refuses a ``wait_for_turn: false``
    prompt with the wire form of ``TurnInFlight`` (an error frame carrying the
    sentence and no code — what ``server.py`` emits for it) and acks a steer;
    an owner that saw no opt-in would have parked past the 15 s ack bound,
    which this rig marks by never answering at all.
    """
    from local_operator.session.errors import TURN_IN_FLIGHT
    from local_operator.session.runtime.types import BUSY_DELIVERY_CAPABILITY

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=5151,
        kind="tui",
        session_id="steer-me",
        conversation_name="x",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
        # Default to the capable owner, so the existing delivery test exercises
        # the forwarded mode; the refusal test below passes [] explicitly.
        capabilities=([BUSY_DELIVERY_CAPABILITY] if capabilities is None else capabilities),
    )
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    frames: list[dict[str, Any]] = []
    seen: set[str] = set()

    class Writer:
        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            frames.append(frame)
            future = daemon._pending_reqs[(record.pid, frame["req"])]
            if frame["command_id"] in seen:
                detail = "already admitted"
            elif frame["op"] == "prompt":
                assert frame.get("wait_for_turn") is False, "a waiting prompt would 504"
                if busy:
                    future.set_result(
                        {"op": "error", "req": frame["req"], "message": TURN_IN_FLIGHT}
                    )
                    return
                detail = "prompt admitted"
            else:
                detail = "steering queued"
            seen.add(frame["command_id"])
            future.set_result({"op": "ack", "req": frame["req"], "detail": detail})

        async def drain(self) -> None:
            return None

    entry.writer = Writer()  # type: ignore[assignment]
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": "pw123"})
    return client, frames


_CONTINUATION = {
    "text": "change course",
    "images": [],
    "command_id": "4f1d2c3b-5a69-4e7f-8a1b-2c3d4e5f6a7b",
}


def test_a_prompt_to_a_busy_session_is_steered_under_the_same_id(tmp_path, monkeypatch) -> None:
    """Busy prompt → one refused no-wait prompt, one steer, a prompt 200.

    The defect: the prompt was forwarded with the owner's default wait, so the
    ack outlived ``daemon.request``'s 15 s bound and the phone was told ``504
    session did not answer`` for a message the owner held. Now the route asks
    not to wait and reconciles the refusal exactly as ``send_command`` does.
    """
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=True)
    reply = client.post("/api/sessions/steer-me/command", json={"op": "prompt", **_CONTINUATION})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"ok": True, "detail": "steering queued", "delivered_as": "steer"}
    assert [(f["op"], f["command_id"]) for f in frames] == [
        ("prompt", _CONTINUATION["command_id"]),
        ("steer", _CONTINUATION["command_id"]),
    ]
    assert "wait_for_turn" not in frames[1]

    # The composer's envelope replay after a lost ack: same id, single delivery.
    retry = client.post("/api/sessions/steer-me/command", json={"op": "prompt", **_CONTINUATION})
    assert retry.status_code == 200
    assert retry.json()["detail"] == "already admitted"
    # NIT-1: the retry's own op is not how the message landed, so it is not reported.
    assert "delivered_as" not in retry.json()
    assert [f["op"] for f in frames[2:]] == ["prompt"]


def test_a_prompt_to_an_idle_session_stays_a_prompt(tmp_path, monkeypatch) -> None:
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=False)
    reply = client.post("/api/sessions/steer-me/command", json={"op": "prompt", **_CONTINUATION})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"ok": True, "detail": "prompt admitted", "delivered_as": "prompt"}
    assert [f["op"] for f in frames] == ["prompt"]


def test_a_steer_is_forwarded_once_and_says_so(tmp_path, monkeypatch) -> None:
    """A steer is never reconciled: the owner opens a turn for an idle steer."""
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=False)
    reply = client.post("/api/sessions/steer-me/command", json={"op": "steer", **_CONTINUATION})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"ok": True, "detail": "steering queued", "delivered_as": "steer"}
    assert [f["op"] for f in frames] == ["steer"]
    assert "wait_for_turn" not in frames[0]


def test_a_queued_prompt_fallback_keeps_delivery(tmp_path, monkeypatch) -> None:
    """The prompt -> steer fallback carries ``delivery``: a queued send must not
    arrive as an urgent steer after ``TurnInFlight``."""
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=True)
    reply = client.post(
        "/api/sessions/steer-me/command",
        json={"op": "prompt", **_CONTINUATION, "delivery": "queue"},
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["delivered_as"] == "steer"
    assert [(f["op"], f.get("delivery")) for f in frames] == [
        ("prompt", "queue"),
        ("steer", "queue"),
    ]
    # A bad mode is refused at the wire, never forwarded.
    refused = client.post(
        "/api/sessions/steer-me/command",
        json={"op": "prompt", **_CONTINUATION, "delivery": "whenever"},
    )
    assert refused.status_code == 422, refused.text
    assert len(frames) == 2, "a refused delivery must not reach the owner"


@pytest.mark.parametrize(
    "op,delivery",
    [("prompt", "queue"), ("prompt", "both"), ("steer", "queue")],
)
def test_a_delivery_mode_to_an_owner_without_the_capability_is_refused(
    tmp_path, monkeypatch, op: str, delivery: str
) -> None:
    """The relay refuses ``queue``/``both`` to a record without the token.

    The mode is a promise about cancelling the owner's running tool; an
    owner that predates it would silently drop the key and deliver an urgent
    steer. Both legal modes, both ops — before any frame is written.
    """
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=True, capabilities=[])
    reply = client.post(
        "/api/sessions/steer-me/command",
        json={"op": op, **_CONTINUATION, "delivery": delivery},
    )
    assert reply.status_code == 422, reply.text
    assert frames == [], "a refused delivery must not reach the owner"


def test_a_steer_mode_to_an_owner_without_the_capability_still_forwards(
    tmp_path, monkeypatch
) -> None:
    """``steer`` is today's behaviour: no key, no gate, no refusal."""
    client, frames = _continuation_rig(tmp_path, monkeypatch, busy=False, capabilities=[])
    reply = client.post(
        "/api/sessions/steer-me/command",
        json={"op": "steer", **_CONTINUATION, "delivery": "steer"},
    )
    assert reply.status_code == 200, reply.text
    assert [f["op"] for f in frames] == ["steer"]


def test_summary_rows_carry_the_background_work_fact(tmp_path: Path, monkeypatch) -> None:
    """The relay ships ``background_work`` + ``jobs_running`` + ``waiting_on`` (2026-11-07).

    The same orthogonal Running fact the desktop list and feed publish, derived
    by ``SessionRow.background_work`` over the record's counts. Unlike the
    subagent pair it is NOT withheld for a build drain — the drain waits for
    exactly this work — and it IS withheld (``None``/``False``) where the daemon
    cannot vouch for the record at all.
    """
    from local_operator.session.runtime.types import LEAVING_FOR_BUILD, SessionRecord

    cfg = tmp_path / "config"
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    (cfg / "sessions" / "s-bg").mkdir(parents=True, exist_ok=True)

    def record(**extra: Any) -> SessionRecord:
        return SessionRecord(
            pid=4400,
            kind="daemon",
            session_id="s-bg",
            conversation_name="parent",
            cwd="/tmp",
            model_label="test/model",
            control_port=1,
            control_key="k",
            **extra,
        )

    daemon = MobileDaemon(port=0, password="pw")

    def summary(rec: SessionRecord, *, degraded: bool = False) -> dict[str, Any]:
        daemon.table.entries.clear()
        entry = SessionEntry(rec)
        entry.degraded = degraded
        daemon.table.entries[rec.pid] = entry
        return daemon.table._merge_summaries({})[0]

    row = summary(record(jobs_running=1, subagents_running=0, subagents_queued=0))
    assert (row["jobs_running"], row["waiting_on"], row["background_work"]) == (1, 0, True)

    draining = summary(record(subagents_running=1, leaving=LEAVING_FOR_BUILD))
    assert draining["background_work"] is True, draining
    assert draining["subagents_running"] is None, "the pair keeps its own leaving gate"

    finished = summary(record(jobs_running=0, subagents_running=0, subagents_queued=0))
    assert finished["background_work"] is False

    unknown = summary(record(subagents_running=2), degraded=True)
    assert (unknown["jobs_running"], unknown["waiting_on"], unknown["background_work"]) == (
        None,
        None,
        False,
    )
