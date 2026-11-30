"""The desktop ``/model`` command path pays the owner-support admission (R1-1).

WHY THIS FILE EXISTS. The desktop picker dispatches a choice as
``command.run("model", value)`` -> ``POST /v1/desktop/sessions/{id}/commands``,
and that route forwards the slash to the session's owner through
``route_shared_slash``. The owner cannot be relied on to refuse a provider it
cannot serve: a pre-Muse owner's ``_model_slash`` predates
``require_owner_provider`` entirely and reaches ``build_model_spec``, which
builds an unknown-provider spec without complaint. So the VIEWER runs the same
admission the facade's own switch runs, BEFORE the slash crosses the wire.

These cells pin both halves of that contract on the REAL route over a real
facade shell: a stale owner gets the typed ``runtime_upgrade_needed`` refusal
with zero owner RPCs (nothing that could mutate selection, spec or journal ever
reaches the owner), a bound positive owner still forwards, and the non-switch
forms (``/model saved``) remain the owner's to answer.

Every case is synthetic: fixture records, fixture settings, an isolated config
root, and a stub connect-state — no socket, no credential, no provider call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.mobile.attach_client import AttachClient, OwnerAckTimeout
from local_operator.model import configure
from local_operator.server.routes import desktop_sessions
from local_operator.session.attached import _PublicationWaiter

TOKEN = "desktop-model-slash-admission-token"
SESSION = "synthetic-desktop-owner"
REQUEST_ID = "33333333-3333-4333-8333-333333333333"

_PRIMARY = configure.ModelSpec(provider="openai", model_id="fixture-old", context_window=128000)


class _SlashClient(AttachClient):
    """The attach client's connect state and its ONE mutating RPC, recorded."""

    def __init__(self) -> None:
        # This seam records owner RPC admission, never opens a socket; the
        # connect bit is what route_shared_slash checks before forwarding.
        self.calls: list[tuple[str, str]] = []
        self._connected = True

    async def slash_result(
        self,
        command: str,
        args: str,
        images: list[dict[str, str]] | None = None,
        *,
        bridge_ack: bool = False,
        defer_ok: bool = False,
        request_id: str | None = None,
    ) -> Any:
        # Same signature as ``AttachClient.slash_result`` (the deferred keys
        # and the Team Bridge ``bridge_ack`` marker are keyword-only there);
        # this seam never defers and never sees a latched session.
        self.calls.append((command, args))
        return {
            "kind": "notice",
            "text": f"model: fixture-old \u2192 {args} (this session)",
            "style": "info",
        }


def _facade(*, version: str, native: list[str] | None = None) -> Any:
    """A real facade shell with the REAL ``route_shared_slash`` and admission.

    ``model``/``effective_model`` are properties (the constant primary), like
    the sibling facade regression: only the actual owner can mutate selection,
    so the shell refusing without an RPC IS the no-mutation proof.
    """
    from local_operator.session.attached import AttachedSession
    from local_operator.session.runtime.types import SessionRecord

    class _Facade(AttachedSession):
        @property
        def model(self) -> configure.ModelSpec:
            return _PRIMARY.model_copy()

        @property
        def effective_model(self) -> configure.ModelSpec:
            return _PRIMARY.model_copy()

        def runtime_model_catalogue(self) -> list[dict[str, Any]]:
            # Truncated/absent inventory is not a negative support claim.
            return []

        def _read_state_field(self, name: str) -> Any:
            # The real store serves a copy-free allow-list only and REFUSES
            # non-scalar fields like ``model_catalogue`` by raising. Mirror
            # that refusal: a lenient double is how the routed arm's misuse of
            # this accessor slipped past these cells while the real store
            # raised (CI's fork e2e, round 1).
            raise KeyError(f"{name!r} is not a copy-free state field")

        async def bind_runtime(
            self,
            *,
            deadline: float | None = None,
            wait_for_publication: _PublicationWaiter | None = None,
        ) -> None:
            # The route's explicit _ensure_bound; this shell is already bound.
            return None

    facade = object.__new__(_Facade)
    facade._can_go_cold = False
    facade._recovering = False
    facade._deliberate_stop = False
    facade._client = _SlashClient()
    facade._runtime_record = SessionRecord(
        pid=12345,
        kind="daemon",
        session_id=SESSION,
        conversation_name="fixture",
        cwd="synthetic-workspace",
        model_label="openai/fixture-old",
        control_port=0,
        control_key="synthetic-unused-control",
        version=version,
        native_provider_ids=native,
    )
    return facade


class _Bridge:
    def __init__(self, remote: Any) -> None:
        self.remote = remote
        self.ingested: list[list[dict[str, str]]] = []

    async def refresh_watch(self) -> None:
        return None

    async def stage_ingested_images(self, payloads: list[dict[str, str]]) -> None:
        self.ingested.append(payloads)


class _Pool:
    """``DesktopSessions``-shaped: the route's only door to a session."""

    def __init__(self, remote: Any) -> None:
        self.remote = remote
        self.bridge = _Bridge(remote)

    @contextlib.asynccontextmanager
    async def session(self, session_id: str, *, read: bool = False):
        # Accepted and ignored like the sibling pool doubles: the door is the
        # route's only entry, and a READ envelope is not what these cells ask.
        del read
        assert session_id == SESSION
        yield self.bridge


@pytest_asyncio.fixture
async def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The REAL command router over a facade shell and an isolated config root."""
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    facade = _facade(version="old-fixture")
    app.state.desktop_sessions = _Pool(facade)
    app.include_router(desktop_sessions.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, facade


async def _model(client: AsyncClient, args: str):
    return await client.post(
        f"/v1/desktop/sessions/{SESSION}/commands",
        json={
            "request_id": REQUEST_ID,
            "command": "model",
            "args": args,
            "images": [],
        },
    )


@pytest.mark.asyncio
async def test_a_stale_owner_refuses_the_forwarded_switch_before_any_owner_rpc(desktop) -> None:
    """The reported R1-1 hole: the pick lands on the owner with no admission.

    ``old-fixture`` is a version no installed build matches, and the record
    advertises no native inventory, so ``require_owner_provider`` must refuse
    with the typed code — and the refusal must fire HERE, on this side, because
    the owner running that version has no gate at all.
    """
    client, facade = desktop
    response = await _model(client, "meta-muse/muse-fixture")
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "runtime_upgrade_needed", detail
    assert "saved sign-in is unchanged" in detail["text"], detail
    # Nothing reached the owner: no set_model/slash RPC, no selection change.
    assert facade._client.calls == []
    assert facade.model.provider == "openai"


@pytest.mark.asyncio
async def test_a_bound_positive_owner_still_forwards_the_switch(desktop) -> None:
    """A current owner's own advert is positive evidence; the pick is served."""
    client, facade = desktop
    facade._runtime_record = facade._runtime_record.__class__(
        **{
            **facade._runtime_record.__dict__,
            "version": "new-fixture",
            "native_provider_ids": ["meta-muse"],
        }
    )
    response = await _model(client, "meta-muse/muse-fixture")
    assert response.status_code == 200, response.text
    result = response.json()["result"]["result"]
    assert result["kind"] == "notice"
    assert facade._client.calls == [("model", "meta-muse/muse-fixture")]


@pytest.mark.asyncio
async def test_non_switch_forms_are_the_owners_to_answer(desktop) -> None:
    """``/model saved`` is a READ the owner answers; the gate must not over-refuse.

    The owner's parse answers ``saved``/``default``/a bare target itself, so a
    stale owner keeps its existing behaviour for those forms and the admission
    applies only where a provider switch is actually being attempted.
    """
    client, facade = desktop
    response = await _model(client, "saved")
    assert response.status_code == 200, response.text
    assert facade._client.calls == [("model", "saved")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (OwnerAckTimeout("synthetic live owner missed acknowledgement"), "runtime_busy"),
        (ConnectionError("synthetic wrong owner"), "runtime_unreachable"),
    ],
)
async def test_model_slash_preserves_owner_failure_disposition(
    desktop, monkeypatch: pytest.MonkeyPatch, failure: Exception, code: str
) -> None:
    """The facade must not turn a live socket's lost ACK into owner loss.

    Neither outcome proves the mutation did not land. The route must preserve
    its typed disposition without dispatching a second mutation itself.
    """
    client, facade = desktop
    calls = []

    async def refuse(*args, **kwargs):
        calls.append(args)
        raise failure

    monkeypatch.setattr(facade._client, "slash_result", refuse)
    response = await _model(client, "openai/fixture-new")
    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == code, response.text
    assert len(calls) == 1
    if code == "runtime_busy":
        assert response.json()["detail"]["retryable"] is True
        assert response.headers["Retry-After"]
    else:
        assert "retryable" not in response.json()["detail"]


@pytest.mark.asyncio
async def test_model_slash_lost_socket_ack_keeps_busy_disposition(desktop, tmp_path: Path) -> None:
    """A written mutation with a missing ACK is indeterminate, not disconnected.

    This deliberately uses an already-established transport rather than the
    runtime handshake: the boundary under test is the actual payload writer's
    timeout crossing the facade and HTTP error adapter. The synthetic peer
    journals the selection but withholds its reply, proving that replay is not
    justified by an ACK timeout. No live owner or provider is involved.
    """
    client, facade = desktop
    release = asyncio.Event()
    settled = asyncio.Event()
    selected = tmp_path / "synthetic-selection.json"
    frames = []

    async def owner(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            frame = json.loads(await reader.readline())
            frames.append(frame)
            selected.write_text(json.dumps({"selected": frame["args"], "effective": frame["args"]}))
            await release.wait()
        finally:
            writer.close()
            await writer.wait_closed()
            settled.set()

    class _ShortAckClient(AttachClient):
        async def slash_result(
            self, command, args, images=None, *, bridge_ack=False, defer_ok=False, request_id=None
        ):
            return await self._request_payload(
                "slash_result", command=command, args=args, images=images or [], deadline_s=0.05
            )

    server = await asyncio.start_server(owner, "127.0.0.1", 0)
    transport = _ShortAckClient(lambda _: None, lambda _: None)
    try:
        _, writer = await asyncio.open_connection(*server.sockets[0].getsockname()[:2])
        transport._writer = writer
        transport._connected = True
        facade._client = transport
        response = await _model(client, "openai/fixture-new")
        assert response.status_code == 503, response.text
        assert response.json()["detail"]["code"] == "runtime_busy", response.text
        assert transport.connected, "the ACK deadline must not be treated as socket death"
        assert json.loads(selected.read_text()) == {
            "selected": "openai/fixture-new",
            "effective": "openai/fixture-new",
        }
        assert len(frames) == 1, "the facade must not replay an indeterminate mutation"
        assert not transport._pending
    finally:
        release.set()
        if transport._writer is not None:
            transport._writer.close()
            await transport._writer.wait_closed()
        server.close()
        await server.wait_closed()
        await asyncio.wait_for(settled.wait(), 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("record_path", ["row", "facts", "locate_cold", "locate_replace"])
@pytest.mark.parametrize(
    ("native", "expected"),
    [
        (["openai"], 200),
        ([], 409),
        (None, 409),
        (["anthropic"], 409),
        ("absent", 409),
        ({"openai": True}, 409),
        ("legacy", 409),
    ],
)
async def test_owner_inventory_survives_peer_projection_before_model_slash(
    desktop, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_path, native, expected
) -> None:
    """Carry OWNER evidence from relay wire row to the public model slash.

    Reachability and the origin's newer build are not provider support. A real
    loopback control stream records exactly what admission allows through;
    neither the provider nor any live session or credential is consulted.
    """
    import os

    from local_operator.network import projection, relay
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    client, facade = desktop
    monkeypatch.setattr(
        __import__(__name__, fromlist=["_PRIMARY"]),
        "_PRIMARY",
        configure.ModelSpec(provider="anthropic", model_id="fixture-old", context_window=128000),
    )
    owner_record = SessionRecord(
        pid=os.getpid(),
        kind="daemon",
        session_id=SESSION,
        conversation_name="synthetic",
        cwd=str(tmp_path),
        model_label="anthropic/fixture-old",
        control_port=0,
        version="owner-distinct-build",
        source_ref="owner-distinct-ref",
        native_provider_ids=native if isinstance(native, list) else None,
        control_key="owner-private-never-export",
    )
    root = tmp_path / "owner"
    root.mkdir()
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    original_scan = registry.scan
    monkeypatch.setattr(
        registry,
        "scan",
        lambda _root, **kwargs: (
            original_scan(_root, **kwargs) if kwargs.get("dirname") else [(owner_record, "live")]
        ),
    )
    wire = next(row for row in server.local_session_rows() if row["session_id"] == SESSION)
    assert "owner-private-never-export" not in json.dumps(wire)
    expected_native = native if isinstance(native, list) else None
    expected_version, expected_ref = owner_record.version, owner_record.source_ref
    if native == "absent":
        for key in ("version", "source_ref", "native_provider_ids"):
            wire.pop(key)
        expected_version = expected_ref = ""
    elif isinstance(native, dict):
        wire.update(version=123, source_ref={}, native_provider_ids=native)
        expected_version = expected_ref = ""
    elif native == "legacy":
        wire.update(version="", source_ref="", native_provider_ids=None)
        expected_version = expected_ref = ""
    row = projection.PeerRow.from_json(wire, device_id="synthetic-owner-device")
    # Federated catalogue serialization is another real consumer boundary.
    row = projection.PeerRow.from_json(row.to_row_json(), device_id=row.device_id)
    record = (
        row.to_record()
        if record_path == "row"
        else projection.RemoteSessionFacts.from_row(row).record()
    )
    if record_path.startswith("locate"):
        # The production cold-open/bind path refreshes facts over the local relay
        # socket. Direct row-to-record projection cannot catch stale seed carry.
        seed = projection.RemoteSessionFacts(
            session_id=SESSION,
            device_id=row.device_id,
            version="cached-owner" if record_path == "locate_replace" else "",
            source_ref="cached-ref" if record_path == "locate_replace" else "",
            native_provider_ids=("openai",) if record_path == "locate_replace" else None,
        )
        monkeypatch.setattr(
            server,
            "_ctl_peer_facts",
            lambda _frame: {
                "owned": True,
                "published": True,
                "pid": owner_record.pid,
                "record": wire,
            },
        )
        server.bind_control()
        server.start()
        try:
            remote = projection.RemoteOwner(
                config_dir=tmp_path / "facade", session_id=SESSION, facts=seed, root=root
            )
            record, pid = await asyncio.to_thread(remote.locate)
            assert record is not None
            assert pid == owner_record.pid
        finally:
            server.stop()
    facade._runtime_record = record
    frames = []
    settled = asyncio.Event()

    async def owner(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while line := await reader.readline():
                frame = json.loads(line)
                frames.append(frame)
                writer.write(
                    json.dumps(
                        {
                            "op": "result",
                            "req": frame["req"],
                            "data": {
                                "kind": "notice",
                                "text": "synthetic owner accepted",
                                "style": "info",
                            },
                        }
                    ).encode()
                    + b"\n"
                )
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            settled.set()

    control = await asyncio.start_server(owner, "127.0.0.1", 0)
    transport = AttachClient(lambda _: None, lambda _: None)
    try:
        reader, writer = await asyncio.open_connection(*control.sockets[0].getsockname()[:2])
        transport._reader, transport._writer = reader, writer
        transport._connected = True
        transport._reader_task = asyncio.create_task(transport._pump())
        facade._client = transport
        response = await _model(client, "openai/gpt-6.1-sol medium")
        assert response.status_code == expected, response.text
        assert record.version == expected_version
        assert record.source_ref == expected_ref
        assert record.native_provider_ids == expected_native
        assert record.control_key == ""
        if expected == 200:
            assert len(frames) == 1
            assert frames[0]["command"] == "model"
            assert frames[0]["args"] == "openai/gpt-6.1-sol medium"
        else:
            assert response.json()["detail"]["code"] == "runtime_upgrade_needed"
            assert frames == []
    finally:
        if transport._writer is not None:
            transport._writer.close()
            await transport._writer.wait_closed()
        control.close()
        await control.wait_closed()
        await asyncio.wait_for(settled.wait(), 2)
        if transport._reader_task is not None:
            await transport._reader_task


@pytest.mark.parametrize(
    ("command", "args", "expected"),
    [
        ("model", "openai/gpt-5", True),
        ("model", "openai/gpt-5 medium", True),
        ("model", "", False),
        ("model", "saved", False),
        ("model", "default openai/gpt-5", False),
        ("model", "list", False),
        ("model", "status", False),
        ("model", "clear", False),
        ("model", "reset", False),
        ("model", "--all", False),
        ("effort", "high", True),
        ("effort", "", False),
        ("effort", "status", False),
        ("effort", "show", False),
        ("effort", "list", False),
        ("fast", "on", True),
        ("fast", "off", True),
        ("fast", "true", True),
        ("fast", "false", True),
        ("fast", "", False),
        ("fast", "status", False),
        ("help", "model", False),
    ],
)
def test_deferrable_setting_switch_classifier(command: str, args: str, expected: bool) -> None:
    """Only mutating model/effort/fast switches are eligible for fast deferral."""
    assert desktop_sessions._is_deferrable_setting_switch(command, args) is expected


@pytest.mark.asyncio
async def test_live_owner_setting_switches_pass_defer_ok_while_read_forms_stay_sync(
    desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live/bound owners receive defer_ok=True + request_id on switches, False on read forms."""
    client, facade = desktop
    recorded: list[tuple[str, str, bool, str | None, bool]] = []

    async def spy_slash_result(
        command: str,
        args: str,
        images: list[dict[str, str]] | None = None,
        *,
        bridge_ack: bool = False,
        defer_ok: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        del images
        recorded.append((command, args, defer_ok, request_id, bridge_ack))
        return {"kind": "notice", "text": "ok", "style": "info"}

    monkeypatch.setattr(facade._client, "slash_result", spy_slash_result)

    cases = [
        ("model", "openai/fixture-new", "44444444-4444-4444-8444-444444444441", True),
        ("effort", "high", "44444444-4444-4444-8444-444444444442", True),
        ("fast", "on", "44444444-4444-4444-8444-444444444443", True),
        ("model", "saved", "44444444-4444-4444-8444-444444444444", False),
        ("effort", "status", "44444444-4444-4444-8444-444444444445", False),
        ("fast", "status", "44444444-4444-4444-8444-444444444446", False),
    ]
    for command, args, req_id, expected_defer in cases:
        resp = await client.post(
            f"/v1/desktop/sessions/{SESSION}/commands",
            json={"request_id": req_id, "command": command, "args": args, "images": []},
        )
        assert resp.status_code == 200, resp.text
        last_cmd, last_args, got_defer, got_req_id, got_bridge_ack = recorded[-1]
        assert (last_cmd, last_args) == (command, args)
        assert got_defer is expected_defer
        assert got_bridge_ack is False
        if expected_defer:
            assert got_req_id == req_id


@pytest.mark.asyncio
async def test_cold_local_setting_switch_delegates_to_applier_offline_without_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Genuinely cold local sessions validate offline and delegate to SettingsApplier cleanly."""
    from local_operator.server.utils.settings_intents import Current

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    class _ColdRemote:
        is_cold = True

        async def bind_runtime(self, **_kwargs: Any) -> None:
            raise AssertionError("cold setting switch must not spawn or bind a runtime")

    class _ColdBridge:
        def __init__(self) -> None:
            self.remote = _ColdRemote()
            self.remote_row = None

        async def refresh_watch(self) -> None:
            return None

    class _ColdPool:
        def __init__(self) -> None:
            self.bridge = _ColdBridge()
            self.bumped = 0

        @contextlib.asynccontextmanager
        async def session(self, session_id: str, *, read: bool = False):
            del read
            assert session_id == SESSION
            yield self.bridge

        def bump_list_epoch(self) -> None:
            self.bumped += 1

    class _StubDriver:
        async def current(self, session_id: str) -> Current:
            assert session_id == SESSION
            return Current(model="openai/o3", effort="low", fast=False)

    class _StubApplier:
        def __init__(self) -> None:
            self.driver = _StubDriver()
            self.submitted: list[dict[str, Any]] = []
            self._gen = 0

        async def snapshot(self, session_id: str) -> dict[str, dict[str, Any]]:
            return {session_id: {}}

        async def submit(
            self,
            session_id: str,
            *,
            kind: str,
            value: Any,
            effort: str | None = None,
            request_id: str,
            base: Any = None,
        ) -> tuple[bool, dict[str, Any], dict[str, Any]]:
            self._gen += 1
            slot = {
                "kind": kind,
                "value": value,
                "effort": effort,
                "request_id": request_id,
                "generation": self._gen,
                "state": "pending",
            }
            self.submitted.append({**slot, "session_id": session_id, "base": base})
            return True, slot, {kind: slot}

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    pool = _ColdPool()
    applier = _StubApplier()
    app.state.desktop_sessions = pool
    app.state.settings_applier = applier
    app.include_router(desktop_sessions.router)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            # Invalid provider is refused offline with 422 and zero submits/spawns.
            bad = await client.post(
                f"/v1/desktop/sessions/{SESSION}/commands",
                json={
                    "request_id": "55555555-5555-4555-8555-555555555551",
                    "command": "model",
                    "args": "nonexistent-provider-xyz/fake-model",
                    "images": [],
                },
            )
            assert bad.status_code == 422, bad.text
            assert bad.json()["detail"]["code"] == "model_unknown"
            assert applier.submitted == []

            # Valid cold /model, /effort, and /fast off delegate cleanly without spawning.
            valid_cases = [
                (
                    "model",
                    "openai/o3 high",
                    "55555555-5555-4555-8555-555555555552",
                    "model",
                    "openai/o3",
                    "high",
                ),
                (
                    "effort",
                    "medium",
                    "55555555-5555-4555-8555-555555555553",
                    "effort",
                    "medium",
                    None,
                ),
                (
                    "fast",
                    "off",
                    "55555555-5555-4555-8555-555555555554",
                    "fast",
                    False,
                    None,
                ),
            ]
            for expected_gen, (cmd, args, req_id, exp_kind, exp_val, exp_effort) in enumerate(
                valid_cases, start=1
            ):
                ok = await client.post(
                    f"/v1/desktop/sessions/{SESSION}/commands",
                    json={"request_id": req_id, "command": cmd, "args": args, "images": []},
                )
                assert ok.status_code == 200, ok.text
                res = ok.json()["result"]["result"]
                assert res["kind"] == "notice"
                assert res["text"] == "queued"
                assert res["style"] == "info"
                assert res["data"] == {
                    "queued": True,
                    "request_id": req_id,
                    "intent_id": f"{SESSION}:{exp_kind}:{expected_gen}",
                }
                entry = applier.submitted[-1]
                assert entry["kind"] == exp_kind
                assert entry["value"] == exp_val
                assert entry["effort"] == exp_effort
                assert entry["request_id"] == req_id
            assert pool.bumped == 3
    finally:
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()


def _build_cold_command_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    current_model: str | None = "openai/o3",
    existing_slots: dict[str, dict[str, Any]] | None = None,
    seen_requests: set[str] | None = None,
    raise_replaced: bool = False,
) -> tuple[FastAPI, Any]:
    from local_operator.server.utils.settings_intents import Current, RequestReplaced

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    class _ColdRemote:
        is_cold = True

        async def bind_runtime(self, **_kwargs: Any) -> None:
            raise AssertionError("cold setting switch must not spawn or bind a runtime")

    class _ColdBridge:
        def __init__(self) -> None:
            self.remote = _ColdRemote()
            self.remote_row = None

        async def refresh_watch(self) -> None:
            return None

    class _ColdPool:
        def __init__(self) -> None:
            self.bridge = _ColdBridge()
            self.bumped = 0

        @contextlib.asynccontextmanager
        async def session(self, session_id: str, *, read: bool = False):
            del read
            assert session_id == SESSION
            yield self.bridge

        def bump_list_epoch(self) -> None:
            self.bumped += 1

    class _Driver:
        async def current(self, session_id: str) -> Current:
            assert session_id == SESSION
            return Current(model=current_model, effort=None, fast=False)

    class _Applier:
        def __init__(self) -> None:
            self.driver = _Driver()
            self.slots: dict[str, dict[str, Any]] = dict(existing_slots or {})
            self.seen: set[str] = set(seen_requests or set())
            self.submitted: list[dict[str, Any]] = []
            self._gen = 0

        async def snapshot(self, session_id: str) -> dict[str, dict[str, Any]]:
            return {session_id: dict(self.slots)}

        async def seen_request(self, session_id: str, request_id: str) -> bool:
            assert session_id == SESSION
            return request_id in self.seen

        async def submit(
            self,
            session_id: str,
            *,
            kind: str,
            value: Any,
            effort: str | None = None,
            request_id: str,
            base: Any = None,
        ) -> tuple[bool, dict[str, Any], dict[str, Any]]:
            if raise_replaced:
                raise RequestReplaced("superseded while validating")
            self._gen += 1
            slot = {
                "kind": kind,
                "value": value,
                "effort": effort,
                "request_id": request_id,
                "generation": self._gen,
                "state": "pending",
            }
            self.slots[kind] = slot
            self.seen.add(request_id)
            self.submitted.append({**slot, "session_id": session_id, "base": base})
            return True, slot, dict(self.slots)

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    applier = _Applier()
    app.state.desktop_sessions = _ColdPool()
    app.state.settings_applier = applier
    app.include_router(desktop_sessions.router)
    return app, applier


@pytest.mark.asyncio
async def test_cold_invalid_model_retry_same_request_id_never_strands_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refusing a cold /model switch leaves no NULL receipt; same request_id retries as 422."""
    app, applier = _build_cold_command_app(tmp_path, monkeypatch)
    req_id = "66666666-6666-4666-8666-666666666661"
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            for _ in range(2):
                resp = await client.post(
                    f"/v1/desktop/sessions/{SESSION}/commands",
                    json={
                        "request_id": req_id,
                        "command": "model",
                        "args": "bogus/nonexistent-model",
                        "images": [],
                    },
                )
                assert resp.status_code == 422, resp.text
                assert resp.json()["detail"]["code"] == "model_unknown"
        assert applier.submitted == []
        assert not (tmp_path / "desktop-receipts.db").exists()
    finally:
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()


@pytest.mark.asyncio
async def test_cold_effort_on_unconfigured_slash_model_and_invalid_effort_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh Current(model='/') accepts valid effort and rejects bogus effort without 409."""
    # 1. Valid `/effort high` on a fresh unconfigured session (`Current(model="/")`) succeeds.
    app, applier = _build_cold_command_app(tmp_path / "slash", monkeypatch, current_model="/")
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            ok = await client.post(
                f"/v1/desktop/sessions/{SESSION}/commands",
                json={
                    "request_id": "66666666-6666-4666-8666-666666666662",
                    "command": "effort",
                    "args": "high",
                    "images": [],
                },
            )
            assert ok.status_code == 200, ok.text
            res = ok.json()["result"]["result"]
            assert res["kind"] == "notice"
            assert res["text"] == "queued"
            assert res["data"]["queued"] is True
            assert len(applier.submitted) == 1
            assert applier.submitted[0]["kind"] == "effort"
            assert applier.submitted[0]["value"] == "high"
    finally:
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()

    # 2. Invalid effort token when target is "", "/", or None is refused with 422 (never 200/409).
    for idx, unresolved in enumerate(("", "/", None)):
        case_root = tmp_path / f"bad-effort-{idx}"
        bad_app, bad_applier = _build_cold_command_app(
            case_root, monkeypatch, current_model=unresolved
        )
        req_id = f"66666666-6666-4666-8666-66666666667{idx}"
        try:
            async with AsyncClient(
                transport=ASGITransport(app=bad_app),
                base_url="http://localhost",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                for _ in range(2):
                    resp = await client.post(
                        f"/v1/desktop/sessions/{SESSION}/commands",
                        json={
                            "request_id": req_id,
                            "command": "effort",
                            "args": "definitely_invalid_effort",
                            "images": [],
                        },
                    )
                    assert resp.status_code == 422, resp.text
                    assert resp.json()["detail"]["code"] == "effort_unsupported"
            assert bad_applier.submitted == []
        finally:
            receipts = getattr(bad_app.state, "desktop_receipts", None)
            if receipts is not None:
                receipts.close()


@pytest.mark.asyncio
async def test_cold_command_replay_before_validation_and_superseded_seen_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active slot replay short-circuits validation; superseded seen_request 409s cleanly."""
    from local_operator.server.routes import desktop_settings_intents

    # 1. Active slot replay succeeds BEFORE validation (even if _validate_model would refuse).
    replay_id = "66666666-6666-4666-8666-666666666681"
    app_replay, applier_replay = _build_cold_command_app(
        tmp_path / "replay",
        monkeypatch,
        existing_slots={
            "model": {
                "kind": "model",
                "value": "openai/retired-model",
                "effort": "high",
                "request_id": replay_id,
                "generation": 7,
                "state": "pending",
            }
        },
        seen_requests={replay_id},
    )

    async def fail_validate(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("validation must not run on an already-admitted replay")

    with monkeypatch.context() as patch:
        patch.setattr(desktop_settings_intents, "_validate_model", fail_validate)
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app_replay),
                base_url="http://localhost",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as client:
                resp = await client.post(
                    f"/v1/desktop/sessions/{SESSION}/commands",
                    json={
                        "request_id": replay_id,
                        "command": "model",
                        "args": "openai/retired-model high",
                        "images": [],
                    },
                )
                assert resp.status_code == 200, resp.text
                res = resp.json()["result"]["result"]
                assert res["data"] == {
                    "queued": True,
                    "request_id": replay_id,
                    "intent_id": f"{SESSION}:model:7",
                }
                assert applier_replay.submitted == []
        finally:
            receipts = getattr(app_replay.state, "desktop_receipts", None)
            if receipts is not None:
                receipts.close()

    # 2. Superseded request_id already in seen_request returns 409 generation_moved without
    # stranding a receipt; retrying returns the same 409 generation_moved.
    stale_id = "66666666-6666-4666-8666-666666666682"
    app_stale, applier_stale = _build_cold_command_app(
        tmp_path / "stale",
        monkeypatch,
        existing_slots={
            "model": {
                "kind": "model",
                "value": "openai/o3",
                "effort": None,
                "request_id": "66666666-6666-4666-8666-666666666699",
                "generation": 8,
                "state": "pending",
            }
        },
        seen_requests={stale_id, "66666666-6666-4666-8666-666666666699"},
    )
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app_stale),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            for _ in range(2):
                resp = await client.post(
                    f"/v1/desktop/sessions/{SESSION}/commands",
                    json={
                        "request_id": stale_id,
                        "command": "model",
                        "args": "openai/o3",
                        "images": [],
                    },
                )
                assert resp.status_code == 409, resp.text
                assert resp.json()["detail"]["code"] == "generation_moved"
        assert applier_stale.submitted == []
    finally:
        receipts = getattr(app_stale.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()

    # 3. RequestReplaced raised inside applier.submit releases the receipt via Unclaimed so
    # retries still receive 409 generation_moved (never 409 ReceiptConflict).
    race_id = "66666666-6666-4666-8666-666666666683"
    app_race, _ = _build_cold_command_app(tmp_path / "race", monkeypatch, raise_replaced=True)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app_race),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            for _ in range(2):
                resp = await client.post(
                    f"/v1/desktop/sessions/{SESSION}/commands",
                    json={
                        "request_id": race_id,
                        "command": "model",
                        "args": "openai/o3",
                        "images": [],
                    },
                )
                assert resp.status_code == 409, resp.text
                assert resp.json()["detail"]["code"] == "generation_moved"
    finally:
        receipts = getattr(app_race.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()
