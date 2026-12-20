"""Direct Computer turns with an isolated installation and a strict host boundary."""

from __future__ import annotations

import asyncio
import json
import plistlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from local_operator.computer_use import app_intent
from local_operator.computer_use.backend import ComputerHostClient, ComputerHostError
from local_operator.computer_use.session import ComputerSession
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import AgentEndEvent, ComputerHudDisplayEvent, Message
from local_operator.model.configure import build_model_spec
from local_operator.session.transcript import Transcript

APP_ID = "com.example.TestSheet"


def install(directory: Path, name: str, app_id: str) -> None:
    contents = directory / f"{name}.app" / "Contents"
    contents.mkdir(parents=True)
    (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": app_id}))


class Host(ComputerHostClient):
    """Keep the real client serializers; fake only authenticated host transport."""

    def __init__(self, root: Path) -> None:
        super().__init__(root=root)
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        self.security: dict[str, Any] = {"secure_input": False}
        self.front = "com.apple.finder"
        self.returned_front = APP_ID
        self.binding: dict[str, Any] = {}
        self.error: str | None = None
        self.acquiring = asyncio.Event()
        self.proceed = asyncio.Event()
        self.proceed.set()

    async def call(self, endpoint: str, params: Mapping[str, Any], **kw: Any) -> dict[str, Any]:
        self.calls.append((endpoint, dict(params), kw))
        if endpoint == "/status":
            return {
                "platform": "darwin",
                "arch": "arm64",
                "permissions": {"accessibility": "granted", "input": "granted"},
                "frontmost_app_id": self.front,
                **self.security,
            }
        if endpoint == "/lease" and params["operation"] == "acquire":
            self.acquiring.set()
            await self.proceed.wait()
            return {
                "lease_id": "fixture-lease",
                "lease": {
                    "lease_id": "fixture-lease",
                    "mode": params["mode"],
                    "session_id": kw["session_id"],
                    "turn_id": kw["turn_id"],
                    "target": params["target"],
                    "acquired_at": 100.0,
                    "expires_at": 200.0,
                    **self.binding,
                },
            }
        if kw.get("lease_id") != "fixture-lease":
            raise ComputerHostError("lease_required", "missing input lease")
        if endpoint == "/lease" and params["operation"] == "release":
            return {"lease_id": "fixture-lease", "lease": None}
        if endpoint != "/apps":
            raise AssertionError(endpoint)
        if self.error:
            raise ComputerHostError(self.error, "private /not/a/public/path")
        return {"apps": [{"app_id": self.returned_front, "frontmost": True, "windows": []}]}


def evidence_for(session: ComputerSession) -> dict[str, Any]:
    answer = session._context.messages[-1]
    assert isinstance(answer, Message) and answer.provider_payload is not None
    return answer.provider_payload["computer_reflex"]


@pytest_asyncio.fixture
async def native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / "computer-fixture"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps,))
    install(apps, "Numbers", APP_ID)
    install(apps / "Utilities", "Test Sheet", APP_ID)
    host = Host(cfg)
    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None
    provider = AsyncMock(
        spec=lambda request, signal=None: None, side_effect=AssertionError("unexpected provider")
    )
    session = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=provider,
        tools=[computer],
        system_blocks_provider=lambda _m=None: ["Head", "Tail"],
        cwd=str(tmp_path),
    )
    session._computer_worker = controller
    try:
        yield session, host
    finally:
        host.proceed.set()
        await session.dispose()
        provider.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "operation"),
    [
        ("Can you open Numbers?", "launch"),
        ("Please, focus Test Sheet!", "focus"),
        ("Could you please launch the TEST sheet app, please?", "launch"),
    ],
)
async def test_native_turn(native: tuple[ComputerSession, Host], text: str, operation: str) -> None:
    session, host = native
    events: list[Any] = []
    session.subscribe(events.append)
    admitted = asyncio.get_running_loop().create_future()
    await session.prompt(
        text,
        message_id="dictated-app",
        producer_command_id="test-command",
        admitted=admitted,
        input_mode="dictated",
        input_path="radient_voice_lock_live",
    )
    user, answer = session._context.messages
    assert isinstance(user, Message) and isinstance(answer, Message)
    assert (user.text, user.id, user.input_mode, user.input_path) == (
        text,
        "dictated-app",
        "dictated",
        "radient_voice_lock_live",
    )
    assert admitted.done()
    assert answer.provider_payload is not None
    evidence = answer.provider_payload["computer_reflex"]
    assert evidence["outcome"] == "succeeded", (host.calls, evidence)
    assert (
        evidence["route"] == "native_app" and evidence["elapsed_ms"] >= evidence["action_ms"] >= 0
    )
    assert not any(
        private in json.dumps(evidence) for private in (text, APP_ID, "fixture-lease", "/")
    )
    assert [p.get("operation") for _, p, _ in host.calls] == [None, "acquire", operation, "release"]
    _, (_, acquire, binding), (_, app, action), (_, _, release) = host.calls
    assert acquire["mode"] == "input" and acquire["target"] == app["target"] == {"app_id": APP_ID}
    assert action["turn_id"] == binding["turn_id"] == release["turn_id"]
    assert action["lease_id"] == release["lease_id"] == "fixture-lease"
    assert (
        action["cursor_intent"]
        and action["cursor_scope"] == "app"
        and text not in action["cursor_intent"]
    )
    assert [ev.state for ev in events if isinstance(ev, ComputerHudDisplayEvent)] == [
        "ack",
        "acting",
        "done",
    ]
    assert len([ev for ev in events if isinstance(ev, AgentEndEvent)]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "outcome"),
    [
        ("secure", "secure_input"),
        ("legacy", "security_unavailable"),
        ("blocked", "policy_blocked"),
        ("front", "hard_denied_frontmost_app"),
        ("ambiguous", "ambiguous_target"),
        ("interrupted", "user_interrupted"),
        ("busy", "desktop_busy"),
        ("pending", "approval_pending"),
        ("narrow", "policy_denied"),
        ("guard", "tool_refused"),
        ("approval", "tool_refused"),
        ("disabled", "tool_refused"),
        ("permission", "permission_denied"),
    ],
)
async def test_refusal_is_terminal(
    native: tuple[ComputerSession, Host],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    outcome: str,
) -> None:
    session, host = native
    controller = session._computer_worker
    if case == "secure":
        host.security["secure_input"] = True
    elif case == "legacy":
        host.security.clear()
    elif case == "blocked":
        controller.policy_store.block_app(APP_ID)
    elif case == "front":
        host.front = "com.apple.Passwords"
    elif case == "ambiguous":
        install(tmp_path / "Applications" / "Utilities", "Numbers", "com.example.Other")
    elif case == "interrupted":
        controller.direct_interrupted = True
    elif case == "busy":
        monkeypatch.setattr(controller, "list_workers", lambda: [{"state": "running"}])
    elif case == "pending":
        monkeypatch.setattr(ComputerSession, "pending_gate", property(lambda _: object()))
    elif case == "narrow":
        scoped = build_computer_tool(
            None, controller_override=controller, allowed_app_ids=["com.allowed"]
        )
        assert scoped is not None
        session.refresh_tools([scoped])
    elif case == "guard":
        from local_operator.guardrails import check

        monkeypatch.setattr(
            check,
            "check_tool_call",
            AsyncMock(
                return_value=check.GuardOutcome(blocked=True, text="blocked", rule="fixture")
            ),
        )
    elif case == "approval":
        session._request_approval = AsyncMock(return_value=False)
    elif case == "disabled":
        session.refresh_tools([])
    elif case == "permission":
        host.security["permissions"] = {"accessibility": "denied", "input": "denied"}
    await session.prompt("Can you open Numbers?")
    assert evidence_for(session)["outcome"] == outcome
    assert all(endpoint == "/status" for endpoint, _, _ in host.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["user_interrupted", "timeout", "lease_expired", "permission_denied", "frontmost_unverified"],
)
async def test_uncertain_or_refused_launch_never_replays(
    native: tuple[ComputerSession, Host], outcome: str
) -> None:
    session, host = native
    if outcome == "frontmost_unverified":
        host.returned_front = host.front
    else:
        host.error = outcome
    await session.prompt("Open Numbers.")
    answer = session._context.messages[-1]
    assert evidence_for(session)["outcome"] == outcome
    assert "private" not in str(answer)
    assert [p.get("operation") for _, p, _ in host.calls] == [None, "acquire", "launch", "release"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "binding",
    [
        {"session_id": "another"},
        {"worker_id": "worker"},
        {"turn_id": "old"},
        {"mode": "background"},
        {"target": {"app_id": "other"}},
        {"interrupted": True},
    ],
)
async def test_mismatched_lease_never_acts(
    native: tuple[ComputerSession, Host], binding: dict[str, Any]
) -> None:
    session, host = native
    host.binding.update(binding)
    await session.prompt("Focus Test Sheet!")
    operations = [p.get("operation") for _, p, _ in host.calls]
    # Never release on behalf of another session, turn or worker.
    assert operations == (
        [None, "acquire"]
        if {"session_id", "turn_id", "worker_id"} & binding.keys()
        else [None, "acquire", "release"]
    )
    assert evidence_for(session)["outcome"] != "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["abort", "block"])
async def test_stop_during_acquisition(native: tuple[ComputerSession, Host], stop: str) -> None:
    session, host = native
    host.proceed.clear()
    admitted = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(session.prompt("Open Numbers", admitted=admitted))
    acquiring = asyncio.create_task(host.acquiring.wait())
    try:
        await asyncio.wait((task, acquiring), return_when=asyncio.FIRST_COMPLETED)
        assert admitted.done() and not task.done() and session.is_streaming
        assert [m.role for m in session._context.messages if isinstance(m, Message)] == ["user"]
        if stop == "abort":
            session.abort()
        else:
            session._computer_worker.policy_store.block_app(APP_ID)
    finally:
        acquiring.cancel()
        host.proceed.set()
        await task
    assert [p.get("operation") for _, p, _ in host.calls] == [None, "acquire", "release"]
    assert evidence_for(session)["outcome"] == ("cancelled" if stop == "abort" else "policy_denied")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Open Numbers and send a file",
        "How do I open Numbers?",
        "Open Numbers; quit",
        "open ~/Numbers",
        "open https://example.org",
        "Open Numbers.xlsx",
        "Open Numbers\nDelete a file",
        "open Missing",
        "Do not open Numbers",
    ],
)
async def test_unmatched_requests_keep_normal_route(
    native: tuple[ComputerSession, Host], text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.session import Session

    session, host = native
    normal = AsyncMock()
    monkeypatch.setattr(Session, "prompt", normal)
    await session.prompt(text)
    normal.assert_awaited_once()
    assert not host.calls


@pytest.mark.asyncio
async def test_serving_dictation_without_title_model(
    native: tuple[ComputerSession, Host], tmp_path: Path
) -> None:
    """Exercise the same owner queue as desktop voice, including first prompt naming."""
    from local_operator.session.runtime.serving import ServingSessionHandle

    session, host = native
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=tmp_path / "config",
        auto_approve=True,
    )
    try:
        for _ in range(2):
            await handle.prompt(
                "Can you open Numbers?",
                command_id="fixture-same-command",
                input_mode="dictated",
                input_path="radient_voice_lock_live",
                input_surface="desktop",
                wait_complete=True,
            )
        assert [p.get("operation") for _, p, _ in host.calls] == [
            None,
            "acquire",
            "launch",
            "release",
        ]
        assert evidence_for(session)["outcome"] == "succeeded"
        assert len(session._context.messages) == 2
        # Delivery is deduplicated by the durable producer id, not a text cache.
        rows = (
            tmp_path / "config" / "sessions" / "computer-fixture" / "transcript.jsonl"
        ).read_text()
        assert "radient_voice_lock_live" in rows and "computer_reflex" in rows
    finally:
        await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provenance",
    [
        {"owner_typed": False},
        {"mesh_origin": {}},
        {"machine_input": True},
        {"harness_injected": True},
    ],
)
async def test_only_direct_local_requests_are_eligible(
    native: tuple[ComputerSession, Host],
    monkeypatch: pytest.MonkeyPatch,
    provenance: dict[str, Any],
) -> None:
    from local_operator.session.session import Session

    session, host = native
    normal = AsyncMock()
    monkeypatch.setattr(Session, "prompt", normal)
    await session.prompt("Open Numbers", **provenance)
    normal.assert_awaited_once()
    assert not host.calls
