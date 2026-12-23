"""Direct Computer turns with an isolated installation and a strict host boundary."""

from __future__ import annotations

import asyncio
import json
import plistlib
import time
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
        self.lease: dict[str, Any] | None = None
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
                "active_lease": self.lease,
                **self.security,
            }
        if endpoint == "/lease" and params["operation"] == "acquire":
            self.acquiring.set()
            await self.proceed.wait()
            now = time.time()
            self.lease = {
                "lease_id": "fixture-lease",
                "mode": params["mode"],
                "session_id": kw["session_id"],
                "turn_id": kw["turn_id"],
                "target": params["target"],
                "acquired_at": now,
                "expires_at": now + 60,
                **self.binding,
            }
            return {"lease_id": "fixture-lease", "lease": self.lease}
        if kw.get("lease_id") != "fixture-lease":
            raise ComputerHostError("lease_required", "missing input lease")
        if endpoint == "/lease" and params["operation"] == "release":
            self.lease = None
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
        ("Hey, open up Numbers!", "launch"),
        ("Open up Numbers", "launch"),
        ("Hey. Open up Numbers, please.", "launch"),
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
    assert [p.get("operation") for _, p, _ in host.calls] == [
        None,
        "acquire",
        None,
        operation,
        "release",
    ]
    _, (_, acquire, binding), (_, _, check), (_, app, action), (_, _, release) = host.calls
    assert check["turn_id"] == binding["turn_id"]
    assert acquire["mode"] == "input" and acquire["target"] == app["target"] == {"app_id": APP_ID}
    assert action["turn_id"] == binding["turn_id"] == release["turn_id"]
    assert action["lease_id"] == release["lease_id"] == "fixture-lease"
    assert (
        action["cursor_intent"]
        and action["cursor_scope"] == binding["cursor_scope"] == "desktop"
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
        ("interrupted", "user_interrupted"),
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
    elif case == "interrupted":
        controller.direct_interrupted = True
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
    [
        "user_interrupted",
        "lease_expired",
        "permission_denied",
    ],
)
async def test_uncertain_or_refused_launch_never_replays(
    native: tuple[ComputerSession, Host], outcome: str
) -> None:
    session, host = native
    host.error = outcome
    await session.prompt("Open Numbers.")
    answer = session._context.messages[-1]
    assert evidence_for(session)["outcome"] == outcome
    assert "private" not in str(answer)
    assert [p.get("operation") for _, p, _ in host.calls] == [
        None,
        "acquire",
        None,
        "launch",
        "release",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("invalid_params", "invalid_request"),
        ("action_failed", "action_failed"),
        ("app_not_found", "app_not_found"),
        ("frontmost_unverified", "frontmost_unverified"),
        ("stale_observation", "stale_observation"),
        ("timeout", "timeout"),
        ("desktop_busy", "desktop_busy"),
        ("ambiguous", "ambiguous_target"),
    ],
)
async def test_operational_app_launch_failure_falls_through_to_system2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    expected_reason: str,
) -> None:
    """Operational misses on policy-allowed apps (like Steam invalid_params) fall through to S2."""
    from local_operator.harness.types import (
        StreamEndEvent,
        StreamStartEvent,
        StreamTextDelta,
    )
    from local_operator.i18n.keys import wire_computer as _app_copy
    from local_operator.i18n.messages import render_resolved

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / f"computer-fallback-{case}"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps,))
    steam_id = "com.valvesoftware.steam"
    install(apps, "Steam", steam_id)
    if case == "ambiguous":
        install(apps / "Utilities", "Steam", "com.valvesoftware.steam.alt")

    host = Host(cfg)
    host.returned_front = steam_id
    if case == "frontmost_unverified":
        host.returned_front = host.front
    elif case not in ("desktop_busy", "ambiguous"):
        host.error = case

    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    if case == "desktop_busy":
        monkeypatch.setattr(controller, "list_workers", lambda: [{"state": "running"}])
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None

    seen_requests: list[Any] = []

    async def s2_stream(request: Any, signal: Any = None):
        del signal
        seen_requests.append(request)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Opened Steam via Spotlight.")
        yield StreamEndEvent(stop_reason="stop")

    session = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=s2_stream,
        tools=[computer],
        system_blocks_provider=lambda _m=None: ["Head", "Tail"],
        cwd=str(tmp_path),
    )
    session._computer_worker = controller
    snapshot_calls: list[dict[str, Any]] = []
    if session._desktop_context_cache is not None:
        orig_snapshot = session._desktop_context_cache.snapshot

        async def _spy_snapshot(*args: Any, **kwargs: Any) -> Any:
            snapshot_calls.append({"args": args, "kwargs": kwargs})
            return await orig_snapshot(*args, **kwargs)

        monkeypatch.setattr(session._desktop_context_cache, "snapshot", _spy_snapshot)

    events: list[Any] = []
    session.subscribe(events.append)
    admitted = asyncio.get_running_loop().create_future()
    try:
        with caplog.at_level("WARNING"):
            await session.prompt(
                "Can you open Steam？",
                message_id="msg-steam-1",
                producer_command_id="cmd-steam-1",
                admitted=admitted,
            )
        assert admitted.done()
        assert len(seen_requests) == 1, "System 2 must handle operational app launch misses"
        # Finding #5: operational fallthrough must NEVER run a redundant
        # cache.snapshot() RPC or emit an "already in live context" warning.
        assert (
            snapshot_calls == []
        ), f"Unexpected redundant cache.snapshot() calls: {snapshot_calls}"
        assert not any("already in live context" in rec.getMessage() for rec in caplog.records), [
            rec.getMessage() for rec in caplog.records
        ]
        status_calls = [ep for ep, _, _ in host.calls if ep == "/status"]
        if case in ("ambiguous", "desktop_busy"):
            assert status_calls == []
        else:
            # 1 in _run_app_request + 1 in _call_with_reflex_lease (zero extra snapshot RPC).
            assert len(status_calls) == 2
        assert session._turn_token is None
        # System 2's ephemeral ledger note must explain the operational miss + fallback options.
        req_texts = [
            m.text for m in seen_requests[0].messages if isinstance(m, Message) and m.role == "user"
        ]
        assert any(
            f"reason={expected_reason}" in t and "Dock click, Spotlight" in t for t in req_texts
        ), req_texts

        # Exactly one user row and one S2 assistant reply — no duplicate user rows,
        # and NEVER the false "Computer can't open this app." refusal.
        dialogue = [
            m
            for m in session._context.messages
            if isinstance(m, Message) and m.role in {"user", "assistant"}
        ]
        assert [m.role for m in dialogue] == ["user", "assistant"]
        assert dialogue[0].id == "msg-steam-1"
        assert dialogue[1].text == "Opened Steam via Spotlight."
        assert dialogue[1].text != render_resolved(_app_copy.blocked())
        assert len([ev for ev in events if isinstance(ev, AgentEndEvent)]) == 1
        assert host.lease is None
        # Durable transcript holds exactly one user row (with producer_command_id) + S2 answer.
        rows = [
            json.loads(line)
            for line in (sdir / "transcript.jsonl").read_text().splitlines()
            if line.strip()
        ]
        user_rows = [
            r
            for r in rows
            if r.get("type") == "message" and r.get("payload", {}).get("role") == "user"
        ]
        assert len(user_rows) == 1
        assert session._transcript.has_entry("msg-steam-1")
        assert session._transcript.has_admitted_command("cmd-steam-1")
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "utterance", "bundles", "block_bundle", "expected_outcome"),
    [
        (
            "keychain",
            "Open Keychain Access",
            [("Keychain Access", "com.apple.keychainaccess")],
            None,
            "hard_denied_app",
        ),
        (
            "blocked_slack",
            "Open Slack",
            [("Slack", "com.tinyspeck.slackmacgap")],
            "com.tinyspeck.slackmacgap",
            "policy_blocked",
        ),
        (
            "ambiguous_hard_denied",
            "Open Notes",
            [("Notes", "com.example.Notes"), ("Notes", "com.apple.keychainaccess")],
            None,
            "hard_denied_app",
        ),
        (
            "ambiguous_user_blocked",
            "Open Notes",
            [("Notes", "com.example.Notes"), ("Notes", "com.example.BlockedNotes")],
            "com.example.BlockedNotes",
            "policy_blocked",
        ),
        (
            "unknown_refusal_code",
            "Open Numbers",
            [("Numbers", APP_ID)],
            None,
            "some_future_policy_code",
        ),
    ],
)
async def test_hard_denied_blocked_and_ambiguous_blocked_apps_never_fall_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    utterance: str,
    bundles: list[tuple[str, str]],
    block_bundle: str | None,
    expected_outcome: str,
) -> None:
    """Finding #1: policy/hard-deny/unknown refusals always fail closed with s2_called == 0."""
    from local_operator.computer_use import dual_process
    from local_operator.i18n.keys import wire_computer as _app_copy
    from local_operator.i18n.messages import render_resolved

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / f"computer-failclosed-{case}"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps_dir = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps_dir,))
    for idx, (app_name, bundle_id) in enumerate(bundles):
        target_dir = apps_dir if idx == 0 else apps_dir / "Utilities"
        install(target_dir, app_name, bundle_id)

    host = Host(cfg)
    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    if block_bundle is not None:
        controller.policy_store.block_app(block_bundle)
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None

    s2_called = 0

    async def fail_if_s2(*args: Any, **kwargs: Any):
        nonlocal s2_called
        s2_called += 1
        raise AssertionError("System 2 must NOT run for hard-denied or blocked app requests")
        yield  # pragma: no cover

    if case == "unknown_refusal_code":
        monkeypatch.setattr(
            dual_process,
            "evaluate_reflex_safety",
            AsyncMock(return_value=dual_process.SafetyVerdict(False, "some_future_policy_code")),
        )
        from local_operator.computer_use import session as cu_session

        monkeypatch.setattr(
            cu_session,
            "evaluate_reflex_safety",
            AsyncMock(return_value=dual_process.SafetyVerdict(False, "some_future_policy_code")),
        )

    session = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=fail_if_s2,
        tools=[computer],
        system_blocks_provider=lambda _m=None: ["Head", "Tail"],
        cwd=str(tmp_path),
    )
    session._computer_worker = controller
    try:
        await session.prompt(utterance)
        assert s2_called == 0
        answer = session._context.messages[-1]
        assert isinstance(answer, Message) and answer.role == "assistant"
        assert answer.text == render_resolved(_app_copy.blocked())
        assert evidence_for(session)["outcome"] == expected_outcome
        assert all(ep == "/status" for ep, _, _ in host.calls)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_replacement_steer_operational_fallthrough_settles_hud_and_clears_turn_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #3: steering an app request into an operational miss settles HUD & turn token."""
    from local_operator.harness.types import (
        ComputerTurnSettledEvent,
        StreamEndEvent,
        StreamStartEvent,
        StreamTextDelta,
    )
    from local_operator.session.runtime.serving import ServingSessionHandle

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / "computer-steer-fallback"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps_dir = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps_dir,))
    install(apps_dir, "Numbers", APP_ID)
    steam_id = "com.valvesoftware.steam"
    install(apps_dir, "Steam", steam_id)

    host = Host(cfg)
    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None

    s2_calls: list[Any] = []

    async def s2_stream(request: Any, signal: Any = None):
        del signal
        s2_calls.append(request)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Opened Steam via Spotlight after steer.")
        yield StreamEndEvent(stop_reason="stop")

    session = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=s2_stream,
        tools=[computer],
        system_blocks_provider=lambda _m=None: ["Head", "Tail"],
        cwd=str(tmp_path),
    )
    session._computer_worker = controller
    events: list[Any] = []
    session.subscribe(events.append)

    owner = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=cfg,
        auto_approve=True,
    )
    host.proceed.clear()
    try:
        await owner.prompt("Open Numbers", command_id="orig-numbers")
        await host.acquiring.wait()
        # Steer with Steam whose native launch will fail operationally (`invalid_params`).
        host.error = "invalid_params"
        await owner.steer(
            "Open Steam",
            command_id="steer-steam",
            input_surface="desktop",
            input_mode="dictated",
            input_path="radient_voice_lock_live",
        )
        host.proceed.set()
        assert owner._prompt_drain_task is not None
        await owner._prompt_drain_task

        assert len(s2_calls) == 1
        settled = [ev for ev in events if isinstance(ev, ComputerTurnSettledEvent)]
        assert len(settled) >= 1, "HUD settlement event must fire after steer operational fallback"
        assert session._turn_token is None
        assert session._claimed_hud_steer is None
        assert host.lease is None
        assistant_texts = [
            m.text
            for m in session._context.messages
            if isinstance(m, Message) and m.role == "assistant"
        ]
        assert assistant_texts[-1] == "Opened Steam via Spotlight after steer."
    finally:
        host.proceed.set()
        await owner.dispose()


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
async def test_protected_foreground_during_approval(native: tuple[ComputerSession, Host]) -> None:
    session, host = native

    async def approve(*args: Any, **kwargs: Any) -> bool:
        host.front = "com.apple.Passwords"
        return True

    session._request_approval = approve
    await session.prompt("Hey, open up Numbers!")
    assert evidence_for(session)["outcome"] == "hard_denied_surface"
    assert [p.get("operation") for _, p, _ in host.calls] == [None, "acquire", None, "release"]
    assert host.lease is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop", ["abort", "block", "front", "secure", "permission", "legacy", "replaced", "expired"]
)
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
        elif stop == "block":
            session._computer_worker.policy_store.block_app(APP_ID)
        elif stop == "front":
            session._computer_worker.policy_store.block_app(host.front)
        elif stop == "secure":
            host.security["secure_input"] = True
        elif stop == "permission":
            host.security["permissions"] = {"accessibility": "granted", "input": "denied"}
        elif stop == "legacy":
            host.security.clear()
        elif stop == "replaced":
            host.security["active_lease"] = None
        elif stop == "expired":
            host.binding["expires_at"] = time.time() - 1
    finally:
        acquiring.cancel()
        host.proceed.set()
        await task
    assert [p.get("operation") for _, p, _ in host.calls] == (
        [None, "acquire", "release"] if stop == "abort" else [None, "acquire", None, "release"]
    )
    assert host.lease is None
    assert (
        evidence_for(session)["outcome"]
        == {
            "abort": "cancelled",
            "block": "policy_denied",
            "front": "policy_denied",
            "secure": "secure_input_active",
            "permission": "permission_denied",
            "legacy": "permission_denied",
            "replaced": "lease_required",
            "expired": "lease_expired",
        }[stop]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Open Numbers and send a file",
        "Hey, open up Numbers and send a file!",
        "Open up Numbers, then quit",
        "Hey, open up Numbers; quit",
        "Hey, open up Numbers.xlsx",
        "Hey, open up /Applications/Numbers.app",
        "Hey, do not open up Numbers",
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
            None,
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
        # A later idle delta must not resurrect streaming on attached viewers.
        session.set_model(build_model_spec("anthropic", "claude-sonnet-5-5"), explicit=True)
        assert not session.is_streaming and not session.frontend_state.streaming
        assert not handle.frontend_state_seed.streaming
        await handle.prompt("Hey, open up Numbers!", command_id="another", wait_complete=True)
        # The model switch can also journal a notice; only dialogue is a turn.
        dialogue = [
            m
            for m in session._context.messages
            if isinstance(m, Message) and m.role in {"user", "assistant"}
        ]
        assert [m.role for m in dialogue] == ["user", "assistant", "user", "assistant"]
        assert [m.text for m in dialogue[::2]] == ["Can you open Numbers?", "Hey, open up Numbers!"]
        assert sum(p.get("operation") == "launch" for _, p, _ in host.calls) == 2
    finally:
        await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True])
async def test_serving_replacement_uses_one_durable_native_turn(
    native: tuple[ComputerSession, Host], tmp_path: Path, stop: bool
) -> None:
    from local_operator.session.runtime.serving import ServingSessionHandle

    session, host = native
    owner = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=tmp_path / "config",
        auto_approve=True,
    )
    host.proceed.clear()
    try:
        await owner.prompt("Open Numbers", command_id="original")
        await host.acquiring.wait()
        replacement = "Hey, open up Numbers!"
        await owner.steer(
            replacement,
            command_id="replace",
            input_surface="desktop",
            input_mode="dictated",
            input_path="radient_voice_lock_live",
        )
        if stop:
            await owner.abort()
        host.proceed.set()
        assert owner._prompt_drain_task is not None
        await owner._prompt_drain_task
        assert await owner.steer(replacement, command_id="replace") == "already admitted"
        assert not session.queued_steering() and not owner.frontend_state_seed.streaming
        assert session._transcript.has_entry("replace")
        first, cancelled, second, answer = session._context.messages
        assert isinstance(first, Message) and isinstance(second, Message)
        assert isinstance(cancelled, Message) and isinstance(answer, Message)
        assert (first.id, second.id, second.text) == ("original", "replace", replacement)
        assert (second.input_mode, second.input_path) == ("dictated", "radient_voice_lock_live")
        assert (
            cancelled.provider_payload
            and cancelled.provider_payload["computer_reflex"]["outcome"] == "cancelled"
        )
        assert evidence_for(session)["outcome"] == ("cancelled" if stop else "succeeded")
        effects = [p["operation"] for _, p, _ in host.calls if "operation" in p]
        assert effects == ["acquire", "release"] + (
            [] if stop else ["acquire", "launch", "release"]
        )
    finally:
        host.proceed.set()
        await owner.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before_stop", "after_stop"),
    [(True, False), (False, True), (True, True)],
)
async def test_stop_fences_each_correction_at_its_own_admission(
    native: tuple[ComputerSession, Host], tmp_path: Path, before_stop: bool, after_stop: bool
) -> None:
    from local_operator.session.runtime.serving import ServingSessionHandle

    session, host = native
    calculator = "com.example.Calculator"
    install(tmp_path / "Applications", "Calculator", calculator)
    host.returned_front = calculator
    owner = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=tmp_path / "config",
        auto_approve=True,
    )
    host.proceed.clear()
    stale = "Open Calculator and show it to me"
    fresh = "Open Calculator"

    async def correct(text: str, command_id: str) -> str:
        return await owner.steer(
            text,
            command_id=command_id,
            input_surface="desktop",
            input_mode="dictated",
            input_path="radient_voice_lock_live",
        )

    try:
        await owner.prompt("Hey, open up Numbers", command_id="original")
        await host.acquiring.wait()
        if before_stop:
            assert await correct(stale, "stale") == "steering queued"
        await owner.abort()
        if after_stop:
            assert await correct(fresh, "fresh") == "steering queued"
        host.proceed.set()
        assert owner._prompt_drain_task is not None
        await owner._prompt_drain_task

        # A stopped ordinary correction must settle here, not escape to a
        # later provider wake. Retrying either producer must be a no-op.
        assert not session.queued_steering() and not owner.frontend_state_seed.streaming
        expected = [("original", "Hey, open up Numbers")]
        if before_stop:
            expected.append(("stale", stale))
        if after_stop:
            expected.append(("fresh", fresh))
        rows = [m for m in session._context.messages if isinstance(m, Message)]
        assert [m.role for m in rows] == ["user", "assistant"] * len(expected)
        assert [(m.id, m.text) for m in rows[::2]] == expected
        for command_id, text in expected[1:]:
            assert session._transcript.has_entry(command_id)
            assert await correct(text, command_id) == "already admitted"
        if before_stop:
            assert rows[3].text == rows[1].text
        effects = [p["operation"] for _, p, _ in host.calls if "operation" in p]
        assert effects == ["acquire", "release"] + (
            ["acquire", "launch", "release"] if after_stop else []
        )
        if after_stop:
            assert evidence_for(session)["outcome"] == "succeeded"
            launch = next(p for _, p, _ in host.calls if p.get("operation") == "launch")
            assert launch["target"]["app_id"] == calculator
        assert host.lease is None
    finally:
        host.proceed.set()
        await owner.dispose()


@pytest.mark.asyncio
async def test_interrupt_during_spool_rejects_steer_before_queue(
    native: tuple[ComputerSession, Host],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.session.runtime.serving import ServingSessionHandle

    session, host = native
    owner = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=tmp_path / "config",
    )
    spool = owner._spool_for_successor

    async def stop_at_append(*args: Any, **kwargs: Any) -> str:
        receipt = await spool(*args, **kwargs)
        await owner.abort()
        return receipt

    monkeypatch.setattr(owner, "_spool_for_successor", stop_at_append)
    try:
        with pytest.raises(RuntimeError, match="interrupted before admission"):
            await owner.steer("Open Numbers", command_id="stopped-steer", input_surface="desktop")
        assert not session.queued_steering() and not host.calls
        assert not session._transcript.has_entry("stopped-steer")
    finally:
        await owner.dispose()


@pytest.mark.asyncio
async def test_interrupt_stops_owned_work_after_turn_and_fences_waiting_worker(
    native: tuple[ComputerSession, Host], tmp_path: Path
) -> None:
    from local_operator.session.runtime.serving import ServingSessionHandle

    session, host = native
    cfg = tmp_path / "config"
    owner = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        config_dir=cfg,
        auto_approve=True,
    )
    await owner.prompt("Open Numbers", wait_complete=True)
    assert not session.is_streaming
    preamble = session._build_computer_preamble()
    assert 'lease_mode="input", cursor_scope="desktop"' in preamble
    assert "never shell substitutes" in preamble
    started = asyncio.Event()
    waiting = asyncio.Event()
    launched: list[str] = []

    async def run(record: Any, tool: Any) -> str:
        launched.append(record.worker_id)
        started.set()
        await asyncio.Event().wait()
        return ""

    controller = session._computer_worker
    controller._runner_factory = run
    other = ComputerUseWorkerController(
        session_id="peer",
        config_dir=cfg,
        session_dir=cfg / "sessions" / "peer",
        runner_factory=run,
        client=Host(cfg),
    )
    try:
        mine = await controller.start(goal="active")
        await started.wait()
        peer = await other.start(goal="another session")
        execute = AsyncMock()
        parked = AsyncMock()
        job_id = session.jobs.register("task", "pending child", parked, queued=True)

        async def pending() -> Any:
            waiting.set()
            return await session._execute_computer_tool_with_dedup(
                execute, "pending", {"op": "worker_start", "goal": "queued"}
            )

        async with session._action_gate:
            blocked = asyncio.create_task(pending())
            await waiting.wait()
            await owner.abort()
        assert (await blocked).is_error
        execute.assert_not_awaited()
        job = session.jobs.get(job_id)
        assert job is not None and job.status == "cancelled" and not job.queued
        parked.assert_not_awaited()
        assert mine.state == "cancelled" and mine._custom_task.done()
        assert peer.state == "running" and launched == [mine.worker_id, peer.worker_id]
        await owner.prompt("Open Numbers", wait_complete=True)
        assert evidence_for(session)["outcome"] == "succeeded" and host.lease is None
    finally:
        await other.dispose()
        await owner.dispose()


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


def test_installed_app_ids_discovers_crossover_and_wine_apps_in_user_applications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 5.1: scans ~/Applications to depth 2 (CrossOver) without walking .app/Contents."""
    monkeypatch.setenv("HOME", str(tmp_path))
    user_apps = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (user_apps,))

    # Depth 0: ~/Applications/Brotato.app
    install(user_apps, "Brotato", "com.example.Brotato")
    # Depth 1: ~/Applications/CrossOver/Median XL.app (with underscore in CrossOver bundle id)
    install(user_apps / "CrossOver", "Median XL", "com.codeweavers.CrossOver.Median_XL")
    # Depth 2: ~/Applications/CrossOver/Steam/Steam.app
    install(user_apps / "CrossOver" / "Steam", "Steam", "com.codeweavers.CrossOver.Steam")
    # Depth 3 (beyond bound): must NOT be discovered
    install(
        user_apps / "CrossOver" / "Steam" / "Deep",
        "TooDeep",
        "com.codeweavers.CrossOver.TooDeep",
    )
    # Nested .app inside another .app/Contents: must NEVER be descended into
    install(
        user_apps / "Brotato.app" / "Contents" / "Helpers",
        "InnerHelper",
        "com.example.InnerHelper",
    )
    # Hidden folder: must be skipped
    install(user_apps / ".hidden", "SecretApp", "com.example.SecretApp")
    # Symlinked subdirectory loop: must be skipped cleanly without recursing
    loop_link = user_apps / "LoopDir"
    loop_link.symlink_to(user_apps)

    assert app_intent.installed_app_ids("Brotato") == {"com.example.Brotato"}
    assert app_intent.installed_app_ids("Median XL") == {"com.codeweavers.CrossOver.Median_XL"}
    assert app_intent.installed_app_ids("Steam") == {"com.codeweavers.CrossOver.Steam"}
    assert app_intent.installed_app_ids("TooDeep") == set()
    assert app_intent.installed_app_ids("InnerHelper") == set()
    assert app_intent.installed_app_ids("SecretApp") == set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("utterance", "app_name", "bundle_id"),
    [
        ("Open up Slack.", "Slack", "com.tinyspeck.slackmacgap"),
        ("Open Messages", "Messages", "com.apple.MobileSMS"),
        ("Open Mail", "Mail", "com.apple.mail"),
        ("Open Email", "Email", "com.example.Email"),
        ("Open Reset", "Reset", "com.example.Reset"),
    ],
)
async def test_policy_allowed_apps_with_token_colliding_names_open_on_fast_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    app_name: str,
    bundle_id: str,
) -> None:
    """Policy-allowed apps (Slack, Mail, Messages, Email, Reset) open cleanly, never blocked."""
    from local_operator.i18n.keys import wire_computer as _app_copy
    from local_operator.i18n.messages import render_resolved

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / f"computer-open-{app_name.lower()}"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps_dir = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps_dir,))
    install(apps_dir, app_name, bundle_id)

    host = Host(cfg)
    host.returned_front = bundle_id
    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None
    provider = AsyncMock(
        spec=lambda request, signal=None: None, side_effect=AssertionError("unexpected S2 call")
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
        await session.prompt(utterance)
        answer = session._context.messages[-1]
        assert isinstance(answer, Message) and answer.role == "assistant"
        assert answer.text != render_resolved(_app_copy.blocked())
        assert answer.text == render_resolved(_app_copy.opened())
        evidence = evidence_for(session)
        assert evidence["route"] == "native_app"
        assert evidence["outcome"] == "succeeded"
        launch_calls = [
            p for ep, p, _ in host.calls if ep == "/apps" and p.get("operation") == "launch"
        ]
        assert len(launch_calls) == 1
        assert launch_calls[0]["target"] == {"app_id": bundle_id}
        provider.assert_not_called()
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferral_reason",
    ["low_confidence", "system2_active"],
)
async def test_reflex_deferral_reasons_fall_through_to_system2_never_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deferral_reason: str,
) -> None:
    """Defense-in-depth: System-1 eligibility deferrals fall through to S2, never blocked."""
    from local_operator.computer_use import dual_process
    from local_operator.computer_use import session as cu_session
    from local_operator.harness.types import (
        StreamEndEvent,
        StreamStartEvent,
        StreamTextDelta,
    )
    from local_operator.i18n.keys import wire_computer as _app_copy
    from local_operator.i18n.messages import render_resolved

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / f"computer-deferral-{deferral_reason}"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    apps_dir = tmp_path / "Applications"
    monkeypatch.setattr(app_intent, "_application_dirs", lambda: (apps_dir,))
    slack_id = "com.tinyspeck.slackmacgap"
    install(apps_dir, "Slack", slack_id)

    host = Host(cfg)
    host.returned_front = slack_id
    controller = ComputerUseWorkerController(
        session_id=sdir.name, config_dir=cfg, session_dir=sdir, client=host
    )
    computer = build_computer_tool(None, controller_override=controller)
    assert computer is not None

    verdict = dual_process.SafetyVerdict(False, deferral_reason)
    monkeypatch.setattr(dual_process, "evaluate_reflex_safety", AsyncMock(return_value=verdict))
    monkeypatch.setattr(cu_session, "evaluate_reflex_safety", AsyncMock(return_value=verdict))

    s2_calls = 0

    async def s2_stream(request: Any, signal: Any = None):
        nonlocal s2_calls
        del request, signal
        s2_calls += 1
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Opened Slack via System 2.")
        yield StreamEndEvent(stop_reason="stop")

    session = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=s2_stream,
        tools=[computer],
        system_blocks_provider=lambda _m=None: ["Head", "Tail"],
        cwd=str(tmp_path),
    )
    session._computer_worker = controller
    try:
        await session.prompt("Open up Slack.")
        assert s2_calls == 1
        answer = session._context.messages[-1]
        assert isinstance(answer, Message) and answer.role == "assistant"
        assert answer.text == "Opened Slack via System 2."
        assert answer.text != render_resolved(_app_copy.blocked())
        assert (
            "unsafe_utterance_token" not in cu_session._APP_REQUEST_OPERATIONAL_FALLTHROUGH_ERRORS
        )
    finally:
        await session.dispose()
