"""Comprehensive regression tests for Aida first-run wake hardening and TUI onboarding."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from local_operator import aida
from local_operator.aida import onboarding
from local_operator.config import ConfigManager
from local_operator.harness.types import (
    CustomMessage,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE, DueWake, WakeSchedule
from local_operator.providers.auth_store import AuthStore
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.wakes import store as wake_store


def _make_session(
    tmp_path: Path,
    session_id: str,
    stream_fn: Any,
) -> Session:
    directory = tmp_path / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    sess = Session(
        model=ModelSpec(provider="test", model_id="mock", context_window=32_000),
        stream_fn=stream_fn,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["You are Aida."],
        cwd=str(tmp_path),
    )
    # Treat test sessions as attended so `_aida_greeting_may_land` delivers
    # under non-TTY pytest runners.
    sess._aida_attended_probe = lambda: True
    return sess


def _due_greeting(session_id: str) -> DueWake:
    schedule = WakeSchedule(
        id=onboarding.GREETING_WAKE_ID,
        kind="scheduled",
        message="[first-run] surface=desktop",
        created_at=1_700_000_000_000,
        next_due_at=1_700_000_001_000,
        hidden=True,
        notify=False,
        origin="desktop",
    )
    return DueWake(schedule=schedule, occurrence=1)


@pytest.mark.asyncio
async def test_greeting_failure_and_empty_reply_revert_to_requested_never_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    outcome = await onboarding.greet(tmp_path, her_id, surface=onboarding.SURFACE_DESKTOP)
    assert outcome == "greeted"
    assert onboarding.greeting_state(tmp_path) == onboarding.GREETING_ARMED

    # 1. Provider exception during greeting turn must NOT burn `delivered`.
    async def failing_stream(_req: Any, _sig: Any) -> AsyncIterator[Any]:
        raise RuntimeError("401 unauthorized API key")
        yield  # pragma: no cover

    sess_fail = _make_session(tmp_path, her_id, failing_stream)
    try:
        await sess_fail._deliver_wake(_due_greeting(her_id))
        if sess_fail._background_tasks:
            await asyncio.gather(*tuple(sess_fail._background_tasks), return_exceptions=True)
    finally:
        await sess_fail.dispose()

    rec = onboarding.greeting_record(tmp_path)
    assert rec["state"] == onboarding.GREETING_REQUESTED
    assert rec["delivered_at"] is None
    assert rec["armed_at"] is None
    assert "401 unauthorized" in str(rec.get("last_error") or "")
    assert isinstance(rec.get("failed_at"), int)
    # Background ticks must not retry-storm a failed greeting automatically.
    assert onboarding.greeting_armable(tmp_path) is False

    # Explicit greet() clears the recorded error and re-arms cleanly.
    rearmed = await onboarding.greet(tmp_path, her_id, surface=onboarding.SURFACE_DESKTOP)
    assert rearmed == "greeted"
    clean_rec = onboarding.greeting_record(tmp_path)
    assert clean_rec["state"] == onboarding.GREETING_ARMED
    assert "last_error" not in clean_rec
    assert "failed_at" not in clean_rec

    # 2. Empty visible assistant reply must also revert to requested.
    async def empty_stream(_req: Any, _sig: Any) -> AsyncIterator[Any]:
        yield StreamEndEvent(stop_reason="stop")

    sess_empty = _make_session(tmp_path, her_id, empty_stream)
    try:
        await sess_empty._deliver_wake(_due_greeting(her_id))
        if sess_empty._background_tasks:
            await asyncio.gather(*tuple(sess_empty._background_tasks), return_exceptions=True)
    finally:
        await sess_empty.dispose()

    rec_empty = onboarding.greeting_record(tmp_path)
    assert rec_empty["state"] == onboarding.GREETING_REQUESTED
    assert rec_empty["delivered_at"] is None
    assert isinstance(rec_empty.get("failed_at"), int)

    # 3. Clean non-empty reply stamps `delivered` and clears error fields.
    assert await onboarding.greet(tmp_path, her_id, surface=onboarding.SURFACE_DESKTOP) == "greeted"

    async def ok_stream(_req: Any, _sig: Any) -> AsyncIterator[Any]:
        yield StreamTextDelta(delta="Hi! I'm Aida, your chief of staff.")
        yield StreamEndEvent(stop_reason="stop")

    sess_ok = _make_session(tmp_path, her_id, ok_stream)
    try:
        await sess_ok._deliver_wake(_due_greeting(her_id))
        if sess_ok._background_tasks:
            await asyncio.gather(*tuple(sess_ok._background_tasks), return_exceptions=True)
    finally:
        await sess_ok.dispose()

    rec_done = onboarding.greeting_record(tmp_path)
    assert rec_done["state"] == onboarding.GREETING_DELIVERED
    assert isinstance(rec_done["delivered_at"], int)
    assert "last_error" not in rec_done
    assert "failed_at" not in rec_done

    # Failure helper must never overwrite an already settled greeting.
    assert onboarding.record_greeting_failure(tmp_path, reason="late error") is False
    assert onboarding.greeting_state(tmp_path) == onboarding.GREETING_DELIVERED


@pytest.mark.asyncio
async def test_provider_configured_requires_credentials_for_cloud_and_oauth_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = ConfigManager(config_dir=tmp_path)
    cfg.update_config({"hosting": "openai", "model_name": "gpt-4o"})
    assert onboarding.provider_configured(tmp_path) is False

    # OAuth-only cloud provider (env_keys=None, allows_missing_api_key=False) must also be False.
    cfg.update_config({"hosting": "google-ai-ultra", "model_name": "gemini-2.5-pro"})
    assert onboarding.provider_configured(tmp_path) is False

    # Stored credential makes cloud provider ready synchronously.
    store = AuthStore(tmp_path / "auth.db")
    try:
        store.upsert_credential("openai", {"key": "sk-test", "type": "api_key"})
    finally:
        store.close()
    cfg.update_config({"hosting": "openai", "model_name": "gpt-4o"})
    assert onboarding.provider_configured(tmp_path) is True

    # Keyless local server needs no credential row.
    cfg.update_config({"hosting": "ollama", "model_name": "llama3.2"})
    assert onboarding.provider_configured(tmp_path) is True


@pytest.mark.asyncio
async def test_user_prompt_before_greeting_disarms_wake_and_marks_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    assert await onboarding.greet(tmp_path, her_id, surface=onboarding.SURFACE_TUI) == "greeted"
    assert onboarding.greeting_state(tmp_path) == onboarding.GREETING_ARMED

    async def reply_stream(_req: Any, _sig: Any) -> AsyncIterator[Any]:
        yield StreamTextDelta(delta="Happy to help!")
        yield StreamEndEvent(stop_reason="stop")

    sess = _make_session(tmp_path, her_id, reply_stream)
    try:
        await sess.prompt("Hey Aida, quick question")
        assert onboarding.greeting_state(tmp_path) == onboarding.GREETING_SKIPPED
        entry = wake_store.read_entry(tmp_path, her_id) or {}
        ids = [row.get("id") for row in entry.get("schedules") or []]
        assert onboarding.GREETING_WAKE_ID not in ids

        # If a stale greeting due item still arrives later, it skips without prompting again.
        await sess._deliver_wake(_due_greeting(her_id))
        assert onboarding.greeting_state(tmp_path) == onboarding.GREETING_SKIPPED
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_serving_handle_ticks_reconcile_when_onboarding_json_becomes_armable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    reconciles: list[str] = []

    class FakeAidaSession:
        session_id = her_id
        _aida_duty = True

        def running_subagents(self) -> int:
            return 0

        async def _aida_reconcile_now(self) -> None:
            reconciles.append("reconcile")

        def set_aida_inline_ui_probe(self, _probe: Any) -> None:
            pass

    handle = ServingSessionHandle(
        FakeAidaSession(),
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        install_gates=False,
        config_dir=tmp_path,
    )
    # Initially owed -> not armable.
    handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert reconciles == []

    # Simulate external POST /v1/desktop/aida writing `requested` while owner held the lock.
    onboarding.request_greeting(tmp_path, surface=onboarding.SURFACE_DESKTOP)
    assert handle.aida_onboarding_needs_nudge() is True
    handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert reconciles == ["reconcile"]


def test_first_run_greeting_message_includes_plugins_global_memory_and_harnesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})

    # Empty state first.
    msg_empty = onboarding.greeting_message(tmp_path, surface=onboarding.SURFACE_DESKTOP)
    assert "plugins=0" in msg_empty
    assert "global_memory=empty" in msg_empty
    assert "importable_harnesses=none" in msg_empty

    # Add MCP server, operator profile note (global memory layer), and a Claude Code directory.
    from local_operator.aida import profile as aida_profile

    (tmp_path / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"transport": "http", "url": "https://x"}}}),
        encoding="utf-8",
    )
    aida_profile.record_profile_note("Staff engineer focusing on Python", config_dir=tmp_path)
    (tmp_path / ".claude" / "projects").mkdir(parents=True)

    msg_rich = onboarding.greeting_message(tmp_path, surface=onboarding.SURFACE_TUI)
    assert "plugins=linear" in msg_rich
    assert "global_memory=present" in msg_rich
    assert "importable_harnesses=" in msg_rich and "claude" in msg_rich


@pytest.mark.asyncio
async def test_desktop_aida_greet_owner_pronoun_and_busy_maps_to_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx import ASGITransport, AsyncClient

    from local_operator.server.app import app

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-aida-token")
    app.state.config_manager = ConfigManager(config_dir=tmp_path)
    app.state.config_manager.update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    headers = {"Authorization": "Bearer test-aida-token", "Host": "127.0.0.1:1111"}

    async def _owner(*_args: Any, **_kwargs: Any) -> str:
        return "owner"

    monkeypatch.setattr(onboarding, "greet", _owner)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        resp = await client.post("/v1/desktop/aida", json={"op": "greet"})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["result"]["held"] is True
        assert "she will say hello there" in payload["message"]

        async def _busy(*_args: Any, **_kwargs: Any) -> str:
            return "busy"

        monkeypatch.setattr(onboarding, "greet", _busy)
        busy_resp = await client.post("/v1/desktop/aida", json={"op": "greet"})
        assert busy_resp.status_code == 409
        assert busy_resp.json()["detail"]["code"] == "aida_store_busy"


@pytest.mark.asyncio
async def test_aida_first_run_wake_enables_inline_ui_for_capable_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    async def noop_stream(_req: Any, _sig: Any) -> AsyncIterator[Any]:
        yield StreamTextDelta(delta="Hello!")
        yield StreamEndEvent(stop_reason="stop")

    sess = _make_session(tmp_path, her_id, noop_stream)
    sess._aida_inline_ui_probe = lambda: ("desktop", True)
    try:
        msg = CustomMessage(
            custom_type=WAKE_PROMPT_MESSAGE_TYPE,
            details={"wake_id": onboarding.GREETING_WAKE_ID, "hidden": True},
        )
        msg._aida_greeting_surface = "desktop"
        msg._inline_ui_viewer_capable = True
        sess._note_run_input_surface(msg)
        assert sess._run_input_surface == "desktop"
        assert sess._run_inline_ui_viewer_capable is True
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_tui_explicit_target_and_temporary_do_not_hijack_first_run_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})

    app_target = OperatorApp(
        lambda: _factory(FakeSession()),
        resume_factory=lambda _sid: _factory(FakeSession()),
        explicit_target=True,
    )
    assert await app_target._route_first_run_boot() is False

    app_temp = OperatorApp(
        lambda: _factory(FakeSession()),
        resume_factory=lambda _sid: _factory(FakeSession()),
        start_temporary=True,
    )
    assert await app_temp._route_first_run_boot() is False


@pytest.mark.asyncio
async def test_tui_waking_indicator_mounts_on_adopt_and_transitions_on_turn_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.app import DEFAULT_ACTIVITY, OperatorApp
    from local_operator.tui.events import TurnStarted
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    class HerSession(FakeSession):
        @property
        def session_id(self) -> str:  # type: ignore[override]
            return her_id

    app = OperatorApp(
        lambda: _factory(FakeSession()),
        resume_factory=lambda _sid: _factory(HerSession()),
    )
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(40):
            await pilot.pause()
            if app._conversation_id() == her_id and app._aida_waking_greeting:
                break
        assert app._conversation_id() == her_id
        assert app._aida_waking_greeting is True
        assert app._working_block is not None
        assert "waking up" in app._working_fallback.lower()

        # Once the real greeting turn starts, waking indicator transitions seamlessly to thinking.
        app.on_turn_started(TurnStarted())
        await pilot.pause()
        assert app._aida_waking_greeting is False
        assert app._working_fallback == DEFAULT_ACTIVITY
        assert app._working_block is not None


@pytest.mark.asyncio
async def test_tui_hosting_not_chat_error_enters_setup_state_with_cta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session_factory import HostingNotChatError
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.test_app_pilot import _await_setup_state

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    async def _not_chat_factory() -> Any:
        raise HostingNotChatError(
            "Provider 'typesafe' does not serve chat completions.",
            hosting="typesafe",
            source="config",
        )

    app = OperatorApp(_not_chat_factory)
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_setup_state(app, pilot)
        assert app._setup_state is True
        assert app._invalid_hosting == "typesafe"
        assert app._splash_notice is not None
        assert "typesafe" in app._splash_notice
        assert "not a chat provider" in app._splash_notice
        assert "/login radient" in app._splash_notice


@pytest.mark.asyncio
async def test_tui_setup_login_radient_defers_phone_offer_until_after_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session_factory import HostingNotConfiguredError
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory
    from tests.unit.tui.test_app_pilot import FakeProviderController, _await_setup_state

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-key")
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    events: list[str] = []

    class HerSession(FakeSession):
        @property
        def session_id(self) -> str:  # type: ignore[override]
            return her_id

    async def _no_hosting_factory() -> Any:
        raise HostingNotConfiguredError("Hosting platform is not configured.")

    app = OperatorApp(
        _no_hosting_factory,
        resume_factory=lambda _sid: _factory(HerSession()),
        provider_controller=FakeProviderController(),
    )
    orig_boot = app._boot_after_setup

    async def tracked_boot() -> None:
        events.append("boot_after_setup")
        await orig_boot()

    async def tracked_offer(_notice: Any, *, ends_empty_state: bool = True) -> None:
        events.append(f"offer_phone:ends_empty={ends_empty_state}")

    monkeypatch.setattr(app, "_boot_after_setup", tracked_boot)
    monkeypatch.setattr(app, "_offer_phone_access", tracked_offer)

    async with app.run_test(size=(100, 30)) as pilot:
        await _await_setup_state(app, pilot)
        await app._login_flow("radient")
        await pilot.pause()

    assert events == ["boot_after_setup", "offer_phone:ends_empty=False"], events


def test_provider_configured_isolates_auth_db_per_config_dir_and_never_creates_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_c = tmp_path / "root_c"
    root_d = tmp_path / "root_d"
    for root in (root_a, root_b, root_c, root_d):
        root.mkdir()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("LOP_BEDROCK_AUTH", raising=False)

    # (a) Credentials in root_a (even when ambient LOCAL_OPERATOR_CONFIG_DIR=root_a)
    # must NEVER leak into provider_configured(root_b), and empty root_b must NOT
    # have auth.db created on disk.
    store_a = AuthStore(root_a / "auth.db")
    try:
        store_a.upsert_credential("openai", {"key": "sk-root-a", "type": "api_key"})
    finally:
        store_a.close()
    ConfigManager(config_dir=root_b).update_config({"hosting": "openai", "model_name": "gpt-4o"})
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root_a))
    monkeypatch.setenv("HOME", str(root_a))

    assert onboarding.provider_configured(root_b) is False
    assert not (root_b / "auth.db").exists()

    # (b) Credentials in root_c/auth.db ARE found even when ambient
    # LOCAL_OPERATOR_CONFIG_DIR=root_d is empty, and root_d/auth.db is NOT created.
    store_c = AuthStore(root_c / "auth.db")
    try:
        store_c.upsert_credential("openai", {"key": "sk-root-c", "type": "api_key"})
    finally:
        store_c.close()
    ConfigManager(config_dir=root_c).update_config({"hosting": "openai", "model_name": "gpt-4o"})
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root_d))
    monkeypatch.setenv("HOME", str(root_d))

    assert onboarding.provider_configured(root_c) is True
    assert not (root_d / "auth.db").exists()

    # (c) Bedrock ambient auth config in root_c does not leak into root_b, and
    # explicit AWS_PROFILE enables Bedrock when routing already chose bedrock.
    ConfigManager(config_dir=root_b).update_config(
        {"hosting": "bedrock", "model_name": "us.anthropic.claude-sonnet-4-5-20250929-v1:0"}
    )
    ConfigManager(config_dir=root_c).update_config(
        {
            "hosting": "bedrock",
            "model_name": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "providers": {"bedrock": {"auth": "ambient"}},
        }
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root_c))
    assert onboarding.provider_configured(root_c) is True
    assert onboarding.provider_configured(root_b) is False
    assert not (root_b / "auth.db").exists()

    monkeypatch.setenv("AWS_PROFILE", "dev-bedrock")
    assert onboarding.provider_configured(root_b) is True


@pytest.mark.asyncio
async def test_her_conversation_has_user_message_reads_compressed_gzip_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    session_dir = tmp_path / "sessions" / her_id
    plain = session_dir / "transcript.jsonl"
    if plain.exists():
        plain.unlink()

    gz_path = session_dir / "transcript.jsonl.gz"
    assistant_only = json.dumps(
        {"type": "message", "payload": {"kind": "message", "role": "assistant", "content": ""}}
    )
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(assistant_only + "\n")
    assert onboarding.her_conversation_has_user_message(tmp_path) is False

    user_row = json.dumps(
        {
            "type": "message",
            "payload": {"kind": "message", "role": "user", "content": "Hello Aida!"},
        }
    )
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(assistant_only + "\n" + user_row + "\n")
    assert onboarding.her_conversation_has_user_message(tmp_path) is True


@pytest.mark.asyncio
async def test_greeting_armable_and_nudge_short_circuit_when_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    onboarding.request_greeting(tmp_path, surface=onboarding.SURFACE_DESKTOP)
    assert onboarding.greeting_armable(tmp_path) is True

    class FakeAidaSession:
        session_id = her_id
        _aida_duty = True

        def running_subagents(self) -> int:
            return 0

        def set_aida_inline_ui_probe(self, _probe: Any) -> None:
            pass

    handle = ServingSessionHandle(
        FakeAidaSession(),
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        install_gates=False,
        config_dir=tmp_path,
    )
    assert handle.aida_onboarding_needs_nudge() is True

    # Pausing Aida must short-circuit before provider_configured() so paused
    # installs never spin into reconcile on lease beats or heartbeats.
    ConfigManager(config_dir=tmp_path).update_config({"aida": {"cadence": {"paused": True}}})

    def _boom(_root: Any) -> bool:
        raise AssertionError("provider_configured must not be called while paused")

    monkeypatch.setattr(onboarding, "provider_configured", _boom)
    assert onboarding.greeting_armable(tmp_path) is False
    assert handle.aida_onboarding_needs_nudge() is False


@pytest.mark.asyncio
async def test_tui_aida_command_in_place_retries_failed_greeting_and_restarts_waking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    reconciles: list[str] = []

    class HerSession(FakeSession):
        @property
        def session_id(self) -> str:  # type: ignore[override]
            return her_id

        async def _aida_reconcile_now(self) -> bool:
            reconciles.append("reconciled")
            return True

    app = OperatorApp(
        lambda: _factory(HerSession()),
        resume_factory=lambda _sid: _factory(HerSession()),
    )
    notices: list[tuple[str, str]] = []

    def capture_notice(body: str, kind: Any = "info") -> None:
        notices.append((body, str(kind)))

    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(40):
            await pilot.pause()
            if app._conversation_id() == her_id:
                break
        assert app._conversation_id() == her_id

        # Simulate Aida's greeting failing while the user is already in her room.
        onboarding.record_greeting_failure(tmp_path, reason="401 unauthorized")
        app._poll_aida_waking_state()
        await pilot.pause()
        assert onboarding.greeting_record(tmp_path).get("failed_at") is not None
        assert app._aida_waking_greeting is False

        await app._aida_open("", None, capture_notice)
        await pilot.pause()

        rec = onboarding.greeting_record(tmp_path)
        assert rec.get("failed_at") is None
        assert "last_error" not in rec
        assert reconciles == ["reconciled"]
        assert app._aida_waking_greeting is True
        assert not any("already open" in text.lower() for text, _ in notices)


@pytest.mark.asyncio
async def test_tui_boot_after_setup_preserves_temporary_and_explicit_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})

    reloaded: list[str] = []

    for is_temp, is_explicit in ((True, False), (False, True)):
        base_factory = lambda: _factory(FakeSession())  # noqa: E731
        app = OperatorApp(
            base_factory,
            resume_factory=lambda _sid: _factory(FakeSession()),
            start_temporary=is_temp,
            explicit_target=is_explicit,
        )

        async def _fake_reload(tag: str = f"{is_temp}:{is_explicit}") -> None:
            reloaded.append(tag)

        monkeypatch.setattr(app, "_reload_session", _fake_reload)
        await app._boot_after_setup()
        assert app._session_factory is base_factory
        assert app._aida_first_run_outcome is None

    assert len(reloaded) == 2


@pytest.mark.asyncio
async def test_tui_waking_and_not_chat_splash_strings_fit_74_cells_and_no_duplicate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.cells import cell_len

    from local_operator.i18n.keys import tui_app as tui_keys
    from local_operator.i18n.text import tr
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    t = tr("tui.app")
    splash_samples = [
        t(tui_keys.aida_waking_splash(name="Aida")),
        t(tui_keys.aida_waking_paused(name="Aida")),
        t(tui_keys.aida_waking_retry(name="Aida")),
        t(tui_keys.aida_waking_no_provider(name="Aida")),
    ]
    for hosting in ("elevenlabs", "typesafe", "fal", "cartesia"):
        for origin in ("--hosting", "the environment", "the agent"):
            splash_samples.append(t(tui_keys.setup_not_chat_source(hosting=hosting, origin=origin)))
    for sample in splash_samples:
        assert cell_len(sample) <= 74, f"Exceeded 74 cells ({cell_len(sample)}): {sample!r}"

    # Verify _poll_aida_waking_state emits {reason} ONCE in transcript and keeps
    # the splash concise with a state-carrying toast headline (not bare "Aida").
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    ConfigManager(config_dir=tmp_path).update_config({"hosting": "test", "model_name": "mock"})
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    onboarding.request_greeting(tmp_path, surface=onboarding.SURFACE_TUI)
    onboarding.record_greeting_failure(tmp_path, reason="HTTP 401 invalid API key")

    app = OperatorApp(
        lambda: _factory(FakeSession()),
        resume_factory=lambda _sid: _factory(FakeSession()),
    )
    sys_notices: list[tuple[str, str]] = []
    splash_calls: list[tuple[str, str, str | None]] = []

    monkeypatch.setattr(
        app,
        "_system_notice",
        lambda text, kind="info": sys_notices.append((text, kind)),
    )
    monkeypatch.setattr(
        app,
        "_announce_on_splash",
        lambda text, kind, *, headline=None: splash_calls.append((text, kind, headline)),
    )
    monkeypatch.setattr(app, "_dismiss_working_block", lambda: None)
    app._aida_waking_greeting = True
    app._poll_aida_waking_state()

    assert len(sys_notices) == 1
    assert "HTTP 401 invalid API key" in sys_notices[0][0]
    assert len(splash_calls) == 1
    splash_text, splash_kind, splash_headline = splash_calls[0]
    assert splash_kind == "warning"
    assert cell_len(splash_text) <= 74
    assert "HTTP 401 invalid API key" not in splash_text
    assert splash_text != sys_notices[0][0]
    assert splash_headline == "Could not wake Aida"
