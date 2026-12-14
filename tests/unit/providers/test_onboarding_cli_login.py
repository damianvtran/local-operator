"""Regression tests for CLI local login, pasted API key validation, and HostingNotChatError."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli
from local_operator.config import ConfigManager
from local_operator.providers import auth_cli, key_check
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import ProviderController
from local_operator.providers.login_defaults import is_unusable_hosting, plan_login_defaults
from local_operator.providers.oauth.callback_server import LoginCallbacks, LoginError


def test_is_unusable_hosting_treats_non_chat_providers_as_unusable() -> None:
    assert is_unusable_hosting("typesafe") is True
    assert is_unusable_hosting("elevenlabs") is True
    assert is_unusable_hosting("fal") is True
    assert is_unusable_hosting("radient") is False
    assert is_unusable_hosting("ollama") is False


def test_plan_login_defaults_surface_aware_cli_vs_tui() -> None:
    cli_plan = plan_login_defaults("typesafe", "", None, surface="cli")
    assert cli_plan.receipt is not None
    assert "lop login <provider>" in cli_plan.receipt
    assert "/model" not in cli_plan.receipt

    tui_plan = plan_login_defaults("typesafe", "", None, surface="tui")
    assert tui_plan.receipt is not None
    assert "/model" in tui_plan.receipt


def test_cli_preflight_reports_hosting_not_chat_with_actionable_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from local_operator.agents import AgentRegistry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "typesafe")
    args = argparse.Namespace(hosting=None, model=None, agent_name=None, agent_id=None)

    rc = cli._preflight_hosting_model(manager, AgentRegistry(tmp_path), None, args)
    assert rc == 1
    out = capsys.readouterr().err
    assert "typesafe" in out
    assert "not chat completions" in out.lower()
    assert "lop login radient" in out


def test_cli_run_login_handles_local_setup_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    called: list[str] = []

    async def fake_login(self: ProviderController, provider_id: str, **_kwargs: Any) -> str:
        called.append(provider_id)
        return "Configured Ollama (http://localhost:11434/v1, model llama3.2)."

    monkeypatch.setattr(ProviderController, "login", fake_login)
    store = AuthStore(tmp_path / "auth.db")
    try:
        rc = auth_cli.run_login("ollama", tmp_path, store)
    finally:
        store.close()
    assert rc == 0
    assert called == ["ollama"]
    out = capsys.readouterr().out
    assert "Configured Ollama" in out


@pytest.mark.asyncio
async def test_api_key_login_rejects_definitive_401_and_does_not_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    controller = ProviderController(
        store,
        tmp_path,
        login_callbacks=lambda _d: LoginCallbacks(on_manual_code_input=lambda: "sk-invalid"),
    )

    async def reject(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.KeyCheck(False, "OpenRouter rejected this API key.")

    monkeypatch.setattr(key_check, "check_api_key", reject)
    try:
        with pytest.raises(LoginError) as exc:
            await controller.login("openrouter")
        msg = str(exc.value)
        assert "OpenRouter rejected this API key." in msg
        assert "/login openrouter" in msg
        assert store.list_credentials("openrouter") == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_api_key_login_fails_open_with_warning_on_inconclusive_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    warnings: list[str] = []
    controller = ProviderController(
        store,
        tmp_path,
        login_callbacks=lambda _d: LoginCallbacks(
            on_manual_code_input=lambda: "sk-offline-valid",
            on_warning=warnings.append,
        ),
    )

    async def offline(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.KeyCheck(None, "Could not reach OpenRouter to verify this key.")

    monkeypatch.setattr(key_check, "check_api_key", offline)
    try:
        msg = await controller.login("openrouter")
        assert "openrouter" in msg.lower()
        creds = store.list_credentials("openrouter")
        assert len(creds) == 1
        assert creds[0].data["key"] == "sk-offline-valid"
        assert warnings == ["Could not reach OpenRouter to verify this key."]
    finally:
        store.close()
