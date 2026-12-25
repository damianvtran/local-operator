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
from local_operator.providers.login_defaults import (
    is_unusable_hosting,
    plan_login_defaults,
)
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
    from local_operator.providers.registry import get_provider_definition

    store = AuthStore(tmp_path / "auth.db")
    controller = ProviderController(
        store,
        tmp_path,
        login_callbacks=lambda _d: LoginCallbacks(on_manual_code_input=lambda: "sk-invalid"),
    )
    # `openrouter` is browser OAuth now; `openrouter-key` is its API-key paste
    # flavour (stored under `openrouter` via store_credentials_as).
    openrouter_key = get_provider_definition("openrouter-key")
    assert openrouter_key is not None

    async def reject(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.classify(openrouter_key, 401, "")

    monkeypatch.setattr(key_check, "check_api_key", reject)
    try:
        with pytest.raises(LoginError) as exc:
            await controller.login("openrouter-key")
        msg = str(exc.value)
        assert exc.value.has_cta is True
        assert "OpenRouter rejected this API key." in msg
        assert "Check it and try again" not in msg
        assert msg.count("/login openrouter-key") == 1
        assert store.list_credentials("openrouter") == []
    finally:
        store.close()


def test_cli_rejected_api_key_prints_single_cta_without_double_wrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from local_operator.providers.registry import get_provider_definition

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    anthropic = get_provider_definition("anthropic")
    assert anthropic is not None

    async def reject(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.classify(anthropic, 401, "")

    monkeypatch.setattr(key_check, "check_api_key", reject)
    monkeypatch.setattr(
        auth_cli,
        "_callbacks_interactive",
        lambda _d: LoginCallbacks(on_manual_code_input=lambda: "sk-ant-invalid"),
    )
    store = AuthStore(tmp_path / "auth.db")
    try:
        rc = auth_cli.run_login("anthropic-key", tmp_path, store)
        assert rc == 1
        assert store.list_credentials("anthropic") == []
    finally:
        store.close()
    out = capsys.readouterr().out
    assert "Anthropic rejected this API key." in out
    assert out.count("lop login anthropic-key") == 1
    assert "/login" not in out
    assert "Check it and try again" not in out
    assert "Verify your credentials or network" not in out


def test_cli_local_setup_failure_has_no_slash_login_and_single_retry_cta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import socket

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with socket.socket() as stopped:
        stopped.bind(("127.0.0.1", 0))
        endpoint = f"http://127.0.0.1:{stopped.getsockname()[1]}/v1"
        answers = iter([endpoint, ""])
        monkeypatch.setattr(
            auth_cli,
            "_callbacks_interactive",
            lambda _d: LoginCallbacks(on_setup_input=lambda *_a: next(answers)),
        )
        store = AuthStore(tmp_path / "auth.db")
        try:
            rc = auth_cli.run_login("ollama", tmp_path, store)
        finally:
            store.close()
    assert rc == 1
    out = capsys.readouterr().out
    assert "Cannot reach the server" in out
    assert "/login" not in out
    assert out.count("lop login ollama") == 1


@pytest.mark.asyncio
async def test_tui_rejected_api_key_and_local_setup_failure_have_single_retry_cta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.transcript import NoticeBlock
    from tests.unit.aida.test_aida_tui import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    class StubController:
        def __init__(self, exc: Exception, local_setup: bool) -> None:
            self._exc = exc
            self._local_setup = local_setup

        def provider(self, _pid: str) -> Any:
            return type(
                "Def",
                (),
                {
                    "id": _pid,
                    "name": _pid,
                    "local_setup": self._local_setup,
                    "login": object(),
                    "callback_port": None,
                },
            )()

        def set_login_callbacks(self, _cb: Any) -> None:
            return None

        async def login(self, _pid: str, **_kwargs: Any) -> str:
            raise self._exc

    # 1. Rejected pasted API key carrying has_cta=True must NOT be double-wrapped.
    api_err = LoginError(
        "Anthropic rejected this API key. Verify it on the Anthropic dashboard, "
        "then retry with /login anthropic-key.",
        has_cta=True,
    )
    app1 = OperatorApp(
        lambda: _factory(FakeSession()),
        provider_controller=StubController(api_err, local_setup=False),
    )
    async with app1.run_test(size=(100, 30)) as pilot:
        await app1._login_flow("anthropic-key")
        await pilot.pause()
        err_msgs = [b._text for b in app1.query(NoticeBlock) if b.notice_kind == "error"]
    assert len(err_msgs) == 1
    assert err_msgs[0].count("/login anthropic-key") == 1
    assert "verify your credentials or network" not in err_msgs[0].lower()

    # 2. Local setup failure wraps diagnosis cleanly with exactly ONE /login command.
    local_err = ValueError(
        "Cannot reach the server — start it and verify its URL and port (nothing changed)."
    )
    app2 = OperatorApp(
        lambda: _factory(FakeSession()),
        provider_controller=StubController(local_err, local_setup=True),
    )
    async with app2.run_test(size=(100, 30)) as pilot:
        await app2._login_flow("ollama")
        await pilot.pause()
        local_msgs = [b._text for b in app2.query(NoticeBlock) if b.notice_kind == "error"]
    assert len(local_msgs) == 1
    assert local_msgs[0].count("/login ollama") == 1
    assert "make sure the local server is running" not in local_msgs[0].lower()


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
        msg = await controller.login("openrouter-key")
        assert "openrouter" in msg.lower()
        creds = store.list_credentials("openrouter")
        assert len(creds) == 1
        assert creds[0].data["key"] == "sk-offline-valid"
        assert warnings == ["Could not reach OpenRouter to verify this key."]
    finally:
        store.close()
