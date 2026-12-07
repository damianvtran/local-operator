"""Settings-funnel disclosure for first-time Keenable activation (PR #4832)."""

from __future__ import annotations

from typing import Any

import pytest

from local_operator import settings_control, settings_io
from local_operator.config import ConfigManager
from local_operator.web_search.providers import KEENABLE_SELECTION_NOTICE
from local_operator.web_search.service import load_search_settings, save_search_settings


def test_write_setting_does_not_print_the_notice(tmp_path, capsys) -> None:
    """Disclosure belongs to each interface, not to the shared writer."""
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY["web_search.providers"]
    current = manager.get_config().values
    assert settings_io.keenable_settings_would_activate(
        current, setting, value=["duckduckgo", "keenable"]
    )
    assert settings_io.keenable_activation_notice(
        current, setting, value=["duckduckgo", "keenable"]
    ) == KEENABLE_SELECTION_NOTICE
    settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"])
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out
    settings = load_search_settings(manager)
    assert "keenable" in settings.providers


def test_write_setting_is_quiet_when_keenable_is_already_active(tmp_path, capsys) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    save_search_settings(manager, settings)
    setting = settings_io.BY_KEY["web_search.providers"]
    current = manager.get_config().values
    assert not settings_io.keenable_settings_would_activate(
        current, setting, value=["duckduckgo", "keenable"]
    )
    settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"])
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out


def test_clearing_a_keenable_exclusion_is_a_first_activation(tmp_path, capsys) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    settings.excluded_providers = ["keenable"]
    save_search_settings(manager, settings)
    capsys.readouterr()
    setting = settings_io.BY_KEY["web_search.excluded_providers"]
    current = manager.get_config().values
    assert settings_io.keenable_settings_would_activate(current, setting, value=[])
    settings_io.write_setting(manager, setting, [])
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out


def test_reset_of_excluded_providers_is_a_first_activation(tmp_path) -> None:
    """empty_unsets reset of exclusions can activate a listed Keenable."""
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    settings.excluded_providers = ["keenable"]
    save_search_settings(manager, settings)
    setting = settings_io.BY_KEY["web_search.excluded_providers"]
    current = manager.get_config().values
    assert settings_io.keenable_settings_would_activate(current, setting, resetting=True)
    assert (
        settings_io.keenable_activation_notice(current, setting, resetting=True)
        == KEENABLE_SELECTION_NOTICE
    )
    settings_io.reset_setting(manager, setting)
    loaded = load_search_settings(manager)
    assert "keenable" in loaded.providers
    assert "keenable" not in loaded.excluded_providers


def test_apply_returns_the_notice_on_first_activation_and_not_again(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY["web_search.providers"]
    notice = settings_control.apply(manager, setting, ["duckduckgo", "keenable"])
    assert notice == KEENABLE_SELECTION_NOTICE
    again = settings_control.apply(manager, setting, ["duckduckgo", "keenable"])
    assert again is None


def test_apply_reset_of_exclusions_returns_the_notice(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    settings.excluded_providers = ["keenable"]
    save_search_settings(manager, settings)
    setting = settings_io.BY_KEY["web_search.excluded_providers"]
    notice = settings_control.apply(manager, setting, "")
    assert notice == KEENABLE_SELECTION_NOTICE
    loaded = load_search_settings(manager)
    assert "keenable" not in loaded.excluded_providers


@pytest.mark.asyncio
async def test_patch_and_reset_attach_notice_on_first_activation(
    tmp_path, monkeypatch
) -> None:
    import httpx
    from fastapi import FastAPI

    from local_operator.server.routes import settings as settings_routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-token")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[settings_routes.get_config_manager] = lambda: manager
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://ui.test",
        headers={"Authorization": "Bearer test-token"},
    ) as ui:
        saved = await ui.patch(
            "/v1/settings/web_search.providers",
            json={"value": ["duckduckgo", "keenable"]},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["result"]["notice"] == KEENABLE_SELECTION_NOTICE
        again = await ui.patch(
            "/v1/settings/web_search.providers",
            json={"value": ["duckduckgo", "keenable"]},
        )
        assert again.status_code == 200, again.text
        assert again.json()["result"].get("notice", "") == ""

        excluded = settings_io.BY_KEY["web_search.excluded_providers"]
        settings_io.write_setting(manager, excluded, ["keenable"])
        reset = await ui.post("/v1/settings/web_search.excluded_providers/reset")
        assert reset.status_code == 200, reset.text
        assert reset.json()["result"]["notice"] == KEENABLE_SELECTION_NOTICE
