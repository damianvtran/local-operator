"""Settings-funnel consent for first-time Keenable activation (PR #4832, round 3).

A change that FIRST turns Keenable on is decided inside the config write lock,
against the state about to be committed, and is refused (nothing stored) unless
the operator's explicit yes (`confirm_keenable`) rides with it. The agent
`setting` tool never carries that yes.
"""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from local_operator import settings_control, settings_io
from local_operator.config import ConfigManager
from local_operator.web_search.models import SearchProviderId
from local_operator.web_search.providers import KEENABLE_SELECTION_NOTICE
from local_operator.web_search.service import load_search_settings, save_search_settings

PROVIDERS = "web_search.providers"
EXCLUDED = "web_search.excluded_providers"


def _stored(manager: ConfigManager) -> dict[str, Any]:
    fresh = ConfigManager(manager.config_dir).get_config().values
    web = fresh.get("web_search")
    return dict(web) if isinstance(web, dict) else {}


def _seed(manager: ConfigManager, *, providers: list[str], excluded: list[str]) -> None:
    settings = load_search_settings(manager)
    settings.providers = cast("list[SearchProviderId]", list(providers))
    settings.excluded_providers = cast("list[SearchProviderId]", list(excluded))
    save_search_settings(manager, settings)


def test_the_notice_is_the_full_disclosure_with_the_way_to_turn_it_off() -> None:
    assert "logs it and the returned results" in KEENABLE_SELECTION_NOTICE
    assert "secrets or personal data" in KEENABLE_SELECTION_NOTICE
    assert "billed" in KEENABLE_SELECTION_NOTICE
    assert "`local-operator search disable keenable`" in KEENABLE_SELECTION_NOTICE
    assert "`/search disable keenable`" in KEENABLE_SELECTION_NOTICE


def test_an_unconfirmed_activating_write_is_refused_and_stores_nothing(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    before = _stored(manager)
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"])
    assert refused.value.notice == KEENABLE_SELECTION_NOTICE
    assert refused.value.code == settings_io.KEENABLE_CONFIRMATION_CODE
    assert _stored(manager) == before
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_a_confirmed_activating_write_is_stored(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"], confirm_keenable=True)
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


def test_a_non_activating_write_needs_no_confirmation(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY[PROVIDERS], ["brave", "duckduckgo"])
    assert load_search_settings(ConfigManager(tmp_path)).providers == ["brave", "duckduckgo"]


def test_a_write_is_quiet_when_keenable_is_already_active(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=[])
    settings_io.write_setting(
        manager, settings_io.BY_KEY[PROVIDERS], ["duckduckgo", "keenable", "brave"]
    )
    assert "brave" in load_search_settings(ConfigManager(tmp_path)).providers


def test_write_setting_prints_nothing(tmp_path, capsys) -> None:
    """Disclosure belongs to each interface, not to the shared writer."""
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(
        manager, settings_io.BY_KEY[PROVIDERS], ["duckduckgo", "keenable"], confirm_keenable=True
    )
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out


def test_clearing_a_keenable_exclusion_is_a_first_activation(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    setting = settings_io.BY_KEY[EXCLUDED]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.write_setting(manager, setting, [])
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
    settings_io.write_setting(manager, setting, [], confirm_keenable=True)
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


def test_reset_of_exclusions_is_gated_and_leaves_the_value_in_place(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    setting = settings_io.BY_KEY[EXCLUDED]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.reset_setting(manager, setting)
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
    settings_io.reset_setting(manager, setting, confirm_keenable=True)
    loaded = load_search_settings(ConfigManager(tmp_path))
    assert "keenable" in loaded.providers
    assert "keenable" not in loaded.excluded_providers


def test_a_sibling_change_after_the_prediction_needs_a_fresh_confirmation(tmp_path) -> None:
    """The caller predicted NO activation from its snapshot; a sibling setting changed
    on disk before the commit. The recheck under the lock sees the fresh state, so the
    write is refused instead of silently turning Keenable on."""
    seed = ConfigManager(tmp_path)
    _seed(seed, providers=["duckduckgo"], excluded=["keenable"])
    caller = ConfigManager(tmp_path)  # its snapshot: keenable excluded
    providers = settings_io.BY_KEY[PROVIDERS]
    wanted = ["duckduckgo", "keenable"]
    assert not settings_io.keenable_settings_would_activate(
        caller.get_config().values, providers, value=wanted
    )

    # A sibling process clears the exclusion after the caller predicted.
    sibling = ConfigManager(tmp_path)
    settings_io.write_setting(sibling, settings_io.BY_KEY[EXCLUDED], ["brave"])

    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.write_setting(caller, providers, wanted)
    stored = load_search_settings(ConfigManager(tmp_path))
    assert stored.providers == ["duckduckgo"]
    assert stored.excluded_providers == ["brave"]  # the sibling's change survived

    settings_io.write_setting(caller, providers, wanted, confirm_keenable=True)
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


def test_a_confirmed_prediction_that_is_no_longer_an_activation_still_saves(tmp_path) -> None:
    seed = ConfigManager(tmp_path)
    _seed(seed, providers=["duckduckgo"], excluded=[])
    caller = ConfigManager(tmp_path)
    sibling = ConfigManager(tmp_path)
    settings_io.write_setting(sibling, settings_io.BY_KEY[EXCLUDED], ["keenable"])
    settings_io.write_setting(
        caller, settings_io.BY_KEY[PROVIDERS], ["duckduckgo", "keenable"], confirm_keenable=True
    )
    stored = load_search_settings(ConfigManager(tmp_path))
    assert "keenable" in stored.providers and "keenable" in stored.excluded_providers


# -- the agent `setting` tool ------------------------------------------------


def test_apply_refuses_an_activating_write_and_stores_nothing(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    with pytest.raises(settings_control.KeenableActivationUnconfirmed):
        settings_control.apply(manager, settings_io.BY_KEY[PROVIDERS], ["duckduckgo", "keenable"])
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_apply_refuses_the_clear_that_would_activate(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    with pytest.raises(settings_control.KeenableActivationUnconfirmed):
        settings_control.apply(manager, settings_io.BY_KEY[EXCLUDED], "")
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]


def test_apply_keeps_non_activating_edits_working(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    settings_control.apply(manager, settings_io.BY_KEY[PROVIDERS], ["brave", "duckduckgo"])
    assert load_search_settings(ConfigManager(tmp_path)).providers == ["brave", "duckduckgo"]
    # Removing or excluding Keenable is never an activation.
    settings_control.apply(manager, settings_io.BY_KEY[EXCLUDED], ["keenable"])
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]


@pytest.mark.asyncio
async def test_the_setting_tool_refuses_in_english_with_a_stable_code(
    tmp_path, monkeypatch
) -> None:
    from local_operator.tools import builtin

    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    refused = await builtin.execute_setting(
        "call-1", {"op": "set", "key": PROVIDERS, "value": ["duckduckgo", "keenable"]}
    )
    assert refused.is_error is True
    assert refused.details == {"key": PROVIDERS, "code": settings_io.KEENABLE_CONFIRMATION_CODE}
    text = getattr(refused.content[0], "text", "")
    assert "Only the operator can opt in" in text
    assert KEENABLE_SELECTION_NOTICE not in text
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers

    reset = await builtin.execute_setting("call-2", {"op": "set", "key": EXCLUDED, "value": ""})
    assert not reset.is_error  # nothing excluded, so clearing activates nothing

    ok = await builtin.execute_setting(
        "call-3", {"op": "set", "key": PROVIDERS, "value": ["brave", "duckduckgo"]}
    )
    assert not ok.is_error
    assert "notice" not in json.loads(getattr(ok.content[0], "text", "{}"))


# -- Desktop: PATCH / reset --------------------------------------------------


async def _client(tmp_path, monkeypatch):
    import httpx
    from fastapi import FastAPI

    from local_operator.server.routes import settings as settings_routes

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-token")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[settings_routes.get_config_manager] = lambda: manager
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://ui.test",
        headers={"Authorization": "Bearer test-token"},
    )
    return client, manager


@pytest.mark.asyncio
async def test_patch_asks_for_confirmation_before_saving_and_cancel_changes_nothing(
    tmp_path, monkeypatch
) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    async with ui:
        asked = await ui.patch(
            f"/v1/settings/{PROVIDERS}", json={"value": ["duckduckgo", "keenable"]}
        )
        assert asked.status_code == 409, asked.text
        detail = asked.json()["detail"]
        assert detail["code"] == "keenable_activation_requires_confirmation"
        assert detail["text"] == KEENABLE_SELECTION_NOTICE
        # Cancel = the client simply does not retry. Nothing was saved.
        assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers

        confirmed = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["duckduckgo", "keenable"], "confirm_keenable": True},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert "notice" not in confirmed.json()["result"]
        assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers

        again = await ui.patch(
            f"/v1/settings/{PROVIDERS}", json={"value": ["duckduckgo", "keenable"]}
        )
        assert again.status_code == 200, again.text


@pytest.mark.asyncio
async def test_reset_asks_for_confirmation_before_saving(tmp_path, monkeypatch) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    path = f"/v1/settings/{EXCLUDED}/reset"
    async with ui:
        asked = await ui.post(path)
        assert asked.status_code == 409, asked.text
        assert asked.json()["detail"]["code"] == "keenable_activation_requires_confirmation"
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]

        confirmed = await ui.post(path, json={"confirm_keenable": True})
        assert confirmed.status_code == 200, confirmed.text
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


@pytest.mark.asyncio
async def test_an_empty_patch_that_would_activate_needs_confirmation(tmp_path, monkeypatch) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    async with ui:
        asked = await ui.patch(f"/v1/settings/{EXCLUDED}", json={"value": ""})
        assert asked.status_code == 409, asked.text
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
        confirmed = await ui.patch(
            f"/v1/settings/{EXCLUDED}", json={"value": "", "confirm_keenable": True}
        )
        assert confirmed.status_code == 200, confirmed.text


# -- `lop config edit` ---------------------------------------------------------


def test_config_edit_prints_the_notice_before_it_stores(tmp_path, monkeypatch, capsys) -> None:
    import argparse

    from local_operator import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    args = argparse.Namespace(key=PROVIDERS, value="duckduckgo,keenable")
    assert cli.config_edit_command(args) == 0
    out = capsys.readouterr().out
    assert out.index(KEENABLE_SELECTION_NOTICE) >= 0
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


def test_config_edit_refuses_when_a_sibling_makes_it_a_new_activation(
    tmp_path, monkeypatch, capsys
) -> None:
    """The command predicted no activation (keenable excluded), then the exclusion was
    cleared before the commit: the recheck under the lock refuses and stores nothing."""
    import argparse

    from local_operator import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _seed(ConfigManager(tmp_path), providers=["duckduckgo"], excluded=["keenable"])

    real_notice = settings_io.keenable_activation_notice
    calls: list[int] = []

    def predict_then_sibling_change(current, setting, **kwargs):
        notice = real_notice(current, setting, **kwargs)
        if not calls:  # the CLI's own prediction; later calls are the lock-time recheck
            calls.append(1)
            settings_io.write_setting(
                ConfigManager(tmp_path), settings_io.BY_KEY[EXCLUDED], ["brave"]
            )
        return notice

    monkeypatch.setattr(settings_io, "keenable_activation_notice", predict_then_sibling_change)
    args = argparse.Namespace(key=PROVIDERS, value="duckduckgo,keenable")
    assert cli.config_edit_command(args) == 1
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers
    captured = capsys.readouterr()
    assert KEENABLE_SELECTION_NOTICE in captured.err + captured.out
