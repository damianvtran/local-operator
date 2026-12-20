"""Settings-funnel consent for first-time Keenable activation (PR #4832, round 3).

A change that FIRST turns Keenable on is decided inside the config write lock,
against the state about to be committed, and is refused (nothing stored) unless
the operator's explicit yes rides with it. That yes is a token bound to the
operation, the normalized proposed value and the provider/exclusion state the
operator was shown (`keenable_confirmation`), re-checked inside the lock, so a
yes for one state cannot save another. The agent `setting` tool never carries it.
"""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from local_operator import settings_control, settings_io
from local_operator.config import ConfigManager
from local_operator.web_search.models import SearchProviderId
from local_operator.web_search.providers import KEENABLE_SELECTION_NOTICE
from local_operator.web_search.service import (
    WebSearchService,
    load_search_settings,
    save_search_settings,
)

PROVIDERS = "web_search.providers"
EXCLUDED = "web_search.excluded_providers"


def _stored(manager: ConfigManager) -> dict[str, Any]:
    fresh = ConfigManager(manager.config_dir).get_config().values
    web = fresh.get("web_search")
    return dict(web) if isinstance(web, dict) else {}


def _token(manager: ConfigManager, key: str, value: Any = None, *, resetting: bool = False) -> str:
    """The confirmation an operator surface would hold after being shown the notice."""
    request = settings_io.keenable_activation_request(
        manager.get_config().values, settings_io.BY_KEY[key], value=value, resetting=resetting
    )
    assert request is not None, "the change was expected to activate Keenable"
    return request.token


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
    settings_io.write_setting(
        manager,
        setting,
        ["duckduckgo", "keenable"],
        keenable_confirmation=_token(manager, PROVIDERS, ["duckduckgo", "keenable"]),
    )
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
        manager,
        settings_io.BY_KEY[PROVIDERS],
        ["duckduckgo", "keenable"],
        keenable_confirmation=_token(manager, PROVIDERS, ["duckduckgo", "keenable"]),
    )
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out


def test_clearing_a_keenable_exclusion_is_a_first_activation(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    setting = settings_io.BY_KEY[EXCLUDED]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.write_setting(manager, setting, [])
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
    settings_io.write_setting(
        manager, setting, [], keenable_confirmation=_token(manager, EXCLUDED, [])
    )
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


def test_reset_of_exclusions_is_gated_and_leaves_the_value_in_place(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    setting = settings_io.BY_KEY[EXCLUDED]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.reset_setting(manager, setting)
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
    settings_io.reset_setting(
        manager,
        setting,
        keenable_confirmation=_token(manager, EXCLUDED, resetting=True),
    )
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

    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(caller, providers, wanted)
    stored = load_search_settings(ConfigManager(tmp_path))
    assert stored.providers == ["duckduckgo"]
    assert stored.excluded_providers == ["brave"]  # the sibling's change survived

    # The refusal carries the token for THIS fresh state; the yes is given for it.
    settings_io.write_setting(caller, providers, wanted, keenable_confirmation=refused.value.token)
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


def test_a_confirmed_prediction_that_is_no_longer_an_activation_still_saves(tmp_path) -> None:
    seed = ConfigManager(tmp_path)
    _seed(seed, providers=["duckduckgo"], excluded=[])
    caller = ConfigManager(tmp_path)
    # The operator confirmed against this snapshot, where the activation was real.
    token = _token(caller, PROVIDERS, ["duckduckgo", "keenable"])
    sibling = ConfigManager(tmp_path)
    settings_io.write_setting(sibling, settings_io.BY_KEY[EXCLUDED], ["keenable"])
    settings_io.write_setting(
        caller,
        settings_io.BY_KEY[PROVIDERS],
        ["duckduckgo", "keenable"],
        keenable_confirmation=token,
    )
    stored = load_search_settings(ConfigManager(tmp_path))
    assert "keenable" in stored.providers and "keenable" in stored.excluded_providers


# -- the confirmation is bound to the operation, value and state ---------------


def test_a_bare_true_or_a_made_up_token_is_not_a_confirmation(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    for bogus in ("true", "1", "yes", "0" * 64, "not-a-token"):
        with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
            settings_io.write_setting(
                manager, setting, ["duckduckgo", "keenable"], keenable_confirmation=bogus
            )
        assert refused.value.stale is True
        assert refused.value.token  # the token that WOULD confirm this exact change
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


@pytest.mark.parametrize("malformed", ["not-a-token", "jà-oui-é", "\u202e", "x" * 5000])
def test_a_malformed_confirmation_is_a_stale_refusal_not_a_crash(tmp_path, malformed) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(
            manager, setting, ["duckduckgo", "keenable"], keenable_confirmation=malformed
        )
    assert refused.value.stale is True
    assert refused.value.token
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_the_first_refusal_is_not_stale_and_carries_the_token_that_confirms(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    wanted = ["duckduckgo", "keenable"]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(manager, setting, wanted)
    assert refused.value.stale is False
    assert refused.value.token == _token(manager, PROVIDERS, wanted)
    settings_io.write_setting(manager, setting, wanted, keenable_confirmation=refused.value.token)
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


def test_the_same_proposal_spelled_differently_is_the_same_confirmation(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    as_list = _token(manager, PROVIDERS, ["duckduckgo", "keenable"])
    as_text = _token(manager, PROVIDERS, "duckduckgo, keenable")
    assert as_list == as_text


def test_a_confirmation_for_another_value_cannot_save_this_one(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY[PROVIDERS]
    token = _token(manager, PROVIDERS, ["duckduckgo", "keenable"])
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(
            manager, setting, ["brave", "duckduckgo", "keenable"], keenable_confirmation=token
        )
    assert refused.value.stale is True
    assert refused.value.token != token
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_a_confirmation_for_one_operation_cannot_confirm_another(tmp_path) -> None:
    """An edit's yes cannot complete a reset of the same key, nor another key's edit."""
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    clearing = _token(manager, EXCLUDED, [])
    resetting = _token(manager, EXCLUDED, resetting=True)
    assert clearing != resetting
    excluded = settings_io.BY_KEY[EXCLUDED]
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.reset_setting(manager, excluded, keenable_confirmation=clearing)
    with pytest.raises(settings_io.KeenableActivationUnconfirmed):
        settings_io.write_setting(manager, excluded, [], keenable_confirmation=resetting)
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]


def test_state_that_changes_after_the_notice_was_shown_asks_again(tmp_path) -> None:
    """The operator saw the notice and said yes; THEN the provider list changed.

    The yes was for the earlier state, so the write is refused with a fresh token
    (stale) and stores nothing. Only a yes for the state now on disk saves."""
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo"], excluded=[])
    setting = settings_io.BY_KEY[PROVIDERS]
    wanted = ["duckduckgo", "keenable"]
    shown = _token(manager, PROVIDERS, wanted)  # the notice is on screen for this state

    # Another process changes the exclusions while the card is open. The change is
    # still an activation, so the notice applies, but not to the state that was shown.
    settings_io.write_setting(ConfigManager(tmp_path), settings_io.BY_KEY[EXCLUDED], ["brave"])

    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(manager, setting, wanted, keenable_confirmation=shown)
    assert refused.value.stale is True
    assert refused.value.token != shown
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers

    settings_io.write_setting(manager, setting, wanted, keenable_confirmation=refused.value.token)
    stored = load_search_settings(ConfigManager(tmp_path))
    assert "keenable" in stored.providers and stored.excluded_providers == ["brave"]


def test_a_provider_list_changed_after_the_notice_asks_again_for_a_reset(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    shown = _token(manager, EXCLUDED, resetting=True)
    settings_io.write_setting(
        ConfigManager(tmp_path), settings_io.BY_KEY[PROVIDERS], ["brave", "duckduckgo", "keenable"]
    )
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.reset_setting(
            manager, settings_io.BY_KEY[EXCLUDED], keenable_confirmation=shown
        )
    assert refused.value.stale is True
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]


def test_a_token_from_another_process_is_not_accepted(tmp_path, monkeypatch) -> None:
    """Tokens are keyed per process: a restart (or a forged digest) re-asks."""
    manager = ConfigManager(tmp_path)
    token = _token(manager, PROVIDERS, ["duckduckgo", "keenable"])
    monkeypatch.setattr(settings_io, "_KEENABLE_CONFIRMATION_KEY", b"another process" * 2)
    with pytest.raises(settings_io.KeenableActivationUnconfirmed) as refused:
        settings_io.write_setting(
            manager,
            settings_io.BY_KEY[PROVIDERS],
            ["duckduckgo", "keenable"],
            keenable_confirmation=token,
        )
    assert refused.value.stale is True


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


def _keenable_eligible(tmp_path) -> bool:
    # Check the chain a new search would use, without dispatching a query.
    settings = load_search_settings(ConfigManager(tmp_path))
    return "keenable" in WebSearchService(settings, tmp_path).candidates()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["patch", "agent"])
@pytest.mark.parametrize(
    "stored, needs_consent",
    [
        pytest.param(
            {"providers": ["duckduckgo"], "excluded_providers": ["keenable "]},
            True,
            id="padded-exclusion",
        ),
        pytest.param({"providers": "duckduckgo,keenable"}, True, id="scalar-order"),
        pytest.param({"providers": ["duckduckgo", "keenable "]}, True, id="padded-order"),
        pytest.param(
            {"providers": ["duckduckgo"], "excluded_providers": "keenable"},
            True,
            id="scalar-exclusion",
        ),
        pytest.param(
            {"providers": ["duckduckgo"], "excluded_providers": ["keenable"]},
            False,
            id="exact-exclusion",
        ),
    ],
)
async def test_stored_yaml_repair_requires_consent_only_on_activation(
    tmp_path, monkeypatch, surface, stored, needs_consent
) -> None:
    from local_operator.tools import builtin

    manager = ConfigManager(tmp_path)
    manager.set_config_value("web_search", stored)
    before = manager.config_file.read_bytes()
    assert not _keenable_eligible(tmp_path)
    wanted = ["duckduckgo", "keenable"]
    if surface == "agent":
        monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
        result = await builtin.execute_setting(
            "call-1", {"op": "set", "key": PROVIDERS, "value": wanted}
        )
        assert result.is_error is needs_consent
        if needs_consent:
            assert result.details == {
                "key": PROVIDERS,
                "code": settings_io.KEENABLE_CONFIRMATION_CODE,
            }
    else:
        ui, _ = await _client(tmp_path, monkeypatch)
        async with ui:
            response = await ui.patch(f"/v1/settings/{PROVIDERS}", json={"value": wanted})
            assert response.status_code == (409 if needs_consent else 200), response.text
            if needs_consent:
                detail = response.json()["detail"]
                assert detail["code"] == settings_io.KEENABLE_CONFIRMATION_CODE
                assert detail["text"] == KEENABLE_SELECTION_NOTICE
    assert not _keenable_eligible(tmp_path)
    if needs_consent:
        assert manager.config_file.read_bytes() == before
    else:
        saved = _stored(manager)
        assert saved["providers"] == wanted
        assert saved["excluded_providers"] == ["keenable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["api", "agent"])
@pytest.mark.parametrize(
    "listed, excluded, key, value, needs_consent",
    [
        pytest.param(False, False, PROVIDERS, ["duckduckgo", "keenable"], True, id="list"),
        pytest.param(True, True, EXCLUDED, "", True, id="reset-exclusion"),
        pytest.param(True, True, EXCLUDED, ["brave"], True, id="edit-exclusion"),
        pytest.param(False, True, PROVIDERS, ["duckduckgo", "keenable"], False, id="excluded"),
        pytest.param(False, True, EXCLUDED, "", False, id="unlisted"),
        pytest.param(True, False, PROVIDERS, ["duckduckgo"], False, id="withdraw"),
    ],
)
async def test_invalid_strategy_cannot_hide_an_opt_in_until_repaired(
    tmp_path, monkeypatch, surface, listed, excluded, key, value, needs_consent
) -> None:
    from local_operator.tools import builtin

    manager = ConfigManager(tmp_path)
    manager.set_config_value(
        "web_search",
        {
            "strategy": "unrecognized",
            "providers": ["duckduckgo", "keenable"] if listed else ["duckduckgo"],
            "excluded_providers": ["keenable"] if excluded else [],
        },
    )
    assert not _keenable_eligible(tmp_path)
    before = manager.config_file.read_bytes()
    # Repair the unrelated field through the same surface. A refused edit must
    # not leave a dormant opt-in that takes effect on this second write.
    if surface == "api":
        ui, _ = await _client(tmp_path, monkeypatch)
        async with ui:
            path = f"/v1/settings/{key}"
            if value == "":
                edit = await ui.post(f"{path}/reset")
            else:
                edit = await ui.patch(path, json={"value": value})
            after_edit = manager.config_file.read_bytes()
            repair = await ui.patch("/v1/settings/web_search.strategy", json={"value": "ordered"})
            assert repair.status_code == 200, repair.text
            assert edit.status_code == (409 if needs_consent else 200), edit.text
            if needs_consent:
                assert edit.json()["detail"]["code"] == settings_io.KEENABLE_CONFIRMATION_CODE
    else:
        monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
        result = await builtin.execute_setting("edit", {"op": "set", "key": key, "value": value})
        after_edit = manager.config_file.read_bytes()
        repaired = await builtin.execute_setting(
            "repair", {"op": "set", "key": "web_search.strategy", "value": "ordered"}
        )
        assert not repaired.is_error
        assert result.is_error is needs_consent
        if needs_consent:
            assert result.details == {"key": key, "code": settings_io.KEENABLE_CONFIRMATION_CODE}
    assert (after_edit == before) is needs_consent
    assert load_search_settings(ConfigManager(tmp_path)).strategy == "ordered"
    assert not _keenable_eligible(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["round_robin", "unrecognized"])
async def test_stored_yaml_repair_invalidates_confirmation_when_effective_exclusions_change(
    tmp_path, monkeypatch, strategy
) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    stored = {"strategy": strategy, "providers": ["duckduckgo"]}
    manager.set_config_value("web_search", {**stored, "excluded_providers": ["brave "]})
    path = f"/v1/settings/{PROVIDERS}"
    wanted = ["duckduckgo", "keenable"]
    async with ui:
        first = await ui.patch(path, json={"value": wanted})
        assert first.status_code == 409, first.text
        shown = first.json()["detail"]["confirmation"]
        # Trimming the stored ID would conflate an ignored typo and a real exclusion.
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []
        ConfigManager(tmp_path).set_config_value(
            "web_search", {**stored, "excluded_providers": ["brave"]}
        )
        before = manager.config_file.read_bytes()
        stale = await ui.patch(path, json={"value": wanted, "keenable_confirmation": shown})
        assert stale.status_code == 409, stale.text
        detail = stale.json()["detail"]
        assert detail["stale"] is True
        assert detail["confirmation"] != shown
        assert manager.config_file.read_bytes() == before
        assert not _keenable_eligible(tmp_path)
        confirmed = await ui.patch(
            path, json={"value": wanted, "keenable_confirmation": detail["confirmation"]}
        )
        assert confirmed.status_code == 200, confirmed.text
        if strategy == "unrecognized":
            assert not _keenable_eligible(tmp_path)
            repair = await ui.patch("/v1/settings/web_search.strategy", json={"value": "ordered"})
            assert repair.status_code == 200, repair.text
        assert _keenable_eligible(tmp_path)
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["brave"]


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
        assert detail["stale"] is False
        assert detail["dialog"] == {
            "title": "Turn on Keenable web search?",
            "confirm_label": "Turn on Keenable",
            "cancel_label": "Cancel",
            "cancelled": "Cancelled. No settings were changed.",
        }
        token = detail["confirmation"]
        assert token
        # Cancel = the client simply does not retry. Nothing was saved.
        assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers

        confirmed = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["duckduckgo", "keenable"], "keenable_confirmation": token},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert "notice" not in confirmed.json()["result"]
        assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers

        again = await ui.patch(
            f"/v1/settings/{PROVIDERS}", json={"value": ["duckduckgo", "keenable"]}
        )
        assert again.status_code == 200, again.text


@pytest.mark.asyncio
async def test_the_old_boolean_flag_is_not_a_confirmation(tmp_path, monkeypatch) -> None:
    ui, _manager = await _client(tmp_path, monkeypatch)
    async with ui:
        refused = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["duckduckgo", "keenable"], "confirm_keenable": True},
        )
        assert refused.status_code == 422, refused.text  # unknown field, extra=forbid
        wrong_type = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["duckduckgo", "keenable"], "keenable_confirmation": True},
        )
        assert wrong_type.status_code == 422, wrong_type.text
        assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


@pytest.mark.asyncio
async def test_a_confirmation_for_another_value_gets_a_fresh_notice_not_a_save(
    tmp_path, monkeypatch
) -> None:
    ui, _manager = await _client(tmp_path, monkeypatch)
    async with ui:
        first = await ui.patch(
            f"/v1/settings/{PROVIDERS}", json={"value": ["duckduckgo", "keenable"]}
        )
        token = first.json()["detail"]["confirmation"]
        other = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["brave", "duckduckgo", "keenable"], "keenable_confirmation": token},
        )
        assert other.status_code == 409, other.text
        detail = other.json()["detail"]
        assert detail["stale"] is True
        assert detail["text"] == KEENABLE_SELECTION_NOTICE
        assert detail["confirmation"] != token
        assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


@pytest.mark.asyncio
async def test_state_changed_after_the_notice_brings_the_notice_back_instead_of_saving(
    tmp_path, monkeypatch
) -> None:
    """Desktop showed the notice (409), the operator confirmed, but the stored state
    moved in between: the stale confirmation must re-show the notice, not save."""
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo"], excluded=[])
    async with ui:
        asked = await ui.patch(
            f"/v1/settings/{PROVIDERS}", json={"value": ["duckduckgo", "keenable"]}
        )
        token = asked.json()["detail"]["confirmation"]
        settings_io.write_setting(ConfigManager(tmp_path), settings_io.BY_KEY[EXCLUDED], ["brave"])
        stale = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={"value": ["duckduckgo", "keenable"], "keenable_confirmation": token},
        )
        assert stale.status_code == 409, stale.text
        detail = stale.json()["detail"]
        assert detail["stale"] is True and detail["confirmation"] != token
        assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers

        # Confirming the notice that was just re-shown completes the ORIGINAL edit.
        done = await ui.patch(
            f"/v1/settings/{PROVIDERS}",
            json={
                "value": ["duckduckgo", "keenable"],
                "keenable_confirmation": detail["confirmation"],
            },
        )
        assert done.status_code == 200, done.text
        stored = load_search_settings(ConfigManager(tmp_path))
        assert "keenable" in stored.providers and stored.excluded_providers == ["brave"]


@pytest.mark.asyncio
async def test_reset_asks_for_confirmation_before_saving(tmp_path, monkeypatch) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    path = f"/v1/settings/{EXCLUDED}/reset"
    async with ui:
        asked = await ui.post(path)
        assert asked.status_code == 409, asked.text
        detail = asked.json()["detail"]
        assert detail["code"] == "keenable_activation_requires_confirmation"
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]

        confirmed = await ui.post(path, json={"keenable_confirmation": detail["confirmation"]})
        assert confirmed.status_code == 200, confirmed.text
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


@pytest.mark.asyncio
async def test_a_reset_confirmation_cannot_complete_an_edit_or_survive_a_state_change(
    tmp_path, monkeypatch
) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    async with ui:
        reset_token = (await ui.post(f"/v1/settings/{EXCLUDED}/reset")).json()["detail"][
            "confirmation"
        ]
        # The same token on an edit of the same key is a different operation.
        edit = await ui.patch(
            f"/v1/settings/{EXCLUDED}", json={"value": [], "keenable_confirmation": reset_token}
        )
        assert edit.status_code == 409, edit.text
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]

        settings_io.write_setting(
            ConfigManager(tmp_path),
            settings_io.BY_KEY[PROVIDERS],
            ["brave", "duckduckgo", "keenable"],
        )
        stale = await ui.post(
            f"/v1/settings/{EXCLUDED}/reset", json={"keenable_confirmation": reset_token}
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["stale"] is True
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]


@pytest.mark.asyncio
async def test_an_empty_patch_that_would_activate_needs_confirmation(tmp_path, monkeypatch) -> None:
    ui, manager = await _client(tmp_path, monkeypatch)
    _seed(manager, providers=["duckduckgo", "keenable"], excluded=["keenable"])
    async with ui:
        asked = await ui.patch(f"/v1/settings/{EXCLUDED}", json={"value": ""})
        assert asked.status_code == 409, asked.text
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
        confirmed = await ui.patch(
            f"/v1/settings/{EXCLUDED}",
            json={"value": "", "keenable_confirmation": asked.json()["detail"]["confirmation"]},
        )
        assert confirmed.status_code == 200, confirmed.text


# -- `lop config edit` ---------------------------------------------------------


def _config_edit(tmp_path, monkeypatch, value: str, *, answers: list[str] | None, tty: bool = True):
    """Run `lop config edit web_search.providers <value>` with scripted answers."""
    import argparse

    from local_operator import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: tty, raising=False)
    prompts: list[str] = []
    scripted = iter(answers or [])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(scripted)

    monkeypatch.setattr("builtins.input", fake_input)
    args = argparse.Namespace(key=PROVIDERS, value=value)
    return cli.config_edit_command(args), prompts


def test_config_edit_shows_the_notice_then_stores_only_after_a_yes(
    tmp_path, monkeypatch, capsys
) -> None:
    status, prompts = _config_edit(tmp_path, monkeypatch, "duckduckgo,keenable", answers=["y"])
    assert status == 0
    assert KEENABLE_SELECTION_NOTICE in capsys.readouterr().out
    assert len(prompts) == 1  # the notice was followed by an explicit question
    assert "keenable" in load_search_settings(ConfigManager(tmp_path)).providers


@pytest.mark.parametrize("answer", ["", "n", "no", "anything else"])
def test_config_edit_stores_nothing_without_a_yes(tmp_path, monkeypatch, capsys, answer) -> None:
    status, _prompts = _config_edit(tmp_path, monkeypatch, "duckduckgo,keenable", answers=[answer])
    assert status == 1
    out = capsys.readouterr().out
    assert KEENABLE_SELECTION_NOTICE in out
    assert "Cancelled. No settings were changed." in out
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_config_edit_without_a_terminal_cannot_confirm_and_stores_nothing(
    tmp_path, monkeypatch, capsys
) -> None:
    """Printing the notice is not consent: with no one to answer, nothing is saved."""
    status, prompts = _config_edit(
        tmp_path, monkeypatch, "duckduckgo,keenable", answers=None, tty=False
    )
    assert status == 1
    assert prompts == []
    assert KEENABLE_SELECTION_NOTICE in capsys.readouterr().out
    assert "keenable" not in load_search_settings(ConfigManager(tmp_path)).providers


def test_config_edit_does_not_ask_when_nothing_activates(tmp_path, monkeypatch, capsys) -> None:
    status, prompts = _config_edit(tmp_path, monkeypatch, "brave,duckduckgo", answers=None)
    assert status == 0 and prompts == []
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out
    assert load_search_settings(ConfigManager(tmp_path)).providers == ["brave", "duckduckgo"]


def test_config_edit_asks_again_when_state_changes_after_the_notice(
    tmp_path, monkeypatch, capsys
) -> None:
    """The operator is looking at the notice; another process changes the state; their
    'y' was for the earlier state, so the command shows the notice again and asks again."""
    _seed(ConfigManager(tmp_path), providers=["duckduckgo"], excluded=[])
    changed: list[int] = []

    import argparse

    from local_operator import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    answers = iter(["y", "n"])
    prompts: list[str] = []

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        if not changed:  # while the first notice is on screen
            changed.append(1)
            settings_io.write_setting(
                ConfigManager(tmp_path), settings_io.BY_KEY[EXCLUDED], ["brave"]
            )
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    status = cli.config_edit_command(argparse.Namespace(key=PROVIDERS, value="duckduckgo,keenable"))
    assert status == 1  # the second prompt was answered "n"
    assert len(prompts) == 2
    assert capsys.readouterr().out.count(KEENABLE_SELECTION_NOTICE) == 2
    stored = load_search_settings(ConfigManager(tmp_path))
    assert "keenable" not in stored.providers
    assert stored.excluded_providers == ["brave"]  # the other process's change survived


def test_config_edit_clear_that_would_activate_needs_its_own_yes(
    tmp_path, monkeypatch, capsys
) -> None:
    import argparse

    from local_operator import cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _seed(ConfigManager(tmp_path), providers=["duckduckgo", "keenable"], excluded=["keenable"])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    assert cli.config_edit_command(argparse.Namespace(key=EXCLUDED, value="")) == 1
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["keenable"]
    monkeypatch.setattr("builtins.input", lambda _prompt="": "yes")
    assert cli.config_edit_command(argparse.Namespace(key=EXCLUDED, value="")) == 0
    assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


# -- `lop search test` (the human boundary) ------------------------------------


def _search_test(monkeypatch, tmp_path, *, locale: str | None = None, as_json: bool = False):
    from local_operator.cli import build_cli_parser
    from local_operator.web_search.cli import search_command

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    if locale is not None:
        monkeypatch.setattr(
            "local_operator.i18n.resolve.resolve_language", lambda *_a, **_k: locale
        )
    argv = ["search", "test", "hello", "--provider", "keenable"]
    if as_json:
        argv.append("--json")
    args = build_cli_parser().parse_args(argv)
    return search_command(args)


def test_search_test_prints_the_catalogue_sentence_not_the_model_facing_text(
    tmp_path, monkeypatch, capsys
) -> None:
    assert _search_test(monkeypatch, tmp_path) == 1
    out = capsys.readouterr().out
    # The same whole-message catalogue entry the settings surfaces use ...
    assert out.strip() == (
        "'keenable' is opt-in only and is not in your search order. "
        "To use it, name it in `search order <providers...> keenable`."
    )
    # ... with none of the model-facing wrapper.
    assert "Search provider" not in out and "error:" not in out


def test_search_test_renders_the_refusal_in_the_resolved_language(
    tmp_path, monkeypatch, capsys
) -> None:
    seen: list[str | None] = []
    from local_operator.web_search import providers

    real = providers.provider_refusal

    def spy(provider_id, settings, config_dir, *, locale=None):
        seen.append(locale)
        return real(provider_id, settings, config_dir, locale=locale)

    monkeypatch.setattr(providers, "provider_refusal", spy)
    assert _search_test(monkeypatch, tmp_path, locale="fr") == 1
    # The human boundary asked the catalogue for the user's language ...
    assert seen == ["fr"]
    capsys.readouterr()


@pytest.mark.parametrize("locale", [None, "fr"])
def test_search_test_json_keeps_the_english_error_line_and_exit_status(
    tmp_path, monkeypatch, capsys, locale
) -> None:
    # Machine mode is not the human boundary: whatever the locale, `--json` prints the
    # model-facing English refusal behind the same `error:` prefix it always had and
    # exits 1, so scripts that match on it keep working.
    assert _search_test(monkeypatch, tmp_path, locale=locale, as_json=True) == 1
    out = capsys.readouterr().out.strip()
    assert out.startswith("error: Search provider 'keenable' is opt-in only")
    assert "n'est pas" not in out and "opt-in only" in out


def test_search_test_json_does_not_ask_the_catalogue_for_a_language(
    tmp_path, monkeypatch, capsys
) -> None:
    from local_operator.web_search import providers

    def boom(*_a, **_k):
        raise AssertionError("the --json path must not localize")

    monkeypatch.setattr(providers, "provider_refusal", boom)
    assert _search_test(monkeypatch, tmp_path, locale="fr", as_json=True) == 1
    capsys.readouterr()


@pytest.mark.asyncio
async def test_the_model_facing_refusal_stays_english_with_a_stable_code(tmp_path) -> None:
    from local_operator.web_search.providers import ProviderRefusedError

    service = WebSearchService(load_search_settings(ConfigManager(tmp_path)), tmp_path)
    with pytest.raises(ProviderRefusedError) as refused:
        await service.search("hello", forced_provider="keenable")
    assert refused.value.code == "provider_opt_in_required"
    assert str(refused.value).startswith("Search provider 'keenable' is opt-in only")
