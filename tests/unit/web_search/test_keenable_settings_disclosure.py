"""Settings-funnel disclosure for first-time Keenable activation (PR #4832)."""

from __future__ import annotations

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.web_search.providers import KEENABLE_SELECTION_NOTICE
from local_operator.web_search.service import load_search_settings, save_search_settings


def test_write_setting_discloses_before_naming_keenable(tmp_path, capsys) -> None:
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY["web_search.providers"]
    settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"])
    out = capsys.readouterr().out
    assert KEENABLE_SELECTION_NOTICE in out
    settings = load_search_settings(manager)
    assert "keenable" in settings.providers


def test_write_setting_is_quiet_when_keenable_is_already_active(tmp_path, capsys) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    save_search_settings(manager, settings)
    setting = settings_io.BY_KEY["web_search.providers"]
    settings_io.write_setting(manager, setting, ["duckduckgo", "keenable"])
    assert KEENABLE_SELECTION_NOTICE not in capsys.readouterr().out


def test_write_setting_discloses_when_clearing_a_keenable_exclusion(tmp_path, capsys) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    settings.excluded_providers = ["keenable"]
    save_search_settings(manager, settings)
    capsys.readouterr()
    setting = settings_io.BY_KEY["web_search.excluded_providers"]
    settings_io.write_setting(manager, setting, [])
    assert KEENABLE_SELECTION_NOTICE in capsys.readouterr().out
