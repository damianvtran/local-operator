"""``settings_control``: the unattributed settings seam (approval boundary).

The approval gate authorises a LOOSENING on ``source="local"`` — "a write the
operator made through the facade in the process holding the gate"
(``harness.approval.loosening_is_authorised``). The agent's ``setting`` tool
executes in processes that can hold a live gate (the embedded TUI,
``lop exec``), so an agent write must NOT mint that attribution. These tests
pin both halves of the seam: no in-process fan-out for the agent path, the file
converging for every other observer as a DISK change, and the facade's default
(the operator surfaces' attribution) left untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from local_operator import settings_control, settings_io
from local_operator.config import ConfigManager
from local_operator.config_watch import _reset_for_tests, process_watcher


@pytest.fixture(autouse=True)
def _fresh_registry():
    _reset_for_tests()
    yield
    _reset_for_tests()


def _row(key: str) -> Any:
    setting = settings_control.resolve(key)
    assert setting is not None, key
    return setting


@pytest.mark.asyncio
async def test_an_agent_write_is_unattributed_in_process(tmp_path: Path) -> None:
    """The tool's write must produce NO ``source="local"`` anywhere.

    A subscribed listener (the shape the gate's host reads) hears nothing
    synchronously; the file is updated; and the writer's OWN watcher sees the
    change on its next disk poll — attributed ``"disk"``, the classification
    under which a live gate may tighten and may never loosen.
    """
    watcher = process_watcher(tmp_path)
    watcher.start()
    seen: list[Any] = []
    watcher.subscribe(seen.append)
    try:
        manager = ConfigManager(tmp_path)
        settings_control.apply(manager, _row("language"), "en")

        assert seen == []  # no local attribution, synchronously or otherwise
        change = watcher.poll_now()
        assert change is not None
        assert change.source == "disk"
        assert change.changed_keys == {"language"}
    finally:
        await watcher.stop()


@pytest.mark.asyncio
async def test_the_facade_default_keeps_the_operator_attribution(tmp_path: Path) -> None:
    """The OTHER direction of the same pin: an operator surface's write still
    reaches listeners as ``"local"`` — the seam narrows the agent path only."""
    watcher = process_watcher(tmp_path)
    watcher.start()
    seen: list[Any] = []
    watcher.subscribe(seen.append)
    try:
        manager = ConfigManager(tmp_path)
        settings_io.write_setting(manager, _row("language"), "en")
        assert [change.source for change in seen] == ["local"]
        assert seen[0].changed_keys == {"language"}
    finally:
        await watcher.stop()


@pytest.mark.asyncio
async def test_model_setting_cannot_save_automatic_tool_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session_factory import saved_tool_approval_is_auto
    from local_operator.tools import builtin

    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    manager = ConfigManager(tmp_path)
    setting = _row("tool_approval_mode")
    assert settings_control.read(manager, setting) == "auto"
    refused = await builtin.execute_setting(
        "test-setting", {"op": "set", "key": setting.key, "value": "auto"}
    )
    assert refused.is_error
    assert "operator-only" in getattr(refused.content[0], "text", "")
    assert not (tmp_path / "config.yml").exists()
    assert not saved_tool_approval_is_auto(tmp_path)

    # The authenticated surface still has permission, and a model can tighten.
    settings_io.write_setting(manager, setting, "auto", notify=False)
    assert saved_tool_approval_is_auto(tmp_path)
    tightened = await builtin.execute_setting(
        "test-setting", {"op": "set", "key": setting.key, "value": "ask"}
    )
    assert not tightened.is_error
    assert not saved_tool_approval_is_auto(tmp_path)
    assert ConfigManager(tmp_path).get_config_value(setting.key) == "ask"


def test_cascade_keys_are_refused_and_the_file_is_untouched(tmp_path: Path) -> None:
    setting = _row("retry.fallbackChains")
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, _row("language"), "en")
    before = (tmp_path / "config.yml").read_bytes()
    with pytest.raises(ValueError) as refusal:
        settings_control.apply(manager, setting, {"default": ["zai/glm-5.3"]})
    assert "snapshot" in str(refusal.value) and "base" in str(refusal.value)
    assert (tmp_path / "config.yml").read_bytes() == before


def test_an_empty_value_clears_an_empty_unsets_row(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    settings_control.apply(manager, _row("hosting"), "example-host")
    settings_control.apply(manager, _row("hosting"), "")
    assert settings_io.is_default(manager, _row("hosting")) is True
    import yaml

    written = yaml.safe_load((tmp_path / "config.yml").read_text(encoding="utf-8"))
    assert "hosting" not in (written.get("values") or {})


def test_the_registry_refusal_passes_through_verbatim(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    setting = _row("language")
    with pytest.raises(ValueError) as refusal:
        settings_io.write_setting(manager, setting, "xx")
    with pytest.raises(ValueError) as via_seam:
        settings_control.apply(manager, setting, "xx")
    assert str(via_seam.value) == str(refusal.value)


def test_an_unreadable_file_is_refused_and_never_renamed(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, _row("language"), "en")
    broken = "values: [not, a, mapping\n"
    (tmp_path / "config.yml").write_text(broken, encoding="utf-8")
    with pytest.raises(settings_control.ConfigUnreadableError):
        settings_control.apply(manager, _row("language"), "en")
    assert list(tmp_path.glob("config.yml.bad.*")) == []
    assert (tmp_path / "config.yml").read_text(encoding="utf-8") == broken


# -- bash.heavy_jobs.scope: the agent may turn it on, never off (PR #5026 S-3) --


#: Every spelling the registry stores as off: the typed value, its numeric
#: forms, and each text form ``settings_io.coerce`` accepts, in any case and
#: with surrounding blanks.
_OFF_SPELLINGS = [False, 0, 0.0, "false", "False", "FALSE", "off", "OFF", "no", "No", "0", " off "]

#: The keys the agent may switch on but never off (PR #5026 S-3, S-3a):
#: ``bash.memory.enabled`` off removes the heavy-call scope too.
_ON_ONLY_KEYS = ["bash.heavy_jobs.scope", "bash.memory.enabled"]


@pytest.mark.parametrize("key", _ON_ONLY_KEYS)
@pytest.mark.parametrize("off", _OFF_SPELLINGS)
def test_the_agent_seam_refuses_turning_the_heavy_scope_off(
    tmp_path: Path, key: str, off: Any
) -> None:
    """Turning the kernel memory ceiling off is the operator's call, never the model's."""
    manager = ConfigManager(tmp_path)
    with pytest.raises(ValueError) as refusal:
        settings_control.apply(manager, _row(key), off)
    assert "operator setting" in str(refusal.value)
    assert f"lop config edit {key} false" in str(refusal.value)
    assert not (tmp_path / "config.yml").exists()


@pytest.mark.parametrize("key", _ON_ONLY_KEYS)
def test_the_agent_seam_still_turns_the_heavy_scope_on(tmp_path: Path, key: str) -> None:
    settings_control.apply(ConfigManager(tmp_path), _row(key), True)
    path = tuple(_row(key).path)
    assert ConfigManager(tmp_path).get_nested_value(path, None) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _ON_ONLY_KEYS)
async def test_the_setting_tool_refuses_off_and_allows_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    from local_operator.tools import builtin

    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    refused = await builtin.execute_setting("t", {"op": "set", "key": key, "value": False})
    assert refused.is_error
    assert "operator setting" in getattr(refused.content[0], "text", "")
    assert not (tmp_path / "config.yml").exists()
    allowed = await builtin.execute_setting("t", {"op": "set", "key": key, "value": True})
    assert not allowed.is_error
    assert ConfigManager(tmp_path).get_nested_value(tuple(_row(key).path), None) is True


@pytest.mark.parametrize("key", _ON_ONLY_KEYS)
def test_operator_surfaces_still_turn_the_heavy_scope_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """/settings (the registry funnel) and ``lop config edit`` are unchanged."""
    import argparse

    from local_operator import cli

    path = tuple(_row(key).path)
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, _row(key), False, notify=False)
    assert ConfigManager(tmp_path).get_nested_value(path, None) is False
    settings_io.write_setting(manager, _row(key), True, notify=False)
    monkeypatch.setattr(cli, "config_dir", lambda: tmp_path)
    code = cli.config_edit_command(argparse.Namespace(key=key, value="false"))
    assert code == 0
    assert ConfigManager(tmp_path).get_nested_value(path, None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _ON_ONLY_KEYS)
async def test_patch_v1_settings_still_turns_the_heavy_scope_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    import httpx
    from fastapi import FastAPI
    from fastapi.exceptions import RequestValidationError

    from local_operator.server.app import (
        desktop_validation_error,
        managed_desktop_boundary,
    )
    from local_operator.server.routes import settings as settings_route

    token = "synthetic-heavy-scope-desktop-token"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    app = FastAPI()
    app.include_router(settings_route.router)
    app.middleware("http")(managed_desktop_boundary)
    app.exception_handler(RequestValidationError)(desktop_validation_error)
    app.state.config_manager = ConfigManager(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        response = await client.patch(f"/v1/settings/{key}", json={"value": False})
    assert response.status_code == 200, response.text
    assert ConfigManager(tmp_path).get_nested_value(tuple(_row(key).path), None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    (
        "guard.work_safety.standing_policy_v1.merge_autonomous",
        "guard.work_safety.standing_policy_v1.deploy_autonomous",
        "guard.work_safety.standing_policy_v1.continue_in_scope",
    ),
)
async def test_model_setting_cannot_write_guard_work_safety_standing_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """S-25.2 (BLOCKER S-1): agent ``setting`` tool must never mutate standing policy."""

    from local_operator.tools import builtin

    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    manager = ConfigManager(tmp_path)
    setting = _row(key)
    assert key in settings_control.OPERATOR_ONLY
    refused = await builtin.execute_setting("test-s25-2", {"op": "set", "key": key, "value": "yes"})
    assert refused.is_error
    assert "operator-only" in getattr(refused.content[0], "text", "")
    assert not (tmp_path / "config.yml").exists()
    with pytest.raises(ValueError, match="operator-only"):
        settings_control.apply(manager, setting, "yes")
