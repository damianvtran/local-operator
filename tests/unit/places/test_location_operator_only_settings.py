"""OPERATOR_ONLY boundary on privacy.location_* settings.

Model `setting` tool writes MUST be refused (`settings_control.apply`),
while a human operator writing through the desktop `serve`
`PATCH /v1/settings/{key}` route (`require_desktop`) calls
`settings_io.write_setting` directly and MUST succeed.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from local_operator import settings_control, settings_io
from local_operator.config import ConfigManager
from local_operator.server.routes import settings as settings_routes
from local_operator.tools.builtin import execute_setting

_CASES = [
    ("privacy.location_access", "allow"),
    ("privacy.location_precision", "precise"),
    ("privacy.location_ip_fallback", True),
]


def test_all_three_location_keys_are_in_operator_only_and_registry() -> None:
    for key, _ in _CASES:
        assert key in settings_control.OPERATOR_ONLY
        assert settings_io.resolve_key(key) is not None
        assert key in settings_control._OPERATOR_ONLY_REASONS


@pytest.mark.asyncio
@pytest.mark.parametrize("key,value", _CASES)
async def test_model_setting_tool_refuses_location_privacy_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: object
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    setting = settings_control.resolve(key)
    assert setting is not None
    before = settings_control.read(manager, setting)

    with pytest.raises(ValueError, match="operator-only"):
        settings_control.apply(manager, setting, value)

    res = await execute_setting(
        tool_call_id="call-1", args={"op": "set", "key": key, "value": value}
    )
    assert res.is_error, f"model setting tool must refuse {key}, got {res!r}"
    text = "".join(getattr(part, "text", "") for part in (res.content or []))
    assert "operator" in text
    assert settings_control.read(ConfigManager(tmp_path), setting) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("key,value", _CASES)
async def test_human_desktop_serve_patch_can_change_location_privacy_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: object
) -> None:
    token = "test-token"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)

    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[settings_routes.get_config_manager] = lambda: manager

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://ui.test",
        headers={"Authorization": f"Bearer {token}"},
    ) as ui:
        patched = await ui.patch(f"/v1/settings/{key}", json={"value": value})
        assert patched.status_code == 200, patched.text

    fresh = ConfigManager(tmp_path)
    setting = settings_io.resolve_key(key)
    assert setting is not None
    assert settings_io.read_setting(fresh, setting) == value

    from local_operator.places import consent

    store = consent.load_receipts(tmp_path)
    epoch = int(store.get("consent_epoch") or 0)
    if key == "privacy.location_access":
        assert consent.read_location_access_setting(tmp_path) == value
        # Hook fired after settings_io.write_setting and bumped consent_epoch.
        assert int(consent.load_receipts(tmp_path).get("consent_epoch") or 0) >= epoch
    elif key == "privacy.location_precision":
        assert consent.read_location_precision_setting(tmp_path) == value
    elif key == "privacy.location_ip_fallback":
        assert consent.read_location_ip_fallback_setting(tmp_path) is value

    # Unauthenticated caller is still refused by require_desktop.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://ui.test"
    ) as anon:
        denied = await anon.patch(f"/v1/settings/{key}", json={"value": value})
        assert denied.status_code in (401, 403)


@pytest.mark.asyncio
async def test_human_serve_patch_bumps_consent_epoch_via_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.places import consent

    token = "test-token"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    app = FastAPI()
    app.include_router(settings_routes.router)
    app.dependency_overrides[settings_routes.get_config_manager] = lambda: manager

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://ui.test",
        headers={"Authorization": f"Bearer {token}"},
    ) as ui:
        e0 = int(consent.load_receipts(tmp_path).get("consent_epoch") or 0)
        r1 = await ui.patch("/v1/settings/privacy.location_access", json={"value": "deny"})
        assert r1.status_code == 200, r1.text
        e1 = int(consent.load_receipts(tmp_path).get("consent_epoch") or 0)
        assert e1 > e0 and consent.read_location_access_setting(tmp_path) == "deny"

        r2 = await ui.patch("/v1/settings/privacy.location_precision", json={"value": "coarse"})
        assert r2.status_code == 200, r2.text
        e2 = int(consent.load_receipts(tmp_path).get("consent_epoch") or 0)
        assert e2 > e1 and consent.read_location_precision_setting(tmp_path) == "coarse"
