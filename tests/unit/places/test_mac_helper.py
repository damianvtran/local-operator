"""`places/mac_helper.py` wrapper tests (never touch real macOS TCC prompts)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from local_operator.places import mac_helper


def _fake_helper(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "lop-location"
    p.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    os.chmod(p, 0o755)
    return p


def test_candidate_paths_include_bundled_lop_location_app() -> None:
    paths = mac_helper.candidate_helper_paths()
    assert any(str(p).endswith("macos/LOPLocation.app/Contents/MacOS/lop-location") for p in paths)


@pytest.mark.asyncio
async def test_authorization_status_reads_json_without_prompt(tmp_path: Path) -> None:
    helper = _fake_helper(
        tmp_path,
        'if [ "$1" = "--authorization-status-json" ]; then '
        'echo \'{"ok":true,"status":"denied","authorized":false}\'; exit 0; fi; exit 99',
    )
    out = await mac_helper.read_authorization_status_json(helper=helper)
    assert out == {"ok": True, "status": "denied", "authorized": False}


@pytest.mark.asyncio
async def test_capture_local_mac_fix_success_and_error_mapping(tmp_path: Path) -> None:
    ok_helper = _fake_helper(
        tmp_path,
        'if [ "$1" = "--capture-json" ]; then '
        'echo \'{"ok":true,"lat":43.65,"lng":-79.38,"accuracy_m":10.0}\'; exit 0; fi; exit 1',
    )
    got = await mac_helper.capture_local_mac_fix(precision="balanced", helper=ok_helper)
    assert got["ok"] is True and got["lat"] == 43.65

    err_helper = _fake_helper(
        tmp_path,
        'echo \'{"ok":false,"error":"os_permission_denied"}\'; exit 2',
    )
    with pytest.raises(mac_helper.MacLocationError) as caught:
        await mac_helper.capture_local_mac_fix(helper=err_helper)
    assert caught.value.code == "os_permission_denied"


def test_find_location_helper_honours_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = _fake_helper(tmp_path, 'echo \'{"ok":true}\'')
    monkeypatch.setenv("LOP_LOCATION_HELPER", str(helper))
    assert mac_helper.find_location_helper() == helper
