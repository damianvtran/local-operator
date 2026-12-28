"""Unit tests for Desktop API computer blocklist, apps, and permissions/guide routes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.computer_use import state as state_store
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from tests.computer_use.conftest import MockComputerHostServer


@pytest.fixture()
def isolated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


@pytest.fixture()
def mock_host(isolated_root: Path):
    server = MockComputerHostServer(isolated_root)
    try:
        yield server
    finally:
        server.close()


def _make_app(config_root: Path, *, control_key: str | None = None) -> FastAPI:
    app = FastAPI()
    app.state.config_dir = config_root
    if control_key is not None:
        app.state.computer_control_key = control_key
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)
    return app


def test_blocklist_routes_crud_v7_and_hard_denied_protection(
    isolated_root: Path,
) -> None:
    app = _make_app(isolated_root)
    with TestClient(app) as client:
        # 1. Removed legacy /approvals routes return 404
        assert client.get("/v1/desktop/computer/approvals").status_code == 404
        assert (
            client.post(
                "/v1/desktop/computer/approvals",
                json={"app_id": "com.example.Notes"},
            ).status_code
            == 404
        )

        # 2. Empty blocklist returns the companion's own non-overridable controls;
        # credential apps/OS security agents are the native engine's boundary,
        # not a Python name list.
        r_get0 = client.get("/v1/desktop/computer/blocklist")
        assert r_get0.status_code == 200
        res0 = r_get0.json()["result"]
        assert res0["blocked_apps"] == []
        assert res0["count"] == 0
        assert "com.local-operator.computer" in res0["hard_denied_apps"]
        assert "com.local-operator.computer.hotkey-helper" in res0["hard_denied_apps"]
        assert "com.local-operator.computer." in res0["hard_denied_prefixes"]
        for not_listed in (
            "com.1password.1password",
            "com.apple.securityagent",
            "com.apple.keychainaccess",
        ):
            assert not_listed not in res0["hard_denied_apps"]

        # 3. V7 voice authority -> HTTP 403 voice_policy_forbidden
        r_voice = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "com.example.Mail", "authority": "voice"},
        )
        assert r_voice.status_code == 403
        assert r_voice.json()["detail"]["code"] == "voice_policy_forbidden"

        # 4. Non-operator_ui authority -> HTTP 400 policy_denied
        r_cli = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "com.example.Mail", "authority": "operator_cli"},
        )
        assert r_cli.status_code == 400
        assert r_cli.json()["detail"]["code"] == "policy_denied"

        # 5. Control char in app_id -> HTTP 400 invalid_request
        r_bad = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "com.example.\x00bad"},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["detail"]["code"] == "invalid_request"

        # 6. Add app -> persisted & returned sorted
        r_add1 = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "Com.Example.Notes"},
        )
        assert r_add1.status_code == 200
        assert r_add1.json()["result"] == {
            "app_id": "com.example.notes",
            "blocked_apps": ["com.example.notes"],
            "count": 1,
        }

        r_add2 = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "com.example.Alpha"},
        )
        assert r_add2.status_code == 200
        assert r_add2.json()["result"]["blocked_apps"] == [
            "com.example.alpha",
            "com.example.notes",
        ]
        assert r_add2.json()["result"]["count"] == 2

        # 7. The companion's own controls cannot be added via POST OR removed via
        # DELETE (HTTP 403).
        for denied_app in (
            "com.local-operator.computer",
            "com.local-operator.computer.hotkey-helper",
            "local-operator-computer",
            "localoperatorcomputer",
        ):
            r_add_hard = client.post(
                "/v1/desktop/computer/blocklist",
                json={"app_id": denied_app},
            )
            assert r_add_hard.status_code == 403
            assert r_add_hard.json()["detail"]["code"] == "hard_denied_surface"

            r_hard = client.delete(f"/v1/desktop/computer/blocklist/{denied_app}")
            assert r_hard.status_code == 403
            assert r_hard.json()["detail"]["code"] == "hard_denied_surface"

        # 7a. Users can voluntarily block and unblock System Settings via the blocklist API
        r_block_sys = client.post(
            "/v1/desktop/computer/blocklist",
            json={"app_id": "com.apple.systempreferences"},
        )
        assert r_block_sys.status_code == 200
        assert "com.apple.systempreferences" in r_block_sys.json()["result"]["blocked_apps"]
        r_unblock_sys = client.delete("/v1/desktop/computer/blocklist/com.apple.systempreferences")
        assert r_unblock_sys.status_code == 200
        assert r_unblock_sys.json()["result"]["removed"] is True

        # 7b. DELETE enforces V7 voice 403 and non-operator_ui 400 parity with POST (MINOR-1)
        for voice_auth in ("voice", "voice_copilot"):
            r_del_voice = client.delete(
                f"/v1/desktop/computer/blocklist/com.example.Notes?authority={voice_auth}"
            )
            assert r_del_voice.status_code == 403
            assert r_del_voice.json()["detail"]["code"] == "voice_policy_forbidden"
        r_del_cli = client.delete(
            "/v1/desktop/computer/blocklist/com.example.Notes?authority=operator_cli"
        )
        assert r_del_cli.status_code == 400
        assert r_del_cli.json()["detail"]["code"] == "policy_denied"
        # Entry is still intact after refused DELETEs
        assert (
            "com.example.notes"
            in client.get("/v1/desktop/computer/blocklist").json()["result"]["blocked_apps"]
        )

        # 8. Remove blocked app -> removed=True, second remove -> removed=False
        r_del1 = client.delete("/v1/desktop/computer/blocklist/com.example.Notes")
        assert r_del1.status_code == 200
        assert r_del1.json()["result"] == {
            "app_id": "com.example.notes",
            "removed": True,
            "blocked_apps": ["com.example.alpha"],
            "count": 1,
        }
        r_del2 = client.delete("/v1/desktop/computer/blocklist/com.example.Notes")
        assert r_del2.status_code == 200
        assert r_del2.json()["result"]["removed"] is False


def test_apps_route_read_only_live_and_offline(
    mock_host: MockComputerHostServer,
    isolated_root: Path,
) -> None:
    # Live companion -> returns running=True and apps list
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        r_live = client.get("/v1/desktop/computer/apps")
    assert r_live.status_code == 200
    res_live = r_live.json()["result"]
    assert res_live["running"] is True
    assert res_live["error"] is None
    assert len(res_live["apps"]) == 1
    assert res_live["apps"][0]["app_id"] == "com.example.Notes"

    # Offline companion -> returns running=False and NEVER launches companion
    state_store.remove(isolated_root)
    with TestClient(_make_app(isolated_root)) as client:
        r_off = client.get("/v1/desktop/computer/apps")
    assert r_off.status_code == 200
    assert r_off.json()["result"] == {"running": False, "apps": [], "error": None}


def test_permissions_guide_opens_drag_guide_when_accessibility_missing(
    mock_host: MockComputerHostServer,
) -> None:
    mock_host.permissions["accessibility"] = "denied"
    mock_host.permissions["screen_recording"] = "denied"

    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/guide",
            json={
                "session_id": "sess-ui-1",
                "required_permissions": ["accessibility", "screen_recording"],
            },
        )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["missing_permissions"] == ["accessibility", "screen_recording"]
    assert result["permissions"]["accessibility"] == "denied"
    assert result["guide_opened"] is True
    assert result["guide_permission"] == "accessibility"
    assert result["ready"] is False

    # Companion received direct_ui POST /permissions/guide with open=True for first missing perm
    assert len(mock_host.guide_calls) == 1
    assert mock_host.guide_calls[0] == {"permission": "accessibility", "open": True}
    # No per-app grant file is written by permissions/guide
    assert not ComputerPolicyStore(mock_host.config_root).policy_path.exists()


def test_permissions_guide_returns_ready_true_when_permissions_already_granted(
    mock_host: MockComputerHostServer,
) -> None:
    mock_host.permissions["accessibility"] = "granted"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/guide",
            json={"required_permissions": ["accessibility"]},
        )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["missing_permissions"] == []
    assert result["guide_opened"] is False
    assert result["guide_permission"] is None
    assert result["ready"] is True
    assert mock_host.guide_calls == []


def test_permissions_guide_understands_device_control(
    mock_host: MockComputerHostServer,
) -> None:
    """The macOS companion's new ``device_control`` permission flows through the route."""
    mock_host.permissions["device_control"] = "denied"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/guide",
            json={"required_permissions": ["device_control"]},
        )
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert result["permissions"]["device_control"] == "denied"
        assert result["missing_permissions"] == ["device_control"]
        assert result["guide_permission"] == "device_control"
        assert result["ready"] is False
        assert mock_host.guide_calls == [{"permission": "device_control", "open": True}]

        mock_host.permissions["device_control"] = "granted"
        ready = client.post(
            "/v1/desktop/computer/permissions/guide",
            json={"required_permissions": ["device_control"]},
        )
    assert ready.status_code == 200
    assert ready.json()["result"]["ready"] is True


@pytest.mark.parametrize(
    "denied_app",
    [
        "com.local-operator.computer",
        "com.local-operator.computer.hotkey-helper",
        "local-operator-computer",
        "localoperatorcomputer",
    ],
)
def test_approve_and_guide_compat_alias_refuses_hard_denied_apps_with_403(
    mock_host: MockComputerHostServer,
    denied_app: str,
) -> None:
    mock_host.permissions["accessibility"] = "denied"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={
                "app_id": denied_app,
                "scope": "persistent",
            },
        )
    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "hard_denied_surface"
    # Must NOT open guide or write policy file for hard-denied apps
    assert mock_host.guide_calls == []
    assert not ComputerPolicyStore(mock_host.config_root).policy_path.exists()


@pytest.mark.parametrize(
    "bad_app",
    [
        "com.apple.SecurityAgent\x00",
        "com.apple.SecurityAgent\n",
        "com.example.Notes\r",
        "com.example.Notes\x1f",
        "com.example.Notes\x7f",
        "   ",
    ],
)
def test_approve_and_guide_rejects_control_char_and_blank_app_ids_with_400(
    mock_host: MockComputerHostServer,
    bad_app: str,
) -> None:
    """BLOCKER-1: control-char / NUL / blank app_ids fail with HTTP 400 before guidance."""
    mock_host.permissions["accessibility"] = "denied"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={
                "app_id": bad_app,
                "session_id": "sess-bad-app",
                "scope": "persistent",
                "required_permissions": ["accessibility"],
            },
        )
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_request"
    assert mock_host.guide_calls == []
    assert not ComputerPolicyStore(mock_host.config_root).policy_path.exists()


def test_permission_handoff_advertised_approve_and_guide_route_accepts_legacy_payload(
    mock_host: MockComputerHostServer,
) -> None:
    """MAJOR-2: handoff approve_and_guide_route matches compat route accepting app_id/scope."""
    from local_operator.computer_use.tool import _build_permission_handoff

    handoff = _build_permission_handoff(
        reason="os_permission_missing",
        missing_permissions=["accessibility"],
        app_id="com.example.Notes",
        session_id="sess-legacy-wire",
    )
    assert handoff["guide_route"] == "/v1/desktop/computer/permissions/guide"
    assert (
        handoff["approve_and_guide_route"] == "/v1/desktop/computer/permissions/approve-and-guide"
    )

    mock_host.permissions["accessibility"] = "denied"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            handoff["approve_and_guide_route"],
            json={
                "app_id": "com.example.Notes",
                "session_id": "sess-legacy-wire",
                "scope": "persistent",
                "required_permissions": ["accessibility"],
            },
        )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["approved"] is True
    assert result["app_id"] == "com.example.notes"
    assert result["guide_opened"] is True


def test_approve_and_guide_compat_alias_guides_without_writing_app_approvals(
    mock_host: MockComputerHostServer,
    isolated_root: Path,
) -> None:
    # Live companion with missing accessibility: guides without writing any grant
    mock_host.permissions["accessibility"] = "denied"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        r_live = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={
                "app_id": "com.example.Notes",
                "session_id": "sess-ui-compat",
                "scope": "session",
                "required_permissions": ["accessibility"],
            },
        )
    assert r_live.status_code == 200
    res_live = r_live.json()["result"]
    assert res_live["approved"] is True
    assert res_live["app_id"] == "com.example.notes"
    assert res_live["missing_permissions"] == ["accessibility"]
    assert res_live["guide_opened"] is True
    assert res_live["guide_permission"] == "accessibility"
    assert res_live["ready"] is False
    assert not ComputerPolicyStore(mock_host.config_root).policy_path.exists()

    # Offline companion + optional app_id
    state_store.remove(isolated_root)
    with TestClient(_make_app(isolated_root)) as client:
        r1 = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={"app_id": "com.example.Notes", "scope": "persistent"},
        )
        assert r1.status_code == 200
        res1 = r1.json()["result"]
        assert res1["approved"] is True
        assert res1["app_id"] == "com.example.notes"
        assert res1["missing_permissions"] == ["accessibility"]
        assert res1["guide_opened"] is False
        assert res1["guide_permission"] is None
        assert res1["ready"] is False

        r2 = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={"required_permissions": ["accessibility"]},
        )
        assert r2.status_code == 200
        res2 = r2.json()["result"]
        assert res2["approved"] is True
        assert res2["app_id"] is None
        assert res2["ready"] is False
        assert not ComputerPolicyStore(isolated_root).policy_path.exists()


def test_permissions_guide_enforces_real_require_desktop_auth_and_origin(
    mock_host: MockComputerHostServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """m4: Exercise un-overridden require_desktop across 503 / 401 / 403 / 200."""
    from local_operator.server import desktop as desktop_mod

    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_TOKEN", raising=False)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)

    app = FastAPI()
    app.state.config_dir = mock_host.config_root
    app.state.computer_control_key = mock_host.control_key
    app.include_router(desktop_computer.router)

    payload = {
        "session_id": "sess-auth-1",
        "required_permissions": ["accessibility"],
    }

    with TestClient(app) as client:
        # 503 when desktop plane is closed (no spawn token / claim)
        r_503 = client.post("/v1/desktop/computer/permissions/guide", json=payload)
        assert r_503.status_code == 503

        # Enable desktop plane with bearer + allowed Origin
        token = "desktop-bearer-test-token-42"
        origin = "http://localhost:5187"
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", origin)

        # 401 when bearer is missing or wrong
        r_401_missing = client.post(
            "/v1/desktop/computer/permissions/guide",
            json=payload,
            headers={"Origin": origin},
        )
        assert r_401_missing.status_code == 401

        r_401_wrong = client.post(
            "/v1/desktop/computer/permissions/guide",
            json=payload,
            headers={"Origin": origin, "Authorization": "Bearer wrong-token"},
        )
        assert r_401_wrong.status_code == 401

        # 403 when Origin is outside the allowlist (even with valid bearer)
        r_403 = client.post(
            "/v1/desktop/computer/permissions/guide",
            json=payload,
            headers={
                "Origin": "https://evil.example",
                "Authorization": f"Bearer {token}",
            },
        )
        assert r_403.status_code == 403

        # 200 with valid bearer + allowed Origin
        mock_host.permissions["accessibility"] = "granted"
        r_200 = client.post(
            "/v1/desktop/computer/permissions/guide",
            json=payload,
            headers={
                "Origin": origin,
                "Authorization": f"Bearer {token}",
            },
        )
        assert r_200.status_code == 200
        result = r_200.json()["result"]
        assert result["ready"] is True
