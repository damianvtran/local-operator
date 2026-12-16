"""Unit tests for Desktop API computer permissions approve-and-guide route."""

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


def test_approve_and_guide_approves_app_and_opens_drag_guide_when_accessibility_missing(
    mock_host: MockComputerHostServer,
) -> None:
    mock_host.permissions["accessibility"] = "denied"
    mock_host.permissions["screen_recording"] = "denied"

    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={
                "app_id": "com.example.Notes",
                "session_id": "sess-ui-1",
                "scope": "session",
                "required_permissions": ["accessibility", "screen_recording"],
            },
        )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["approved"] is True
    assert result["app_id"] == "com.example.notes"
    assert result["missing_permissions"] == ["accessibility", "screen_recording"]
    assert result["permissions"]["accessibility"] == "denied"
    assert result["guide_opened"] is True
    assert result["guide_permission"] == "accessibility"
    assert result["ready"] is False

    # Companion received direct_ui POST /permissions/guide with open=True for first missing perm
    assert len(mock_host.guide_calls) == 1
    assert mock_host.guide_calls[0] == {"permission": "accessibility", "open": True}

    # Verify signed grant was persisted in ComputerPolicyStore
    store = ComputerPolicyStore(mock_host.config_root)
    decision = store.check_target("com.example.Notes", session_id="sess-ui-1")
    assert decision.allowed is True


def test_approve_and_guide_returns_ready_true_when_permissions_already_granted(
    mock_host: MockComputerHostServer,
) -> None:
    mock_host.permissions["accessibility"] = "granted"
    app = _make_app(mock_host.config_root, control_key=mock_host.control_key)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={
                "app_id": "com.example.Calendar",
                "scope": "persistent",
            },
        )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["approved"] is True
    assert result["app_id"] == "com.example.calendar"
    assert result["missing_permissions"] == []
    assert result["guide_opened"] is False
    assert result["guide_permission"] is None
    assert result["ready"] is True
    assert mock_host.guide_calls == []


@pytest.mark.parametrize(
    "denied_app",
    [
        "com.1password.1password",
        "com.apple.systempreferences",
        "com.apple.keychainaccess",
        "com.apple.SecurityAgent",
    ],
)
def test_approve_and_guide_refuses_hard_denied_apps_with_403(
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
    # Must NOT open guide or persist any grant for hard-denied apps
    assert mock_host.guide_calls == []
    store = ComputerPolicyStore(mock_host.config_root)
    assert store.list_grants() == []


def test_approve_and_guide_handles_offline_companion_and_optional_app_id(
    isolated_root: Path,
) -> None:
    state_store.remove(isolated_root)
    app = _make_app(isolated_root)
    with TestClient(app) as client:
        # Approve app even when companion is offline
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

        # Omitted app_id still checks permissions safely
        r2 = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json={"required_permissions": ["accessibility"]},
        )
        assert r2.status_code == 200
        res2 = r2.json()["result"]
        assert res2["approved"] is False
        assert res2["app_id"] is None
        assert res2["ready"] is False


def test_approve_and_guide_enforces_real_require_desktop_auth_and_origin(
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
        "app_id": "com.example.Notes",
        "session_id": "sess-auth-1",
        "scope": "session",
        "required_permissions": ["accessibility"],
    }

    with TestClient(app) as client:
        # 503 when desktop plane is closed (no spawn token / claim)
        r_503 = client.post("/v1/desktop/computer/permissions/approve-and-guide", json=payload)
        assert r_503.status_code == 503

        # Enable desktop plane with bearer + allowed Origin
        token = "desktop-bearer-test-token-42"
        origin = "http://localhost:5187"
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", origin)

        # 401 when bearer is missing or wrong
        r_401_missing = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json=payload,
            headers={"Origin": origin},
        )
        assert r_401_missing.status_code == 401

        r_401_wrong = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
            json=payload,
            headers={"Origin": origin, "Authorization": "Bearer wrong-token"},
        )
        assert r_401_wrong.status_code == 401

        # 403 when Origin is outside the allowlist (even with valid bearer)
        r_403 = client.post(
            "/v1/desktop/computer/permissions/approve-and-guide",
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
            "/v1/desktop/computer/permissions/approve-and-guide",
            json=payload,
            headers={
                "Origin": origin,
                "Authorization": f"Bearer {token}",
            },
        )
        assert r_200.status_code == 200
        result = r_200.json()["result"]
        assert result["approved"] is True
        assert result["app_id"] == "com.example.notes"
        assert result["ready"] is True
