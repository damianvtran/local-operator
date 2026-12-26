"""Display-time native-script ``Aida`` on real TUI and wire-error display paths.

Pins the operator decision of 2026-12-25: ``ar``/``ko``/``uk`` display ``آيدا`` /
``아이다`` / ``Аїда`` when the name is the default ``"Aida"``, custom renames pass
through verbatim, and no session-matching or stored-config input ever sees the
localized form.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest

from local_operator.i18n.text import set_active_locale
from local_operator.session.protocol import SessionProtocol
from local_operator.tui.widgets.transcript import NoticeKind


@pytest.fixture(autouse=True)
def _reset_locale():
    set_active_locale("en")
    yield
    set_active_locale("en")


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from local_operator.tui.app import OperatorApp

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # These tests exercise non-session notice/command paths without booting a
    # session; keep the exact never-called factory while satisfying the type.
    app = OperatorApp(cast(Callable[[], Awaitable[SessionProtocol]], lambda: None))
    return app


@pytest.mark.parametrize(
    ("locale", "expected"),
    [("ar", "آيدا"), ("ko", "아이다"), ("uk", "Аїда"), ("pt", "Aida"), ("en", "Aida")],
)
def test_announce_aida_waking_outcome_localizes_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locale: str, expected: str
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(
        app,
        "_announce_on_splash",
        lambda text, kind, *, headline=None, **kw: calls.append((text, kind, headline)),
    )
    set_active_locale(locale)
    for outcome in ("paused", "no-provider", "failed", "busy", "greeted"):
        app._announce_aida_waking_outcome(outcome, "Aida")
    assert calls
    for body, _kind, headline in calls:
        assert expected in body or (headline and expected in headline), (outcome, body, headline)
        if expected != "Aida":
            assert "Aida" not in body
            assert not (headline and "Aida" in headline)

    calls.clear()
    app._announce_aida_waking_outcome("greeted", "민수")
    assert any("민수" in body or (headline and "민수" in headline) for body, _, headline in calls)
    if expected != "Aida":
        assert all("Aida" not in body for body, _, _ in calls)


def test_no_session_notice_setup_view_localizes_inline_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    app._stopped_session_id = None
    app._setup_state = True
    app._aida_setup_view = True
    set_active_locale("ar")
    text, _kind = app._no_session_notice(unsent=True)
    assert "آيدا" in text
    assert "Aida" not in text

    app._aida_setup_view = False
    assert "Aida" not in app._no_session_notice()[0]


def test_cmd_aida_without_launcher_localizes_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path, monkeypatch)
    app._session = cast(SessionProtocol, object())  # non-None session; no resume launcher
    app._resume_factory = None
    app._temporary_pending = None
    notices: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app, "_system_notice", lambda text, kind="info": notices.append((text, kind))
    )
    set_active_locale("ko")
    app._cmd_aida("hello", lambda *a, **k: None)
    assert notices, "expected no-launcher notice"
    assert any("아이다" in text for text, _ in notices), notices


@pytest.mark.asyncio
async def test_aida_control_status_receipt_localizes_and_keeps_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored ``aida.name`` stays ``"Aida"`` while the real status receipt localizes."""
    from local_operator.aida import naming
    from local_operator.config import ConfigManager
    from tests.unit.aida.conftest import write_config

    root = tmp_path
    write_config(root, {"aida": {"name": "Aida"}})
    assert naming.display_name(root) == "Aida"
    app = _make_app(tmp_path, monkeypatch)
    seen: list[str] = []

    def notice(body: str, kind: NoticeKind = "info") -> None:
        seen.append(body)

    set_active_locale("uk")
    await app._aida_control("status", notice)
    assert seen and any("Аїда" in line for line in seen), seen
    assert all("Aida" not in line for line in seen), seen
    assert naming.display_name(root) == "Aida"
    assert ConfigManager(config_dir=root).get_nested_value(("aida", "name")) == "Aida"


@pytest.mark.asyncio
async def test_desktop_route_bootstrap_and_no_provider_localize_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from fastapi import HTTPException

    from local_operator import aida
    from local_operator.aida import onboarding
    from local_operator.server.routes import desktop_aida

    config_manager = SimpleNamespace(config_dir=tmp_path)
    state = SimpleNamespace(config_manager=config_manager)
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    async def no_session(root: object) -> None:
        return None

    async def no_provider(*a: object, **k: object) -> str:
        return "no-provider"

    monkeypatch.setattr(aida, "ensure_session", no_session)
    monkeypatch.setattr(aida, "enabled", lambda *a, **k: True)
    monkeypatch.setattr(onboarding, "greet", no_provider)

    set_active_locale("ar")
    with pytest.raises(HTTPException) as exc_info:
        body_open = desktop_aida.AidaOp(op="open")
        await desktop_aida.post_aida(body_open, request)  # type: ignore[arg-type]
    assert exc_info.value.status_code == 500
    detail_open: Any = exc_info.value.detail
    assert isinstance(detail_open, dict)
    assert "آيدا" in detail_open["text"]

    async def some_session(root: object) -> str:
        return "aaaa11112222"

    monkeypatch.setattr(aida, "ensure_session", some_session)
    with pytest.raises(HTTPException) as exc_info:
        body_greet = desktop_aida.AidaOp(op="greet")
        await desktop_aida.post_aida(body_greet, request)  # type: ignore[arg-type]
    assert exc_info.value.status_code == 409
    detail_greet: Any = exc_info.value.detail
    assert isinstance(detail_greet, dict)
    assert detail_greet["code"] == "aida_no_provider"
    assert "آيدا" in detail_greet["text"]


def test_desktop_route_wire_error_envelopes_localize_display_name() -> None:
    from local_operator.server.routes import desktop_aida

    set_active_locale("ar")
    exc = desktop_aida._refuse_disabled("open", "Aida")
    assert exc.status_code == 409
    detail: Any = exc.detail
    assert isinstance(detail, dict)
    assert detail["code"] == "aida_disabled"
    assert "آيدا" in detail["text"]
    assert detail["params"]["name"] == "Aida"

    exc_custom = desktop_aida._refuse_disabled("open", "Sarah")
    custom_detail: Any = exc_custom.detail
    assert isinstance(custom_detail, dict)
    assert "Sarah" in custom_detail["text"]
    assert "آيدا" not in custom_detail["text"]

    set_active_locale("pt")
    pt_detail: Any = desktop_aida._refuse_disabled("open", "Aida").detail
    assert isinstance(pt_detail, dict)
    assert "Aida" in pt_detail["text"]


@pytest.mark.asyncio
async def test_login_flow_localizes_waking_headline_and_still_offers_phone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: _login_flow's waking headline localizes AND phone offer still runs.

    Also pins that adding a display call before ``offer_phone`` in ``_login_flow``
    never trips over a later local ``active_locale`` import in that method.
    """
    from local_operator import aida
    from local_operator.session_factory import HostingNotConfiguredError
    from local_operator.tui.app import OperatorApp
    from tests.unit.aida.test_aida_tui import FakeSession, _factory
    from tests.unit.tui.test_app_pilot import FakeProviderController, _await_setup_state

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-key")
    her_id = await aida.ensure_session(tmp_path)
    assert her_id is not None

    class HerSession(FakeSession):
        @property
        def session_id(self) -> str:  # type: ignore[override]
            return her_id

    async def _no_hosting_factory() -> NoReturn:
        raise HostingNotConfiguredError("Hosting platform is not configured.")

    app = OperatorApp(
        _no_hosting_factory,
        resume_factory=lambda _sid: _factory(HerSession()),
        provider_controller=FakeProviderController(),
    )
    events: list[str] = []
    splash_calls: list[tuple[str, NoticeKind, str | None]] = []
    orig_boot = app._boot_after_setup

    async def tracked_boot() -> None:
        events.append("boot_after_setup")
        await orig_boot()

    async def tracked_offer(_notice: object, *, ends_empty_state: bool = True) -> None:
        events.append(f"offer_phone:ends_empty={ends_empty_state}")

    orig_splash = app._announce_on_splash

    def tracked_splash(
        text: str, kind: NoticeKind, *, headline: str | None = None, **kw: object
    ) -> None:
        splash_calls.append((text, kind, headline))
        orig_splash(text, kind, headline=headline, **kw)

    monkeypatch.setattr(app, "_boot_after_setup", tracked_boot)
    monkeypatch.setattr(app, "_offer_phone_access", tracked_offer)
    monkeypatch.setattr(app, "_announce_on_splash", tracked_splash)

    async with app.run_test(size=(100, 30)) as pilot:
        await _await_setup_state(app, pilot)
        # Switch after boot: run_test's boot calls activate_resolved_locale,
        # which re-resolves from config and would overwrite a pre-boot move.
        set_active_locale("ar")
        await app._login_flow("radient")
        await pilot.pause()

    assert "boot_after_setup" in events
    assert "offer_phone:ends_empty=False" in events, events
    connected_headlines = [h for (_t, k, h) in splash_calls if k == "success" and h is not None]
    assert any("آيدا" in h for h in connected_headlines), splash_calls
