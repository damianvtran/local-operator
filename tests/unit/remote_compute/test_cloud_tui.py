from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.i18n.keys import tui_session_sidebar as _ss
from local_operator.proc_env import strip_run_credentials
from local_operator.remote_compute import errors as rc_errors
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_BRAND,
    CLOUD_COPY_EN,
    tui_cloud_listing_summary,
)
from local_operator.remote_compute.runner import validate_cloud_server_base_url
from local_operator.resume import SessionRow
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets import session_sidebar as ss_mod

SUPPORTED_12 = (
    "en",
    "fr",
    "es",
    "zh-CN",
    "ru",
    "vi",
    "ur",
    "hi",
    "ar",
    "ko",
    "pt",
    "uk",
)


class _FakeAppHost:
    """Minimal stand-in owning only the attributes `_cmd_*_cloud` touch.

    Mounting the real 21k-line `OperatorApp` would boot Textual screens,
    MCP discovery and background pollers to exercise a pure command router.
    """

    def __init__(self) -> None:
        self.created: list[tuple[str | None, str]] = []
        self.models: list[str] = []
        self.notices: list[tuple[str, str]] = []
        self.transitions: list[Any] = []

    def _cmd_new_cloud(self, tail: str, notice: Any) -> None:
        OperatorApp._cmd_new_cloud(cast(Any, self), tail, notice)

    def _cmd_network_cloud(self, arg: str, notice: Any) -> None:
        OperatorApp._cmd_network_cloud(cast(Any, self), arg, notice)

    def _create_and_open_cloud(
        self, mode: str | None, prompt: str, notice: Any, *, model: str = "", preview: Any = None
    ):
        self.created.append((mode, prompt))
        self.models.append(model)

        async def _done() -> None:
            return None

        return _done()

    def _run_session_transition(self, coro: Any) -> None:
        asyncio.run(coro)

    def _start_new_local_session(self, notice: Any, **kwargs: Any) -> None:
        self.created.append(("local", ""))

    def _system_notice(self, text: str, level: str) -> None:
        self.notices.append((text, level))


@pytest.mark.parametrize(
    ("arg", "expected_mode", "expected_prompt"),
    [
        ("", None, ""),
        ("write a test", None, "write a test"),
        ("fast write it", "fast", "write it"),
        ("Faster write it", "fast", "write it"),
        ("cheaper tidy logs", "cheap", "tidy logs"),
    ],
)
def test_new_cloud_distinguishes_omitted_speed_from_user_selection(
    arg: str, expected_mode: str | None, expected_prompt: str
) -> None:
    host = _FakeAppHost()
    notice = lambda _t, _l=None: None  # noqa: E731 — tiny test notice sink

    OperatorApp._cmd_new(cast(Any, host), f"cloud {arg}".rstrip(), notice)  # type: ignore[arg-type]

    assert host.created == [(expected_mode, expected_prompt)]


def test_new_local_and_remote_grammar_unaffected_by_cloud_branch() -> None:
    host = _FakeAppHost()
    notice = lambda _t, _l=None: None  # noqa: E731
    OperatorApp._cmd_new(cast(Any, host), "ordinary prompt", notice)  # type: ignore[arg-type]
    assert host.created == [("local", "")]


def test_new_cloud_model_choice_is_orthogonal_to_speed() -> None:
    """RFC §6.2/§7.2: `model <id>` is a peer word of cheap/fast, prompt stays intact."""
    host = _FakeAppHost()
    notice: Any = lambda *_args, **_kwargs: None
    arg = "cloud fast model deepseek/deepseek-v4-pro fix the tests"

    OperatorApp._cmd_new(cast(Any, host), arg, notice)

    assert host.created == [("fast", "fix the tests")]
    assert host.models == ["deepseek/deepseek-v4-pro"]


def test_new_cloud_model_word_without_id_refuses_and_creates_nothing() -> None:
    host = _FakeAppHost()
    notices: list[tuple[str, str]] = []

    def notice(body: str, kind: str = "error") -> None:
        notices.append((body, kind))

    OperatorApp._cmd_new(cast(Any, host), "cloud model", notice)  # type: ignore[arg-type]
    assert host.created == []
    assert notices and "model <id>" in notices[0][0]


def test_new_cloud_prompt_opening_with_model_is_still_a_prompt() -> None:
    """`model` is reserved only AFTER the optional speed word, so a prompt keeps its first word."""
    host = _FakeAppHost()
    notice: Any = lambda *_args, **_kwargs: None
    OperatorApp._cmd_new(cast(Any, host), "cloud fast explain the model layer", notice)
    assert host.created == [("fast", "explain the model layer")]
    assert host.models == [""]


def test_cloud_create_model_only_carries_radient_pass_ids() -> None:
    from local_operator.remote_compute.hosting import cloud_session_model

    # A local provider's provider/model_id is a local selector, never a /v1/models id.
    assert cloud_session_model(provider="deepseek", model_id="deepseek-flash") is None
    assert cloud_session_model(provider="anthropic", model_id="claude-sonnet-5.6") is None
    assert cloud_session_model() is None
    # A Radient Pass-backed session names a catalogue id, slashes included.
    assert (
        cloud_session_model(provider="radient", model_id="deepseek/deepseek-v4-pro")
        == "deepseek/deepseek-v4-pro"
    )
    assert cloud_session_model(provider="radient-key", model_id="auto") == "auto"
    # Our own namespace prefix never reaches the create body.
    assert (
        cloud_session_model(provider="radient", model_id="radient/deepseek/deepseek-v4-pro")
        == "deepseek/deepseek-v4-pro"
    )
    assert cloud_session_model(chosen="radient/deepseek/deepseek-v4-pro") == (
        "deepseek/deepseek-v4-pro"
    )
    # An explicit choice is independent of the session's model and speed.
    assert (
        cloud_session_model(
            chosen="anthropic/claude-sonnet-5.6", provider="radient", model_id="auto"
        )
        == "anthropic/claude-sonnet-5.6"
    )
    # The facade's display placeholder is a stand-in, not a model to send.
    assert cloud_session_model(provider="radient", model_id="radient-cloud") is None


def test_cloud_facade_model_keeps_full_radient_pass_id() -> None:
    from local_operator.remote_compute.hosting import CLOUD_MODEL_UNKNOWN
    from local_operator.server.utils.cloud_facade import CloudSessionFacade

    facade = CloudSessionFacade(
        "cloud:cs-1",
        summary={
            "session_id": "cs-1",
            "status": "hibernated",
            "compute_mode": "cheap",
            "model": "deepseek/deepseek-v4-pro",
        },
    )
    assert facade.model.provider == "radient"
    assert facade.model.model_id == "deepseek/deepseek-v4-pro"

    auto = CloudSessionFacade(
        "cloud:cs-2",
        summary={
            "session_id": "cs-2",
            "status": "hibernated",
            "compute_mode": "cheap",
            "model": "auto",
        },
    )
    assert auto.model.model_id == "auto"

    # A namespaced value an older build stored is not a catalogue id -> placeholder.
    legacy = CloudSessionFacade(
        "cloud:cs-3",
        summary={
            "session_id": "cs-3",
            "status": "hibernated",
            "compute_mode": "cheap",
            "model": "radient/deepseek-flash",
        },
    )
    assert legacy.model.model_id == CLOUD_MODEL_UNKNOWN

    empty = CloudSessionFacade("cloud:cs-4", summary=None)
    assert empty.model.model_id == CLOUD_MODEL_UNKNOWN


class _FakeCloudClient:
    calls: list[dict[str, Any]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def create_session(self, **kwargs: Any) -> dict[str, Any]:
        type(self).calls.append(kwargs)
        return {
            "session_id": "cs-abc123",
            "status": "provisioning",
            "compute_mode": kwargs.get("compute_mode"),
        }

    async def aclose(self) -> None:
        return None


class _FakeCloudCreateHost:
    def __init__(self, provider: str | None, model_id: str | None) -> None:
        model = SimpleNamespace(provider=provider, model_id=model_id) if provider else None
        self._session = SimpleNamespace(model=model)
        self.adopted: list[Any] = []
        self.notices: list[tuple[str, str]] = []

    async def _adopt_built_viewer(self, facade: Any, *, before_adopt: Any) -> None:
        before_adopt()
        self.adopted.append(facade)

    def _system_notice(self, body: str, kind: str = "info") -> None:
        self.notices.append((body, kind))


def _run_cloud_create(
    monkeypatch: pytest.MonkeyPatch, *, provider: str | None, model_id: str | None, chosen: str = ""
) -> dict[str, Any]:
    from local_operator.remote_compute import cloud_client as cc
    from local_operator.server.utils import cloud_facade as cf

    _FakeCloudClient.calls = []
    sentinel = SimpleNamespace(marker="cloud-facade")
    seen: list[dict[str, Any]] = []

    async def fake_open(
        cloud_id: str, *, expected_login: Any, config_dir: Any = None, summary: Any = None
    ):
        assert expected_login == login
        seen.append({"cloud_id": cloud_id, "summary": summary})
        return sentinel

    login = cf.CloudLogin(1, "fixture", "first", "https://api.radienthq.com")
    monkeypatch.setattr(cf, "cloud_login", lambda: login)
    monkeypatch.setattr(cc, "CloudComputeClient", _FakeCloudClient)
    monkeypatch.setattr(cf, "open_cloud_facade", fake_open)
    host = _FakeCloudCreateHost(provider, model_id)
    notice: Any = lambda *_args, **_kwargs: None
    asyncio.run(
        OperatorApp._create_and_open_cloud(  # type: ignore[arg-type]
            cast(Any, host), "cheap", "hello", notice, model=chosen
        )
    )
    assert host.adopted == [sentinel]
    assert _FakeCloudClient.calls, "create_session was not called"
    return _FakeCloudClient.calls[0]


def test_cloud_create_omits_model_for_a_local_provider_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-P6: `deepseek/deepseek-flash` from the local session is NOT a /v1/models id."""
    call = _run_cloud_create(monkeypatch, provider="deepseek", model_id="deepseek-flash")
    assert call["model"] is None
    assert call["compute_mode"] == "cheap"
    assert call["prompt"] == "hello"


def test_cloud_create_carries_a_radient_pass_session_model_without_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = _run_cloud_create(monkeypatch, provider="radient", model_id="deepseek/deepseek-v4-pro")
    assert call["model"] == "deepseek/deepseek-v4-pro"


def test_cloud_create_explicit_model_choice_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = _run_cloud_create(
        monkeypatch,
        provider="deepseek",
        model_id="deepseek-flash",
        chosen="radient/deepseek/deepseek-v4-pro",
    )
    assert call["model"] == "deepseek/deepseek-v4-pro"


def test_new_and_network_cloud_share_the_last_deliberate_speed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from unittest.mock import AsyncMock

    from local_operator.remote_compute import cloud_client as cc
    from local_operator.remote_compute.cloud_speed import CloudSpeedPreview
    from local_operator.server.utils import cloud_facade as cf

    class Host(_FakeCloudCreateHost):
        _cloud_speed_preview: CloudSpeedPreview | None = None
        _cmd_new_cloud = OperatorApp._cmd_new_cloud
        _run_session_transition = _FakeAppHost._run_session_transition
        _create_and_open_cloud = OperatorApp._create_and_open_cloud

    login = cf.CloudLogin(1, "fixture", "first", "https://api.radienthq.com")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cf, "cloud_login", lambda: login)
    monkeypatch.setattr(cc, "CloudComputeClient", _FakeCloudClient)
    monkeypatch.setattr(_FakeCloudClient, "calls", [])
    opened = AsyncMock()
    monkeypatch.setattr(cf, "open_cloud_facade", opened)
    host = Host(None, None)
    notice = host._system_notice
    OperatorApp._cmd_new(cast(Any, host), "cloud cheap", notice)
    # Another window changed the preference after this picker painted Faster.
    # Retrying with a fresh preview is safe; silently changing the tier is not.
    host._cloud_speed_preview = CloudSpeedPreview(login, "fast")
    OperatorApp._cmd_new(cast(Any, host), "cloud", notice)
    assert len(_FakeCloudClient.calls) == 1 and host.notices.pop()[1] == "warning"
    OperatorApp._cmd_network_cloud(cast(Any, host), "cloud new model vendor/chat", notice)
    OperatorApp._cmd_network_cloud(cast(Any, host), "cloud fast", notice)
    OperatorApp._cmd_new(cast(Any, host), "cloud", notice)
    modes = ["cheap", "cheap", "fast", "fast"]
    assert [call["compute_mode"] for call in _FakeCloudClient.calls] == modes
    assert _FakeCloudClient.calls[1]["model"] == "vendor/chat"
    assert [call.kwargs["summary"]["compute_mode"] for call in opened.await_args_list] == modes
    assert "Cheaper" in host.notices[1][0] and "Faster" in host.notices[3][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_at", ["save", "hydrate", "adopt", "completion"])
async def test_cloud_create_never_opens_one_owners_session_as_another(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, switch_at: str
) -> None:
    from unittest.mock import AsyncMock

    from local_operator.remote_compute import cloud_client as cc
    from local_operator.remote_compute import cloud_speed
    from local_operator.server.utils import cloud_facade as cf

    original = cf.CloudLogin(1, "a", "first", "https://a.invalid")
    replacement = cf.CloudLogin(1, "b", "second", original.api_url)
    login = original
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cf, "cloud_login", lambda: login)
    monkeypatch.setattr(cc, "CloudComputeClient", _FakeCloudClient)
    monkeypatch.setattr(_FakeCloudClient, "calls", [])
    save = cloud_speed._remember_speed
    opened = cf.open_cloud_facade
    detail = AsyncMock(return_value={"session_id": "cs-abc123"})
    history = AsyncMock(return_value={"messages": []})
    monkeypatch.setattr(_FakeCloudClient, "get_session", detail, raising=False)
    monkeypatch.setattr(_FakeCloudClient, "history", history, raising=False)

    def save_then_switch(owner, mode):
        nonlocal login
        save(owner, mode)
        if switch_at == "save":
            login = replacement

    async def switch_around_open(*args, **kwargs):
        nonlocal login
        if switch_at == "hydrate":
            login = replacement
        facade = await opened(*args, **kwargs)
        if switch_at == "adopt":
            login = replacement
        return facade

    monkeypatch.setattr(cloud_speed, "_remember_speed", save_then_switch)
    monkeypatch.setattr(cf, "open_cloud_facade", switch_around_open)

    class Host(_FakeCloudCreateHost):
        async def _adopt_built_viewer(self, facade: Any, *, before_adopt: Any) -> None:
            nonlocal login
            await super()._adopt_built_viewer(facade, before_adopt=before_adopt)
            if switch_at == "completion":
                login = replacement

    host = Host(None, None)
    await OperatorApp._create_and_open_cloud(cast(Any, host), "cheap", "", host._system_notice)
    assert len(_FakeCloudClient.calls) == 1
    if switch_at == "completion":
        assert len(host.adopted) == 1 and host.adopted[0].summary is None
    else:
        assert not host.adopted
    assert host.notices[-1][1] == "warning" and "cs-abc123" not in host.notices[-1][0]
    assert cloud_speed._saved_speed(original) == "cheap"
    assert cloud_speed._saved_speed(replacement) == "fast"
    assert detail.await_count == history.await_count == int(switch_at in ("adopt", "completion"))


def test_network_cloud_works_with_zero_mesh_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    """RFC §7: `/network cloud` never prompts `lop network init`."""
    from local_operator.server.utils import cloud_facade as cf

    class _FakeCache:
        async def alist(self, force: bool = False):
            return ([{"title": "demo", "status": "running", "compute_mode": "cheap"}], False)

    monkeypatch.setattr(cf, "cloud_listing_cache", lambda: _FakeCache())
    host = _FakeAppHost()
    notices: list[tuple[str, str]] = []
    host._system_notice = lambda t, level: notices.append((t, level))  # type: ignore[method-assign]

    OperatorApp._cmd_network(cast(Any, host), "cloud", lambda *_: None)  # type: ignore[arg-type]

    assert host.created == []  # bare `/network cloud` lists, does not create
    assert len(notices) == 1
    assert notices[0][1] == "info"
    assert "network init" not in notices[0][0]


def test_open_remote_viewer_cloud_prefix_uses_cloud_facade(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    from local_operator.server.utils import cloud_facade as cf
    from local_operator.session import remote_open

    sentinel = SimpleNamespace(marker="cloud-facade-sentinel")
    called: list[tuple[str, Any]] = []

    async def fake_open(cloud_id: str, *, config_dir: Any = None, summary: Any = None) -> Any:
        called.append((cloud_id, config_dir))
        return sentinel

    async def _takeover() -> Any:
        return None

    monkeypatch.setattr(cf, "open_cloud_facade", fake_open)
    got = asyncio.run(
        remote_open.open_remote_viewer("cloud:cs-real-9", config_dir=tmp_path, takeover=_takeover)
    )
    assert got is sentinel
    assert called and called[0][0] == "cloud:cs-real-9"


def test_remote_row_for_and_silence_resolve_cloud_prefix_without_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.session import remote_open

    row = remote_open.remote_row_for("cloud:cs-xyz", pathlib.Path("/nonexistent-root"))
    assert row is not None
    assert row.id == "cloud:cs-xyz"
    assert row.locality == "cloud"
    assert row.is_remote is True or getattr(row, "locality", "") == "cloud"
    same, silence = remote_open.remote_row_and_silence(
        "cloud:cs-xyz", pathlib.Path("/nonexistent-root")
    )
    assert same is not None and same.id == "cloud:cs-xyz"
    assert silence == ()


def test_sidebar_tooltip_and_marks_for_cloud_rows() -> None:
    row = SessionRow(
        id="cloud:cs-1",
        mtime=1_700_000_000.0,
        name="Cloud chat",
        kind="cloud",
        locality="cloud",
        owner_device="",
        owner_device_name="Radient Cloud",
        reachable=True,
    )
    entry = SimpleNamespace(
        id=row.id,
        row=row,
        shows_completion_mark=False,
        completion_kind="",
        human_token="",
        human_kind="",
        human_completion_kind="",
        completion_reason="",
        status="Running",
        status_code="running",
    )
    fake_sb = SimpleNamespace()
    desc = ss_mod.SessionSidebar._describe(fake_sb, entry)  # type: ignore[arg-type]
    assert desc is not None
    assert "On Radient Cloud" in desc.splitlines()
    assert ss_mod.REMOTE_MARK == "↗"


def test_tui_session_sidebar_keys_exact_and_all_12_locales_present() -> None:
    root = pathlib.Path("local_operator/i18n/catalogues")
    present = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    assert present == sorted(SUPPORTED_12), f"unexpected catalogue dirs: {present}"
    for bad in ("de", "ja", "pt-BR", "zh-TW"):
        assert not (root / bad).exists()

    en = json.loads((root / "en" / "tui.session_sidebar.json").read_text(encoding="utf-8"))
    assert en["tui.session_sidebar.tooltip.cloud_location"] == "On Radient Cloud"
    assert en["tui.session_sidebar.location_cloud_inline"] == "on Radient Cloud"
    assert len(en["tui.session_sidebar.tooltip.cloud_location"]) == 16
    assert len(en["tui.session_sidebar.location_cloud_inline"]) == 16
    assert str(_ss.tooltip_cloud_location().code) == "tui.session_sidebar.tooltip.cloud_location"
    assert str(_ss.location_cloud_inline().code) == "tui.session_sidebar.location_cloud_inline"

    for loc in SUPPORTED_12:
        data = json.loads((root / loc / "tui.session_sidebar.json").read_text(encoding="utf-8"))
        for key in (
            "tui.session_sidebar.tooltip.cloud_location",
            "tui.session_sidebar.location_cloud_inline",
        ):
            assert key in data
            assert "Radient Cloud" in data[key], f"{loc} lost brand name: {data[key]!r}"
            assert data[key] == data[key].strip()


def test_cloud_en_copy_matches_spec_punctuation_rules() -> None:
    assert CLOUD_BRAND == "Radient Cloud"
    assert CLOUD_COPY_EN["refusal.billing_inactive"] == (
        "Cloud compute is not available on this billing account. Check your "
        "Radient Console billing settings."
    )
    for k, val in CLOUD_COPY_EN.items():
        assert "..." not in val, f"{k} uses three dots instead of ellipsis"
        assert "!" not in val, f"{k} uses exclamation"
        assert "Radiant" not in val
        assert "—" not in val, f"{k} uses em dash"


def test_tui_cloud_listing_summary_renders_status_mode_cost() -> None:
    from local_operator.remote_compute.cloud_client import CloudSessionSummary

    s = CloudSessionSummary.from_dict(
        {
            "session_id": "cs-1",
            "title": "Build runner",
            "status": "running",
            "compute_mode": "cheap",
            "target_pool": "spot",
            "cost_usd": "0.12",
        }
    )
    text = tui_cloud_listing_summary([s])
    assert "Radient Cloud (1):" in text


def test_errors_map_revoked_and_cloud_codes_per_contract() -> None:
    e401_revoked = rc_errors.refusal_for(401, code="revoked")
    assert isinstance(e401_revoked, rc_errors.RemoteComputeRevoked)
    assert not isinstance(e401_revoked, rc_errors.LoginRequired)
    e402_bi = rc_errors.refusal_for(402, code="billing_inactive")
    assert isinstance(e402_bi, rc_errors.BillingInactive)
    e402_be = rc_errors.refusal_for(402, code="billing_exhausted_running")
    assert isinstance(e402_be, rc_errors.BillingExhaustedRunning)
    assert isinstance(e402_be, rc_errors.InsufficientCredit)


def test_validate_cloud_server_base_url_canonical_rules() -> None:
    assert (
        validate_cloud_server_base_url("https://api.radienthq.com/") == "https://api.radienthq.com"
    )
    assert validate_cloud_server_base_url("http://127.0.0.1:18080") == "http://127.0.0.1:18080"
    with pytest.raises(ValueError):
        validate_cloud_server_base_url("http://api.radienthq.com")


def test_probe_spawns_strip_run_credentials_without_mutating_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import memory_guard
    from local_operator.tools import group_reaper

    captured: list[dict[str, str]] = []

    def fake_run(*args: Any, **kwargs: Any) -> SimpleNamespace:
        captured.append(dict(kwargs.get("env") or {}))
        return SimpleNamespace(returncode=0, stdout="Mon 27 Dec 00:00:00 2026\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("RADIENT_API_KEY", "secret-run-key")
    monkeypatch.setenv("LOP_RUN_TOKEN", "secret-run-token")

    group_reaper._run_ps(["ps", "-eo", "pid="])
    group_reaper._owner_start_token(os.getpid())
    memory_guard._run_probe(["ps", "-o", "rss="], 1.0)

    assert len(captured) == 3
    for env in captured:
        assert "RADIENT_API_KEY" not in env
        assert "LOP_RUN_TOKEN" not in env
        assert "PATH" in env
    assert os.environ["RADIENT_API_KEY"] == "secret-run-key"
    assert os.environ["LOP_RUN_TOKEN"] == "secret-run-token"
    cleaned = strip_run_credentials(dict(os.environ))
    assert "RADIENT_API_KEY" not in cleaned and "LOP_RUN_TOKEN" not in cleaned


def test_provenance_env_without_git_and_forge_cli_env_strip_run_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.guardrails import provenance

    monkeypatch.setenv("RADIENT_API_KEY", "secret-model-token")
    monkeypatch.setenv("LOP_RUN_TOKEN", "secret-run-token")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/tmp/should-be-filtered")
    e1 = provenance._env_without_git()
    e2 = provenance._forge_cli_env("gh")
    for env in (e1, e2):
        assert "RADIENT_API_KEY" not in env
        assert "LOP_RUN_TOKEN" not in env
    assert os.environ["RADIENT_API_KEY"] == "secret-model-token"
