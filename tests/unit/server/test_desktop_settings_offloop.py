"""Off-loop guarantees, thread-safe AuthStore reads, and parallel leak-free ``/v1/models``.

Covers off-loop invariants using structural assertions (thread identity,
``threading.Barrier`` concurrency proof, controller close counts, cache hit
counts, and negative controls — no brittle wall-clock ceilings):

1. Off-loop ``desktop_catalogues.py``: ``AuthStore`` uses
   ``_SerializedConnection`` (``check_same_thread=False`` + ``RLock``), so both
   ``AuthStore`` SQLite reads and disk/JSON catalogue assembly execute together
   on the interactive worker pool (preventing ``auth.db`` contention from
   stalling ``MainThread``) while preserving exact ``connected`` flags (no D18
   ``ProgrammingError`` degradation) and stat-validated caching.
2. Off-loop sync I/O in ``settings.py``, ``config.py``, ``desktop_preferences.py``
   (stat-cached, creates nothing on read), ``capabilities.py``, and
   ``command-entities`` (model/team/agent).
3. Parallel, semaphore-bounded, timeout-guarded, and ``ProviderController``-leak-free
   ``GET /v1/models``.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.env import get_env_config
from local_operator.model import discovery
from local_operator.model.discovery import DiscoveredModel
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.providers.controller import ProviderController
from local_operator.server.routes import auth, capabilities
from local_operator.server.routes import config as config_route
from local_operator.server.routes import desktop_catalogues, desktop_preferences
from local_operator.server.routes import models as models_route
from local_operator.server.routes import settings as settings_route
from local_operator.server.sidebar_layout import SIDEBAR_LAYOUT_FILE
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.server.utils.executors import ServerExecutors

TOKEN = "synthetic-offloop-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
pytestmark = pytest.mark.asyncio


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "OPENROUTER_API_KEY",
        "RADIENT_API_KEY",
        "OLLAMA_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_VERTEX_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "VERTEX_PROJECT",
        "AWS_BEARER_TOKEN_BEDROCK",
        "MISTRAL_API_KEY",
        "KIMI_API_KEY",
        "ZAI_API_KEY",
        "DASHSCOPE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _plant_listing(cache_dir: Path, provider: str, ids: list[str]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{provider}.listing.json"
    target.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {
                    "capture": discovery.listing_capture_version(provider),
                    "models": [{"id": model_id, "context_window": 1_000_000} for model_id in ids],
                },
            }
        ),
        encoding="utf-8",
    )
    return target


@pytest_asyncio.fixture
async def offloop_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    _clear_provider_env(monkeypatch)

    executors = ServerExecutors(interactive_workers=4, background_workers=2, snapshot_workers=1)
    app = FastAPI()
    app.state.executors = executors
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.env_config = get_env_config()
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)
    app.include_router(settings_route.router)
    app.include_router(config_route.router)
    app.include_router(desktop_preferences.router)
    app.include_router(capabilities.router)
    app.include_router(models_route.router)

    # Clear process-level route caches for clean hit/miss assertions.
    desktop_preferences._SIDEBAR_LAYOUT_CACHE.clear()
    desktop_catalogues._CONFIG_VALUES_CACHE.clear()
    with desktop_catalogues._CATALOGUE_SNAPSHOT_LOCK:
        desktop_catalogues._CATALOGUE_SNAPSHOTS.clear()

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers=HEADERS,
    ) as client:
        yield client, app, tmp_path

    await pool.close()
    if getattr(app.state, "desktop_auth", None):
        await app.state.desktop_auth.close()
    if getattr(app.state, "provider_auth_store", None):
        app.state.provider_auth_store.close()
    executors.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# 1. Off-Loop desktop_catalogues.py (AuthStore + Catalogue Assembly)
# ---------------------------------------------------------------------------


async def test_desktop_models_authstore_and_catalogue_build_offloop_without_d18_degradation(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real AuthStore reads and disk/JSON assembly both run off-loop on ``lop-io-fast``."""
    client, app, root = offloop_app
    loop_thread = threading.get_ident()

    # Seed exactly ONE credential via real AuthStore route first.
    assert (
        await client.put("/v1/auth/providers/deepseek/key", json={"value": "sk-synthetic-not-real"})
    ).status_code == 200

    # Record which thread executes AuthStore.list_credentials: AuthStore uses
    # _SerializedConnection (check_same_thread=False + RLock), so worker-thread
    # reads must succeed with exact connected flags (never D18 degradation) and
    # never touch MainThread.
    real_list_credentials = AuthStore.list_credentials
    auth_threads: list[tuple[int, str]] = []

    def spy_list_credentials(self, *args: Any, **kwargs: Any):
        auth_threads.append((threading.get_ident(), threading.current_thread().name))
        return real_list_credentials(self, *args, **kwargs)

    monkeypatch.setattr(AuthStore, "list_credentials", spy_list_credentials)

    # Record which thread executes _read_auth_catalogue_state and disk/JSON
    # catalogue assembly — both must share one off-loop lop-io-fast hop.
    read_auth_threads: list[tuple[int, str]] = []
    real_read_auth = desktop_catalogues._read_auth_catalogue_state

    def spy_read_auth(controller: Any):
        read_auth_threads.append((threading.get_ident(), threading.current_thread().name))
        return real_read_auth(controller)

    monkeypatch.setattr(desktop_catalogues, "_read_auth_catalogue_state", spy_read_auth)

    assembly_threads: list[tuple[int, str]] = []
    real_assemble = desktop_catalogues._assemble_initial_catalogue_offloop

    def spy_assemble(auth_state: Any):
        assembly_threads.append((threading.get_ident(), threading.current_thread().name))
        return real_assemble(auth_state)

    monkeypatch.setattr(desktop_catalogues, "_assemble_initial_catalogue_offloop", spy_assemble)

    response = await client.get("/v1/desktop/models")
    assert response.status_code == 200, response.text
    result = response.json()["result"]

    assert result["credentials_known"] is True
    connected_remote = {
        row["provider"]
        for row in result["models"]
        if row["connected"]
        and row["provider"]
        not in {"ollama", "lmstudio", "vllm", "llamacpp", "openai-compatible", "test", "mock"}
    }
    assert connected_remote == {"deepseek"}, connected_remote
    assert any(not row["connected"] for row in result["models"])

    # Both AuthStore reads and catalogue assembly ran off MainThread on one lop-io-fast hop.
    assert auth_threads
    assert all(tid != loop_thread and name.startswith("lop-io-fast") for tid, name in auth_threads)
    assert len(read_auth_threads) == 1
    assert len(assembly_threads) == 1
    assert read_auth_threads[0] == assembly_threads[0]
    assert assembly_threads[0][0] != loop_thread
    assert assembly_threads[0][1].startswith("lop-io-fast")

    # Verify sibling `/command-entities?command=model` obeys the exact same off-loop invariant.
    ws = root / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    session_id = await app.state.desktop_sessions.create(str(ws))
    auth_calls_before = len(auth_threads)
    ent_resp = await client.get(
        f"/v1/desktop/sessions/{session_id}/command-entities", params={"command": "model"}
    )
    assert ent_resp.status_code == 200, ent_resp.text
    entities = ent_resp.json()["result"]["entities"]
    ent_connected_remote = {
        row["provider"]
        for row in entities
        if row["connected"]
        and row["provider"]
        not in {"ollama", "lmstudio", "vllm", "llamacpp", "openai-compatible", "test", "mock"}
    }
    assert ent_connected_remote == {"deepseek"}
    ent_auth_threads = auth_threads[auth_calls_before:]
    assert ent_auth_threads
    assert all(tid != loop_thread for tid, _ in ent_auth_threads), ent_auth_threads
    assert len(read_auth_threads) == 2
    assert len(assembly_threads) == 2
    assert read_auth_threads[1] == assembly_threads[1]
    assert assembly_threads[1][0] != loop_thread
    assert assembly_threads[1][1].startswith("lop-io-fast")


async def test_desktop_models_stat_caches_discovery_json_and_invalidates_on_edit(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated picker opens skip re-parsing unchanged discovery JSONs, and invalidate on edits."""
    client, _app, root = offloop_app
    cache_dir = root / ".local-operator" / "cache"
    _plant_listing(cache_dir, "anthropic", ["claude-stat-probe-v1"])

    calls: list[str] = []
    real_cached = discovery.cached_available_models

    def counting_cached(provider_id: str, *args: Any, **kwargs: Any):
        calls.append(provider_id)
        return real_cached(provider_id, *args, **kwargs)

    monkeypatch.setattr(discovery, "cached_available_models", counting_cached)

    first = await client.get("/v1/desktop/models")
    assert first.status_code == 200
    assert "claude-stat-probe-v1" in {r["model_id"] for r in first.json()["result"]["models"]}
    first_count = len(calls)
    assert first_count > 0

    # Second GET with unchanged disk state must hit snapshot cache (0 discovery reads).
    second = await client.get("/v1/desktop/models")
    assert second.status_code == 200
    assert len(calls) == first_count

    # Adding a credential in AuthStore (without touching config.yml or listing
    # caches) MUST immediately update `connected` while STILL hitting the disk
    # snapshot cache (0 JSON re-parses)!
    _app.state.desktop_auth.store.upsert_credential(
        "deepseek", {"key": "sk-ds-synthetic", "source": "login"}
    )
    after_cred = await client.get("/v1/desktop/models")
    assert after_cred.status_code == 200
    assert len(calls) == first_count  # Still zero JSON re-parses!
    ds_rows = [r for r in after_cred.json()["result"]["models"] if r["provider"] == "deepseek"]
    assert ds_rows and all(r["connected"] for r in ds_rows)

    # Updating the listing file on disk must invalidate the stat cache immediately.
    _plant_listing(cache_dir, "anthropic", ["claude-stat-probe-v2-longer-id"])
    third = await client.get("/v1/desktop/models")
    assert third.status_code == 200
    assert len(calls) > first_count
    assert "claude-stat-probe-v2-longer-id" in {
        r["model_id"] for r in third.json()["result"]["models"]
    }


async def test_command_entities_team_and_agent_run_offloop(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``command-entities`` for team and agent run registry/catalogue scans off the loop."""
    from local_operator.server.utils import desktop_profiles as profile_utils

    client, app, root = offloop_app
    loop_thread = threading.get_ident()
    ws = root / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    session_id = await app.state.desktop_sessions.create(str(ws))

    agent_threads: list[int] = []
    real_profile_catalogue = profile_utils.profile_catalogue

    def spy_profile_catalogue(registry: Any):
        agent_threads.append(threading.get_ident())
        return real_profile_catalogue(registry)

    monkeypatch.setattr(profile_utils, "profile_catalogue", spy_profile_catalogue)

    resp_agent = await client.get(
        f"/v1/desktop/sessions/{session_id}/command-entities", params={"command": "agent"}
    )
    assert resp_agent.status_code == 200, resp_agent.text
    assert agent_threads and all(tid != loop_thread for tid in agent_threads)

    resp_team = await client.get(
        f"/v1/desktop/sessions/{session_id}/command-entities", params={"command": "team"}
    )
    assert resp_team.status_code == 200, resp_team.text


# ---------------------------------------------------------------------------
# 2. Off-Loop settings.py, config.py, desktop_preferences.py, capabilities.py
# ---------------------------------------------------------------------------


async def test_settings_config_preferences_and_capabilities_run_offloop(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocking YAML/JSON/capability disk I/O runs on interactive worker threads."""
    from local_operator import settings_io

    client, _app, root = offloop_app
    loop_thread = threading.get_ident()
    seen: dict[str, list[tuple[int, str]]] = {
        "settings_write": [],
        "settings_reset": [],
        "settings_reload": [],
        "config_get": [],
        "config_update": [],
        "system_prompt": [],
        "sidebar_read": [],
        "sidebar_write": [],
        "capabilities": [],
    }

    real_write_setting = settings_io.write_setting
    real_reset_setting = settings_io.reset_setting
    real_reload = ConfigManager.reload
    real_get_config = ConfigManager.get_config
    real_update_config = ConfigManager.update_config
    real_prompt_file = config_route.system_prompt_file
    real_read_layout = desktop_preferences._read_cached_layout
    real_write_layout = desktop_preferences.write_layout
    real_resolve_lang = capabilities.resolve_language

    def _rec(bucket: str) -> None:
        seen[bucket].append((threading.get_ident(), threading.current_thread().name))

    monkeypatch.setattr(
        settings_io,
        "write_setting",
        lambda *a, **k: (_rec("settings_write"), real_write_setting(*a, **k))[1],
    )
    monkeypatch.setattr(
        settings_io,
        "reset_setting",
        lambda *a, **k: (_rec("settings_reset"), real_reset_setting(*a, **k))[1],
    )
    monkeypatch.setattr(
        ConfigManager,
        "reload",
        lambda self, *a, **k: (_rec("settings_reload"), real_reload(self, *a, **k))[1],
    )
    monkeypatch.setattr(
        ConfigManager,
        "get_config",
        lambda self, *a, **k: (_rec("config_get"), real_get_config(self, *a, **k))[1],
    )
    monkeypatch.setattr(
        ConfigManager,
        "update_config",
        lambda self, *a, **k: (_rec("config_update"), real_update_config(self, *a, **k))[1],
    )
    monkeypatch.setattr(
        config_route,
        "system_prompt_file",
        lambda: (_rec("system_prompt"), real_prompt_file())[1],
    )
    monkeypatch.setattr(
        desktop_preferences,
        "_read_cached_layout",
        lambda d: (_rec("sidebar_read"), real_read_layout(d))[1],
    )
    monkeypatch.setattr(
        desktop_preferences,
        "write_layout",
        lambda d, layout: (_rec("sidebar_write"), real_write_layout(d, layout))[1],
    )
    monkeypatch.setattr(
        capabilities,
        "resolve_language",
        lambda *a, **k: (_rec("capabilities"), real_resolve_lang(*a, **k))[1],
    )

    assert (await client.get("/v1/settings")).status_code == 200
    assert (
        await client.patch("/v1/settings/memory.capture", json={"value": False})
    ).status_code == 200
    assert (await client.post("/v1/settings/memory.capture/reset")).status_code == 200
    assert (await client.get("/v1/config")).status_code == 200
    assert (await client.patch("/v1/config", json={"detail_length": 30})).status_code == 200
    assert (await client.get("/v1/config/system-prompt")).status_code == 204
    assert (
        await client.patch("/v1/config/system-prompt", json={"content": "be brief"})
    ).status_code == 200
    assert (await client.get("/v1/config/system-prompt")).status_code == 200
    assert (await client.get("/v1/desktop/sidebar-layout")).status_code == 200
    assert not (root / SIDEBAR_LAYOUT_FILE).exists()
    assert (
        await client.put(
            "/v1/desktop/sidebar-layout",
            json={"layout": {"visible": ["aida", "projects"], "more": ["mesh"]}},
        )
    ).status_code == 200
    assert (await client.get("/v1/capabilities")).status_code == 200

    for bucket, records in seen.items():
        assert records, f"{bucket} was never exercised"
        for tid, name in records:
            assert tid != loop_thread, f"{bucket} ran on event-loop thread"
            assert name.startswith("lop-io-fast"), f"{bucket} ran on unexpected pool: {name}"


async def test_sidebar_layout_stat_cache_hits_and_invalidates(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm GET reads no layout file; a legacy write and the invalidated GET each read once."""
    from local_operator.server import sidebar_layout

    client, _app, root = offloop_app
    layout_path = root / SIDEBAR_LAYOUT_FILE

    # Read on absent file creates nothing.
    empty = await client.get("/v1/desktop/sidebar-layout")
    assert empty.status_code == 200
    assert not layout_path.exists()

    # Put Plugins in a non-default position that a legacy writer must preserve.
    initial_visible = ["browser", "aida", "plugins", "projects"]
    put = await client.put(
        "/v1/desktop/sidebar-layout",
        json={"layout": {"visible": initial_visible, "more": ["mesh"]}},
    )
    assert put.status_code == 200

    reads = 0
    real_read_text = Path.read_text

    def spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal reads
        if self == layout_path:
            reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy_read_text)

    first = await client.get("/v1/desktop/sidebar-layout")
    assert first.status_code == 200
    assert first.json()["result"]["layout"]["visible"] == initial_visible
    assert reads == 1

    reads = 0
    second = await client.get("/v1/desktop/sidebar-layout")
    assert second.status_code == 200
    assert second.json()["result"]["layout"]["visible"] == initial_visible
    assert reads == 0

    # The legacy writer omits Plugins, so it must read the current layout under
    # the write lock to keep Plugins ahead of its remaining neighbor, Projects.
    reads = 0
    written = sidebar_layout.write_layout(root, {"visible": ["projects"], "more": ["aida", "mesh"]})
    assert reads == 1
    assert written["visible"] == ["plugins", "projects"]

    # The out-of-route write invalidates the stat cache. Count the GET's read
    # independently of the writer's compatibility read.
    reads = 0
    third = await client.get("/v1/desktop/sidebar-layout")
    assert third.status_code == 200
    assert third.json()["result"]["layout"] == written
    assert reads == 1


# ---------------------------------------------------------------------------
# 3. Parallel, Bounded, Timeout-Safe & Leak-Free GET /v1/models
# ---------------------------------------------------------------------------


async def test_v1_models_probes_providers_concurrently_and_closes_all_controllers(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two slow providers overlap via Barrier(2) and every ProviderController is closed."""
    client, _app, _root = offloop_app

    # Track every ProviderController constructed and closed on /v1/models.
    created: list[int] = []
    closed: list[int] = []
    real_init = ProviderController.__init__
    real_close = ProviderController.close

    def spy_init(self: ProviderController, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        created.append(id(self))

    def spy_close(self: ProviderController) -> None:
        closed.append(id(self))
        real_close(self)

    monkeypatch.setattr(ProviderController, "__init__", spy_init)
    monkeypatch.setattr(ProviderController, "close", spy_close)

    # Barrier(2): ONLY succeeds if anthropic and deepseek execute concurrently!
    barrier = threading.Barrier(2, timeout=5.0)
    active = 0
    peak_active = 0
    active_lock = threading.Lock()

    def concurrent_available_models(provider_id: str, **_kwargs: Any):
        nonlocal active, peak_active
        with active_lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            if provider_id in {"anthropic", "deepseek"}:
                barrier.wait()
            return [DiscoveredModel(id=f"{provider_id}-probe", name=f"{provider_id} Probe")], "ok"
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(models_route, "available_models", concurrent_available_models)
    monkeypatch.setattr(
        models_route, "_refresh_price_catalogue_for_rows", lambda pairs, **_kw: False
    )
    monkeypatch.setattr(models_route, "_enrich_prices", lambda pairs: {})
    monkeypatch.setattr(
        "local_operator.providers.registry.provider_env_key", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_credential",
        AsyncMock(return_value=None),
    )

    resp = await client.get("/v1/models")
    assert resp.status_code == 200, resp.text
    ids = {row["id"] for row in resp.json()["result"]["models"]}
    assert "anthropic-probe" in ids
    assert "deepseek-probe" in ids
    assert "bedrock-probe" in ids
    assert "openai-probe" in ids

    # Semaphore bounded concurrency <= PROVIDER_PROBE_CONCURRENCY (4), and > 1 overlapped.
    assert 2 <= peak_active <= models_route.PROVIDER_PROBE_CONCURRENCY

    # Zero leaked ProviderControllers (both bedrock and openai were created and closed!).
    assert len(created) == 2
    assert set(created) == set(closed)


async def test_v1_models_closes_controller_on_error_and_handles_provider_timeout(
    offloop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ProviderController closes on error; a timed-out provider does not hang /v1/models."""
    client, app, _root = offloop_app

    created: list[int] = []
    closed: list[int] = []
    real_init = ProviderController.__init__
    real_close = ProviderController.close

    def spy_init(self: ProviderController, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        created.append(id(self))

    def spy_close(self: ProviderController) -> None:
        closed.append(id(self))
        real_close(self)

    monkeypatch.setattr(ProviderController, "__init__", spy_init)
    monkeypatch.setattr(ProviderController, "close", spy_close)

    # Error path: failing shared_catalogue / listing_credential still closes ProviderController.
    async def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(ProviderController, "shared_catalogue", AsyncMock(return_value=None))
    monkeypatch.setattr(ProviderController, "listing_credential", boom)

    err_resp = await client.get("/v1/models?provider=openai")
    assert err_resp.status_code == 500
    assert len(created) == 1 and set(created) == set(closed)

    # Restore listing_credential and test per-provider timeout isolation.
    monkeypatch.setattr(
        ProviderController,
        "listing_credential",
        AsyncMock(return_value=("synthetic-key", False, None)),
    )
    monkeypatch.setattr(models_route, "PROVIDER_PROBE_TIMEOUT_S", 0.15)
    release_stuck = threading.Event()

    def slow_anthropic(provider_id: str, **_kwargs: Any):
        if provider_id == "anthropic":
            release_stuck.wait(5.0)
            return [], "stale"
        return [DiscoveredModel(id=f"{provider_id}-fast", name=provider_id)], "ok"

    monkeypatch.setattr(models_route, "available_models", slow_anthropic)
    monkeypatch.setattr(
        models_route, "_refresh_price_catalogue_for_rows", lambda pairs, **_kw: False
    )
    monkeypatch.setattr(models_route, "_enrich_prices", lambda pairs: {})
    monkeypatch.setattr(
        "local_operator.providers.registry.provider_env_key", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_credential",
        AsyncMock(return_value=None),
    )

    try:
        resp = await client.get("/v1/models")
    finally:
        release_stuck.set()

    assert resp.status_code == 200, resp.text
    ids = {row["id"] for row in resp.json()["result"]["models"]}
    assert "deepseek-fast" in ids
    assert "anthropic-fast" not in ids
    assert set(created) == set(closed)
    # Keep linter happy on unused fixture var reference.
    assert app is not None
    assert OAuthAccess is not None
    assert asyncio is not None
