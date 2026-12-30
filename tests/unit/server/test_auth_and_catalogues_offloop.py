"""Regression tests proving auth.db lock contention never stalls MainThread.

Phase 6 WS1:
- ``GET /v1/auth/providers``, ``GET /v1/desktop/models`` (both initial and live),
  ``GET /v1/desktop/sessions/{id}/command-entities?command=model``, and mutating
  ``routes/auth.py`` routes (``save_key``, ``logout``, ``bedrock_connect``,
  ``bedrock_sso_login``) execute all synchronous ``AuthStore`` and disk calls
  off ``MainThread`` on ``executors.interactive`` (``lop-io-fast*``).
- While ``host.store._conn.lock`` is held by another thread, concurrent
  ``GET /health`` responds in well under 100 ms while ``GET /v1/auth/providers``
  and ``GET /v1/desktop/models`` wait safely on the worker pool.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.env import get_env_config
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.bedrock import login as bedrock_login
from local_operator.providers.bedrock import profiles as bedrock_profiles
from local_operator.providers.bedrock import sso_login as bedrock_sso_login
from local_operator.server.routes import auth, desktop_catalogues, health
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.server.utils.executors import ServerExecutors

TOKEN = "synthetic-auth-offloop-token"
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


@pytest_asyncio.fixture
async def nonblocking_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)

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


async def test_held_auth_store_lock_does_not_block_health_during_providers_and_models(
    nonblocking_app,
) -> None:
    """Holding ``AuthStore._conn.lock`` must never freeze MainThread for ``/health``."""
    client, app, root = nonblocking_app

    # Seed one real credential so DesktopAuth + AuthStore are initialized.
    put_resp = await client.put(
        "/v1/auth/providers/deepseek/key", json={"value": "sk-synthetic-not-real"}
    )
    assert put_resp.status_code == 200, put_resp.text

    # Warm `/health` once so its process-level install-identity TTL cache is populated
    # before we pin `AuthStore._conn.lock` (avoids measuring one-time cold disk/metadata
    # lookup instead of MainThread responsiveness).
    warm_health = await client.get("/health")
    assert warm_health.status_code == 200

    ws = root / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    session_id = await app.state.desktop_sessions.create(str(ws))

    host = app.state.desktop_auth
    store_lock = host.store._conn.lock

    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def _hold_store_lock() -> None:
        with store_lock:
            lock_acquired.set()
            # Keep the AuthStore mutex pinned until the main task verifies
            # /health stays snappy while /v1/auth/providers & /v1/desktop/models wait.
            release_lock.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_store_lock, name="test-auth-lock-holder", daemon=True)
    holder.start()
    assert lock_acquired.wait(timeout=2.0)

    providers_task = asyncio.create_task(client.get("/v1/auth/providers"))
    models_task = asyncio.create_task(client.get("/v1/desktop/models"))
    entities_task = asyncio.create_task(
        client.get(
            f"/v1/desktop/sessions/{session_id}/command-entities",
            params={"command": "model"},
        )
    )
    try:
        # Let all three requests enter their interactive worker threads and block
        # on ``AuthStore._conn.lock``.
        await asyncio.sleep(0.05)
        assert not providers_task.done()
        assert not models_task.done()
        assert not entities_task.done()

        # Event loop must stay completely responsive while all three wait on auth.db.
        t0 = time.monotonic()
        health_resp = await client.get("/health")
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert health_resp.status_code == 200
        assert elapsed_ms < 100.0, f"/health blocked by auth.db lock ({elapsed_ms:.1f} ms)"
        assert not providers_task.done()
        assert not models_task.done()
        assert not entities_task.done()
    finally:
        release_lock.set()
        holder.join(timeout=2.0)
        # Always settle in-flight requests before fixture teardown closes sessions.
        responses = await asyncio.gather(
            providers_task, models_task, entities_task, return_exceptions=True
        )

    providers_resp, models_resp, entities_resp = responses
    assert not isinstance(providers_resp, BaseException), providers_resp
    assert not isinstance(models_resp, BaseException), models_resp
    assert not isinstance(entities_resp, BaseException), entities_resp
    assert providers_resp.status_code == 200, providers_resp.text
    assert models_resp.status_code == 200, models_resp.text
    assert entities_resp.status_code == 200, entities_resp.text

    providers_rows = providers_resp.json()["result"]["providers"]
    assert {row["id"] for row in providers_rows if row["has_credential"]} == {"deepseek"}

    models_result = models_resp.json()["result"]
    assert models_result["credentials_known"] is True
    connected_remote = {
        row["provider"]
        for row in models_result["models"]
        if row["connected"]
        and row["provider"]
        not in {"ollama", "lmstudio", "vllm", "llamacpp", "openai-compatible", "test", "mock"}
    }
    assert connected_remote == {"deepseek"}


async def test_auth_routes_run_store_and_disk_work_on_interactive_pool(
    nonblocking_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auth routes run store and disk I/O off MainThread on ``lop-io-fast``."""
    client, _app, _root = nonblocking_app
    loop_thread = threading.get_ident()

    recorded: dict[str, list[tuple[int, str]]] = {
        "upsert": [],
        "list": [],
        "delete_for_provider": [],
        "bedrock_region": [],
        "bedrock_profiles": [],
    }

    real_upsert = AuthStore.upsert_credential
    real_list = AuthStore.list_credentials
    real_delete_provider = AuthStore.delete_credentials_for_provider

    def spy_upsert(self, *args: Any, **kwargs: Any):
        recorded["upsert"].append((threading.get_ident(), threading.current_thread().name))
        return real_upsert(self, *args, **kwargs)

    def spy_list(self, *args: Any, **kwargs: Any):
        recorded["list"].append((threading.get_ident(), threading.current_thread().name))
        return real_list(self, *args, **kwargs)

    def spy_delete_provider(self, *args: Any, **kwargs: Any):
        recorded["delete_for_provider"].append(
            (threading.get_ident(), threading.current_thread().name)
        )
        return real_delete_provider(self, *args, **kwargs)

    monkeypatch.setattr(AuthStore, "upsert_credential", spy_upsert)
    monkeypatch.setattr(AuthStore, "list_credentials", spy_list)
    monkeypatch.setattr(AuthStore, "delete_credentials_for_provider", spy_delete_provider)

    # 1. save_key
    save_resp = await client.put(
        "/v1/auth/providers/deepseek/key", json={"value": "sk-synthetic-not-real"}
    )
    assert save_resp.status_code == 200, save_resp.text
    assert recorded["upsert"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast") for tid, name in recorded["upsert"]
    )

    # 2. providers
    recorded["list"].clear()
    prov_resp = await client.get("/v1/auth/providers")
    assert prov_resp.status_code == 200, prov_resp.text
    assert recorded["list"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast") for tid, name in recorded["list"]
    )

    # 3. logout
    logout_resp = await client.delete("/v1/auth/providers/deepseek/credentials")
    assert logout_resp.status_code == 200, logout_resp.text
    assert recorded["delete_for_provider"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast")
        for tid, name in recorded["delete_for_provider"]
    )

    # 4. bedrock_connect (region resolution + store write)
    def spy_effective_region(inp: Any) -> str:
        recorded["bedrock_region"].append((threading.get_ident(), threading.current_thread().name))
        return getattr(inp, "region", None) or "us-east-1"

    monkeypatch.setattr(bedrock_login, "effective_region", spy_effective_region)
    recorded["upsert"].clear()
    connect_resp = await client.put(
        "/v1/auth/providers/bedrock/connection",
        json={
            "method": "api_key",
            "region": "us-east-1",
            "api_key": "synthetic-bedrock-token",
        },
    )
    assert connect_resp.status_code == 200, connect_resp.text
    assert recorded["bedrock_region"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast")
        for tid, name in recorded["bedrock_region"]
    )
    assert recorded["upsert"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast") for tid, name in recorded["upsert"]
    )

    # 5. bedrock_sso_login (profile scan + aws CLI lookup)
    def spy_list_profiles() -> list[bedrock_profiles.AwsProfile]:
        recorded["bedrock_profiles"].append(
            (threading.get_ident(), threading.current_thread().name)
        )
        return [
            bedrock_profiles.AwsProfile(
                name="synthetic-sso",
                kind="sso",
                region="us-east-1",
            )
        ]

    monkeypatch.setattr(bedrock_profiles, "list_profiles", spy_list_profiles)
    monkeypatch.setattr(bedrock_sso_login, "refusal", lambda _kind: "aws_cli_missing")

    sso_resp = await client.post(
        "/v1/auth/providers/bedrock/sso-login", json={"profile": "synthetic-sso"}
    )
    assert sso_resp.status_code == 422, sso_resp.text
    assert recorded["bedrock_profiles"]
    assert all(
        tid != loop_thread and name.startswith("lop-io-fast")
        for tid, name in recorded["bedrock_profiles"]
    )
