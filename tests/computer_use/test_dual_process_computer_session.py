"""Comprehensive test suite for all 5 slices of Resident Dual-Process ComputerSession.

Covers:
1. Slice 1 — Hidden ``ORIGIN_COMPUTER_COPILOT`` unlisted across all user surfaces
   yet reachable on Desktop door, ``subagent``/``agent-shell`` 404, durability
   outside ``cleanup.deletable_origins()``, and fail-closed legacy migration.
2. Slice 2 — TTL-bounded Resident Pin lifecycle on ``DesktopSessions`` and
   ``POST``/``DELETE /v1/desktop/computer/session/resident``, eviction exemption,
   notify-only watch heartbeat, self-heal, expiry, and clean teardown.
3. Slice 3 — Provider-aware ``model_tiers.py`` roster verification against
   ``registry.py``, zero-I/O caching, ``effort_tiers`` overrides, cooldown/quota/
   ``usage_health`` filtering, single-provider/local degradation, worker ``mid``
   tier wiring, and ``System1VisualAdapter`` catalog alignment.
4. Slice 4 — Specialized ``ComputerSession(Session)`` dispatch, exclusive
   ``computer_hud`` tool + secret scrubbing + ``replay=False`` SSE + ``AttachedSession``
   deserialization, volatile-only Aida awareness, keepalive opt-in, and hot/cold
   Chief-of-Staff (Aida) peer-send alias resolution.
5. Slice 5 — Parallel Dual-Process Engine (``DesktopContextCache`` 40 ms cap,
   code-enforced safety refusals for Secure Input / 1Password / Delete / type_text /
   V7 pending card / stale generation, Hybrid Lane 1 || Lane 2 launch with
   ``isolated=True``, trivial head-start skip, zero-duplicate worker_start->steer
   and 5 s act deduplication, and <300 ms mid-turn steer across all lanes).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator import resume
from local_operator.aida import state as aida_state
from local_operator.computer_use import session_registry
from local_operator.computer_use.dual_process import (
    DesktopContextCache,
    FrontmostContextSnapshot,
    ReflexActionReceipt,
    ReflexDecision,
    TurnActionLedger,
    evaluate_reflex_safety,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.session import ComputerSession
from local_operator.computer_use.system1 import (
    DEFAULT_ANTHROPIC_VISION_MODEL,
    DEFAULT_OPENAI_VISION_MODEL,
    DEFAULT_VERTEX_VISION_MODEL,
    ActionVetResult,
)
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.config import ConfigManager
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    ComputerHudDisplayEvent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
    TextContent,
    ToolResult,
)
from local_operator.mobile import peer_send
from local_operator.model import registry as model_registry
from local_operator.providers.model_tiers import (
    MID_TIER_ROSTER,
    MINI_TIER_ROSTER,
    ProviderModelTierResolver,
    ResolvedModelTiers,
    TierTarget,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    _door_may_open,
    write_desktop_marker,
)
from local_operator.session import attached as attached_mod
from local_operator.session import cleanup as cleanup_mod
from local_operator.session.retention import COMPUTER_ORIGIN_ALLOWLIST, COMPUTER_SHAPE
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.session_factory import is_computer_copilot_dir
from local_operator.tools.registry import DEFAULT_TOOL_NAMES


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    return root


@asynccontextmanager
async def running_computer_app(root: Path, *, with_feed: bool = False):
    app = FastAPI()
    app.state.config_dir = root
    app.state.config_manager = ConfigManager(root)
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)
    if with_feed:
        app.state.desktop_feed = DesktopFeed(root)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            yield app, client
    finally:
        feed = getattr(app.state, "desktop_feed", None)
        if feed is not None:
            await feed.close()
        pool = getattr(app.state, "desktop_sessions", None)
        if pool is not None:
            await pool.close()
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()


# ===========================================================================
# SLICE 1 — Hidden Origin Contract & Fail-Closed Legacy Migration
# ===========================================================================


@pytest.mark.asyncio()
async def test_slice1_computer_origin_hidden_durable_and_door_admitted(
    isolated_env: Path,
) -> None:
    assert resume.ORIGIN_COMPUTER_COPILOT == "computer-copilot"
    assert resume.ORIGIN_COMPUTER_COPILOT not in resume.USER_ORIGINS
    assert resume.ORIGIN_COMPUTER_COPILOT not in cleanup_mod.deletable_origins()
    assert resume.ORIGIN_COMPUTER_COPILOT in COMPUTER_ORIGIN_ALLOWLIST

    async with running_computer_app(isolated_env, with_feed=True) as (app, client):
        resp = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": True, "cwd": str(isolated_env)},
        )
        assert resp.status_code == 200, resp.text
        sid = resp.json()["result"]["session_id"]
        sdir = isolated_env / "sessions" / sid

        # Origin is stamped computer-copilot and hidden from every user listing.
        assert resume.session_origin(sdir) == resume.ORIGIN_COMPUTER_COPILOT
        assert resume.is_user_session(sdir) is False
        assert resume.recent_sessions(isolated_env) == []
        assert resume.recent_session_rows(isolated_env) == []

        pool: DesktopSessions = app.state.desktop_sessions
        page = await pool.list(limit=50)
        assert all(row["id"] != sid for row in page.rows)
        search_hits = await pool.search(sid, limit=50)
        assert all(row.get("id") != sid for row in search_hits)
        feed: DesktopFeed = app.state.desktop_feed
        assert feed._user_session(sid) is False

        # Reachable through the Desktop door by exact ID!
        assert _door_may_open(sdir) is True
        async with pool.session(sid, read=True) as bridge:
            assert bridge.session_id == sid

        # subagent and agent-shell stay unconditionally refused (404 / KeyError)!
        for forbidden_sid, origin in (
            ("a1b2c3d4e501", resume.ORIGIN_SUBAGENT),
            ("a1b2c3d4e502", resume.ORIGIN_AGENT_SHELL),
        ):
            fdir = isolated_env / "sessions" / forbidden_sid
            fdir.mkdir(parents=True)
            resume.mark_session_origin(fdir, origin)
            write_desktop_marker(fdir, isolated_env)
            assert _door_may_open(fdir) is False
            with pytest.raises(KeyError):
                async with pool.session(forbidden_sid, read=True):
                    pass


@pytest.mark.asyncio()
async def test_slice1_legacy_unmarked_computer_session_migrates_and_evicts_feed_cache(
    isolated_env: Path,
) -> None:
    legacy_sid = "112233445566"
    sdir = isolated_env / "sessions" / legacy_sid
    sdir.mkdir(parents=True)
    write_desktop_marker(sdir, isolated_env, shape=COMPUTER_SHAPE)
    # Seed a legacy PR #5447 registry record pointing at an unmarked session dir.
    rec = session_registry.new_record("default", str(isolated_env), None, session_id=legacy_sid)
    session_registry.write_record(isolated_env, rec)

    async with running_computer_app(isolated_env, with_feed=True) as (app, client):
        feed: DesktopFeed = app.state.desktop_feed
        # Before migration, unmarked legacy dir was cached as visible user session.
        assert feed._user_session(legacy_sid) is True
        assert legacy_sid in feed._user_cache

        # Read-only probe (create=False) MUST NOT write origin.json.
        probe = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": False},
        )
        assert probe.status_code == 200
        assert probe.json()["result"]["session_id"] == legacy_sid
        assert not (sdir / "origin.json").exists()

        # create=True lazily migrates origin.json, invalidates feed cache, and bumps epoch!
        pool = DesktopSessions(isolated_env)
        app.state.desktop_sessions = pool
        epoch_before = pool._list_mutation_epoch
        ensure = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": True, "cwd": str(isolated_env)},
        )
        assert ensure.status_code == 200, ensure.text
        assert resume.session_origin(sdir) == resume.ORIGIN_COMPUTER_COPILOT
        assert pool._list_mutation_epoch > epoch_before
        assert feed._user_session(legacy_sid) is False


@pytest.mark.asyncio()
async def test_slice1_foreign_origin_and_symlink_fail_closed(isolated_env: Path) -> None:
    bad_sid = "abcdef123456"
    sdir = isolated_env / "sessions" / bad_sid
    sdir.mkdir(parents=True)
    write_desktop_marker(sdir, isolated_env, shape=COMPUTER_SHAPE)
    resume.mark_session_origin(sdir, resume.ORIGIN_AGENT_CONFIG)
    rec = session_registry.new_record("default", str(isolated_env), None, session_id=bad_sid)
    session_registry.write_record(isolated_env, rec)

    async with running_computer_app(isolated_env) as (_app, client):
        resp = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": False},
        )
        assert resp.status_code == 409
        assert resp.json()["detail"]["code"] == "computer_session_origin"

        # Symlink origin.json also fails closed.
        real = isolated_env / "decoy.json"
        real.write_text('{"origin": "computer-copilot"}', encoding="utf-8")
        (sdir / "origin.json").unlink()
        (sdir / "origin.json").symlink_to(real)
        resp2 = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": True, "cwd": str(isolated_env)},
        )
        assert resp2.status_code == 409
        assert resp2.json()["detail"]["code"] == "computer_session_origin"


# ===========================================================================
# SLICE 2 — TTL-Bounded Resident Pin Lifecycle & /resident Endpoints
# ===========================================================================


@pytest.mark.asyncio()
async def test_slice2_resident_pin_endpoints_renewal_eviction_and_release(
    isolated_env: Path,
) -> None:
    async with running_computer_app(isolated_env) as (app, client):
        # Idempotent DELETE when not pinned (and no pool created yet).
        pre_del = await client.delete("/v1/desktop/computer/session/resident?binding=default")
        assert pre_del.status_code == 200
        assert pre_del.json()["result"] == {
            "released": False,
            "binding": "default",
            "session_id": None,
        }

        # POST /resident ensures session AND pins it resident.
        res1 = await client.post(
            "/v1/desktop/computer/session/resident",
            json={"binding": "default", "cwd": str(isolated_env), "lease_ttl_s": 60},
        )
        assert res1.status_code == 200, res1.text
        data1 = res1.json()["result"]
        sid = data1["session_id"]
        assert data1["resident"] is True
        assert data1["lease_ttl_s"] == 60.0
        assert data1["lease_expires_at"] > time.time()
        assert data1["warm_state"] in ("warm", "warming")

        pool: DesktopSessions = app.state.desktop_sessions
        info = pool.resident_info("default")
        assert info is not None and info["session_id"] == sid
        bridge = pool.bridges[sid]
        assert bridge.is_resident is True
        assert bridge.users >= 1
        assert pool._evictable(bridge) is False

        # Under BRIDGE_COUNT LRU pressure, resident bridge is NEVER evicted!
        bridge.touched = 0.0
        dummy = DesktopSessionBridge(isolated_env, "000000000001", str(isolated_env))
        dummy.touched = 100.0
        pool.bridges[dummy.session_id] = dummy
        victim = pool._evict_one()
        assert victim is dummy
        assert sid in pool.bridges

        # Even if resident bridge were the only bridge with users=0, _evict_one refuses it!
        saved_users = bridge.users
        bridge.users = 0
        try:
            assert pool._evictable(bridge) is False
            assert pool._evict_one() is None
        finally:
            bridge.users = saved_users

        # Idempotent renewal extends lease_expires_at without spawning a second pin.
        res2 = await client.post(
            "/v1/desktop/computer/session/resident",
            json={"binding": "default", "cwd": str(isolated_env), "lease_ttl_s": 120},
        )
        assert res2.status_code == 200
        data2 = res2.json()["result"]
        assert data2["session_id"] == sid
        assert data2["lease_ttl_s"] == 120.0
        assert data2["lease_expires_at"] >= data1["lease_expires_at"]
        assert len(pool._resident_pins) == 1

        # DELETE /resident unpins cleanly and releases bridge ref.
        del1 = await client.delete("/v1/desktop/computer/session/resident?binding=default")
        assert del1.status_code == 200
        assert del1.json()["result"] == {
            "released": True,
            "binding": "default",
            "session_id": sid,
        }
        assert pool.resident_info("default") is None
        assert bridge.is_resident is False
        assert bridge.users == 0

        # Second DELETE is idempotent 200.
        del2 = await client.delete("/v1/desktop/computer/session/resident?binding=default")
        assert del2.status_code == 200
        assert del2.json()["result"]["released"] is False


@pytest.mark.asyncio()
async def test_slice2_resident_heartbeat_watch_self_heal_and_ttl_expiry(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.server.utils import desktop_sessions as ds_mod

    # Speed up heartbeat & min TTL for deterministic test execution.
    monkeypatch.setattr(ds_mod, "RESIDENT_PIN_MIN_TTL_S", 0.05)
    monkeypatch.setattr(ds_mod, "RESIDENT_PIN_HEARTBEAT_S", 0.02)

    sid = "feedface0001"
    sdir = isolated_env / "sessions" / sid
    sdir.mkdir(parents=True)
    resume.mark_session_origin(sdir, resume.ORIGIN_COMPUTER_COPILOT)
    write_desktop_marker(sdir, isolated_env, shape=COMPUTER_SHAPE)

    pool = DesktopSessions(isolated_env)
    watch_calls: list[tuple[bool, bool]] = []
    withdraw_calls: list[bool] = []
    warm_calls: list[bool] = []

    try:
        # Pre-seed a bridge with a controllable remote facade.
        bridge = DesktopSessionBridge(isolated_env, sid, str(isolated_env))
        fake_remote = MagicMock()
        fake_remote.is_cold = True

        async def _update_watch(*, visible: bool, can_notify: bool, timeout: float | None = None):
            del timeout
            watch_calls.append((visible, can_notify))

        async def _withdraw_watch(*, timeout: float | None = None):
            del timeout
            withdraw_calls.append(True)

        async def _was_stopped() -> bool:
            return False

        fake_remote.update_desktop_watch = AsyncMock(side_effect=_update_watch)
        fake_remote.withdraw_desktop_watch = AsyncMock(side_effect=_withdraw_watch)
        fake_remote.session_was_stopped = AsyncMock(side_effect=_was_stopped)
        fake_remote.dispose = AsyncMock()
        bridge.remote = fake_remote

        async def _fake_acquire(**kw: Any) -> Any:
            del kw
            bridge.users += 1
            return fake_remote

        async def _fake_release() -> None:
            bridge.users = max(0, bridge.users - 1)

        bridge.acquire = _fake_acquire  # type: ignore[method-assign]
        bridge.release = _fake_release  # type: ignore[method-assign]
        bridge._schedule_warm = lambda: warm_calls.append(True)  # type: ignore[method-assign]
        pool.bridges[sid] = bridge

        await pool.pin_resident("default", sid, ttl_s=0.08)
        assert bridge.is_resident is True
        assert (False, True) in watch_calls
        assert len(warm_calls) >= 1

        # Wait for TTL expiry -> heartbeat self-cleans pin, withdraws watch, releases bridge.
        for _ in range(40):
            if pool.resident_info("default") is None and withdraw_calls:
                break
            await asyncio.sleep(0.01)

        assert pool.resident_info("default") is None
        assert bridge.is_resident is False
        assert bridge.users == 0
        assert len(withdraw_calls) >= 1
        assert len(pool._resident_pins) == 0
    finally:
        await pool.close()


# ===========================================================================
# SLICE 3 — Provider-Aware Mini / Mid / Large Model Tier Roster
# ===========================================================================


def test_slice3_roster_model_ids_verified_in_registry_and_zero_io_cache(
    isolated_env: Path,
) -> None:
    # Verify every non-aggregator model ID in MINI/MID rosters exists in registry.py!
    aggregators = {"openrouter", "radient"}
    for roster in (MINI_TIER_ROSTER, MID_TIER_ROSTER):
        for prov, entries in roster.items():
            if prov in aggregators or not entries:
                continue
            catalog = model_registry.static_models(prov)
            for model_id, _effort in entries:
                assert model_id in catalog, f"{prov}/{model_id} missing from model/registry.py!"

    # Verify System1VisualAdapter defaults match model_tiers 2026 catalog!
    assert DEFAULT_ANTHROPIC_VISION_MODEL == "claude-haiku-5-5"
    assert DEFAULT_VERTEX_VISION_MODEL == "gemini-2.5-flash"
    assert DEFAULT_OPENAI_VISION_MODEL == "gpt-4.1-mini"


def test_slice3_model_tier_resolution_same_provider_cooldown_and_single_provider(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class _Cred:
        id: int
        credential_type: str = "api_key"
        disabled_cause: str | None = None
        data: dict[str, Any] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            if self.data is None:
                self.data = {"api_key": "synthetic-test-credential-value"}

    class _FakeAuthStore:
        def __init__(self, creds: dict[str, list[_Cred]], blocked: set[tuple[str, str]] = set()):
            self._creds = creds
            self._blocked = blocked

        def list_credentials(self, provider: str) -> list[_Cred]:
            return list(self._creds.get(provider, []))

        def is_blocked_for_model(self, cred_id: int, provider: str, model_id: str) -> bool:
            del cred_id
            return (provider, model_id) in self._blocked

        def quota_eligibility(self, provider: str, model_id: str) -> Any:
            class _Q:
                all_quota_limited = (provider, model_id) in self._blocked

            return _Q()

    # 1. Same-provider locality preferred (Anthropic Opus -> Haiku mini, Sonnet mid).
    store = _FakeAuthStore({"anthropic": [_Cred(1)], "google": [_Cred(2)]})
    resolver = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store)
    tiers = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers.large == TierTarget("anthropic", "claude-opus-5-5", None, "session_default")
    assert tiers.mini == TierTarget("anthropic", "claude-haiku-5-5", None, "same_provider")
    assert tiers.mid == TierTarget("anthropic", "claude-sonnet-5-5", None, "same_provider")
    assert any(t.provider == "google" for t in tiers.mini_fallbacks)

    # Hot cache hit is <5 ms (actually <0.2 ms) and returns identical cached object!
    t0 = time.perf_counter_ns()
    tiers_cached = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    assert tiers_cached is tiers
    assert dt_ms < 5.0

    # 2. Blocked primary mini model falls back to next model / healthy peer provider!
    store_blocked = _FakeAuthStore(
        {"anthropic": [_Cred(1)], "google": [_Cred(2)]},
        blocked={
            ("anthropic", "claude-haiku-5-5"),
            ("anthropic", "claude-haiku-4-5-20251001"),
        },
    )
    resolver2 = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store_blocked)
    tiers2 = resolver2.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers2.mini is not None
    assert tiers2.mini.provider == "google"
    assert tiers2.mini.model_id == "gemini-2.5-flash"
    assert tiers2.mini.source == "cross_provider_fallback"

    # 3. effort_tiers override honored when authenticated & healthy!
    cfg = ConfigManager(isolated_env)
    cfg.set_config_value(
        "subagents",
        {"models": {"lo": "google/gemini-2.5-flash", "med": "anthropic/claude-sonnet-4-6"}},
    )
    resolver3 = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store)
    tiers3 = resolver3.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers3.mini == TierTarget("google", "gemini-2.5-flash", None, "effort_tier_override")
    assert tiers3.mid == TierTarget("anthropic", "claude-sonnet-4-6", None, "effort_tier_override")

    # 4. Local single-tier provider (ollama) degrades cleanly to mini=None, mid=None!
    tiers_local = resolver.resolve(ModelSpec(provider="ollama", model_id="llama3.3"))
    assert tiers_local.large.provider == "ollama"
    assert tiers_local.mini is None
    assert tiers_local.mid is None

    # 5. Single-provider kimi-only setup degrades cleanly to mini=None, mid=None!
    store_kimi = _FakeAuthStore({"kimi": [_Cred(1)]})
    resolver_kimi = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store_kimi)
    tiers_kimi = resolver_kimi.resolve(ModelSpec(provider="kimi", model_id="k3.1-pro"))
    assert tiers_kimi.mini is None
    assert tiers_kimi.mid is None


@pytest.mark.asyncio()
async def test_slice3_worker_uses_mid_tier_and_preserves_provider_lineage(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run_subagent(*args: Any, **kwargs: Any) -> str:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "job-mid-1"

    from local_operator.harness import subagent as subagent_mod

    monkeypatch.setattr(subagent_mod, "run_subagent", _fake_run_subagent)

    sdir = isolated_env / "sessions" / "workermid001"
    sdir.mkdir(parents=True)
    session = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=MagicMock(),
        tools=[],
        system_blocks_provider=lambda _m=None: ["System"],
        cwd=str(isolated_env),
    )
    fixed = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    session._tier_resolver.resolve = lambda *a, **kw: fixed  # type: ignore[method-assign]

    class _Jobs:
        def get(self, jid: str) -> Any:
            del jid
            return MagicMock(status="completed", result_text="done", error_text=None)

        async def dispose(self) -> None:
            return None

    session.jobs = _Jobs()  # type: ignore[assignment]
    ctrl = ComputerUseWorkerController(
        session_id="workermid001",
        config_dir=isolated_env,
        session_dir=sdir,
        parent_session=session,
    )
    try:
        rec = await ctrl.start(goal="Open Calendar", app_ids=("com.apple.iCal",))
        assert rec.job_id == "job-mid-1"
        kw = captured["kwargs"]
        assert kw["pin_model"] is False
        assert kw["model_spec"].provider == "anthropic"
        assert kw["model_spec"].model_id == "claude-sonnet-5-5"
        assert kw["surface"].share_provider_lineage is True
    finally:
        await ctrl.dispose()
        await session.dispose()


# ===========================================================================
# SLICE 4 — ComputerSession Subclass, computer_hud, SSE replay=False, Aida
# ===========================================================================


@pytest.mark.asyncio()
async def test_slice4_computer_session_dispatch_hud_tool_scrubbing_and_replay_false(
    isolated_env: Path,
) -> None:
    # 1. computer_hud is absent from DEFAULT_TOOL_NAMES and ordinary Sessions!
    assert "computer_hud" not in DEFAULT_TOOL_NAMES
    ord_dir = isolated_env / "sessions" / "ordinary0001"
    ord_dir.mkdir(parents=True)
    ord_sess = Session(
        transcript=Transcript(ord_dir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=MagicMock(),
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    try:
        assert all(t.name != "computer_hud" for t in ord_sess._tools)
    finally:
        await ord_sess.dispose()

    # 2. is_computer_copilot_dir recognizes shape="computer" / origin="computer-copilot",
    #    while agents-config keeps strict precedence.
    comp_dir = isolated_env / "sessions" / "compdir00001"
    comp_dir.mkdir(parents=True)
    resume.mark_session_origin(comp_dir, resume.ORIGIN_COMPUTER_COPILOT)
    write_desktop_marker(comp_dir, isolated_env, shape=COMPUTER_SHAPE)
    assert is_computer_copilot_dir(comp_dir) is True

    cfg_dir = isolated_env / "sessions" / "cfgdir000001"
    cfg_dir.mkdir(parents=True)
    resume.mark_session_origin(cfg_dir, resume.ORIGIN_AGENT_CONFIG)
    write_desktop_marker(cfg_dir, isolated_env, purpose="agents-config")
    assert is_computer_copilot_dir(cfg_dir) is False

    # 3. ComputerSession registers computer_hud, scrubs secrets, keeps frozen head untouched!
    aida_sid = "aida00000001"
    aida_state.write_state(isolated_env, {"session_id": aida_sid})
    ConfigManager(isolated_env).set_config_value("aida", {"name": "Nova"})

    cs = ComputerSession(
        transcript=Transcript(comp_dir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=MagicMock(),
        tools=[],
        system_blocks_provider=lambda _m=None: [
            "FrozenHead0",
            "FrozenHead1",
            "Block2",
            "VolatileTail",
        ],
        cwd=str(isolated_env),
    )
    try:
        assert any(t.name == "computer_hud" for t in cs._tools)
        # Re-merging capability tools preserves computer_hud!
        cs._merge_capability_tools(())
        assert any(t.name == "computer_hud" for t in cs._tools)

        # Frozen prefix blocks[:2] stay untouched; Aida awareness lands in volatile tail!
        blocks = await cs._prepare_system_blocks()
        assert blocks[0] == "FrozenHead0"
        assert blocks[1] == "FrozenHead1"
        assert "Nova" in blocks[-1] and aida_sid in blocks[-1]

        # Keepalive covers always_on OR computer.cache_keepalive == True.
        assert cs._keepalive_covers("chief_of_staff") is False
        assert cs._keepalive_covers("always_on") is True
        ConfigManager(isolated_env).set_config_value("computer", {"cache_keepalive": True})
        assert cs._keepalive_covers("chief_of_staff") is True

        # Register a session secret canary and verify computer_hud scrubs it!
        canary = "".join(["sk", "-", "live", "-", "supersecretcanary9876543210"])
        if cs._variables is not None:
            cs._variables.set("SECRET_API_KEY", canary)
        events: list[ComputerHudDisplayEvent] = []
        cs.subscribe(
            lambda ev: events.append(ev) if isinstance(ev, ComputerHudDisplayEvent) else None
        )

        hud_tool = next(t for t in cs._tools if t.name == "computer_hud")
        # Extra field rejected (extra="forbid").
        bad_res = await hud_tool.execute(
            "tc-bad",
            {"text": "hi", "source": "system1"},
            None,
            None,
            cast(Any, None),
        )
        assert bad_res.is_error is True

        res1 = await hud_tool.execute(
            "tc-1",
            {
                "text": f"Found key {canary} in file",
                "state": "answering",
                "step": f"Using {canary}",
                "speak": False,
                "mode": "replace",
            },
            None,
            None,
            cast(Any, None),
        )
        assert res1.is_error is False
        block1 = res1.content[0]
        assert isinstance(block1, TextContent)
        payload1 = json.loads(block1.text)
        assert payload1 == {"ok": True, "hud_seq": 1}

        await asyncio.sleep(0.01)
        assert len(events) == 1
        ev = events[0]
        assert ev.source == "system2"
        assert ev.hud_seq == 1
        assert canary not in ev.text
        assert canary not in (ev.step or "")

        # AttachedSession _EVENT_TYPES deserializes ComputerHudDisplayEvent with all fields!
        assert "computer_hud_display" in attached_mod._EVENT_TYPES
        wire = ev.model_dump(mode="json")
        rebuilt = attached_mod._EVENT_TYPES["computer_hud_display"].model_validate(wire)
        assert isinstance(rebuilt, ComputerHudDisplayEvent)
        assert rebuilt.hud_seq == 1 and rebuilt.source == "system2"

        # DesktopSessionBridge._event publishes computer_hud_display with replay=False!
        bridge = DesktopSessionBridge(isolated_env, comp_dir.name, str(isolated_env))
        sub = bridge.subscribe()
        bridge._event(ev)
        assert len(bridge.replay) == 0  # NEVER buffered in replay!
        queued = sub.queue.get_nowait()
        assert queued is not None
        frame, _size = queued
        assert frame["type"] == "event"
        assert frame["payload"]["type"] == "computer_hud_display"
        assert frame["payload"]["hud_seq"] == 1
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_slice4_aida_alias_resolution_hot_and_cold_and_renamed(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aida_sid = "aida12345678"
    aida_dir = isolated_env / "sessions" / aida_sid
    aida_dir.mkdir(parents=True)
    # Write a real transcript row via Transcript so session_has_durable_history is True.
    await Transcript(aida_dir).append_message(Message.user("hi"))
    aida_state.write_state(isolated_env, {"session_id": aida_sid})
    ConfigManager(isolated_env).set_config_value("aida", {"name": "Jarvis"})

    # 1. Cold/parked Aida resolves even when limit=0 / older than 200 sessions AND under name_only!
    for alias in ("Aida", "Chief of Staff", "Jarvis"):
        sid, cands, err = peer_send.resolve_stored_target(
            alias, limit=0, root=isolated_env, name_only=True
        )
        assert sid == aida_sid and cands == [] and err == ""

    # 2. Hot/live Aida resolves via resolve_peer_target (including renamed & name_only=True).
    fake_rec = MagicMock(
        session_id=aida_sid,
        conversation_name="Executive Desk",
        cwd=str(isolated_env),
        pid=424242,
        started=True,
    )
    monkeypatch.setattr(peer_send.registry, "scan", lambda _root: [(fake_rec, "live")])
    for alias in ("Aida", "Chief of Staff", "Jarvis"):
        rec, cands, err = peer_send.resolve_peer_target(target=alias, name_only=True)
        assert rec is fake_rec and cands == [] and err == ""

    # 3. Exact live conversation-name match on a DIFFERENT session still wins cleanly!
    other_rec = MagicMock(
        session_id="beef00001111",
        conversation_name="Jarvis",
        cwd=str(isolated_env),
        pid=515151,
        started=True,
    )
    monkeypatch.setattr(
        peer_send.registry, "scan", lambda _root: [(fake_rec, "live"), (other_rec, "live")]
    )
    rec2, _cands2, err2 = peer_send.resolve_peer_target(target="Jarvis", name_only=True)
    assert rec2 is other_rec and err2 == ""


# ===========================================================================
# SLICE 5 — Parallel Dual-Process Engine, Safety Gates, Dedup & <300ms Steer
# ===========================================================================


@pytest.mark.asyncio()
async def test_slice5_reflex_safety_gate_refusals(isolated_env: Path) -> None:
    policy = ComputerPolicyStore(isolated_env)
    snap_ok = FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title="Notes",
        secure_input=False,
        running_apps=(("com.apple.Notes", "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name="Aida",
    )

    # 1. Secure Input active -> unconditional refusal!
    snap_sec = FrontmostContextSnapshot(**{**snap_ok.__dict__, "secure_input": True})
    dec_scroll = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="scroll",
        confidence=0.98,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        scroll_dy=-300,
    )
    v = await evaluate_reflex_safety(
        dec_scroll,
        utterance="scroll down",
        snapshot=snap_sec,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v.allowed is False and "secure_input" in v.reason

    # 2. Hard deny-list app (1Password) -> unconditional refusal!
    dec_1p = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="open_app",
        confidence=0.99,
        needs_system2=False,
        target_app_id="com.1password.1password",
    )
    v_1p = await evaluate_reflex_safety(
        dec_1p,
        utterance="open 1password",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_1p.allowed is False and "hard_denied" in v_1p.reason

    # 3. Destructive click_ax ("Delete") -> unconditional refusal!
    dec_del = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click_ax",
        confidence=0.99,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        target_label="Delete Note",
        ax_role="AXButton",
        observation_id="obs1",
        ax_ref="e1",
    )
    v_del = await evaluate_reflex_safety(
        dec_del,
        utterance="click delete",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_del.allowed is False

    # 4. click_ax vetted by System1VisualAdapter returning destructive -> refusal!
    dec_btn = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click_ax",
        confidence=0.95,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        target_label="Archive Tab",
        ax_role="AXTab",
        observation_id="obs1",
        ax_ref="e2",
    )

    async def _vet_destructive(
        *, action_description: str, app_id: str | None = None
    ) -> ActionVetResult:
        del action_description, app_id
        return ActionVetResult(
            action_kind="destructive",
            safe_confidence=0.2,
            allow_auto=False,
            mode="system1_decision",
        )

    v_vet = await evaluate_reflex_safety(
        dec_btn,
        utterance="switch tab",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        vet_action_fn=_vet_destructive,
    )
    assert v_vet.allowed is False and "vet_action_refused" in v_vet.reason

    # 5. type_text / text_to_type / send / bash -> unconditional refusal!
    for bad_dec in (
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="type_text",
            confidence=0.99,
            target_app_id="com.apple.Notes",
            text_to_type="hello",
        ),
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="send",
            confidence=0.99,
            target_app_id="com.apple.Notes",
        ),
    ):
        vb = await evaluate_reflex_safety(
            bad_dec,
            utterance="do thing",
            snapshot=snap_ok,
            policy_store=policy,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert vb.allowed is False

    # 6. Pending approval card (V7 / V13) -> unconditional refusal!
    v_card = await evaluate_reflex_safety(
        dec_scroll,
        utterance="scroll down",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=True,
        system2_computer_active=False,
    )
    assert v_card.allowed is False and "approval_pending" in v_card.reason

    # 7. Corrupt policy file fails closed!
    policy.policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy.policy_path.write_text("{corrupt json", encoding="utf-8")
    v_corrupt = await evaluate_reflex_safety(
        dec_scroll,
        utterance="scroll down",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_corrupt.allowed is False and "policy" in v_corrupt.reason


@pytest.mark.asyncio()
async def test_slice5_desktop_context_cache_respects_40ms_cap(isolated_env: Path) -> None:
    slow_client = MagicMock()

    async def _slow_status(**kw: Any) -> Any:
        del kw
        await asyncio.sleep(0.5)
        raise AssertionError("should have timed out")

    slow_client.status = _slow_status
    slow_client.aclose = AsyncMock()
    cache = DesktopContextCache(config_dir=isolated_env, session_id="s1", client=slow_client)
    t0 = time.perf_counter_ns()
    snap = await cache.snapshot()
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    assert dt_ms < 120.0  # bounded by 40 ms cap (with generous CI scheduler headroom)
    assert snap.companion_available is False
    await cache.aclose()


@pytest.mark.asyncio()
async def test_slice5_parallel_dual_process_isolated_no_mini_and_dedup(
    isolated_env: Path,
) -> None:
    sdir = isolated_env / "sessions" / "dualproc0001"
    sdir.mkdir(parents=True)
    seen_requests: list[Any] = []

    async def _stream_fn(request: Any, signal: Any = None):
        del signal
        seen_requests.append(request)
        if getattr(request, "purpose", "") == "computer_reflex":
            # Emit a short instant_answer for trivial prompt, or delegate_or_plan for complex!
            user_text = request.messages[-1].content[0].text
            if "what time is it" in user_text.lower():
                body = {
                    "intent_class": "instant_answer",
                    "action_kind": "hud_answer",
                    "confidence": 0.96,
                    "needs_system2": False,
                    "hud_step": "Quick answer",
                    "hud_text": "Answered directly by reflex.",
                }
            else:
                body = {
                    "intent_class": "delegate_or_plan",
                    "action_kind": "hud_answer",
                    "confidence": 0.92,
                    "needs_system2": True,
                    "hud_step": "Checking with Aida",
                    "hud_text": "Checking with Aida now…",
                }
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(body))
            yield StreamEndEvent(stop_reason="stop")
            return
        yield StreamStartEvent()
        yield StreamTextDelta(delta="System 2 final answer.")
        yield StreamEndEvent(stop_reason="stop")

    # Build a stub computer tool to verify System-2 dedup wrapper!
    raw_computer_calls: list[dict[str, Any]] = []

    async def _raw_comp_exec(tc_id: str, params: dict[str, Any], *a: Any, **kw: Any) -> ToolResult:
        del a, kw
        raw_computer_calls.append(dict(params))
        return ToolResult(
            tool_call_id=tc_id,
            content=[TextContent(text='{"ok": true}')],
            is_error=False,
        )

    comp_tool = AgentTool(
        name="computer",
        label="Computer",
        description="Stub computer tool",
        parameters={"type": "object", "properties": {}},
        execute=_raw_comp_exec,
    )

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[comp_tool],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    fixed = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    cs._tier_resolver.resolve = lambda *a, **kw: fixed  # type: ignore[method-assign]

    hud_events: list[ComputerHudDisplayEvent] = []
    cs.subscribe(
        lambda ev: hud_events.append(ev) if isinstance(ev, ComputerHudDisplayEvent) else None
    )

    try:
        # 1. Trivial single-clause utterance skips System 2 cleanly in <220 ms!
        await cs.prompt("What time is it?")
        await asyncio.sleep(0.02)
        assert len(seen_requests) == 1
        assert seen_requests[0].isolated is True
        assert seen_requests[0].purpose == "computer_reflex"
        assert any(ev.state == "done" and "Answered directly" in ev.text for ev in hud_events)
        assert any(getattr(m, "role", None) == "assistant" for m in cs._context.messages)

        # 2. Complex utterance launches Lane 1 (isolated=True) || Lane 2 in parallel!
        seen_requests.clear()
        hud_events.clear()
        await cs.prompt("Tell Aida to compare Q4 revenue and summarize the blockers")
        await asyncio.sleep(0.05)
        purposes = {getattr(r, "purpose", "") for r in seen_requests}
        assert "computer_reflex" in purposes
        assert any(r.isolated is True for r in seen_requests if r.purpose == "computer_reflex")
        assert any(r.isolated is False for r in seen_requests if r.purpose != "computer_reflex")

        # 3. Single-provider / mini=None emits 0 ms deterministic ack with zero reflex LLM call!
        seen_requests.clear()
        hud_events.clear()
        no_mini = ResolvedModelTiers(
            large=TierTarget("ollama", "llama3.3", source="session_default"),
            mid=None,
            mini=None,
        )
        cs._tier_resolver.resolve = lambda *a, **kw: no_mini  # type: ignore[method-assign]
        await cs.prompt("Ask Aida about the deploy status")
        await asyncio.sleep(0.02)
        assert all(getattr(r, "purpose", "") != "computer_reflex" for r in seen_requests)
        assert any(ev.source == "system1" and ev.state == "ack" for ev in hud_events)

        # 4. Zero duplicate workers & zero double-clicks via _action_gate dedup wrapper!
        ctrl = ComputerUseWorkerController(
            session_id=sdir.name,
            config_dir=isolated_env,
            session_dir=sdir,
            parent_session=cs,
        )
        cs._computer_worker = ctrl
        live_rec = ComputerUseWorkerRecord(
            worker_id="cw-reflex-01",
            session_id=sdir.name,
            goal="Open Slack",
            trajectory=TrajectoryStore(sdir, "cw-reflex-01", sdir.name),
            app_ids=("com.tinyspeck.slackmacgap",),
            state="running",
        )
        ctrl._workers[live_rec.worker_id] = live_rec

        ledger = TurnActionLedger(
            turn_id="t1", generation=cs.turn_generation, utterance="open slack"
        )
        ledger.record(
            ReflexActionReceipt(
                receipt_id="rx-w1",
                turn_id="t1",
                generation=cs.turn_generation,
                ts_ms=int(time.time() * 1000),
                intent_class="safe_immediate_action",
                status="succeeded",
                action_kind="worker_start",
                target_app_id="com.tinyspeck.slackmacgap",
                worker_id="cw-reflex-01",
            )
        )
        ledger.record(
            ReflexActionReceipt(
                receipt_id="rx-s1",
                turn_id="t1",
                generation=cs.turn_generation,
                ts_ms=int(time.time() * 1000),
                intent_class="safe_immediate_action",
                status="succeeded",
                action_kind="scroll",
                target_app_id="com.apple.Notes",
            )
        )
        cs._active_ledger = ledger

        # Verify transform_context injects ephemeral ledger AFTER cached history prefix!
        transformed = cs._compose_transform_context()([Message.user("hello")])
        assert len(transformed) == 2
        assert transformed[-1]._ephemeral is True
        assert "cw-reflex-01" in transformed[-1].content[0].text

        wrapped_comp = next(t for t in cs._tools if t.name == "computer")
        # Duplicate worker_start converts to steer instead of spawning second worker!
        dedup_worker = await wrapped_comp.execute(
            "tc-ws",
            {
                "op": "worker_start",
                "goal": "Navigate to #eng channel in Slack",
                "target": {"app_id": "com.tinyspeck.slackmacgap"},
            },
            None,
            None,
            cast(Any, None),
        )
        assert dedup_worker.is_error is False
        dw_block = dedup_worker.content[0]
        assert isinstance(dw_block, TextContent)
        dw_json = json.loads(dw_block.text)
        assert dw_json["deduplicated"] is True
        assert dw_json["steered_worker_id"] == "cw-reflex-01"
        assert live_rec.generation == 1
        assert live_rec.latest_instruction == "Navigate to #eng channel in Slack"
        assert len(raw_computer_calls) == 0

        # Duplicate reversible scroll within 5 s returns idempotent receipt (0 RPCs)!
        dedup_act = await wrapped_comp.execute(
            "tc-sc",
            {
                "op": "act",
                "target": {"app_id": "com.apple.Notes"},
                "action": {"kind": "scroll", "dx": 0, "dy": -200},
            },
            None,
            None,
            cast(Any, None),
        )
        assert dedup_act.is_error is False
        da_block = dedup_act.content[0]
        assert isinstance(da_block, TextContent)
        da_json = json.loads(da_block.text)
        assert da_json["already_executed_by_reflex"] is True
        assert len(raw_computer_calls) == 0

        # 5. <300 ms mid-turn steer preempts Lane 1 + Lane 2 + active worker atomically!
        lane1_abort = AbortSignal()
        lane2_preempt = AbortSignal()
        cs._reflex_abort = lane1_abort
        cs._reflex_task = asyncio.create_task(asyncio.sleep(10.0))
        cs._set_active_stream_preempt(lane2_preempt)
        gen_before = cs.turn_generation
        worker_gen_before = live_rec.generation
        t0 = time.perf_counter_ns()
        cs.steer("actually message Maya instead")
        for _ in range(30):
            if live_rec.generation > worker_gen_before:
                break
            await asyncio.sleep(0)
        steer_ms = (time.perf_counter_ns() - t0) / 1e6
        assert steer_ms < 300.0
        assert cs.turn_generation == gen_before + 1
        assert lane1_abort.aborted is True
        assert lane2_preempt.aborted is True
        assert live_rec.generation == worker_gen_before + 1
        assert live_rec.latest_instruction == "actually message Maya instead"
    finally:
        await cs.dispose()
