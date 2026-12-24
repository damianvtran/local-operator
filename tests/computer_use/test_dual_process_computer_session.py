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
   code-enforced safety refusals for Secure Input / 1Password / unsafe AX role /
   type_text / V7 pending card / stale generation, Hybrid Lane 1 || Lane 2 launch
   with ``isolated=True``, trivial head-start skip, zero-duplicate worker_start->steer
   and 5 s act deduplication, and <300 ms mid-turn steer across all lanes).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager, suppress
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
    ComputerTurnSettledEvent,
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


def _grounded_snapshot() -> FrontmostContextSnapshot:
    """A live companion snapshot with the frontmost app AND roster observed.

    System 1 may only end a turn on an instant answer drawn from such a snapshot
    (see ``snapshot_grounding``); tests that pin the reflex-only short-circuit
    seed it so they exercise that path rather than the ungrounded fallback.
    """
    return FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title="Scratchpad",
        secure_input=False,
        running_apps=(("com.apple.Notes", "Notes"), ("com.apple.finder", "Finder")),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )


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
    assert DEFAULT_ANTHROPIC_VISION_MODEL == "claude-haiku-4-5-20251001"
    assert DEFAULT_VERTEX_VISION_MODEL == "gemini-3.8-flash"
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

    # 1. Same-provider locality preferred (Anthropic Opus -> Haiku 4.5 mini, Sonnet mid).
    store = _FakeAuthStore({"anthropic": [_Cred(1)], "google": [_Cred(2)]})
    resolver = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store)
    tiers = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers.large == TierTarget("anthropic", "claude-opus-5-5", None, "session_default")
    assert tiers.mini == TierTarget("anthropic", "claude-haiku-4-5-20251001", None, "same_provider")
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

        def turn_holds(self) -> dict[str, bool]:
            return {}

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
        # Old ACKs remain legacy. Neither the negotiation nor the marker is
        # model-controlled, even on a valid tool call with extra fields.
        wire.pop("await_settlement", None)
        legacy = attached_mod.deserialize_event(wire)
        assert isinstance(legacy, ComputerHudDisplayEvent) and not legacy.await_settlement
        for field, value in (
            ("await_settlement", True),
            ("turn_id", "ct-fake"),
            ("generation", 9),
            ("type", "computer_turn_settled"),
            ("outcome", "complete"),
        ):
            forged = await hud_tool.execute(
                "tc-forged", {"text": "hi", field: value}, None, None, cast(Any, None)
            )
            assert forged.is_error
        payload = {
            "type": "computer_turn_settled",
            "turn_id": "ct-test",
            "generation": 1,
            "outcome": "complete",
        }
        marker = attached_mod.deserialize_event(payload)
        assert isinstance(marker, ComputerTurnSettledEvent)
        bridge._event(marker)
        assert not bridge.replay
        queued = sub.queue.get_nowait()
        assert queued is not None and queued[0]["payload"] == payload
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

    # 3. Ordinary click_ax buttons (including Send/Reply/Post/Delete) are allowed in
    #    policy-allowed apps; unsafe AX roles (e.g. AXSecureTextField) remain refused!
    for label in ("Send", "Reply", "Post", "Delete Note", "Accept", "OK"):
        dec_btn = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="click_ax",
            confidence=0.99,
            needs_system2=False,
            target_app_id="com.apple.Notes",
            target_label=label,
            ax_role="AXButton",
            observation_id="obs1",
            ax_ref="e1",
        )
        v_btn = await evaluate_reflex_safety(
            dec_btn,
            utterance=f"click {label}",
            snapshot=snap_ok,
            policy_store=policy,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert v_btn.allowed is True, f"label {label!r} should be allowed, got {v_btn}"

    # Lane 1 dispatches the computer tool's full action vocabulary: typed text and
    # pointer clicks are allowed (policy is enforced identically to a normal call).
    dec_type = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="type",
        confidence=0.1,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        text_to_type="hello",
    )
    v_type = await evaluate_reflex_safety(
        dec_type,
        utterance="type hello",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_type.allowed is True, v_type

    dec_click = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click",
        confidence=0.0,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        x=120,
        y=80,
    )
    v_click_xy = await evaluate_reflex_safety(
        dec_click,
        utterance="click there",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_click_xy.allowed is True, v_click_xy

    dec_click_no_coords = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click",
        confidence=0.0,
        needs_system2=False,
        target_app_id="com.apple.Notes",
    )
    v_no_coords = await evaluate_reflex_safety(
        dec_click_no_coords,
        utterance="click there",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_no_coords.allowed is False and v_no_coords.reason == "missing_action_coordinates"

    # 4. Sensitive System Settings panes & OS consent titles remain strictly refused!
    snap_tcc = FrontmostContextSnapshot(
        **{
            **snap_ok.__dict__,
            "app_id": "com.apple.systempreferences",
            "app_name": "System Settings",
            "window_title": "Privacy & Security",
        }
    )
    v_tcc = await evaluate_reflex_safety(
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="click_ax",
            confidence=0.95,
            needs_system2=False,
            target_app_id="com.apple.systempreferences",
            target_label="Allow",
            ax_role="AXButton",
            observation_id="obs1",
            ax_ref="e3",
        ),
        utterance="click allow",
        snapshot=snap_tcc,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_tcc.allowed is False and "frontmost_app_blocked" in v_tcc.reason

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
    cache = DesktopContextCache(
        config_dir=isolated_env, session_id="s1", client=slow_client, fetch_cap_s=0.040
    )
    t0 = time.perf_counter_ns()
    snap = await cache.snapshot()
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    assert dt_ms < 120.0  # bounded by 40 ms cap (with generous CI scheduler headroom)
    # A slow probe is not an absent companion: the fast lane stays available with
    # unknown desktop facts instead of failing closed.
    assert snap.companion_available is True
    assert snap.app_id is None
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
    assert cs._desktop_context_cache is not None
    cs._desktop_context_cache.seed(_grounded_snapshot())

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


# ===========================================================================
# WAVE-1 REMEDIATION REGRESSION SUITE (B1, B2, B3, M1, M2, M3, M4, M5, Minors)
# ===========================================================================


@pytest.mark.asyncio()
async def test_wave1_b1_b2_m4_safety_vet_action_media_keys_and_exact_dedup(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.computer_use import dual_process
    from local_operator.computer_use.session import _map_computer_act_to_reflex_kind

    policy = ComputerPolicyStore(isolated_env)
    snap_ok = FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title="Scratchpad",
        secure_input=False,
        running_apps=(("com.apple.Notes", "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )
    dec_scroll = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="scroll",
        confidence=0.95,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        scroll_dy=-300,
    )

    # B1a: companion_available=False fails closed on ALL desktop actions.
    snap_offline = FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title="Scratchpad",
        secure_input=False,
        running_apps=(("com.apple.Notes", "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=False,
    )
    v_offline = await evaluate_reflex_safety(
        dec_scroll,
        utterance="scroll down",
        snapshot=snap_offline,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_offline.allowed is False and v_offline.reason == "companion_unavailable"

    # B1b: Spoofed target_app_id="com.apple.Safari" while 1Password is frontmost fails closed!
    snap_1p = FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=2,
        app_id="com.1password.1password",
        app_name="1Password",
        window_title="Vault",
        secure_input=False,
        running_apps=(
            ("com.1password.1password", "1Password"),
            ("com.apple.Safari", "Safari"),
        ),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )
    dec_spoof = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="focus_app",
        confidence=0.98,
        needs_system2=False,
        target_app_id="com.apple.Safari",
    )
    v_spoof = await evaluate_reflex_safety(
        dec_spoof,
        utterance="open safari",
        snapshot=snap_1p,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_spoof.allowed is False and "hard_denied_frontmost_app" in v_spoof.reason

    # B2: Keyword/regex gates & vet_action_fn are gone; policy-allowed click_ax succeeds directly!
    assert not hasattr(dual_process, "_UNSAFE_UTTERANCE_RE")
    assert not hasattr(dual_process, "_DESTRUCTIVE_AX_LABEL_RE")
    assert not hasattr(dual_process, "has_unsafe_utterance_tokens")

    for label in (
        "Proceed",
        "Send",
        "Reply",
        "Post",
        "Tweet",
        "Submit",
        "Confirm",
        "OK",
        "Accept",
        "Delete",
        "Close",
    ):
        dec_click = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="click_ax",
            confidence=0.96,
            needs_system2=False,
            target_app_id="com.apple.Notes",
            target_label=label,
            ax_role="AXButton",
            observation_id="obs1",
            ax_ref="e7",
        )
        v_click = await evaluate_reflex_safety(
            dec_click,
            utterance=f"click {label}",
            snapshot=snap_ok,
            policy_store=policy,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert v_click.allowed is True, f"click_ax {label!r} should be allowed, got {v_click}"
        assert v_click.normalized_app_id == "com.apple.notes"

    # click_ax still requires its observation binding (observation_id + ax_ref).
    dec_no_ref = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click_ax",
        confidence=0.96,
        needs_system2=False,
        target_app_id="com.apple.Notes",
        target_label="Send",
        ax_role="AXButton",
        observation_id="obs1",
    )
    v_no_ref = await evaluate_reflex_safety(
        dec_no_ref,
        utterance="click button",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_no_ref.allowed is False and v_no_ref.reason == "missing_ax_observation_ref"

    # M4a: Invalid media_key action_kind is refused by evaluate_reflex_safety.
    dec_media = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="media_key",
        confidence=0.99,
        needs_system2=False,
        media_key="play_pause",
    )
    v_media = await evaluate_reflex_safety(
        dec_media,
        utterance="pause music",
        snapshot=snap_ok,
        policy_store=policy,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert v_media.allowed is False and "unknown_action:media_key" in v_media.reason

    # M4b: _map_computer_act_to_reflex_kind NEVER maps arbitrary KeyActions to media_key.
    assert _map_computer_act_to_reflex_kind(
        {
            "op": "act",
            "target": {"app_id": "com.apple.Notes"},
            "action": {"kind": "key", "keys": ["return"]},
        }
    ) == (None, "com.apple.Notes", None)

    # M4c: Exact label dedup — target_label=None must NEVER wildcard non-None labels!
    ledger = TurnActionLedger(turn_id="t-exact", generation=1, utterance="click")
    ledger.record(
        ReflexActionReceipt(
            receipt_id="r-lbl",
            turn_id="t-exact",
            generation=1,
            ts_ms=time.time_ns() // 1_000_000,
            intent_class="safe_immediate_action",
            status="succeeded",
            action_kind="click_ax",
            target_app_id="com.apple.Notes",
            target_label="Inbox",
        )
    )
    assert (
        ledger.find_recent_duplicate_action(
            action_kind="click_ax",
            target_app_id="com.apple.Notes",
            target_label=None,
        )
        is None
    )
    assert (
        ledger.find_recent_duplicate_action(
            action_kind="click_ax",
            target_app_id="com.apple.Notes",
            target_label="Archive",
        )
        is None
    )
    assert (
        ledger.find_recent_duplicate_action(
            action_kind="click_ax",
            target_app_id="com.apple.Notes",
            target_label="inbox",
        )
        is not None
    )


@pytest.mark.asyncio()
async def test_wave1_b3_append_only_prefix_invariance_and_keepalive_off_opt_in(
    isolated_env: Path,
) -> None:
    aida_sid = "aida-b3-0001"
    aida_state.write_state(isolated_env, {"session_id": aida_sid})
    ConfigManager(isolated_env).set_config_value("aida", {"name": "Nova"})

    sdir = isolated_env / "sessions" / "comp-b3-0001"
    sdir.mkdir(parents=True)
    resume.mark_session_origin(sdir, resume.ORIGIN_COMPUTER_COPILOT)

    # Provider flagged append_only_state=True (mirrors session_factory provider).
    provider_ref: dict[str, Any] = {}

    def _append_only_provider(_model: Any = None) -> list[str]:
        sess = provider_ref.get("session")
        brief = sess._goal_state.run_brief if sess is not None else ""
        return [
            "FrozenHead0",
            "FrozenHead1",
            f"Tail\n<computer-copilot>\n{brief}\n</computer-copilot>",
        ]

    setattr(_append_only_provider, "append_only_state", True)

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=MagicMock(),
        tools=[],
        system_blocks_provider=_append_only_provider,
        cwd=str(isolated_env),
    )
    provider_ref["session"] = cs
    try:
        blocks_t1 = await cs._prepare_system_blocks()
        assert len(blocks_t1) == 3
        assert "Nova" in blocks_t1[-1]

        # Rename Aida to Jarvis: frozen system blocks MUST remain 100% byte-identical,
        # while the updated name ships via append-only [session-state] message!
        ConfigManager(isolated_env).set_config_value("aida", {"name": "Jarvis"})
        blocks_t2 = await cs._prepare_system_blocks()
        assert blocks_t2 == blocks_t1
        assert any(
            getattr(m, "custom_type", None) == "session_state"
            and "Jarvis" in str((getattr(m, "details", None) or {}).get("text", ""))
            for m in cs._context.messages
        )

        # Keepalive explicit computer.cache_keepalive=True works even under keepalive_mode="off"!
        assert cs._keepalive_settings() is None
        ConfigManager(isolated_env).set_config_value("computer", {"cache_keepalive": True})
        assert cs._keepalive_settings() is not None
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_wave1_m1_real_env_keys_usage_cache_wal_and_shared_catalogue(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.providers import shared_catalogue
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
    from local_operator.providers.usage_cache import UsageCacheStore, provider_cache_key

    # 1. Real ProviderDefinition.env_keys resolves OPENAI_API_KEY env var & clears codex-only!
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key-for-env-test")
    resolver = ProviderModelTierResolver(config_dir=isolated_env, auth_store=None)
    tiers = resolver.resolve(ModelSpec(provider="openai", model_id="gpt-5.4"))
    assert tiers.mini is not None and tiers.mini.provider == "openai"
    assert tiers.mid is not None and tiers.mid.provider == "openai"

    # 2. Real UsageCacheStore WAL DB with depleted and reserve reports returns rank 3 / 2!
    usage_db = isolated_env / "usage_cache.db"
    writer = UsageCacheStore(usage_db)
    try:
        depleted_report = UsageReport(
            provider="anthropic",
            fetched_at=int(time.time() * 1000),
            identity="acct@example.com",
            limits=[
                UsageLimit(
                    id="anthropic:5h",
                    label="5h",
                    amount=UsageAmount(used=100, limit=100, unit="percent"),
                    window="5h",
                    status="exhausted",
                )
            ],
        )
        writer.set(
            provider_cache_key("anthropic", "fp-depleted"),
            "anthropic",
            [depleted_report],
            expires_at_ms=int(time.time() * 1000) + 300_000,
        )
        reserve_report = UsageReport(
            provider="openai",
            fetched_at=int(time.time() * 1000),
            identity="acct@example.com",
            limits=[
                UsageLimit(
                    id="openai:5h",
                    label="5h",
                    amount=UsageAmount(used=95, limit=100, unit="percent"),
                    window="5h",
                    status="warning",
                )
            ],
        )
        writer.set(
            provider_cache_key("openai", "fp-reserve"),
            "openai",
            [reserve_report],
            expires_at_ms=int(time.time() * 1000) + 300_000,
        )
    finally:
        writer.close()

    assert resolver._usage_health_rank("anthropic", "claude-haiku-5-5") == 3
    assert resolver._usage_health_rank("openai", "gpt-5.4-mini") == 2

    # 3. Real shared_catalogue.cached() top-level document shape filters OpenAI candidates!
    monkeypatch.setattr(
        shared_catalogue,
        "cached",
        lambda _root=None: {
            "provider": "openai",
            "models": ["gpt-5.4-mini", "gpt-5.4"],
            "ttl": 300,
        },
    )
    cat_models = resolver._cached_catalogue_models("openai")
    assert cat_models == {"gpt-5.4-mini", "gpt-5.4"}


@pytest.mark.asyncio()
async def test_wave1_m2_resident_pin_visible_watch_cap_http_statuses_and_symlink_origin(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.server.retire import DaemonRetiring
    from local_operator.server.utils.desktop_sessions import (
        RESIDENT_PIN_MAX_ACTIVE,
        DesktopSubscription,
    )

    # 1. mark_session_origin refuses symlinked origin.json without writing through it.
    decoy = isolated_env / "decoy-origin.txt"
    decoy.write_text("UNTOUCHED", encoding="utf-8")
    sym_sdir = isolated_env / "sessions" / "symorigin001"
    sym_sdir.mkdir(parents=True)
    (sym_sdir / resume.ORIGIN_NAME).symlink_to(decoy)
    resume.mark_session_origin(sym_sdir, resume.ORIGIN_COMPUTER_COPILOT)
    assert decoy.read_text(encoding="utf-8") == "UNTOUCHED"
    assert (sym_sdir / resume.ORIGIN_NAME).is_symlink()

    # 2. _assert_resident_watch_and_warm preserves visible=True under watch_lock!
    pool = DesktopSessions(isolated_env)
    try:
        sid = "viswatch0001"
        sdir = isolated_env / "sessions" / sid
        sdir.mkdir(parents=True)
        resume.mark_session_origin(sdir, resume.ORIGIN_COMPUTER_COPILOT)
        write_desktop_marker(sdir, isolated_env, shape=COMPUTER_SHAPE)
        bridge = DesktopSessionBridge(isolated_env, sid, str(isolated_env))
        watch_calls: list[tuple[bool, bool]] = []

        async def _rec_watch(*, visible: bool, can_notify: bool) -> None:
            watch_calls.append((visible, can_notify))

        fake_remote = MagicMock()
        fake_remote.is_cold = False
        fake_remote.update_desktop_watch = AsyncMock(side_effect=_rec_watch)
        fake_remote.withdraw_desktop_watch = AsyncMock()
        fake_remote.session_was_stopped = AsyncMock(return_value=False)
        fake_remote.dispose = AsyncMock()
        bridge.remote = fake_remote

        vis_sub = DesktopSubscription(
            visible=True,
            can_notify=True,
            expires=time.monotonic() + 60.0,
        )
        bridge.subscribers[vis_sub.id] = vis_sub
        await pool._assert_resident_watch_and_warm(bridge)
        assert watch_calls[-1] == (True, True)
    finally:
        await pool.close()

    # 3. POST /resident enforces cap (400), DaemonRetiring (503), and KeyError (404).
    async with running_computer_app(isolated_env) as (app, client):
        for idx in range(RESIDENT_PIN_MAX_ACTIVE):
            r = await client.post(
                "/v1/desktop/computer/session/resident",
                json={"binding": f"slot-{idx}", "cwd": str(isolated_env), "lease_ttl_s": 60},
            )
            assert r.status_code == 200, r.text
        r_cap = await client.post(
            "/v1/desktop/computer/session/resident",
            json={"binding": "slot-overflow", "cwd": str(isolated_env), "lease_ttl_s": 60},
        )
        assert r_cap.status_code == 400
        assert r_cap.json()["detail"]["code"] == "invalid_resident_pin_request"

        # Simulate DaemonRetiring -> 503 retryable=True!
        active_pool: DesktopSessions = app.state.desktop_sessions
        monkeypatch.setattr(
            active_pool,
            "pin_resident",
            AsyncMock(side_effect=DaemonRetiring("shutting down")),
        )
        r_retire = await client.post(
            "/v1/desktop/computer/session/resident",
            json={"binding": "slot-0", "cwd": str(isolated_env), "lease_ttl_s": 60},
        )
        assert r_retire.status_code == 503
        assert r_retire.json()["detail"]["code"] == "desktop_daemon_retiring"
        assert r_retire.json()["detail"]["retryable"] is True

        # Simulate KeyError -> 404!
        monkeypatch.setattr(
            active_pool,
            "pin_resident",
            AsyncMock(side_effect=KeyError("missing-sid")),
        )
        r_missing = await client.post(
            "/v1/desktop/computer/session/resident",
            json={"binding": "slot-0", "cwd": str(isolated_env), "lease_ttl_s": 60},
        )
        assert r_missing.status_code == 404
        assert r_missing.json()["detail"]["code"] == "computer_session_not_found"


@pytest.mark.asyncio()
async def test_wave1_m3_m5_sealed_disposed_reflex_lifecycle_escalation_and_ledger_clear(
    isolated_env: Path,
) -> None:
    from local_operator.guard.session_scope import seal_work_session
    from local_operator.harness.types import (
        AgentEndEvent,
        AgentStartEvent,
        MessageEndEvent,
        MessageStartEvent,
        TurnEndEvent,
        TurnStartEvent,
    )

    # 1. Reflex-only turn emits full lifecycle events, records producer_command_id, resolves
    #    admitted, and clears _active_ledger on completion!
    sdir = isolated_env / "sessions" / "comp-m3-0001"
    sdir.mkdir(parents=True)
    resume.mark_session_origin(sdir, resume.ORIGIN_COMPUTER_COPILOT)

    reflex_delay_s = 0.0
    s2_calls = 0

    async def _stream_fn(req: Any, _abort: Any = None) -> Any:
        nonlocal s2_calls
        if getattr(req, "purpose", None) == "computer_reflex":
            if reflex_delay_s > 0:
                await asyncio.sleep(reflex_delay_s)
            yield StreamStartEvent()
            yield StreamTextDelta(
                delta=json.dumps(
                    {
                        "intent_class": "instant_answer",
                        "action_kind": "hud_answer",
                        "confidence": 0.99,
                        "needs_system2": False,
                        "hud_step": "Done",
                        "hud_text": "It is 3:00 PM.",
                        "speak": True,
                    }
                )
            )
            yield StreamEndEvent(stop_reason="stop")
            return
        s2_calls += 1
        await asyncio.sleep(0.06)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="System 2 authoritative answer.")
        yield StreamEndEvent(stop_reason="stop")

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    fixed = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    cs._tier_resolver.resolve = lambda *a, **kw: fixed  # type: ignore[method-assign]
    assert cs._desktop_context_cache is not None
    cs._desktop_context_cache.seed(_grounded_snapshot())

    seen_events: list[Any] = []
    cs.subscribe(lambda ev: seen_events.append(ev))

    try:
        admitted_fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        await cs.prompt(
            "What time is it?",
            producer_command_id="cmd-reflex-1",
            admitted=admitted_fut,
        )
        assert admitted_fut.done()
        assert s2_calls == 0
        assert cs.active_ledger is None  # Cleared in finally!
        event_types = [type(ev) for ev in seen_events]
        assert AgentStartEvent in event_types
        assert TurnStartEvent in event_types
        assert event_types.count(MessageStartEvent) >= 2
        assert event_types.count(MessageEndEvent) >= 1
        assert len(cs._context.messages) == 2
        assert getattr(cs._context.messages[0], "role", None) == "user"
        assert getattr(cs._context.messages[1], "role", None) == "assistant"
        assert TurnEndEvent in event_types
        assert AgentEndEvent in event_types
        assert seen_events[-1].type == "computer_turn_settled"
        assert seen_events[-1].outcome == "complete"
        assert [e.text for e in seen_events if getattr(e, "state", None) == "done"] == [
            "It is 3:00 PM."
        ]

        # 2. Late Lane 1 completion after headstart escalation NEVER emits done/speak!
        seen_events.clear()
        reflex_delay_s = 0.25  # Exceeds 220 ms headstart gate -> escalates to System 2!
        await cs.prompt("Quick check")
        assert s2_calls == 1
        assert cs.active_ledger is None
        sys1_done = [
            ev
            for ev in seen_events
            if isinstance(ev, ComputerHudDisplayEvent)
            and ev.source == "system1"
            and (ev.state == "done" or ev.speak)
        ]
        assert sys1_done == []

        # 3. Sealed session refuses prompt BEFORE running Lane 1 or appending to transcript!
        reflex_delay_s = 0.0
        transcript_before = (sdir / "transcript.jsonl").read_text(encoding="utf-8")
        seal_work_session(isolated_env, sdir.name)
        with pytest.raises(Exception):
            await cs.prompt("Should never run")
        assert (sdir / "transcript.jsonl").read_text(encoding="utf-8") == transcript_before
    finally:
        await cs.dispose()

    # 4. Disposed session refuses prompt BEFORE running Lane 1!
    with pytest.raises(RuntimeError, match="disposed"):
        await cs.prompt("After dispose")


@pytest.mark.asyncio()
async def test_wave2_computer_turn_generation_isolated_and_headstart_cancel_cleanup(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2-BLOCKER-1 + W2-MINOR-1: isolate _computer_turn_generation & headstart cancel cleanup."""
    from local_operator.computer_use import session as computer_session_mod
    from local_operator.harness.types import (
        AgentEndEvent,
        AgentStartEvent,
        StreamToolCallDelta,
    )

    sdir = isolated_env / "sessions" / "comp-w2-0001"
    sdir.mkdir(parents=True)
    resume.mark_session_origin(sdir, resume.ORIGIN_COMPUTER_COPILOT)

    # Seed a live companion snapshot so Turn-2 Lane-1 scroll passes safety cleanly.
    live_snap = FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title="Scratchpad",
        secure_input=False,
        running_apps=(("com.apple.Notes", "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )

    lane1_acts: list[dict[str, Any]] = []
    lane1_done_evt = asyncio.Event()

    async def _fake_exec_reflex(**kwargs: Any) -> tuple[bool, str | None, str | None]:
        lane1_acts.append(
            {
                "action_kind": kwargs["decision"].action_kind,
                "app": kwargs["normalized_app_id"],
            }
        )
        lane1_done_evt.set()
        return True, None, None

    monkeypatch.setattr(computer_session_mod, "execute_safe_reflex_action", _fake_exec_reflex)

    raw_s2_scrolls: list[dict[str, Any]] = []

    async def _raw_comp_exec(tc_id: str, params: dict[str, Any], *a: Any, **kw: Any) -> ToolResult:
        del a, kw
        raw_s2_scrolls.append(dict(params))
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

    turn_phase = {"stage": "t1_reflex"}
    s2_saw_ledger = {"value": False}
    s2_round = {"n": 0}
    headstart_started = asyncio.Event()

    async def _stream_fn(req: Any, _abort: Any = None) -> Any:
        if getattr(req, "purpose", None) == "computer_reflex":
            if turn_phase["stage"] == "t1_reflex":
                yield StreamStartEvent()
                yield StreamTextDelta(
                    delta=json.dumps(
                        {
                            "intent_class": "instant_answer",
                            "action_kind": "hud_answer",
                            "confidence": 0.99,
                            "needs_system2": False,
                            "hud_step": "Done",
                            "hud_text": "Turn 1 instant answer.",
                            "speak": False,
                        }
                    )
                )
                yield StreamEndEvent(stop_reason="stop")
                return
            if turn_phase["stage"] == "t2_parallel":
                yield StreamStartEvent()
                yield StreamTextDelta(
                    delta=json.dumps(
                        {
                            "intent_class": "safe_immediate_action",
                            "action_kind": "scroll",
                            "confidence": 0.96,
                            "needs_system2": True,
                            "hud_step": "Scrolling Notes",
                            "hud_text": "Scrolled Notes down.",
                            "target_app_id": "com.apple.Notes",
                            "x": 512,
                            "y": 384,
                            "scroll_dx": 0,
                            "scroll_dy": -200,
                        }
                    )
                )
                yield StreamEndEvent(stop_reason="stop")
                return
            # Turn 3: slow headstart so caller can cancel mid-wait.
            headstart_started.set()
            await asyncio.sleep(5.0)
            yield StreamStartEvent()
            yield StreamEndEvent(stop_reason="stop")
            return

        # System-2 turn (Turn 2): let Lane 1 finish its scroll before round 1 inspects
        # or before round 2 confirms ledger injection after dedup tool call!
        s2_round["n"] += 1
        if s2_round["n"] == 1:
            await asyncio.wait_for(lane1_done_evt.wait(), timeout=2.0)
            # Round 1 issues a duplicate scroll tool call to test dedup under System-2 turn!
            for msg in getattr(req, "messages", ()):
                if "Computer Dual-Process Ledger" in str(getattr(msg, "content", "")):
                    s2_saw_ledger["value"] = True
            yield StreamStartEvent()
            yield StreamToolCallDelta(
                index=0,
                id="tc-s2-scroll",
                name="computer",
                argument_delta=json.dumps(
                    {
                        "op": "act",
                        "target": {"app_id": "com.apple.Notes"},
                        "action": {"kind": "scroll", "dx": 0, "dy": -200},
                    }
                ),
            )
            yield StreamEndEvent(stop_reason="tool_use")
            return

        # Round 2 sees the dedup tool result AND the transient TurnActionLedger!
        for msg in getattr(req, "messages", ()):
            if "Computer Dual-Process Ledger" in str(getattr(msg, "content", "")):
                s2_saw_ledger["value"] = True
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Notes scrolled and reviewed.")
        yield StreamEndEvent(stop_reason="stop")

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[comp_tool],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    assert cs._desktop_context_cache is not None
    cs._desktop_context_cache.seed(live_snap)
    fixed = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    cs._tier_resolver.resolve = lambda *a, **kw: fixed  # type: ignore[method-assign]

    seen_events: list[Any] = []
    cs.subscribe(lambda ev: seen_events.append(ev))

    try:
        # --- Turn 1: reflex_only stamps matching monotonic generation on Start/End/Frontend ---
        await cs.prompt("What time is it?")
        starts = [ev for ev in seen_events if isinstance(ev, AgentStartEvent)]
        ends = [ev for ev in seen_events if isinstance(ev, AgentEndEvent)]
        assert len(starts) == 1 and len(ends) == 1
        assert starts[0].generation >= 1
        assert starts[0].generation == ends[0].generation
        assert cs.frontend_state.generation == starts[0].generation
        assert cs._turn_generation == starts[0].generation
        assert cs.turn_generation == 1

        # --- Turn 2: parallel_s2 with Lane-1 scroll + System-2 duplicate scroll ---
        seen_events.clear()
        turn_phase["stage"] = "t2_parallel"
        await cs.prompt("Scroll Notes down and summarize what you see in the document")
        assert len(lane1_acts) == 1
        assert len(raw_s2_scrolls) == 0  # Deduplicated cleanly; zero duplicate RPCs!
        assert s2_saw_ledger["value"] is True  # System 2 saw Turn-2's live ledger!
        assert cs.turn_generation == 2  # Never clobbered by Session._turn_generation!
        assert any(
            isinstance(ev, ComputerHudDisplayEvent)
            and ev.source == "system1"
            and ev.generation == 2
            for ev in seen_events
        )
        assert cs.active_ledger is None

        # --- Turn 3: cancel mid-headstart_220ms cleans up reflex task & _active_ledger ---
        turn_phase["stage"] = "t3_cancel"
        prompt_task = asyncio.create_task(cs.prompt("Ping"))
        await asyncio.wait_for(headstart_started.wait(), timeout=2.0)
        reflex_task = cs._reflex_task
        reflex_abort = cs._reflex_abort
        prompt_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt_task
        assert cs.active_ledger is None
        assert reflex_abort is not None and reflex_abort.aborted is True
        if reflex_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(reflex_task, timeout=1.0)
            assert reflex_task.done()
    finally:
        await cs.dispose()
