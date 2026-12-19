"""Focused regression tests for <300ms model/effort/fast settings switches."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.model import configure, discovery
from local_operator.providers import shared_catalogue
from local_operator.server.utils import settings_intents as si
from local_operator.session.model_selection import read_model_selection
from local_operator.session.runtime import serving
from local_operator.session.transcript import Transcript

SID_COLD = "c01d00000001"
SID_WARM = "4a7b00000001"


def _init_session(root: Path, sid: str) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    row = {
        "id": "u0",
        "ts": 1760000000.0,
        "type": "message",
        "payload": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    }
    jpath.write_bytes((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
    return sdir


def test_a_parked_model_pick_journals_auto_only_on_entry(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sdir = _init_session(tmp_path, SID_COLD)
    cache = tmp_path / ".local-operator" / "cache"
    cache.mkdir(parents=True)
    (cache / "radient.listing.json").write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "payload": {
                    "capture": discovery.listing_capture_version("radient"),
                    "models": [
                        {
                            "id": "auto",
                            "context_window": 128_000,
                            "reasoning_efforts": ["minimal", "low", "high"],
                        }
                    ],
                },
            }
        )
    )
    for value, effort, want in (
        ("anthropic/claude-opus-5", "low", "low"),
        ("radient/auto", None, "auto"),
        ("anthropic/claude-opus-5", "low", "low"),
        ("radient/auto", "high", "high"),
        ("radient/auto", None, "high"),
    ):
        outcome = si._try_apply_cold_local(tmp_path, SID_COLD, "model", value, effort)
        assert outcome is not None and outcome.status == "applied", outcome
        selected = read_model_selection(sdir, read_only=True)
        assert selected is not None and (selected.selector, selected.effort) == (value, want)


# ---------------------------------------------------------------------------
# 1. Cold/parked local disk-only model/effort/fast switch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cold_local_switch_persists_to_disk_without_spawning_runtime(
    tmp_path: Path,
) -> None:
    sdir = _init_session(tmp_path, SID_COLD)
    jpath = sdir / "transcript.jsonl"
    before_ino = jpath.stat().st_ino
    bind_calls = 0

    async def forbidden_bind() -> None:
        nonlocal bind_calls
        bind_calls += 1
        raise AssertionError("must not spawn runtime for cold local switch")

    class Pool:
        root = tmp_path
        bridges: dict[str, Any] = {}

        @contextlib.asynccontextmanager
        async def session(self, sid: str):
            yield SimpleNamespace(
                remote_row=None,
                remote=SimpleNamespace(_client=None, bind_runtime=forbidden_bind),
                users=1,
            )

    driver = si.BridgeDriver(Pool)
    assert driver.is_warm(SID_COLD, "model") is True
    assert driver.is_warm(SID_COLD, "cwd") is False

    # Pre-warm lazy modules imported inside ``_try_apply_cold_local`` and nested
    # ``cached_model_info_stale_ok`` / ``offered_model_ids`` calls so slow CI
    # workers measure steady-state switch latency (~8-10 ms) rather than
    # one-time Python module import overhead (w2-m1 / r3-m1).
    import local_operator.guard.session_scope  # noqa: F401
    import local_operator.model.discovery  # noqa: F401
    import local_operator.model.registry  # noqa: F401
    import local_operator.providers.local  # noqa: F401
    import local_operator.providers.registry  # noqa: F401
    import local_operator.resume  # noqa: F401
    import local_operator.server.utils.desktop_sessions  # noqa: F401
    import local_operator.session.cold_model  # noqa: F401
    import local_operator.session.compression  # noqa: F401
    import local_operator.session.model_admission  # noqa: F401
    import local_operator.session_lease  # noqa: F401

    configure.cached_model_info_stale_ok("openai", "gpt-6.2-sol", base=tmp_path)
    local_operator.model.discovery.offered_model_ids("openai", root=tmp_path)

    t0 = time.perf_counter()
    out_model = await driver.apply(
        SID_COLD, "model", "openai/gpt-6.2-sol", "high", request_id="req-cold-m"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out_model.status == "applied" and out_model.owner_confirmed is True
    assert bind_calls == 0
    assert elapsed_ms < 250.0
    assert jpath.stat().st_ino == before_ino

    sel = read_model_selection(sdir, read_only=True)
    assert sel is not None
    assert sel.selector == "openai/gpt-6.2-sol"
    assert sel.effort == "high"
    assert sel.fast is False

    out_effort = await driver.apply(SID_COLD, "effort", "medium", None, request_id="req-cold-e")
    assert out_effort.status == "applied" and out_effort.owner_confirmed is True
    out_fast = await driver.apply(SID_COLD, "fast", True, None, request_id="req-cold-f")
    assert out_fast.status == "applied" and out_fast.owner_confirmed is True

    sel2 = read_model_selection(sdir, read_only=True)
    assert sel2 is not None
    assert sel2.selector == "openai/gpt-6.2-sol"
    assert sel2.effort == "medium"
    assert sel2.fast is True
    assert jpath.stat().st_ino == before_ino

    # Transcript replays the appended selected_model custom rows cleanly.
    tr = Transcript(sdir)
    try:
        entries = tr.entries()
        assert entries[-1].type == "custom"
        assert entries[-1].payload["custom_type"] == "selected_model"
        assert entries[-1].payload["details"]["fast"] is True
    finally:
        tr.close()

    # Switching to a different model resets fast mode to False.
    out_model2 = await driver.apply(
        SID_COLD, "model", "anthropic/claude-opus-4-6", None, request_id="req-cold-m2"
    )
    assert out_model2.status == "applied"
    sel3 = read_model_selection(sdir, read_only=True)
    assert sel3 is not None
    assert sel3.selector == "anthropic/claude-opus-4-6"
    assert sel3.effort == "medium"
    assert sel3.fast is False

    # Unsupported fast mode on claude-opus-4-6, bogus model, bogus effort, and
    # sealed Guard sessions are refused cleanly without appending to disk (B4).
    out_bad_fast = await driver.apply(SID_COLD, "fast", True, None, request_id="req-bad-f")
    assert (out_bad_fast.status, out_bad_fast.code) == ("terminal", "fast_mode_unsupported")
    out_bad_model = await driver.apply(
        SID_COLD, "model", "openai/totally-fake-model-xyz-999", None, request_id="req-bad-m"
    )
    assert (out_bad_model.status, out_bad_model.code) == ("terminal", "model_unknown")
    out_bad_effort = await driver.apply(
        SID_COLD, "effort", "ultra_turbo_invalid", None, request_id="req-bad-e"
    )
    assert (out_bad_effort.status, out_bad_effort.code) == ("terminal", "effort_unsupported")
    lines_before_seal = len(jpath.read_text(encoding="utf-8").splitlines())
    with patch("local_operator.guard.session_scope.is_session_sealed", return_value=True):
        out_sealed = await driver.apply(SID_COLD, "effort", "low", None, request_id="req-sealed")
    assert (out_sealed.status, out_sealed.code) == ("terminal", "session_guard_sealed")
    assert len(jpath.read_text(encoding="utf-8").splitlines()) == lines_before_seal

    # Disconnected local bridge (_client=None) is ignored by BridgeDriver.current() (M1).
    class DisconnectedPool:
        root = tmp_path
        bridges = {
            SID_COLD: SimpleNamespace(
                remote_row=None,
                remote=SimpleNamespace(
                    _client=None,
                    settings_reading=lambda: {"model": "openai/stale-cached", "effort": "low"},
                ),
            )
        }

    cur_after_cold = await si.BridgeDriver(DisconnectedPool).current(SID_COLD)
    assert cur_after_cold.model == "anthropic/claude-opus-4-6"

    # When a live runtime PID exists, cold fast path declines and calls bind_runtime.
    with patch("local_operator.resume.live_runtime_pid", return_value=os.getpid()):
        assert driver.is_warm(SID_COLD, "model") is False
        out_live = await driver.apply(
            SID_COLD, "effort", "low", None, request_id="req-live-fallback"
        )
    assert bind_calls == 1
    assert out_live.status == "retry"


# ---------------------------------------------------------------------------
# 2. Dedicated warm semaphore lane is never starved by 4 slow/cold/mesh ops
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_warm_lane_not_blocked_by_saturated_slow_lane(tmp_path: Path) -> None:
    slow_sids = [f"510a0000000{i}" for i in range(4)]
    for sid in (*slow_sids, SID_WARM):
        _init_session(tmp_path, sid)

    slow_entered = asyncio.Event()
    release_slow = asyncio.Event()
    slow_count = 0
    warm_done = asyncio.Event()

    class MixedDriver:
        def is_warm(self, session_id: str, kind: str) -> bool:
            return session_id == SID_WARM and kind in {"model", "effort", "fast"}

        async def current(self, session_id: str) -> si.Current:
            return si.Current(model="openai/gpt-4o", effort="low", fast=False)

        async def apply(
            self,
            session_id: str,
            kind: str,
            value: Any,
            effort: str | None,
            *,
            request_id: str,
        ) -> si.Outcome:
            nonlocal slow_count
            if session_id in slow_sids:
                slow_count += 1
                if slow_count == 4:
                    slow_entered.set()
                await release_slow.wait()
                return si.Outcome("applied", owner_confirmed=True)
            warm_done.set()
            return si.Outcome("applied", owner_confirmed=True)

    applier = si.SettingsApplier(tmp_path, MixedDriver())
    try:
        for sid in slow_sids:
            await applier.submit(
                sid, kind="cwd", value="/tmp", effort=None, request_id=f"r-{sid}", base="/old"
            )
        await asyncio.wait_for(slow_entered.wait(), timeout=2.0)

        t0 = time.perf_counter()
        await applier.submit(
            SID_WARM,
            kind="model",
            value="openai/gpt-5",
            effort="high",
            request_id="r-warm",
            base="openai/gpt-4o",
        )
        await asyncio.wait_for(warm_done.wait(), timeout=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0
    finally:
        release_slow.set()
        await applier.close()


# ---------------------------------------------------------------------------
# 3. OpenAI stale-while-revalidate & executor pool size
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_warm_and_stale_info_skips_blocking_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert serving._SWITCH_EXECUTOR_WORKERS >= 6
    configure.invalidate_model_info_cache()
    try:
        # Unknown model still returns None (never fabricates fallback rows).
        assert (
            configure.cached_model_info_stale_ok(
                "openai", "gpt-definitely-not-a-real-model-xyz", base=tmp_path
            )
            is None
        )

        # Known static OpenAI model (not mesh-borrowed) resolves with zero HTTP —
        # including case-insensitive lookup of GPT-6.2-Sol!
        monkeypatch.setattr(shared_catalogue, "source", lambda *_a, **_kw: None)
        info = configure.cached_model_info_stale_ok("openai", "GPT-6.2-Sol", base=tmp_path)
        assert info is not None
        assert info.id.lower() == "gpt-6.2-sol"

        # Unscoped warm_model_info("openai", ...) refuses process-global _paint_memo
        # so cross-root / mesh-borrowed catalogues can never leak (B3).
        bucket = int(time.time() // configure.DEFAULT_TTL_S)
        configure._paint_memo[("openai", "GPT-6.2-Sol", bucket)] = info.model_copy(
            update={"id": "GPT-6.2-Sol", "name": "GPT-6.2-Sol"}
        )
        assert configure.warm_model_info("openai", "GPT-6.2-Sol") is None

        # prepare_selection returns immediately when local_ready=True without calling sync RPC.
        def forbidden_sync(*_a: Any, **_kw: Any) -> None:
            raise AssertionError("must not call prepare_selection_sync when local_ready=True")

        monkeypatch.setattr(shared_catalogue, "prepare_selection_sync", forbidden_sync)
        t0 = time.perf_counter()
        await shared_catalogue.prepare_selection("openai", tmp_path, local_ready=True)
        assert (time.perf_counter() - t0) * 1000.0 < 50.0

        # Mesh borrower with NO cached receipt returns None even when _paint_memo is populated.
        configure._paint_memo[("openai", "gpt-6.2-sol", bucket - 1)] = info
        monkeypatch.setattr(shared_catalogue, "source", lambda *_a, **_kw: (object(), 1, 1))
        monkeypatch.setattr(shared_catalogue, "cached", lambda *_a, **_kw: None)
        assert configure.cached_model_info_stale_ok("openai", "gpt-6.2-sol", base=tmp_path) is None

        # Approved-but-latched share (source=None, approved=True) also returns None
        # (no static fallback).
        monkeypatch.setattr(shared_catalogue, "source", lambda *_a, **_kw: None)
        monkeypatch.setattr(shared_catalogue, "approved", lambda *_a, **_kw: True)
        assert configure.cached_model_info_stale_ok("openai", "gpt-4o", base=tmp_path) is None
    finally:
        configure.invalidate_model_info_cache()


# ---------------------------------------------------------------------------
# 4. Per-kind settings_results[kind] checked BEFORE read_model_selection()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_settings_results_avoids_disk_scan_and_concurrent_clobber(
    tmp_path: Path,
) -> None:
    _init_session(tmp_path, SID_WARM)

    reading = {
        "model": "openai/gpt-5",
        "effort": "high",
        "fast": False,
        # Singular slot holds ONLY effort (would have clobbered model on old code!)
        "settings_result": {"request_id": "req-e", "kind": "effort", "ok": True},
        "settings_results": {
            "model": {"request_id": "req-m", "kind": "model", "ok": True},
            "effort": {"request_id": "req-e", "kind": "effort", "ok": True},
        },
    }

    class Pool:
        root = tmp_path
        bridges = {
            SID_WARM: SimpleNamespace(
                remote_row=None,
                remote=SimpleNamespace(
                    _client=object(),
                    settings_reading=lambda: reading,
                ),
            )
        }

    driver = si.BridgeDriver(Pool)
    with patch(
        "local_operator.session.model_selection.read_model_selection",
        side_effect=AssertionError("must not backward-scan transcript when live bridge synced"),
    ):
        cur = await driver.current(SID_WARM)

    assert cur.model == "openai/gpt-5"
    assert cur.effort == "high"
    assert cur.result_for("model", "req-m") == {
        "request_id": "req-m",
        "kind": "model",
        "ok": True,
    }
    assert cur.result_for("effort", "req-e") == {
        "request_id": "req-e",
        "kind": "effort",
        "ok": True,
    }


# ---------------------------------------------------------------------------
# 5. Detached viewer (users == 0) receives fast push-woken confirm & refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detached_viewer_confirm_hold_settles_ok_and_refusal(tmp_path: Path) -> None:
    _init_session(tmp_path, SID_WARM)
    detached_events: list[str] = []

    class QueuedClient:
        async def set_model(
            self,
            provider: str,
            model_id: str,
            effort: str | None = None,
            *,
            defer_ok: bool = False,
            request_id: str | None = None,
        ) -> str:
            ok = model_id != "bad-model"

            async def _push() -> None:
                await asyncio.sleep(0.01)
                payload = (
                    {"request_id": request_id, "kind": "model", "ok": True}
                    if ok
                    else {
                        "request_id": request_id,
                        "kind": "model",
                        "ok": False,
                        "code": "model_unknown",
                        "message": "unknown model",
                    }
                )
                si.notify_active_appliers(
                    tmp_path, SID_WARM, payload, settings_results={"model": payload}
                )

            asyncio.create_task(_push())
            return "queued"

    async def bound() -> None:
        return None

    class Pool:
        root = tmp_path
        bridges: dict[str, Any] = {}

        @contextlib.asynccontextmanager
        async def session(self, sid: str):
            yield SimpleNamespace(
                remote_row=None,
                users=1,  # sole holder: exiting detaches immediately
                remote=SimpleNamespace(
                    _client=QueuedClient(),
                    bind_runtime=bound,
                    _require_routed_model_admission=lambda _t: None,
                    settings_reading=lambda: {"model": "openai/gpt-4o"},
                ),
            )
            detached_events.append(sid)

    driver = si.BridgeDriver(Pool)
    t0 = time.perf_counter()
    ok_out = await driver.apply(SID_WARM, "model", "openai/gpt-5", None, request_id="req-ok")
    assert (ok_out.status, ok_out.owner_confirmed) == ("applied", True)
    assert (time.perf_counter() - t0) * 1000.0 < 250.0

    t1 = time.perf_counter()
    bad_out = await driver.apply(SID_WARM, "model", "openai/bad-model", None, request_id="req-bad")
    assert (bad_out.status, bad_out.code) == ("terminal", "model_unknown")
    assert (time.perf_counter() - t1) * 1000.0 < 250.0
    assert len(detached_events) == 2


# ---------------------------------------------------------------------------
# 6. IntentStore.save(durable=False) cuts redundant fsyncs to <= 2 per switch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_intent_store_skips_fsync_on_transient_states(tmp_path: Path) -> None:
    _init_session(tmp_path, SID_WARM)

    class InstantDriver:
        async def current(self, session_id: str) -> si.Current:
            return si.Current(model="openai/gpt-4o", effort="low", fast=False)

        async def apply(
            self,
            session_id: str,
            kind: str,
            value: Any,
            effort: str | None,
            *,
            request_id: str,
        ) -> si.Outcome:
            return si.Outcome("applied", owner_confirmed=True)

    fsync_calls = 0
    real_fsync = os.fsync

    def _counting_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        real_fsync(fd)

    applier = si.SettingsApplier(tmp_path, InstantDriver())
    try:
        with patch("os.fsync", side_effect=_counting_fsync):
            await applier.submit(
                SID_WARM,
                kind="effort",
                value="high",
                effort=None,
                request_id="req-fsync",
                base="low",
            )
            deadline = time.monotonic() + 2.0
            snap: dict[str, Any] = {}
            while time.monotonic() < deadline:
                snap = (await applier.snapshot(SID_WARM)).get(SID_WARM, {})
                if snap.get("effort", {}).get("state") == "applied":
                    break
                await asyncio.sleep(0.005)
        assert snap["effort"]["state"] == "applied"
        # Only submit (pending) + terminal (applied) call os.fsync (applying skipped).
        assert fsync_calls <= 2, f"expected <= 2 fsyncs, got {fsync_calls}"
    finally:
        await applier.close()


# ---------------------------------------------------------------------------
# 7. Disk-only cached_model_info_stale_ok enrichment & completeness gate
# ---------------------------------------------------------------------------


def _plant_cache_doc(cache: Path, stem: str, payload: dict[str, Any], *, age_s: float = 10) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{stem}.json").write_text(
        json.dumps({"fetched_at": time.time() - age_s, "payload": payload}),
        encoding="utf-8",
    )


def test_cached_model_info_stale_ok_enriches_vertex_and_ai_studio_gemini_helium_disk_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk-cached Vertex & AI Studio listings + models.dev enrich
    ``gemini-helium`` to 1M context, canonical display names, prices, audio
    input, 5-rung effort ladder, and Gemini 4+ sampling omission with zero HTTP."""
    from local_operator.model import prices

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    # Vertex AI publisherModels listing carries bare model ids only.
    _plant_cache_doc(
        cache,
        "google-vertex.listing",
        {
            "capture": discovery.listing_capture_version("google-vertex"),
            "models": [{"id": "gemini-helium", "name": "gemini-helium"}],
        },
    )
    # AI Studio listing with echo name and no prices.
    _plant_cache_doc(
        cache,
        "google.listing",
        {
            "capture": discovery.listing_capture_version("google"),
            "models": [{"id": "gemini-helium", "name": "models/gemini-helium"}],
        },
    )
    helium_entry = {
        "id": "gemini-helium",
        "name": "Gemini Helium",
        "cost": {"input": 1.5, "output": 7.5, "cache_read": 0.15},
        "limit": {"context": 1_048_576, "output": 65_536},
        "modalities": {"input": ["text", "image", "audio"], "output": ["text"]},
        "reasoning_options": [
            {"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh"]}
        ],
    }
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project(
            {
                "google-vertex": {"id": "google-vertex", "models": {"gemini-helium": helium_entry}},
                "google": {"id": "google", "models": {"gemini-helium": helium_entry}},
            },
            '"v-helium"',
        ),
    )

    def forbidden_http(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("cached_model_info_stale_ok must perform zero HTTP")

    monkeypatch.setattr("httpx.get", forbidden_http)
    monkeypatch.setattr("httpx.Client.send", forbidden_http)

    v_info = configure.cached_model_info_stale_ok("google-vertex", "gemini-helium", base=tmp_path)
    assert v_info is not None
    assert v_info.context_window == 1_048_576
    assert v_info.max_tokens == 65_536
    assert v_info.name == "Vertex Gemini Helium"
    assert v_info.input_price == 1.5
    assert v_info.output_price == 7.5
    assert v_info.supports_audio_input is True
    assert v_info.supports_prompt_cache is True

    v_spec = configure.build_model_spec("google-vertex", "gemini-helium", v_info)
    assert v_spec.context_window == 1_048_576
    assert v_spec.display_name == "Vertex Gemini Helium"
    assert v_spec.reasoning_efforts == ("minimal", "low", "medium", "high", "xhigh")
    assert v_spec.supports_sampling_params is False

    g_info = configure.cached_model_info_stale_ok("google", "gemini-helium", base=tmp_path)
    assert g_info is not None
    assert g_info.context_window == 1_048_576
    assert g_info.max_tokens == 65_536
    assert g_info.name == "Gemini Helium"
    assert g_info.input_price == 1.5
    assert g_info.output_price == 7.5
    assert g_info.supports_audio_input is True
    assert g_info.supports_prompt_cache is True

    g_spec = configure.build_model_spec("google", "gemini-helium", g_info)
    assert g_spec.context_window == 1_048_576
    assert g_spec.display_name == "Gemini Helium"
    assert g_spec.reasoning_efforts == ("minimal", "low", "medium", "high", "xhigh")
    assert g_spec.supports_sampling_params is False


def test_cached_model_info_stale_ok_refuses_bare_google_rows_when_models_dev_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``models-dev.listing.json`` lacks ``gemini-helium``, refuse to hand
    back a 128k/nameless placeholder so live ``resolve_model_info`` refetches."""
    from local_operator.model import prices

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    # Bare windowless Vertex row + stale models.dev lacking gemini-helium.
    _plant_cache_doc(
        cache,
        "google-vertex.listing",
        {
            "capture": discovery.listing_capture_version("google-vertex"),
            "models": [{"id": "gemini-helium", "name": "gemini-helium", "context_window": 0}],
        },
    )
    # Bare windowless AI Studio row.
    _plant_cache_doc(
        cache,
        "google.listing",
        {
            "capture": discovery.listing_capture_version("google"),
            "models": [{"id": "gemini-helium", "name": "gemini-helium", "context_window": 0}],
        },
    )
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project({"google": {"id": "google", "models": {}}}, '"stale"'),
    )

    assert (
        configure.cached_model_info_stale_ok("google-vertex", "gemini-helium", base=tmp_path)
        is None
    )
    assert configure.cached_model_info_stale_ok("google", "gemini-helium", base=tmp_path) is None

    # Even with a real context_window, an unpriced nameless echo row for a
    # price-catalogue provider still defers to live resolution.
    _plant_cache_doc(
        cache,
        "google.listing",
        {
            "capture": discovery.listing_capture_version("google"),
            "models": [
                {"id": "gemini-helium", "name": "gemini-helium", "context_window": 1_048_576}
            ],
        },
    )
    assert configure.cached_model_info_stale_ok("google", "gemini-helium", base=tmp_path) is None


def test_cached_model_info_stale_ok_preserves_openai_oauth_context_window_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk-only enrichment must never overwrite OAuth OpenAI's account-scoped
    context windows with ``models.dev``'s public API window."""
    from local_operator.model import prices

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    acct = "acct-oauth-iso"
    cache_key = discovery._cache_key(
        "openai", account_scoped=True, account_id=acct, host_scoped=True
    )
    _plant_cache_doc(
        cache,
        cache_key,
        {
            "capture": discovery.listing_capture_version("openai"),
            "models": [
                {
                    "id": "gpt-oauth-unshipped",
                    "name": "gpt-oauth-unshipped",
                    "context_window": 272_000,
                    "default_context_window": 272_000,
                    "max_context_window": 272_000,
                }
            ],
        },
    )
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project(
            {
                "openai": {
                    "id": "openai",
                    "models": {
                        "gpt-oauth-unshipped": {
                            "id": "gpt-oauth-unshipped",
                            "name": "GPT OAuth Unshipped",
                            "cost": {"input": 5.0, "output": 20.0},
                            "limit": {"context": 1_000_000, "output": 128_000},
                        }
                    },
                }
            },
            '"openai-etag"',
        ),
    )

    monkeypatch.setattr(
        configure, "_catalogue_credential", lambda provider, *, base=None: ("oauth-tok", True, acct)
    )
    monkeypatch.setattr(shared_catalogue, "source", lambda base, **kw: None)
    monkeypatch.setattr(shared_catalogue, "approved", lambda base: False)

    info = configure.cached_model_info_stale_ok("openai", "gpt-oauth-unshipped", base=tmp_path)
    assert info is not None
    assert info.context_window == 272_000
    assert info.default_context_window == 272_000
    assert info.max_context_window == 272_000
    assert info.name == "GPT OAuth Unshipped"


def test_cached_model_info_stale_ok_accepts_free_models_from_models_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free models (``found.free=True``, including nameless free entries and
    curated title-case ``GLM-4.7-Flash``) pass the completeness gate."""
    from local_operator.model import prices

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    _plant_cache_doc(
        cache,
        "google.listing",
        {
            "capture": discovery.listing_capture_version("google"),
            "models": [{"id": "gemini-free-exp", "name": "gemini-free-exp"}],
        },
    )
    _plant_cache_doc(
        cache,
        "zai.listing",
        {
            "capture": discovery.listing_capture_version("zai"),
            "models": [{"id": "glm-4.7-flash", "name": "GLM-4.7-Flash"}],
        },
    )
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project(
            {
                "google": {
                    "id": "google",
                    "models": {
                        "gemini-free-exp": {
                            "id": "gemini-free-exp",
                            "name": "",
                            "cost": {"input": 0, "output": 0},
                            "limit": {"context": 1_048_576, "output": 32_768},
                            "modalities": {"input": ["text"], "output": ["text"]},
                        }
                    },
                },
                "zai": {
                    "id": "zai",
                    "models": {
                        "glm-4.7-flash": {
                            "id": "glm-4.7-flash",
                            "name": "GLM-4.7-Flash",
                            "cost": {"input": 0, "output": 0},
                            "limit": {"context": 200_000, "output": 16_384},
                            "modalities": {"input": ["text"], "output": ["text"]},
                        }
                    },
                },
            },
            '"free-etag"',
        ),
    )

    g_free = configure.cached_model_info_stale_ok("google", "gemini-free-exp", base=tmp_path)
    assert g_free is not None
    assert g_free.context_window == 1_048_576
    assert (g_free.input_price, g_free.output_price) == (0.0, 0.0)

    zai_free = configure.cached_model_info_stale_ok("zai", "glm-4.7-flash", base=tmp_path)
    assert zai_free is not None
    assert zai_free.context_window == 200_000
    assert zai_free.name == "GLM-4.7-Flash"
    assert (zai_free.input_price, zai_free.output_price) == (0.0, 0.0)


def test_cached_model_info_stale_ok_openrouter_fallback_normalises_caller_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenRouter-only disk fallback matches ``models/...`` and mixed-case
    caller ids by keying on matched ``row.id``."""
    from local_operator.model import prices

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    _plant_cache_doc(
        cache,
        "google.listing",
        {
            "capture": discovery.listing_capture_version("google"),
            "models": [{"id": "gemini-helium", "name": "gemini-helium"}],
        },
    )
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project({"google": {"id": "google", "models": {}}}, '"empty-md"'),
    )
    _plant_cache_doc(
        cache,
        "openrouter.listing",
        {
            "capture": discovery.listing_capture_version("openrouter"),
            "models": [
                {
                    "id": "google/gemini-helium",
                    "name": "Google: Gemini Helium",
                    "context_window": 1_048_576,
                    "max_tokens": 65_536,
                    "input_price": 1.5,
                    "output_price": 7.5,
                }
            ],
        },
    )

    for caller_id in ("models/gemini-helium", "Gemini-Helium"):
        info = configure.cached_model_info_stale_ok("google", caller_id, base=tmp_path)
        assert info is not None, f"expected OpenRouter fallback for {caller_id!r}"
        assert info.context_window == 1_048_576
        assert (info.input_price, info.output_price) == (1.5, 7.5)


def test_cached_model_info_stale_ok_accepts_unshipped_deepseek_native_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unshipped DeepSeek native listing row with a real context window is
    not rejected by the price-catalogue completeness gate."""
    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    _plant_cache_doc(
        cache,
        "deepseek.listing",
        {
            "capture": discovery.listing_capture_version("deepseek"),
            "models": [
                {
                    "id": "deepseek-future-unshipped",
                    "name": "deepseek-future-unshipped",
                    "context_window": 131_072,
                    "max_tokens": 8_192,
                }
            ],
        },
    )

    info = configure.cached_model_info_stale_ok(
        "deepseek", "deepseek-future-unshipped", base=tmp_path
    )
    assert info is not None
    assert info.context_window == 131_072
    assert info.max_tokens == 8_192


def test_cached_model_info_stale_ok_skips_windowless_prior_bucket_paint_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A windowless prior-bucket ``_paint_memo`` entry (``context_window=-1``)
    must not bypass Step 3 disk enrichment or the completeness gate."""
    from local_operator.model import prices
    from local_operator.model.registry import ModelInfo

    configure.invalidate_model_info_cache()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / ".local-operator" / "cache"

    _plant_cache_doc(
        cache,
        "google-vertex.listing",
        {
            "capture": discovery.listing_capture_version("google-vertex"),
            "models": [{"id": "gemini-helium", "name": "gemini-helium", "context_window": 0}],
        },
    )
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project({"google-vertex": {"id": "google-vertex", "models": {}}}, '"empty"'),
    )
    configure._paint_memo[("google-vertex", "gemini-helium", 1)] = ModelInfo(
        id="gemini-helium",
        name="gemini-helium",
        description="Unknown model",
        context_window=-1,
    )

    assert (
        configure.cached_model_info_stale_ok("google-vertex", "gemini-helium", base=tmp_path)
        is None
    )

    # Once models.dev carries the real window, Step 3 enriches instead of
    # returning the stale windowless memo entry.
    _plant_cache_doc(
        cache,
        prices.PRICE_CATALOGUE_KEY,
        prices.project(
            {
                "google-vertex": {
                    "id": "google-vertex",
                    "models": {
                        "gemini-helium": {
                            "id": "gemini-helium",
                            "name": "Gemini Helium",
                            "cost": {"input": 1.5, "output": 7.5},
                            "limit": {"context": 1_048_576, "output": 65_536},
                        }
                    },
                }
            },
            '"fresh"',
        ),
    )
    enriched = configure.cached_model_info_stale_ok("google-vertex", "gemini-helium", base=tmp_path)
    assert enriched is not None
    assert enriched.context_window == 1_048_576
    assert enriched.name == "Vertex Gemini Helium"
