"""Unit and contract tests for Fixes #1, #2, and #3 (OAuth keys, ModelSpec, Vertex & 502 bench)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.dual_process import (
    REFLEX_SYSTEM_PROMPT,
    FrontmostContextSnapshot,
    invoke_reflex_model,
    parse_reflex_decision,
)
from local_operator.computer_use.system1 import (
    System1RouteBench,
    System1VisualAdapter,
    _has_local_auth_store_credential,
)
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.providers.auth_store import (
    CREDENTIAL_SECRET_KEYS,
    AuthStore,
    credential_has_secret,
)
from local_operator.providers.clients import AnthropicClient, thinking_binds_prefix
from local_operator.providers.model_tiers import (
    FAST_VISION_MODEL_DEFAULTS,
    MINI_TIER_ROSTER,
    ProviderModelTierResolver,
    TierTarget,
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
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    return root


# ---------------------------------------------------------------------------
# Fix #1 — Real OAuth "access" / "refresh" keys
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_oauth_access_refresh_keys(isolated_env: Path) -> None:
    assert "access" in CREDENTIAL_SECRET_KEYS
    assert "refresh" in CREDENTIAL_SECRET_KEYS
    assert credential_has_secret({"access": "tok-access"}) is True
    assert credential_has_secret({"refresh": "tok-refresh"}) is True
    assert credential_has_secret({"api_key": "k"}) is True
    assert credential_has_secret({"access": "   "}) is False
    assert credential_has_secret({}) is False
    assert credential_has_secret(None) is False

    # Persist real AuthStore SQLite rows using exact production OAuth shape ("access"/"refresh").
    db_path = isolated_env / "auth.db"
    store = AuthStore(db_path, config_dir=isolated_env)
    try:
        store.upsert_credential(
            "openai",
            {"type": "oauth", "access": "oa-access-1", "refresh": "oa-refresh-1"},
        )
        store.upsert_credential(
            "anthropic",
            {"type": "oauth", "access": "an-access-1", "refresh": "an-refresh-1"},
        )
        store.upsert_credential(
            "google-vertex",
            {
                "type": "oauth",
                "access": "vx-access-1",
                "refresh": "vx-refresh-1",
                "project_id": "proj-demo-123",
            },
        )

        # Disabled provider row must be ignored.
        disabled_row = store.upsert_credential(
            "openrouter",
            {"type": "oauth", "access": "or-disabled", "refresh": "or-refresh"},
        )
        store.disable_credential(disabled_row.id, "revoked")

        # 1. Local auth store credential helper accepts all three primary providers, zero I/O.
        assert _has_local_auth_store_credential(isolated_env, "openai", auth_store=store) is True
        assert _has_local_auth_store_credential(isolated_env, "anthropic", auth_store=store) is True
        assert (
            _has_local_auth_store_credential(
                isolated_env, "google-vertex", auth_store=store, require_oauth_project=True
            )
            is True
        )
        assert (
            _has_local_auth_store_credential(isolated_env, "openrouter", auth_store=store) is False
        )

        # 2. ProviderModelTierResolver yields non-None mini and mid for all 3 providers!
        resolver = ProviderModelTierResolver(config_dir=isolated_env, auth_store=store)
        for provider, large_model in (
            ("openai", "gpt-6.3-astra"),
            ("anthropic", "claude-opus-5-5"),
            ("google-vertex", "gemini-4-neon"),
        ):
            tiers = resolver.resolve(ModelSpec(provider=provider, model_id=large_model))
            assert tiers.mini is not None, f"{provider} mini should resolve from OAuth row"
            assert tiers.mini.provider == provider
            assert tiers.mid is not None, f"{provider} mid should resolve from OAuth row"
            assert tiers.mid.provider == provider

        # 3. System1VisualAdapter.route_status lists all 3 providers as available routes!
        adapter = System1VisualAdapter(config_dir=isolated_env, auth_store=store)
        try:
            status = await adapter.route_status()
            available = set(status["available_routes"])
            assert any(r.startswith("openai:") for r in available), available
            assert "anthropic:claude-haiku-4-5-20251001" in available, available
            assert "google-vertex:gemini-3.8-flash" in available, available
        finally:
            await adapter.aclose()
    finally:
        store.close()

    # 4. Vertex OAuth row WITHOUT project_id must still be rejected by require_oauth_project=True.
    db2 = isolated_env / "auth_noproj.db"
    store2 = AuthStore(db2, config_dir=isolated_env)
    try:
        store2.upsert_credential(
            "google-vertex",
            {"type": "oauth", "access": "vx-access-noproj", "refresh": "vx-refresh-noproj"},
        )
        assert (
            _has_local_auth_store_credential(
                isolated_env, "google-vertex", auth_store=store2, require_oauth_project=True
            )
            is False
        )
    finally:
        store2.close()


# ---------------------------------------------------------------------------
# Fix #2 — build_model_spec() everywhere + non-thinking reflex + omit-null JSON
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_tier_to_model_spec_and_reflex_request() -> None:
    # 1. Haiku 5.5 with reasoning_effort=None must NOT inherit catalog default "medium".
    haiku55_none = TierTarget("anthropic", "claude-haiku-5-5", None).to_model_spec()
    assert haiku55_none.reasoning_effort is None
    assert haiku55_none.supports_sampling_params is False
    assert haiku55_none.supports_prompt_cache is True
    assert "low" in haiku55_none.reasoning_efforts

    # 2. Explicit valid rung ("low") is preserved.
    haiku55_low = TierTarget("anthropic", "claude-haiku-5-5", "low").to_model_spec()
    assert haiku55_low.reasoning_effort == "low"
    assert thinking_binds_prefix(haiku55_low) is True

    # 3. Haiku 4.5 leads Anthropic mini roster and fast vision defaults.
    assert MINI_TIER_ROSTER["anthropic"][0] == ("claude-haiku-4-5-20251001", None)
    assert FAST_VISION_MODEL_DEFAULTS["anthropic"] == "claude-haiku-4-5-20251001"
    haiku45 = TierTarget("anthropic", "claude-haiku-4-5-20251001", None).to_model_spec()
    assert haiku45.reasoning_effort is None
    assert haiku45.reasoning_efforts == ()
    assert haiku45.supports_prompt_cache is True

    # 4. OpenRouter mini roster leads with Haiku 5.5 effort="none".
    assert MINI_TIER_ROSTER["openrouter"][0] == ("anthropic/claude-haiku-5.5", "none")
    or_spec = TierTarget("openrouter", "anthropic/claude-haiku-5.5", "none").to_model_spec()
    assert or_spec.reasoning_effort == "none"
    assert or_spec.supports_sampling_params is False
    assert thinking_binds_prefix(or_spec) is False

    # 5. AnthropicClient._build_body omits thinking & output_config for effort="none" and None.
    client = AnthropicClient()
    for spec in (
        haiku55_none,
        haiku55_none.model_copy(
            update={
                "reasoning_effort": "none",
                "reasoning_efforts": ("none", "low", "medium"),
            }
        ),
    ):
        req = ChatRequest(
            model=spec,
            system_blocks=["sys"],
            messages=[Message.user("hi")],
            tools=[],
            max_tokens=384,
            temperature=None,
            tool_choice="none",
        )
        body = client._build_body(req)
        assert "thinking" not in body
        assert "output_config" not in body
        assert "temperature" not in body

    body_low = client._build_body(
        ChatRequest(
            model=haiku55_low,
            system_blocks=["sys"],
            messages=[Message.user("hi")],
            tools=[],
            max_tokens=384,
            temperature=None,
            tool_choice="none",
        )
    )
    assert body_low["thinking"] == {"type": "adaptive"}
    assert body_low["output_config"] == {"effort": "low"}

    # 6. invoke_reflex_model uses tier.to_model_spec(), max_tokens=384, temperature=None.
    captured: list[ChatRequest] = []

    async def _fake_stream(request: ChatRequest, signal: AbortSignal):
        del signal
        captured.append(request)
        yield StreamStartEvent()
        # Compact omit-null JSON (optional fields omitted completely).
        yield StreamTextDelta(
            delta=(
                '{"intent_class":"instant_answer","action_kind":"hud_answer",'
                '"confidence":0.95,"needs_system2":false,"hud_step":"Quick answer",'
                '"hud_text":"42"}'
            )
        )
        yield StreamEndEvent(stop_reason="stop")

    snap = FrontmostContextSnapshot(
        captured_at_ms=0,
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title=None,
        secure_input=False,
        running_apps=(),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
    )
    decision = await invoke_reflex_model(
        _fake_stream,
        tier=TierTarget("anthropic", "claude-haiku-5-5", None),
        utterance="what is 6*7?",
        snapshot=snap,
        abort=AbortSignal(),
    )
    assert decision is not None
    assert decision.intent_class == "instant_answer"
    assert decision.hud_text == "42"
    assert decision.target_app_id is None
    assert decision.scroll_dy == 0

    assert len(captured) == 1
    req = captured[0]
    assert req.temperature is None
    assert req.max_tokens == 384
    assert req.isolated is True
    assert req.purpose == "computer_reflex"
    assert req.tools == []
    assert req.tool_choice == "none"
    assert req.model.supports_sampling_params is False
    assert req.model.supports_prompt_cache is True
    assert req.model.reasoning_effort is None
    assert "OMIT" in REFLEX_SYSTEM_PROMPT

    # Truncated JSON fails closed to None (never raises).
    assert parse_reflex_decision('{"intent_class":"instant_answer","hud_text":"trun') is None


# ---------------------------------------------------------------------------
# Fix #3 — google-vertex global 404 filter & immediate 502/503 benching
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_vertex_roster_and_bench(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert MINI_TIER_ROSTER["google-vertex"] == (("gemini-3.8-flash", "low"),)
    assert FAST_VISION_MODEL_DEFAULTS["google-vertex"] == "gemini-3.8-flash"

    @dataclass
    class _Cred:
        id: int
        credential_type: str = "oauth"
        disabled_cause: str | None = None
        data: dict[str, Any] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            if self.data is None:
                self.data = {"access": "tok", "project_id": "p1"}

    class _Store:
        def __init__(self, location: str = "") -> None:
            self._loc = location

        def list_credentials(self, provider: str) -> list[_Cred]:
            if provider != "google-vertex":
                return []
            data = {"access": "tok", "project_id": "p1"}
            if self._loc:
                data["location"] = self._loc
            return [_Cred(1, data=data)]

    # 1. Default global location filters gemini-2.5-flash out of BOTH mini and mid candidates.
    resolver_global = ProviderModelTierResolver(config_dir=isolated_env, auth_store=_Store())
    mini_cands = [m for m, _e in resolver_global._candidates_for_provider("google-vertex", "mini")]
    mid_cands = [m for m, _e in resolver_global._candidates_for_provider("google-vertex", "mid")]
    assert "gemini-2.5-flash" not in mini_cands
    assert "gemini-2.5-flash" not in mid_cands
    assert mini_cands == ["gemini-3.8-flash"]
    assert mid_cands == ["gemini-3.8-flash"]
    tiers = resolver_global.resolve(ModelSpec(provider="google-vertex", model_id="gemini-4-neon"))
    assert tiers.mini is not None and tiers.mini.model_id == "gemini-3.8-flash"
    assert tiers.mid is not None and tiers.mid.model_id == "gemini-3.8-flash"

    # 2. Regional Vertex retains gemini-2.5-flash as mid fallback.
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    mid_regional = [m for m, _e in resolver_global._candidates_for_provider("google-vertex", "mid")]
    assert "gemini-2.5-flash" in mid_regional
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)

    resolver_stored_reg = ProviderModelTierResolver(
        config_dir=isolated_env, auth_store=_Store(location="us-central1")
    )
    assert "gemini-2.5-flash" in [
        m for m, _e in resolver_stored_reg._candidates_for_provider("google-vertex", "mid")
    ]

    # 3. System1RouteBench immediate 502/503 demotion vs 3x 500/504/None vs never 200/400.
    now = [1000.0]
    bench = System1RouteBench(clock=lambda: now[0])

    assert bench.record_failure("native:radient", status=200) is None
    assert bench.record_failure("native:radient", status=400) is None
    assert bench.is_benched("native:radient") is False

    # Single 502 benches immediately for 60s.
    assert bench.record_failure("native:radient", status=502) == 60.0
    assert bench.is_benched("native:radient") is True
    assert bench.remaining_s("native:radient") == pytest.approx(60.0)

    # Single 503 benches immediately for 60s.
    assert bench.record_failure("native:typesafe", status=503) == 60.0
    assert bench.is_benched("native:typesafe") is True

    # 500 / 504 / transport timeout still require 3 consecutive failures.
    assert bench.record_failure("native:openrouter", status=500) is None
    assert bench.is_benched("native:openrouter") is False
    assert bench.record_failure("native:openrouter", status=504) is None
    assert bench.is_benched("native:openrouter") is False
    assert bench.record_failure("native:openrouter", status=None) == 60.0
    assert bench.is_benched("native:openrouter") is True

    # After 61s cooldown expires and allows recovery probe.
    now[0] += 61.0
    assert bench.is_benched("native:radient") is False

    # 4. End-to-end scripted two-leg adapter dispatch: 502 benches leg 1, next call skips it.
    import base64

    from local_operator.computer_use.protocol import CoordinateSpace, FrameGeometry
    from local_operator.computer_use.system1 import _LegFailed, _LegUnavailable

    # Valid minimal 1x1 PNG (67 bytes).
    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
        "+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )

    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    adapter = System1VisualAdapter(config_dir=isolated_env)

    radient_calls = 0
    openrouter_calls = 0

    async def _fake_post_native_leg(
        leg: Any,
        body: Any,
        *,
        include_images_header: bool = False,
        timeout_s: float = 4.0,
    ) -> tuple[dict[str, Any], str]:
        nonlocal radient_calls, openrouter_calls
        del body, include_images_header, timeout_s
        name = getattr(leg, "name", "")
        if name == "radient":
            radient_calls += 1
            raise _LegFailed("HTTP 502 Bad Gateway", status=502)
        if name == "typesafe":
            raise _LegUnavailable("no typesafe key")
        openrouter_calls += 1
        return (
            {
                "model": leg.model_id,
                "answers": {
                    "present": {"noul": 0.95},
                    "where": {
                        "box": {"top": 0.10, "left": 0.10, "bottom": 0.25, "right": 0.20},
                        "confidence": 0.92,
                    },
                },
            },
            "",
        )

    adapter._post_native_leg = _fake_post_native_leg  # type: ignore[method-assign]

    geom = FrameGeometry(
        native=CoordinateSpace(width=1000, height=800),
        model_visible=CoordinateSpace(width=1000, height=800),
    )
    res1 = await adapter.ground_target(
        tiny_png,
        "image/png",
        "Save button",
        frame_geometry=geom,
    )
    assert res1.found is True
    assert res1.vendor == "openrouter"
    assert radient_calls == 1
    assert openrouter_calls == 1
    assert adapter._bench.is_benched("native:radient") is True

    # Second call immediately skips benched native:radient leg!
    res2 = await adapter.ground_target(
        tiny_png,
        "image/png",
        "Save button",
        frame_geometry=geom,
    )
    assert res2.found is True
    assert res2.vendor == "openrouter"
    assert radient_calls == 1  # Still 1 — skipped without hitting network!
    assert openrouter_calls == 2
    assert any(
        entry.get("vendor") == "radient" and entry.get("status") == "skipped_benched"
        for entry in res2.fallback_trace
    )
    await adapter.aclose()
