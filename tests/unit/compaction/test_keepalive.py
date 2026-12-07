"""The cache keep-alive's pure rules: when a turn end arms, when a fire pings.

Table-driven over ``compaction.keepalive`` exactly as the session calls it, so
every skip reason in the design is one row here (mode off, subagent, 5m cache,
a wake that keeps the cache warm anyway, a late fire, the consecutive and daily
caps, a changed prefix, a different route, a request that touched no cache).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.analytics.store import AnalyticsStore
from local_operator.compaction import keepalive
from local_operator.compaction.api import CompactionSettings
from local_operator.harness.wake_types import WakeSchedule
from local_operator.providers.anthropic_cache_ttl import cache_role
from local_operator.wakes.store import (
    is_cache_keepalive_row,
    is_internal_wake_row,
    scheduled_rows,
)

ANCHOR = 1_800_000_000_000
HOUR_MS = 3_600_000


def _arm(**overrides: Any) -> keepalive.KeepaliveDecision:
    args: dict[str, Any] = {
        "mode": "chief_of_staff",
        "covered": True,
        "is_subagent": False,
        "ttl_s": 3600.0,
        "anchor_ms": ANCHOR,
        "cache_read_tokens": 150_000,
        "cache_write_1h_tokens": 400,
        "route_matches": True,
        "other_wake_due_ms": None,
        "remaining_pings": 4,
        "saver_active": False,
    }
    args.update(overrides)
    return keepalive.arm_decision(**args)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, "armed"),
        ({"mode": "off"}, "mode_off"),
        ({"is_subagent": True}, "subagent"),
        ({"covered": False}, "not_covered"),
        ({"ttl_s": 300.0}, "not_1h_cache"),
        ({"ttl_s": None}, "not_1h_cache"),
        ({"anchor_ms": 0}, "no_cache_anchor"),
        ({"cache_read_tokens": 0, "cache_write_1h_tokens": 0}, "no_cache_activity"),
        ({"route_matches": False}, "route_mismatch"),
        ({"other_wake_due_ms": ANCHOR + HOUR_MS - 1}, "wake_keeps_cache_warm"),
        ({"remaining_pings": 0}, "consecutive_cap"),
        ({"saver_active": True}, "saver_active"),
    ],
)
def test_arm_decision_table(overrides: dict[str, Any], reason: str) -> None:
    decision = _arm(**overrides)
    assert decision.reason == reason
    assert decision.ok is (reason == "armed")


def test_a_cold_request_that_wrote_the_whole_prefix_is_worth_keeping_warm() -> None:
    """read=0 with a full 1h write is the case the feature exists for."""
    assert _arm(cache_read_tokens=0, cache_write_1h_tokens=200_000).ok
    # Read-only (the entry's lifetime was written earlier) arms too.
    assert _arm(cache_read_tokens=150_000, cache_write_1h_tokens=0).ok


def test_a_wake_due_after_expiry_does_not_suppress_the_keepalive() -> None:
    assert _arm(other_wake_due_ms=ANCHOR + HOUR_MS).ok


def _fire(**overrides: Any) -> keepalive.KeepaliveDecision:
    args: dict[str, Any] = {
        "now_ms": ANCHOR + 55 * 60_000,
        "anchor_ms": ANCHOR,
        "attempt": 0,
        "max_consecutive": 4,
        "daily_count": 0,
        "daily_max": 24,
        "stored_digest": "abc",
        "current_digest": "abc",
        "route_matches": True,
        "busy": False,
        "saver_active": False,
    }
    args.update(overrides)
    return keepalive.fire_decision(**args)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, "ping"),
        ({"now_ms": ANCHOR + HOUR_MS}, "expired"),
        ({"now_ms": ANCHOR + 3 * HOUR_MS}, "expired"),
        ({"attempt": 4}, "consecutive_cap"),
        ({"busy": True}, "busy"),
        ({"saver_active": True}, "saver_active"),
        ({"route_matches": False}, "route_mismatch"),
        ({"daily_count": None}, "ledger_unreadable"),
        ({"daily_count": 24}, "daily_cap"),
        ({"current_digest": "def"}, "prefix_changed"),
        ({"current_digest": None}, "prefix_changed"),
        ({"stored_digest": "", "current_digest": ""}, "prefix_changed"),
    ],
)
def test_fire_decision_table(overrides: dict[str, Any], reason: str) -> None:
    decision = _fire(**overrides)
    assert decision.reason == reason
    assert decision.ok is (reason == "ping")


def test_the_fourth_ping_is_the_last() -> None:
    assert _fire(attempt=3).ok
    assert not _fire(attempt=4).ok
    assert _fire(daily_count=23).ok


def _tool(name: str, description: str = "d") -> Any:
    # The digest reads the three wire fields only, so a stand-in carries just those.
    return SimpleNamespace(name=name, description=description, parameters={"type": "object"})


def test_prefix_digest_tracks_system_tools_and_history_ids() -> None:
    ids = ["m0", "m1"]
    base = keepalive.prefix_digest(["a", "b"], [_tool("bash")], ids)
    assert base == keepalive.prefix_digest(["a", "b"], [_tool("bash")], list(ids))
    assert base != keepalive.prefix_digest(["a", "c"], [_tool("bash")], ids)
    assert base != keepalive.prefix_digest(["a", "b"], [_tool("bash"), _tool("read")], ids)
    assert base != keepalive.prefix_digest(["a", "b"], [_tool("bash", "other")], ids)
    # Any id in the span moving (a replaced head, a dropped middle) changes it.
    assert base != keepalive.prefix_digest(["a", "b"], [_tool("bash")], ["m0", "m2"])
    assert base != keepalive.prefix_digest(["a", "b"], [_tool("bash")], ["mX", "m1"])
    assert base != keepalive.prefix_digest(["a", "b"], [_tool("bash")], ["m1"])


def test_prefix_digest_is_order_sensitive() -> None:
    """Review R1-2: both ends hash the same journal-ordered projection.

    So a permutation of the same rows is a real change to the cached bytes and
    refuses, rather than buying a full write the ping's ``low_read`` check
    only notices afterwards.
    """
    journal = ["m0", "state-1", "state-2", "reply", "reply-2"]
    swapped = ["m0", "state-1", "reply", "state-2", "reply-2"]
    tools = [_tool("bash")]
    assert keepalive.prefix_digest(["a"], tools, journal) != keepalive.prefix_digest(
        ["a"], tools, swapped
    )


def test_the_ping_is_marked_at_the_main_threads_ttl() -> None:
    assert cache_role("cache_keepalive", delegated=False) == "main"
    assert cache_role("compaction_advisor", delegated=False) == "auxiliary"


def test_settings_defaults() -> None:
    settings = CompactionSettings()
    assert settings.keepalive_mode == "chief_of_staff"
    assert settings.keepalive_max_consecutive == 4
    assert settings.keepalive_daily_max == 24
    assert CompactionSettings(keepalive_mode="always_on").keepalive_mode == "always_on"
    with pytest.raises(ValueError):
        CompactionSettings.model_validate({"keepalive_mode": "sometimes"})
    with pytest.raises(ValueError):
        CompactionSettings(keepalive_max_consecutive=-1)


def test_the_row_is_internal_on_every_human_surface() -> None:
    row = WakeSchedule(
        id=keepalive.row_id(ANCHOR),
        message="prompt-cache keep-alive",
        next_due_at=ANCHOR + 3_300_000,
        kind="cache_keepalive",
        hidden=True,
        cache_anchor_ms=ANCHOR,
        prefix_digest="abc",
    )
    visible = WakeSchedule(id="w1", message="remind me", next_due_at=ANCHOR)
    dumped = row.model_dump()
    assert is_cache_keepalive_row(row) and is_cache_keepalive_row(dumped)
    assert is_internal_wake_row(row) and is_internal_wake_row(dumped)
    # ``scheduled_rows`` is the one filter the wake tool's list, the CLI, the
    # desktop route and feed, the mobile projection and the picker read.
    assert scheduled_rows([row, visible]) == [visible]
    assert scheduled_rows([dumped]) == []
    # The persisted shape round-trips through the model (``extra="forbid"``).
    assert WakeSchedule.model_validate(dumped) == row


def test_count_purpose_calls_reads_the_ledger(tmp_path) -> None:
    from local_operator.analytics.model import CallSnapshot

    store = AnalyticsStore(tmp_path / "analytics.db")

    def snap(session: str, purpose: str, ts: int) -> CallSnapshot:
        return CallSnapshot(
            ts_ms=ts,
            session_id=session,
            provider="anthropic",
            model_id="claude-opus-5-5",
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
            context_tokens=1,
            purpose=purpose,
        )

    store.record_batch(
        [
            snap("s1", "cache_keepalive", ANCHOR),
            snap("s1", "cache_keepalive", ANCHOR + 10),
            snap("s1", "turn", ANCHOR + 20),
            snap("s2", "cache_keepalive", ANCHOR + 30),
            snap("s1", "cache_keepalive", ANCHOR - 86_400_001),
        ]
    )
    try:
        assert store.count_purpose_calls("s1", "cache_keepalive", ANCHOR - 86_400_000) == 2
        assert store.count_purpose_calls("s3", "cache_keepalive", 0) == 0
    finally:
        store.close()


def test_count_purpose_calls_answers_none_when_unreadable(tmp_path) -> None:
    store = AnalyticsStore(tmp_path / "analytics.db")
    store._read_connection = lambda: None  # type: ignore[method-assign]
    try:
        assert store.count_purpose_calls("s1", "cache_keepalive", 0) is None
    finally:
        store.close()


def _in_turn(**overrides: Any) -> keepalive.KeepaliveDecision:
    args: dict[str, Any] = {
        "model_id": "gemini-4-neon",
        "context_tokens": 100_000,
        "cached_tokens": 90_000,
        "saver_active": False,
        "env_disabled": False,
        "mode": keepalive.DEFAULT_KEEPALIVE_MODE,
    }
    args.update(overrides)
    return keepalive.in_turn_keepalive_decision(**args)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, "ok"),
        ({"model_id": "google/gemini-4-neon"}, "ok"),
        ({"model_id": "google/gemini-4-hydrogen:nitro"}, "ok"),
        ({"model_id": "publishers/google/models/gemini-4@001"}, "ok"),
        ({"model_id": "gemini-5-pro"}, "ok"),
        ({"mode": "always_on"}, "ok"),
        # Warm threshold boundary: 64k inclusive.
        ({"context_tokens": 64_000, "cached_tokens": 1}, "ok"),
        ({"context_tokens": 63_999, "cached_tokens": 60_000}, "below_min_context"),
        # Cold threshold boundary: 128k inclusive when cached_tokens <= 0.
        ({"context_tokens": 128_000, "cached_tokens": 0}, "ok"),
        ({"context_tokens": 127_999, "cached_tokens": 0}, "not_warm"),
        # Anthropic Claude 5-minute prompt caches across providers.
        ({"model_id": "claude-sonnet-5-5", "context_tokens": 40_000, "cached_tokens": 1}, "ok"),
        (
            {
                "model_id": "claude-opus-4-6",
                "context_tokens": 189_000,
                "cached_tokens": 180_000,
                "cache_ttl_s": 300.0,
            },
            "ok",
        ),
        (
            {
                "model_id": "anthropic/claude-sonnet-5-5",
                "context_tokens": 100_000,
                "cached_tokens": 90_000,
                "cache_ttl_s": None,
            },
            "ok",
        ),
        (
            {
                "model_id": "us.anthropic.claude-sonnet-4-6-v1:0",
                "context_tokens": 80_000,
                "cached_tokens": 75_000,
            },
            "ok",
        ),
        # Anthropic 1h TTL does NOT expire during a 4-minute tool wait -> long_ttl.
        (
            {
                "model_id": "claude-sonnet-5-5",
                "context_tokens": 200_000,
                "cached_tokens": 180_000,
                "cache_ttl_s": 3600.0,
            },
            "long_ttl",
        ),
        (
            {
                "model_id": "claude-opus-5-5",
                "context_tokens": 200_000,
                "cached_tokens": 180_000,
                "cache_ttl_s": 301.0,
            },
            "long_ttl",
        ),
        # Anthropic below 40k context or cold (cached_tokens == 0) never fires.
        (
            {
                "model_id": "claude-sonnet-5-5",
                "context_tokens": 39_999,
                "cached_tokens": 35_000,
                "cache_ttl_s": 300.0,
            },
            "below_min_context",
        ),
        (
            {
                "model_id": "claude-sonnet-5-5",
                "context_tokens": 200_000,
                "cached_tokens": 0,
                "cache_ttl_s": 300.0,
            },
            "not_warm",
        ),
        # Unsupported models (OpenAI, Gemini <4, Gemma, empty).
        ({"model_id": "gpt-5.4"}, "unsupported_model"),
        ({"model_id": "gpt-6.2-sol"}, "unsupported_model"),
        ({"model_id": "gemini-3.8-flash"}, "unsupported_model"),
        ({"model_id": "gemini-2.5-pro"}, "unsupported_model"),
        ({"model_id": "google/gemma-4-27b-it"}, "unsupported_model"),
        ({"model_id": ""}, "unsupported_model"),
        # Rejection precedence: env_disabled > mode_off > saver_active > unsupported_model.
        ({"env_disabled": True, "mode": "off", "saver_active": True}, "env_disabled"),
        ({"mode": "off", "saver_active": True, "model_id": "gpt-5.4"}, "mode_off"),
        ({"saver_active": True, "model_id": "gpt-5.4"}, "saver_active"),
    ],
)
def test_in_turn_keepalive_decision_table(overrides: dict[str, Any], reason: str) -> None:
    decision = _in_turn(**overrides)
    assert decision.reason == reason
    assert decision.ok is (reason == "ok")


def test_in_turn_keepalive_schedule_per_family() -> None:
    assert keepalive.ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S == 230.0
    assert keepalive.ANTHROPIC_5M_IN_TURN_KEEPALIVE_MIN_CONTEXT_TOKENS == 40_000
    assert keepalive.ANTHROPIC_5M_IN_TURN_KEEPALIVE_MAX_PINGS == 4
    assert keepalive.IN_TURN_KEEPALIVE_MIN_SLEEP_S == 1.0
    assert keepalive.in_turn_keepalive_schedule("gemini-4-neon") == (240.0, 4)
    assert keepalive.in_turn_keepalive_schedule("claude-sonnet-5-5") == (230.0, 4)
    assert keepalive.in_turn_keepalive_schedule("us.anthropic.claude-opus-5-5-v1:0") == (230.0, 4)
    assert keepalive.in_turn_keepalive_schedule("gpt-6.2-sol") is None
    assert keepalive.in_turn_keepalive_schedule("gemini-3.8-flash") is None


@pytest.mark.parametrize(
    ("now_monotonic", "last_turn_started", "interval_s", "expected"),
    [
        # No anchor -> full interval.
        (1000.0, None, 230.0, 230.0),
        (1000.0, None, 240.0, 240.0),
        # Anchor at exact start -> full interval.
        (1000.0, 1000.0, 230.0, 230.0),
        # Streaming latency + sequential tool elapsed time deducted from deadline.
        (1045.0, 1000.0, 230.0, 185.0),
        (1150.0, 1000.0, 230.0, 80.0),
        (1228.5, 1000.0, 230.0, 1.5),
        # Near or past deadline -> clamped to 1.0 s floor.
        (1229.5, 1000.0, 230.0, 1.0),
        (1230.0, 1000.0, 230.0, 1.0),
        (1290.0, 1000.0, 230.0, 1.0),
        # Future / skewed anchor -> clamped to interval_s ceiling.
        (1000.0, 1100.0, 230.0, 230.0),
        # Custom Gemini 240 s interval.
        (1100.0, 1000.0, 240.0, 140.0),
        # Sub-second test interval never exceeds interval_s.
        (1005.0, 1000.0, 0.05, 0.05),
        # Non-positive or non-finite interval fails safe to 0.0.
        (1000.0, 950.0, 0.0, 0.0),
        (1000.0, 950.0, -5.0, 0.0),
        (1000.0, 950.0, float("nan"), 0.0),
        (1000.0, 950.0, float("inf"), 0.0),
        # Non-finite clock falls back to interval_s.
        (float("nan"), 1000.0, 230.0, 230.0),
        (1000.0, float("inf"), 230.0, 230.0),
    ],
)
def test_in_turn_keepalive_sleep_s_anchors_to_turn_start(
    now_monotonic: float,
    last_turn_started: float | None,
    interval_s: float,
    expected: float,
) -> None:
    assert (
        keepalive.in_turn_keepalive_sleep_s(
            now_monotonic=now_monotonic,
            last_turn_started=last_turn_started,
            interval_s=interval_s,
        )
        == expected
    )


def test_in_turn_keepalive_sleep_s_default_interval_is_anthropic_5m() -> None:
    assert (
        keepalive.in_turn_keepalive_sleep_s(now_monotonic=1050.0, last_turn_started=1000.0) == 180.0
    )
    assert (
        keepalive.in_turn_keepalive_sleep_s(now_monotonic=1050.0, last_turn_started=None) == 230.0
    )


def test_keepalive_module_preserves_import_isolation() -> None:
    """Importing keepalive and checking non-Gemini models must not pull in model/session."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    probe = (
        "import json, sys;"
        "from local_operator.compaction import keepalive;"
        "d_claude = keepalive.in_turn_keepalive_decision("
        "model_id='claude-opus-4-6', context_tokens=200_000, cached_tokens=180_000, "
        "saver_active=False, cache_ttl_s=300.0);"
        "assert d_claude == keepalive.KeepaliveDecision(True, 'ok');"
        "d_gpt = keepalive.in_turn_keepalive_decision("
        "model_id='gpt-5.4', context_tokens=200_000, cached_tokens=180_000, "
        "saver_active=False);"
        "assert d_gpt == keepalive.KeepaliveDecision(False, 'unsupported_model');"
        "assert keepalive.in_turn_keepalive_sleep_s("
        "now_monotonic=1050.0, last_turn_started=1000.0) == 180.0;"
        "print(json.dumps(sorted(sys.modules)))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=repo,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    imported = set(json.loads(completed.stdout.strip().splitlines()[-1]))
    forbidden = (
        "local_operator.session",
        "local_operator.model",
        "local_operator.providers",
        "local_operator.config",
    )
    leaked = {
        name
        for name in imported
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    }
    assert not leaked, sorted(leaked)
