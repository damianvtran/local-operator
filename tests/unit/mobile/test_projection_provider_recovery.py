"""Tests for Slice B Mobile Relay projection: ``details.provider_recovery``
on live ``AgentEndEvent.error`` notices and durable ``session_incident`` rows,
including legacy fallback classification, exclusions, and tier-3 frame-cap survival.
"""

from __future__ import annotations

from local_operator.harness.types import AgentEndEvent, CustomMessage, ProviderFailure
from local_operator.mobile.projection import ProjectionFold, cap_projection_frame
from local_operator.mobile.types import (
    SessionProjection,
    SessionRecord,
    _projection_from_json,
)


def _record() -> SessionRecord:
    return SessionRecord(
        pid=1,
        kind="tui",
        session_id="s-pr",
        conversation_name="wire",
        cwd="/tmp",
        model_label="anthropic/claude-opus-4-6",
        control_port=1,
        control_key="secret",
    )


def _make_fold() -> ProjectionFold:
    return ProjectionFold(SessionProjection(session_id="s-pr", pid=1))


def test_live_agent_end_switchable_provider_failure_sets_provider_recovery() -> None:
    fold = _make_fold()
    pf = ProviderFailure(
        provider="anthropic",
        model_id="claude-opus-4-6",
        status=429,
        kind="quota",
        failover_state="none_configured",
    )
    fold.fold_event(
        AgentEndEvent(
            messages=[],
            error="rate limit or quota exceeded (HTTP 429): busy",
            provider_failure=pf,
        )
    )
    notices = [e for e in fold.projection.transcript if e.kind == "notice"]
    assert len(notices) == 1
    row = notices[0]
    assert row.details["severity"] == "error"
    assert row.details["provider_recovery"] == {
        "switch_model": True,
        "kind": "quota",
        "provider": "anthropic",
    }

    # Round-trip through JSON serialization preserves provider_recovery.
    wire = fold.projection.to_json()
    restored = _projection_from_json(wire, _record())
    assert restored.transcript[0].details["provider_recovery"] == {
        "switch_model": True,
        "kind": "quota",
        "provider": "anthropic",
    }


def test_live_agent_end_excludes_aborted_runtime_retired_and_invalid_request() -> None:
    for event in (
        AgentEndEvent(messages=[], error="aborted", aborted=True),
        AgentEndEvent(
            messages=[],
            error="rate limit or quota exceeded (HTTP 429)",
            cut_off="runtime-retired",
            cut_off_cause="runtime-retired",
        ),
        AgentEndEvent(
            messages=[],
            error="invalid request (HTTP 400): bad param",
            provider_failure=ProviderFailure(
                provider="openai",
                model_id="gpt-5.4",
                status=400,
                kind="request",
                failover_state="none_configured",
            ),
        ),
        AgentEndEvent(
            messages=[],
            error="context length exceeded: 250000 tokens",
        ),
        AgentEndEvent(
            messages=[],
            error="MCP server 'linear' authentication failed",
        ),
    ):
        fold = _make_fold()
        fold.fold_event(event)
        notices = [e for e in fold.projection.transcript if e.kind == "notice"]
        assert notices, f"expected notice for {event.error}"
        assert "provider_recovery" not in notices[0].details


def test_durable_session_incident_structured_and_legacy_fallback() -> None:
    # 1. Structured provider_failure carried on session_incident
    structured = CustomMessage(
        id="inc-1",
        custom_type="session_incident",
        details={
            "text": "rate limit or quota exceeded (HTTP 429): busy",
            "category": "rate-limit",
            "raw": "rate limit or quota exceeded (HTTP 429): busy",
            "provider_failure": {
                "version": 1,
                "provider": "anthropic",
                "model_id": "claude-opus-4-6",
                "kind": "quota",
                "failover_state": "none_configured",
                "switch_model_suggested": True,
            },
        },
    )
    # 2. Legacy session_incident without provider_failure (backend fallback classifies it)
    legacy_switchable = CustomMessage(
        id="inc-2",
        custom_type="session_incident",
        details={
            "text": "transient provider error (HTTP 503): overloaded",
            "category": "provider",
            "raw": "transient provider error (HTTP 503): overloaded",
        },
    )
    # 3. Legacy cut-off / interrupted / context-length / MCP rows are excluded
    legacy_interrupted = CustomMessage(
        id="inc-3",
        custom_type="session_incident",
        details={
            "text": "turn interrupted by restart",
            "category": "interrupted",
            "token": "turn-interrupted",
        },
    )
    legacy_context = CustomMessage(
        id="inc-4",
        custom_type="session_incident",
        details={
            "text": "context length exceeded",
            "category": "context-length",
            "raw": "context length exceeded",
        },
    )
    legacy_mcp = CustomMessage(
        id="inc-5",
        custom_type="session_incident",
        details={
            "text": "MCP server 'slack' timed out",
            "category": "mcp",
            "raw": "MCP server 'slack' timed out",
        },
    )

    fold = _make_fold()
    fold.fold_history(
        [structured, legacy_switchable, legacy_interrupted, legacy_context, legacy_mcp]
    )
    notices = [e for e in fold.projection.transcript if e.kind == "notice"]
    assert len(notices) == 5

    assert notices[0].details["severity"] == "error"
    assert notices[0].details["provider_recovery"] == {
        "switch_model": True,
        "kind": "quota",
        "provider": "anthropic",
    }

    assert notices[1].details["severity"] == "error"
    assert notices[1].details["provider_recovery"]["switch_model"] is True

    assert "provider_recovery" not in notices[2].details
    assert "provider_recovery" not in notices[3].details
    assert "provider_recovery" not in notices[4].details


def test_frame_cap_tier_3_preserves_severity_and_provider_recovery() -> None:
    fold = _make_fold()
    fold.fold_event(
        AgentEndEvent(
            messages=[],
            error="rate limit or quota exceeded (HTTP 429): busy",
            provider_failure=ProviderFailure(
                provider="anthropic",
                model_id="claude-opus-4-6",
                status=429,
                kind="quota",
                failover_state="none_configured",
            ),
        )
    )
    # Add oversized details on the row to force tier-3 detail stripping.
    fold.projection.transcript[0].details["extra_bloat"] = "x" * 200_000
    capped, _degraded = cap_projection_frame(fold.projection, cap_bytes=2_000)
    notice = capped["transcript"][0]
    assert notice["details"]["severity"] == "error"
    assert notice["details"]["provider_recovery"] == {
        "switch_model": True,
        "kind": "quota",
        "provider": "anthropic",
    }
    assert "extra_bloat" not in notice["details"]
