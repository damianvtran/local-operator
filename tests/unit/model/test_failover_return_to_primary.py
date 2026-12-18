"""A session on a fallback returns to its primary without a message boundary.

The 2026-12-17/18 incident: one turn answered job results and peer messages for
~15 h, never met ``begin_message``, and so never re-probed its primary; a
signed-out second Anthropic account was skipped silently and also stalled the
preflight's recovery walk. These pin the mid-turn re-probe, the dead-row walk
and the partial sign-out notice.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from local_operator.harness.types import ChatRequest, Message, ModelSpec, StreamEndEvent, Usage
from local_operator.model.configure import create_stream_fn
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.failover import (
    FALLBACK_FAILURE_COOLDOWN_MS,
    FallbackTarget,
    dead_grant_rows,
)
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

#: A synthetic fallback login; never a real credential.
_ZAI_LOGIN = dict(source="login", key="zai-test-placeholder")
OPUS = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
ZAI = FallbackTarget("zai/glm-5.3", None)
SETTINGS = {
    "retry": {
        "usageAwareFallback": True,
        "usageReservePercent": 10,
        "fallbackChains": {"default": ["zai/glm-5.3"]},
    }
}


def _refresh_of(access: str) -> str:
    """The synthetic refresh value ``_oauth`` stores for ``access``."""
    return "-".join(("refresh", access))


def _oauth(access: str, account_id: str, email: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "access": access,
        "refresh": _refresh_of(access),
        "expires": 10**15,
        "account_id": account_id,
    }
    if email:
        data["email"] = email
    return data


def _usage(used_percent: float) -> UsageReport:
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=used_percent, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            )
        ],
    )


class _OkClient:
    def __init__(self, served: list[str]) -> None:
        self.served = served

    async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
        self.served.append(f"{req.model.provider}/{req.model.model_id}")
        yield StreamEndEvent(stop_reason="stop", usage=Usage())


def _age_pin(stream: Any, ms: int) -> None:
    """Move the pin (and any prior probe stamp) ``ms`` into the past."""
    stream._route_state.activated_at_ms -= ms
    stream._last_reprobe_ms = 0


@pytest.mark.asyncio
async def test_midturn_reprobe_returns_quota_pin_after_interval(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    edges: list[Any] = []
    stream.set_route_handler(lambda target, reason: edges.append(target))
    served: list[str] = []
    stream._client_for = lambda _spec: _OkClient(served)  # type: ignore[method-assign]
    state = {"report": _usage(100.0)}
    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: state["report"],
        ):
            stream.begin_message()
            await stream.preflight_usage(OPUS)
            assert stream._route_state.active == ZAI
            edges.clear()

            state["report"] = _usage(5.0)  # the window reset; NO begin_message
            # Negative control: inside the interval the pin holds.
            async for _ in stream(ChatRequest(model=OPUS, messages=[Message.user("x")]), None):
                pass
            assert served == ["zai/glm-5.3"]
            assert stream._route_state.active == ZAI

            _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
            async for _ in stream(ChatRequest(model=OPUS, messages=[Message.user("y")]), None):
                pass
        assert served[-1] == "anthropic/claude-opus-4-8"
        assert stream._route_state.active is None
        assert edges == [None]  # exactly one settle edge, back to the primary
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_midturn_reprobe_respects_401_cooldown(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        stream._usage_checked_selector = "anthropic/claude-opus-4-8"
        # An auth (401) pin: not quota evidence, a 10-minute retry-after.
        await stream._route_state.activate(ZAI, "provider failure: auth", cooldown_ms=600_000)
        assert not stream._route_state.quota_pinned
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: _usage(5.0),
        ):
            _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
            assert stream._arm_midturn_reprobe() is True
            await stream.preflight_usage(OPUS)
            # Interval elapsed but the 401 cooldown has not: no probe yet.
            assert stream._route_state.primary_probe_pending is False

            stream._route_state.primary_retry_at_ms = 0  # cooldown over
            _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
            assert stream._arm_midturn_reprobe() is True
            await stream.preflight_usage(OPUS)
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.active == ZAI  # settled only on wire proof
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_midturn_reprobe_not_before_interval_and_not_for_non_turn_purpose(
    tmp_path,
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    served: list[str] = []
    stream._client_for = lambda _spec: _OkClient(served)  # type: ignore[method-assign]
    try:
        assert stream._arm_midturn_reprobe() is False  # on the primary
        await stream._route_state.activate(ZAI, "quota", quota=True)
        now = stream._route_state.activated_at_ms
        assert stream._arm_midturn_reprobe(now + FALLBACK_FAILURE_COOLDOWN_MS - 1) is False
        assert stream._reprobe_pending is False

        _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
        request = ChatRequest(model=OPUS, messages=[Message.user("x")], purpose="compaction")
        async for _ in stream(request, None):
            pass
        # A helper call never arms (or spends) the turn's re-probe.
        assert stream._last_reprobe_ms == 0
        assert stream._reprobe_pending is False
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_recovers_when_other_row_is_dead_grant(tmp_path) -> None:
    """Cred A blocked (stale verdict), cred B signed out: A is re-probed.

    Before, B (dead, not "blocked") failed the all-blocked test, so the walk
    took the bare ``else`` and kept the fallback with no probe and no notice."""
    store = AuthStore(tmp_path / "auth.db")
    live = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a", "ana@example.com"))
    dead = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b", "sana@example.com"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b"))
    store.block_credential(live.id, "anthropic", block_ms=60_000)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        await stream._route_state.activate(ZAI, "quota", quota=True)
        stream.request_reprobe()
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: _usage(5.0),
        ):
            await stream.preflight_usage(OPUS)
        assert not store.is_blocked(live.id, "anthropic")
        assert stream._route_state.primary_probe_pending is True
        partial = [n for n in notices if "sign-ins is signed out" in n]
        assert partial == [
            "1 of 2 Claude plan sign-ins is signed out (s***@example.com). Sign in again: "
            "/login anthropic in the app, or lop login anthropic in a terminal."
        ]
        assert not any("sana@example.com" in n for n in notices)
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_partial_dead_grant_announces_once_and_again_after_relogin(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a", "ana@example.com"))
    dead = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b", "sana@example.com"))
    assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b"))
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        await stream._announce_partial_sign_out()
        await stream._announce_partial_sign_out()
        assert len(notices) == 1

        # Signed in again: the latch drops, so a later sign-out speaks again.
        again = store.upsert_credential(
            "anthropic", _oauth("oauth-b2", "account-b", "sana@example.com")
        )
        assert again.id == dead.id and not store.grant_is_dead(dead.id)
        await stream._announce_partial_sign_out()
        assert len(notices) == 1
        assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b2"))
        await stream._announce_partial_sign_out()
        assert len(notices) == 2
    finally:
        await stream.close()
        store.close()


def test_dead_grant_rows_partial(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    dead = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    assert dead_grant_rows(store, "anthropic") == ([], 2)
    assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b"))
    rows, total = dead_grant_rows(store, "anthropic")
    assert [row.id for row in rows] == [dead.id] and total == 2
    assert dead_grant_rows(object(), "anthropic") == ([], 0)
    store.close()


@pytest.mark.asyncio
async def test_failed_midturn_probe_resumes_pin_without_switch_notice(tmp_path) -> None:
    """A mid-turn probe the primary still refuses resumes the pinned fallback
    silently: no settle edge, and the next probe waits a fresh interval."""
    from local_operator.providers.failover import ProviderError

    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    edges: list[Any] = []
    stream.set_route_handler(lambda target, reason: edges.append(target))
    served: list[str] = []

    class _PrimaryDown:
        async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
            served.append(f"{req.model.provider}/{req.model.model_id}")
            if req.model.provider == "anthropic":
                raise ProviderError(503, "overloaded", retryable=False, kind="transient")
            yield StreamEndEvent(stop_reason="stop", usage=Usage())

    stream._client_for = lambda _spec: _PrimaryDown()  # type: ignore[method-assign]
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        stream._usage_checked_selector = "anthropic/claude-opus-4-8"
        await stream._route_state.activate(ZAI, "quota", quota=True)
        edges.clear()
        _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: _usage(5.0),
        ):
            async for _ in stream(ChatRequest(model=OPUS, messages=[Message.user("x")]), None):
                pass
        assert served[0] == "anthropic/claude-opus-4-8"
        assert served[-1] == "zai/glm-5.3"
        assert stream._route_state.active == ZAI
        assert edges == []
        assert stream._route_state.primary_retry_at_ms > 0
        assert stream._arm_midturn_reprobe() is False  # a fresh interval starts
    finally:
        await stream.close()
        store.close()
