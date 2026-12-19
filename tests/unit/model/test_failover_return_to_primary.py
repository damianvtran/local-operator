"""A session on a fallback returns to its primary without a message boundary.

The 2026-12-17/18 incident: one turn answered job results and peer messages for
~15 h, never met ``begin_message``, and so never re-probed its primary; a
signed-out second Anthropic account was skipped silently and also stalled the
preflight's recovery walk. These pin the mid-turn re-probe, the dead-row walk
and the partial sign-out notice.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    Usage,
)
from local_operator.model.configure import create_stream_fn
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.failover import (
    FALLBACK_FAILURE_COOLDOWN_MS,
    FallbackTarget,
    ProviderError,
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


def _env_label(req: ChatRequest) -> str:
    """The ``Model:`` the request's env head names ('' when it has none)."""
    for block in reversed(req.system_blocks):
        last = block.rsplit("\n", 1)[-1]
        if last.startswith("Model: "):
            return last.removeprefix("Model: ")
    return ""


class _OkClient:
    def __init__(self, served: list[str], labels: list[str] | None = None) -> None:
        self.served = served
        self.labels = labels if labels is not None else []

    async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
        self.served.append(f"{req.model.provider}/{req.model.model_id}")
        self.labels.append(_env_label(req))
        yield StreamEndEvent(stop_reason="stop", usage=Usage())


class _AuthDownClient(_OkClient):
    """The primary answers 401; every other provider serves."""

    async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
        self.served.append(f"{req.model.provider}/{req.model.model_id}")
        self.labels.append(_env_label(req))
        if req.model.provider == "anthropic":
            raise ProviderError(401, "unauthorized", auth_error=True)
        yield StreamEndEvent(stop_reason="stop", usage=Usage())


@contextlib.contextmanager
def _hermetic(report: UsageReport):
    """No network: a canned usage report, and an OAuth row that is never refreshed.

    A 401 on an OAuth row otherwise force-refreshes against the real token
    endpoint (and a synthetic refresh token's 400 marks the grant dead).
    """

    async def _no_refresh(_self: AuthStore, row: Any, **_kwargs: Any) -> dict[str, Any]:
        return dict(row.data)

    with (
        patch("local_operator.providers.usage.fetch_usage", side_effect=lambda *_a, **_k: report),
        patch.object(AuthStore, "_ensure_oauth_fresh", _no_refresh),
    ):
        yield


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
    stream._client_for = lambda _spec: _AuthDownClient([])  # type: ignore[method-assign]
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        stream._usage_checked_selector = "anthropic/claude-opus-4-8"
        # A REAL 401 on the wire pins the fallback (stream error -> activate),
        # so on base this fails on behaviour, not on a missing attribute.
        with _hermetic(_usage(5.0)):
            async for _ in stream(ChatRequest(model=OPUS, messages=[Message.user("x")]), None):
                pass
            assert stream._route_state.active == ZAI
            assert not stream._route_state.quota_pinned
            # The 401 armed the primary-retry cooldown in wall-clock time;
            # ageing the pin moves only the re-probe interval, not that cooldown.
            assert stream._route_state.primary_retry_at_ms > int(time.time() * 1000)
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
    """Cred A blocked (stale verdict), cred B signed out: A is re-probed AND
    the operator hears that B is signed out.

    Base already recovered here (``get_oauth_access`` blocks the dead row when
    it visits it, so the all-blocked walk ran); the defect was the silence --
    the signed-out account that could have served was never named. The live-row
    filter also keeps the recovery walk from probing B's dead token."""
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


def _turn(text: str, label: str) -> ChatRequest:
    """A turn request whose env head names ``label``, as the session builds it."""
    return ChatRequest(
        model=OPUS,
        messages=[Message.user(text)],
        system_blocks=["persona", f"Today is 2026-12-18.\n\nModel: {label}"],
    )


@pytest.mark.asyncio
async def test_env_label_names_the_fallback_on_the_first_fallback_served_request(
    tmp_path,
) -> None:
    """R1-03 fallback edge: the request that crosses to zai already says zai,
    while the failed primary attempt kept its own (primary) label."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    served: list[str] = []
    labels: list[str] = []
    client = _AuthDownClient(served, labels)
    stream._client_for = lambda _spec: client  # type: ignore[method-assign]
    try:
        with _hermetic(_usage(5.0)):
            async for _ in stream(_turn("x", "anthropic/claude-opus-4-8"), None):
                pass
            # The failed primary attempt kept its label; the fallback-served
            # attempt of the SAME request names the fallback.
            assert served[-1] == "zai/glm-5.3" and labels[-1] == "zai/glm-5.3"
            assert set(labels[:-1]) == {"anthropic/claude-opus-4-8"}
            # Steady state: the session's head already names zai; unchanged.
            async for _ in stream(_turn("y", "zai/glm-5.3"), None):
                pass
            assert served[-1] == "zai/glm-5.3" and labels[-1] == "zai/glm-5.3"
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_env_label_names_the_primary_on_the_return_probe(tmp_path) -> None:
    """R1-03 return edge: the probe that goes back to Opus says Opus, though the
    session built its head while the fallback was still pinned."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", _ZAI_LOGIN)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    served: list[str] = []
    labels: list[str] = []
    stream._client_for = lambda _spec: _OkClient(served, labels)  # type: ignore[method-assign]
    try:
        stream._primary_selector = "anthropic/claude-opus-4-8"
        stream._usage_checked_selector = "anthropic/claude-opus-4-8"
        await stream._route_state.activate(ZAI, "quota", quota=True)
        _age_pin(stream, FALLBACK_FAILURE_COOLDOWN_MS)
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: _usage(5.0),
        ):
            async for _ in stream(_turn("x", "zai/glm-5.3"), None):
                pass
        assert served == ["anthropic/claude-opus-4-8"]
        assert labels == ["anthropic/claude-opus-4-8"]
        assert stream._route_state.active is None
    finally:
        await stream.close()
        store.close()


async def _partial_fixture(tmp_path):
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a", "ana@example.com"))
    dead = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b", "sana@example.com"))
    assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b"))
    return store, dead


@pytest.mark.asyncio
async def test_partial_sign_out_survives_a_quota_recovery(tmp_path) -> None:
    """R1-04: a second fallback episode after a healthy reading does not repeat
    the notice; re-login then a new sign-out announces again."""
    store, dead = await _partial_fixture(tmp_path)
    stream = create_stream_fn(store, SETTINGS, session_id="session-a")
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    primary = "anthropic/claude-opus-4-8"
    try:
        stream._primary_selector = primary
        await stream._on_route_change(ZAI, "provider failure: quota")
        assert len([n for n in notices if "signed out" in n]) == 1
        # Episode ends on a healthy quota reading; a later episode starts.
        stream._clear_quota_latch(primary)
        await stream._on_route_change(ZAI, "provider failure: quota")
        assert len([n for n in notices if "signed out" in n]) == 1

        # Signed in again, and refused again, with NO announce call between.
        store.upsert_credential("anthropic", _oauth("oauth-b2", "account-b", "sana@example.com"))
        assert not store.grant_is_dead(dead.id)
        time.sleep(0.002)  # a distinct dead-grant stamp
        assert store._mark_grant_dead(dead.id, rejected_refresh_token=_refresh_of("oauth-b2"))
        await stream._on_route_change(ZAI, "provider failure: quota")
        assert len([n for n in notices if "signed out" in n]) == 2
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_child_stream_does_not_announce_partial_sign_out(tmp_path) -> None:
    """R1-04: a forked child shares the account; only the top-level session speaks."""
    store, _dead = await _partial_fixture(tmp_path)
    parent = create_stream_fn(store, SETTINGS, session_id="session-a")
    child = parent.fork("session-a-child")
    notices: list[str] = []
    child.set_notice_handler(lambda text, kind: notices.append(text))
    try:
        child._primary_selector = "anthropic/claude-opus-4-8"
        await child._on_route_change(ZAI, "provider failure: quota")
        assert not any("signed out" in n for n in notices)
        assert any("falling back" in n for n in notices)  # the route line still speaks
    finally:
        await child.close()
        await parent.close()
        store.close()
