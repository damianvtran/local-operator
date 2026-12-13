"""The native tunnel-grant manager: PKCE, refresh, step-up failure modes.

Every Radient answer is a queued ``httpx.MockTransport`` response, so the
manager's own request shapes, envelope handling and typed refusals execute
for real. The bearer is a stub callable — the AuthStore refresh dance is
``tunnels.api``'s contract and is pinned there, not here.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import pytest_asyncio

from local_operator.tunnels import stepup

TUNNEL_ID = "a" * 32
HOST = f"{TUNNEL_ID}-lop.radienthq.com"
API = "https://api.radienthq.com"


def _envelope(result: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"result": result})


def _code_ok() -> httpx.Response:
    return _envelope(
        {
            "code": "raw-code",
            "state": "state-1",
            "callback_uri": "lop://auth?code=raw-code",
        }
    )


def _token_ok(access: str = "grant-jwt", refresh: str = "refresh-opaque") -> httpx.Response:
    return _envelope(
        {
            "access_token": access,
            "refresh_token": refresh,
            "exp": int(time.time()) + 300,
            "hostname": HOST,
            "tunnel_id": TUNNEL_ID,
        }
    )


def _stepup_required() -> httpx.Response:
    return httpx.Response(
        401,
        json={
            "error": "Confirm it's you to continue.",
            "message": "Confirm it's you to continue.",
            "code": "stepup_required",
            "max_age": 900,
            "methods": ["totp", "recovery_code"],
        },
        headers={"Cache-Control": "no-store"},
    )


@dataclass
class FakeRadient:
    answers: dict[tuple[str, str], list[httpx.Response]] = field(default_factory=dict)
    calls: list[httpx.Request] = field(default_factory=list)

    def add(self, method: str, path: str, response: httpx.Response) -> None:
        self.answers.setdefault((method, path), []).append(response)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        queue = self.answers.get((request.method, request.url.path))
        assert queue, f"unstubbed call {request.method} {request.url.path}"
        return queue.pop(0)

    def paths(self) -> list[tuple[str, str]]:
        return [(r.method, r.url.path) for r in self.calls]

    def body(self, index: int) -> dict[str, Any]:
        return json.loads(self.calls[index].content or b"{}")


@pytest.fixture
def fake() -> FakeRadient:
    return FakeRadient()


@pytest_asyncio.fixture
async def manager(fake: FakeRadient) -> AsyncIterator[stepup.TunnelGrantManager]:
    async def bearer() -> str:
        return "owner-jwt"

    transport = httpx.MockTransport(fake)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        yield stepup.TunnelGrantManager(
            credential_id=7,
            bearer=bearer,
            client=client,
            refresh_store=stepup.MemoryRefreshTokenStore(),
        )


@pytest.mark.asyncio
async def test_pkce_happy_path_caches_and_skips_second_exchange(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    fake.add("POST", "/v1/tunnels/session/code", _code_ok())
    fake.add("POST", "/v1/tunnels/session/token", _token_ok())

    headers, origin = await manager.grant_headers(HOST)
    assert headers == {"Cookie": "__Host-radient-grant=grant-jwt"}
    assert origin == f"https://{HOST}"
    # PKCE: the challenge the manager sent derives from the verifier it kept.
    code_body = fake.body(0)
    assert code_body["tunnel_id"] == TUNNEL_ID
    assert code_body["hostname"] == HOST
    assert code_body["code_challenge_method"] == "S256"
    assert 1 <= len(code_body["state"]) <= 1024
    token_body = fake.body(1)
    digest = hashlib.sha256(token_body["code_verifier"].encode("ascii")).digest()
    derived = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    assert derived == code_body["code_challenge"]

    again_headers, _ = await manager.grant_headers(HOST)
    assert again_headers == headers
    assert len(fake.calls) == 2  # served from memory, no second exchange


@pytest.mark.asyncio
async def test_cached_refresh_is_used_before_pkce(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    manager._store.save(str(7), HOST, "stored-refresh")  # noqa: SLF001
    fake.add("POST", "/v1/tunnels/session/refresh", _token_ok(access="refreshed-jwt"))

    headers, _ = await manager.grant_headers(HOST)
    assert headers["Cookie"].endswith("refreshed-jwt")
    assert fake.paths() == [("POST", "/v1/tunnels/session/refresh")]
    assert fake.body(0) == {"refresh_token": "stored-refresh", "hostname": HOST}


@pytest.mark.asyncio
async def test_refresh_401_falls_through_to_pkce(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    manager._store.save(str(7), HOST, "stale-refresh")  # noqa: SLF001
    fake.add(
        "POST",
        "/v1/tunnels/session/refresh",
        httpx.Response(401, json={"code": "invalid_grant"}),
    )
    fake.add("POST", "/v1/tunnels/session/code", _code_ok())
    fake.add("POST", "/v1/tunnels/session/token", _token_ok(access="pkce-jwt"))

    headers, _ = await manager.grant_headers(HOST)
    assert headers["Cookie"].endswith("pkce-jwt")
    assert manager._store.load(str(7), HOST) == "refresh-opaque"  # noqa: SLF001
    assert fake.paths() == [
        ("POST", "/v1/tunnels/session/refresh"),
        ("POST", "/v1/tunnels/session/code"),
        ("POST", "/v1/tunnels/session/token"),
    ]


@pytest.mark.asyncio
async def test_402_is_a_typed_non_retryable_refusal(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    fake.add(
        "POST",
        "/v1/tunnels/session/code",
        httpx.Response(402, json={"code": "payment_required"}),
    )
    with pytest.raises(stepup.TunnelBillingRequiredError):
        await manager.grant_headers(HOST)
    # A 402 is a billing verdict, not a freshness problem: a second resolve
    # goes back to the server rather than replaying a cached refusal.
    fake.add(
        "POST",
        "/v1/tunnels/session/code",
        httpx.Response(402, json={"code": "payment_required"}),
    )
    with pytest.raises(stepup.TunnelBillingRequiredError):
        await manager.grant_headers(HOST)


@pytest.mark.asyncio
async def test_stepup_required_is_typed_and_negative_cached(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    fake.add("POST", "/v1/tunnels/session/code", _stepup_required())
    with pytest.raises(stepup.StepUpRequiredError) as caught:
        await manager.grant_headers(HOST)
    assert caught.value.code == "stepup_required"
    assert caught.value.max_age == 900
    assert list(caught.value.methods) == ["totp", "recovery_code"]

    calls_after_first = len(fake.calls)
    with pytest.raises(stepup.StepUpRequiredError):
        await manager.grant_headers(HOST)
    assert len(fake.calls) == calls_after_first  # no upstream hammering


@pytest.mark.asyncio
async def test_complete_step_up_then_code_retry_succeeds(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    fake.add("POST", "/v1/tunnels/session/code", _stepup_required())
    with pytest.raises(stepup.StepUpRequiredError):
        await manager.grant_headers(HOST)

    fake.add(
        "POST",
        "/v1/auth/mfa/step-up",
        _envelope({"method": "totp", "stepup_fresh_until": "2026-12-11T12:00:00Z"}),
    )
    fake.add("POST", "/v1/tunnels/session/code", _code_ok())
    fake.add("POST", "/v1/tunnels/session/token", _token_ok(access="post-stepup"))

    result = await manager.complete_step_up(HOST, code="123456")
    assert result["method"] == "totp"
    assert result["hostname"] == HOST
    assert fake.body(1) == {"code": "123456"}
    assert manager.cached_access_token(HOST) == "post-stepup"

    # The same bearer JWT rode both owner calls.
    assert fake.calls[0].headers["authorization"] == "Bearer owner-jwt"
    assert fake.calls[1].headers["authorization"] == "Bearer owner-jwt"


@pytest.mark.asyncio
async def test_step_up_invalid_code_and_reauth_and_locked(
    fake: FakeRadient, manager: stepup.TunnelGrantManager
) -> None:
    fake.add(
        "POST",
        "/v1/auth/mfa/step-up",
        httpx.Response(401, json={"code": "invalid_code", "attempts_left": 3}),
    )
    with pytest.raises(stepup.StepUpInvalidCodeError) as caught:
        await manager.complete_step_up(HOST, code="000000")
    assert caught.value.attempts_left == 3

    fake.add(
        "POST",
        "/v1/auth/mfa/step-up",
        httpx.Response(403, json={"code": "reauth_required"}),
    )
    with pytest.raises(stepup.ReauthRequiredError):
        await manager.complete_step_up(HOST, code="123456")

    fake.add(
        "POST",
        "/v1/auth/mfa/step-up",
        httpx.Response(
            429,
            json={"code": "mfa_locked", "retry_after": 120},
            headers={"Retry-After": "120"},
        ),
    )
    with pytest.raises(stepup.MfaLockedError) as caught_locked:
        await manager.complete_step_up(HOST, code="123456")
    assert caught_locked.value.retry_after == 120.0


@pytest.mark.asyncio
async def test_wrong_code_count_is_refused_before_the_wire(
    manager: stepup.TunnelGrantManager,
) -> None:
    with pytest.raises(ValueError):
        await manager.complete_step_up(HOST, code="123456", recovery_code="x")
    with pytest.raises(ValueError):
        await manager.complete_step_up(HOST)


def test_tunnel_host_pattern_matches_both_kinds_and_no_other_shape() -> None:
    assert stepup.match_tunnel_host(HOST) == stepup.TunnelHostMatch(TUNNEL_ID, "lop", HOST)
    oc = f"{'b' * 32}-oc.radienthq.com"
    assert stepup.match_tunnel_host(oc) is not None
    assert stepup.match_tunnel_host("mesh.example.com") is None
    assert stepup.match_tunnel_host(f"{'a' * 31}-lop.radienthq.com") is None
    assert stepup.match_tunnel_host("127.0.0.1") is None


def test_recovery_code_warning_names_the_other_sessions_revocation() -> None:
    lowered = stepup.RECOVERY_CODE_WARNING.lower()
    assert "sign out" in lowered and "other" in lowered


@pytest.mark.asyncio
async def test_non_tunnel_host_is_refused_before_the_wire(
    fake: FakeRadient,
    manager: stepup.TunnelGrantManager,
) -> None:
    for bad in ("mesh.example.com", f"{HOST}:443", f"{HOST}/ws"):
        with pytest.raises(ValueError):
            await manager.grant_headers(bad)
        with pytest.raises(ValueError):
            await manager.complete_step_up(bad, code="123456")
    assert fake.calls == []


@pytest.mark.asyncio
async def test_refresh_store_save_failure_falls_back_to_memory_store(
    fake: FakeRadient,
) -> None:
    class _FailingSaveStore(stepup.MemoryRefreshTokenStore):
        def save(self, account_id: str, hostname: str, refresh_token: str) -> None:
            raise OSError("keychain locked")

    async def _bearer() -> str:
        return "owner-jwt"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fake), follow_redirects=False
    ) as client:
        manager = stepup.TunnelGrantManager(
            credential_id=1,
            bearer=_bearer,
            client=client,
            refresh_store=_FailingSaveStore(),
        )
        fake.add("POST", "/v1/tunnels/session/code", _code_ok())
        fake.add("POST", "/v1/tunnels/session/token", _token_ok())
        headers, origin = await manager.grant_headers(HOST)
        assert headers == {"Cookie": "__Host-radient-grant=grant-jwt"}
        assert origin == f"https://{HOST}"
        assert manager._current_store().load("1", HOST) == "refresh-opaque"


@pytest.mark.asyncio
async def test_stepup_hardening_edges_whitespace_retry_after_3xx_and_keychain_escape(
    fake: FakeRadient,
    manager: stepup.TunnelGrantManager,
) -> None:
    with pytest.raises(ValueError):
        await manager.complete_step_up(HOST, code="   ")
    assert fake.calls == []

    # 302 redirect answer refuses instead of accepting or ignoring.
    fake.add(
        "POST",
        "/v1/tunnels/session/code",
        httpx.Response(302, headers={"Location": "https://evil"}),
    )
    with pytest.raises(stepup.TunnelGrantRefusedError) as caught_redir:
        await manager.grant_headers(HOST)
    assert caught_redir.value.status == 302

    # 429 JSON retry_after fallback when header is omitted.
    fake.add(
        "POST",
        "/v1/auth/mfa/step-up",
        httpx.Response(429, json={"code": "mfa_locked", "retry_after": 45}),
    )
    with pytest.raises(stepup.MfaLockedError) as caught_429:
        await manager.complete_step_up(HOST, code="123456")
    assert caught_429.value.retry_after == 45.0

    # Keychain store refuses newline/NUL injection, pins /usr/bin/security, and escapes quotes.
    recorded_cmds: list[list[str]] = []
    recorded: list[str] = []

    class _Done:
        returncode = 0
        stdout = ""
        stderr = ""

    def _runner(argv: list[str], **kwargs: Any) -> _Done:
        recorded_cmds.append(list(argv))
        recorded.append(str(kwargs.get("input") or ""))
        return _Done()

    ks = stepup.KeychainRefreshTokenStore(platform="darwin", runner=_runner)
    with pytest.raises(ValueError):
        ks.save("acct\nevil", HOST, "rt")
    with pytest.raises(ValueError):
        ks.save("acct\x00evil", HOST, "rt")
    with pytest.raises(ValueError):
        ks.save("acct", HOST, "rt\x00bad")
    ks.save('acct"quoted', HOST, 'tok"quoted')
    assert recorded_cmds[0] == ["/usr/bin/security", "-i"]
    assert '\\"quoted@' in recorded[0] and '\\"quoted' in recorded[0]


@pytest.mark.asyncio
async def test_retry_after_bounds_fallback_clear_and_constructor_guard(
    fake: FakeRadient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.setattr(
        stepup,
        "default_refresh_token_store",
        lambda: pytest.fail("Keychain must never be selected without an immutable account_id"),
    )

    async def _bearer() -> str:
        return "owner-jwt"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fake), follow_redirects=False
    ) as client:
        # No account_id + refresh_store=None stays memory-only (never calls OS Keychain).
        unpinned = stepup.TunnelGrantManager(credential_id=5, bearer=_bearer, client=client)
        assert isinstance(unpinned._current_store(), stepup.MemoryRefreshTokenStore)  # noqa: SLF001

        # Huge / non-finite JSON retry_after values are ignored cleanly.
        fake.add(
            "POST",
            "/v1/auth/mfa/step-up",
            httpx.Response(429, json={"code": "mfa_locked", "retry_after": 999999}),
        )
        with pytest.raises(stepup.MfaLockedError) as caught_huge:
            await unpinned.complete_step_up(HOST, code="123456")
        assert caught_huge.value.retry_after is None

        fake.add("POST", "/v1/tunnels/session/code", _stepup_required())
        with pytest.raises(stepup.StepUpRequiredError):
            await unpinned.grant_headers(HOST)
        fake.add("POST", "/v1/tunnels/session/code", _code_ok())
        fake.add("POST", "/v1/tunnels/session/token", _token_ok(access="cleared-jwt"))
        await unpinned.grant_headers(HOST, interactive=True)
        assert unpinned.cached_access_token(f"  {HOST}  ") == "cleared-jwt"
        assert unpinned._negative == {}  # noqa: SLF001

    # Fallback store forget_all clears BOTH memory fallback AND initial store.
    deleted_calls: list[tuple[str, str, str]] = []

    class _FailingSaveTrackingDelete(stepup.MemoryRefreshTokenStore):
        def save(self, account_id: str, hostname: str, refresh_token: str) -> None:
            raise OSError("locked")

        def delete(self, account_id: str, hostname: str) -> None:
            deleted_calls.append(("initial", account_id, hostname))

    initial = _FailingSaveTrackingDelete()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fake), follow_redirects=False
    ) as client:
        mgr = stepup.TunnelGrantManager(
            credential_id=8,
            account_id="acct-real",
            bearer=_bearer,
            client=client,
            refresh_store=initial,
        )
        fake.add("POST", "/v1/tunnels/session/code", _code_ok())
        fake.add("POST", "/v1/tunnels/session/token", _token_ok(access="fallback-jwt"))
        await mgr.grant_headers(HOST)
        mgr.forget_all()
        assert mgr.cached_access_token(HOST) is None
        assert mgr._current_store().load("acct-real", HOST) is None  # noqa: SLF001
        assert ("initial", "acct-real", HOST) in deleted_calls

    # complete_step_up shares one PKCE exchange flight with concurrent grant_headers.
    exchange_started = asyncio.Event()
    exchange_release = asyncio.Event()
    calls: list[str] = []

    class _StepUpRaceClient:
        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            del kwargs
            calls.append(url)
            if url.endswith("/step-up"):
                return httpx.Response(200, json={"result": {"method": "totp"}})
            if url.endswith("/code"):
                exchange_started.set()
                await exchange_release.wait()
                return _code_ok()
            return _token_ok(access="shared-jwt")

    race_mgr = stepup.TunnelGrantManager(
        credential_id=9,
        account_id="acct-race",
        bearer=_bearer,
        client=_StepUpRaceClient(),  # type: ignore[arg-type]
        refresh_store=stepup.MemoryRefreshTokenStore(),
    )
    t_stepup = asyncio.create_task(race_mgr.complete_step_up(HOST, code="123456"))
    await exchange_started.wait()
    t_dial = asyncio.create_task(race_mgr.grant_headers(HOST))
    await asyncio.sleep(0)
    exchange_release.set()
    res_stepup, (hdrs, _) = await asyncio.gather(t_stepup, t_dial)
    assert res_stepup["method"] == "totp"
    assert hdrs == {"Cookie": "__Host-radient-grant=shared-jwt"}
    assert sum(1 for u in calls if u.endswith("/code")) == 1
    assert sum(1 for u in calls if u.endswith("/token")) == 1


@pytest.mark.asyncio
async def test_flight_waiter_cancellation_keeps_in_flight_task_alive() -> None:
    import asyncio

    started = asyncio.Event()
    release = asyncio.Event()

    class _SlowClient:
        calls = 0

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            del kwargs
            self.calls += 1
            if url.endswith("/code"):
                started.set()
                await release.wait()
                return _code_ok()
            return _token_ok()

    async def _bearer() -> str:
        return "owner-jwt"

    mgr = stepup.TunnelGrantManager(
        credential_id=9,
        bearer=_bearer,
        client=_SlowClient(),  # type: ignore[arg-type]
        refresh_store=stepup.MemoryRefreshTokenStore(),
    )
    first = asyncio.create_task(mgr.grant_headers(HOST))
    await started.wait()
    second = asyncio.create_task(mgr.grant_headers(HOST))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    headers, _origin = await second
    assert headers == {"Cookie": "__Host-radient-grant=grant-jwt"}
    assert mgr._client.calls == 2  # type: ignore[attr-defined]
