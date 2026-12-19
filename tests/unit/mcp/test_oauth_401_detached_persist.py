"""A 401 during an in-flight refresh (attached or detached) waits for it to persist (#3337).

An issuer that revokes the old access token at rotation answers a request sent
with the old token with a 401 while the refresh exchange — whether still
attached to the connect that started it or already detached — owns the refresh
lock and is still reading the rotation. The 401 recovery used to wait only
``LOCK_ACQUIRE_TIMEOUT_S`` for that lock; when the token endpoint was slower
than that, the 401 reached the SDK's authorization branch on a healthy grant.
These tests drive the real SDK/httpx2 flow against a real loopback issuer and
resource, with the real cross-process flock, and shrink only
``LOCK_ACQUIRE_TIMEOUT_S`` so the "slower than the lock wait" case costs
seconds instead of the production 15.

"Reached the SDK's authorization branch" is observed directly: the SDK's
metadata-discovery request builder is replaced with one that records the call
and raises, so a test can tell it apart from every other failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
import time
from typing import Any

import pytest
from mcp.client.auth import oauth2 as sdk_oauth2
from mcp.client.streamable_http import create_mcp_http_client

from local_operator.mcp import auth as auth_mod
from tests.unit.mcp.rotating_oauth_server import FakeTokenEndpoint
from tests.unit.mcp.test_auth import FakeAuthStore
from tests.unit.mcp.test_oauth_inflight_refresh_lead import _connected_provider
from tests.unit.mcp.test_oauth_refresh_durability import (  # noqa: F401
    SERVER_URL,
    _cfg,
    _endpoints_for,
    _isolated_lock_dir,
)

#: The shrunk ordinary lock wait. Every "slow" endpoint below answers after
#: SLOW_S, past this bound and well inside the exchange's own persist deadline
#: (``REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S``, unchanged).
LOCK_S = 1.0
SLOW_S = 1.8


class _AuthorizationBranchEntered(Exception):
    """Raised where the SDK starts its full authorization (metadata discovery)."""


@pytest.fixture
def auth_branch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    entered: list[str] = []

    def _record(url: str) -> Any:
        entered.append(url)
        raise _AuthorizationBranchEntered(url)

    monkeypatch.setattr(sdk_oauth2, "create_oauth_metadata_request", _record)
    monkeypatch.setattr(auth_mod, "LOCK_ACQUIRE_TIMEOUT_S", LOCK_S)
    return entered


async def _hour_grant(endpoint: FakeTokenEndpoint, *, leaving: Any = None) -> Any:
    """A connected one-hour grant with 45 s left: inside the full 60 s lead."""
    provider, storage, store = await _connected_provider(endpoint, remaining=45, leaving=leaving)
    tokens = await storage.get_tokens()
    assert tokens is not None
    tokens.expires_in = 3600
    await storage.set_tokens(tokens)
    store.rows[0].data["tokens_obtained_at"] = time.time() + 45 - 3600
    provider.context.current_tokens = tokens
    provider.context.token_expiry_time = storage.stored_token_expiry()
    return provider, storage, store


async def _sibling(store: FakeAuthStore, endpoint: FakeTokenEndpoint) -> Any:
    """A second connected provider (another session) over the SAME stored grant."""
    provider = auth_mod.build_oauth_provider(
        SERVER_URL,
        _cfg(),
        store=store,
        interactive=False,
        endpoints=_endpoints_for(endpoint.token_endpoint),
    )
    await provider._initialize()
    return provider


class _RevokingResource:
    """A loopback resource that accepts ONLY the issuer's current access token."""

    def __init__(self, endpoint: FakeTokenEndpoint) -> None:
        self.endpoint = endpoint
        self.bearers: list[str] = []
        self._server: asyncio.Server | None = None
        self.url = ""

    async def __aenter__(self) -> _RevokingResource:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/resource"
        return self

    async def __aexit__(self, *exc: Any) -> None:
        assert self._server is not None
        self._server.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            bearer = ""
            for line in head.decode("latin-1").split("\r\n")[1:]:
                name, _, value = line.partition(":")
                if name.strip().lower() == "authorization":
                    bearer = value.strip().removeprefix("Bearer ")
            self.bearers.append(bearer)
            if bearer == self.endpoint.access_token:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b'Content-Length: 11\r\nConnection: close\r\n\r\n{"ok":true}'
                )
            else:
                writer.write(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()

    async def get(self, provider: Any) -> int:
        async with create_mcp_http_client(auth=provider) as client:
            return (await client.get(self.url)).status_code


def _early_wait_gives_up_only_after_rotation(
    provider: Any, endpoint: FakeTokenEndpoint
) -> list[str]:
    """Make "the early wait ended with the POST already applied" an ordering fact.

    WHY. The request under test is only sent once the provider's early-refresh
    wait gives up (``_EARLY_REFRESH_WAIT_BUDGET_S``, 250 ms, wall clock). The
    caller needs that to happen AFTER the issuer applied the rotation; but the
    path to the POST starts with a hop to a worker thread for the refresh lock,
    and when that plus the POST outlasts the budget the wait is cancelled with
    nothing on the wire: no rotation, no 401, and the resource answers 200 to a
    still-valid ``access-0`` (measured on an idle-ish host: at most 20 ms from
    the start of the wait to the rotation over 20 runs, so a stall of about
    230 ms on a loaded runner is all it takes). That is correct product
    behaviour, and it is not the case under test.

    The budget and its cancellation are left exactly as they are. The attempt
    runs as its own task, and the budget's cancellation is passed on to it only
    once the endpoint has applied the rotation, which is where the cancellation
    lands on every run that has not been starved.

    Returns a list that stays empty unless the rotation never came (bounded), so
    a broken premise fails the test by name instead of as a wrong status.
    """
    real_attempt = provider._coordinate_refresh_attempt  # noqa: SLF001
    broken: list[str] = []

    async def _attempt(previous_access: str | None) -> None:
        attempt = asyncio.ensure_future(real_attempt(previous_access))
        try:
            await asyncio.shield(attempt)
        except asyncio.CancelledError:
            try:
                await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
            except TimeoutError:
                broken.append("the token endpoint never applied a rotation")
            attempt.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await attempt
            raise

    provider._coordinate_refresh_attempt = _attempt  # noqa: SLF001
    return broken


#: Holds tasks deliberately abandoned on a closed loop in tests so GC does not
#: collect them mid-process and emit "Task was destroyed but it is pending!".
_ABANDONED_TASKS: list[asyncio.Task[Any]] = []


async def _attached_starter_and_sibling(
    endpoint: FakeTokenEndpoint, *, leaving: Any = None
) -> tuple[Any, Any, Any, FakeAuthStore]:
    """A starter whose local token is expired (stays attached) and a fresh sibling.

    The starter's expired expiry skips the 250 ms early-refresh budget, so its
    exchange stays ATTACHED for up to ``REFRESH_HTTP_TIMEOUT_S``. The sibling
    still views ``access-0`` as locally fresh, so it skips pre-request
    coordination and sends ``Bearer access-0`` straight to the revoking
    resource, hitting 401 while the starter's attached exchange holds the lock.
    """
    starter, storage, store = await _connected_provider(endpoint, remaining=-5, leaving=leaving)
    sibling = await _sibling(store, endpoint)
    sibling.context.token_expiry_time = time.time() + 1800
    return starter, sibling, storage, store


async def _wait_for_bearer_401(resource: _RevokingResource, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while resource.bearers != ["access-0"] and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert resource.bearers == ["access-0"], "the 401 must have been served"


async def _assert_lock_free() -> None:
    async with auth_mod._oauth_refresh_lock(SERVER_URL) as lock:
        assert lock, "the exchange must release the refresh lock once it has persisted"


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [0.6, SLOW_S])
async def test_401_adopts_the_detached_rotation(auth_branch: list[str], delay: float) -> None:
    # 0.6 s is the positive control (inside the lock wait, green before #3337);
    # SLOW_S is the case that fell through to authorization before it.
    async with FakeTokenEndpoint(response_delay_s=delay) as endpoint:
        provider, storage, _ = await _hour_grant(endpoint)
        async with _RevokingResource(endpoint) as resource:
            start = time.monotonic()
            status = await resource.get(provider)
            elapsed = time.monotonic() - start
        assert status == 200
        assert resource.bearers == ["access-0", "access-1"]
        assert auth_branch == []
        assert elapsed < delay + 4.0
        assert len(endpoint.requests) == 1
        assert endpoint.reuse_attempts == 0
        assert not endpoint.revoked
        assert (await storage.get_tokens()).refresh_token == "refresh-1"
        assert not storage.send_unconfirmed()
        await _assert_lock_free()


@pytest.mark.asyncio
async def test_sibling_and_concurrent_requests_share_one_exchange(auth_branch: list[str]) -> None:
    async with FakeTokenEndpoint(response_delay_s=SLOW_S) as endpoint:
        provider, storage, store = await _hour_grant(endpoint)
        sibling = await _sibling(store, endpoint)
        async with _RevokingResource(endpoint) as resource:
            first = asyncio.create_task(resource.get(provider))
            # Let the first provider's exchange start and own the lock, so the
            # other requests can only meet it detached, never start their own.
            await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
            statuses = await asyncio.gather(first, resource.get(provider), resource.get(sibling))
        assert statuses == [200, 200, 200]
        # Every request ends on the one rotation. How many first spent a 401 on
        # access-0 depends on scheduling (a second request on the SAME provider
        # queues on the SDK's context lock and may only start after the
        # rotation landed), so only the invariant is pinned.
        assert resource.bearers.count("access-1") == 3
        assert set(resource.bearers) <= {"access-0", "access-1"}
        assert resource.bearers[0] == "access-0"
        assert auth_branch == []
        assert len(endpoint.requests) == 1
        assert endpoint.reuse_attempts == 0
        assert not endpoint.revoked
        assert (await storage.get_tokens()).refresh_token == "refresh-1"


@pytest.mark.asyncio
async def test_cancelled_401_wait_leaves_the_exchange_to_persist(auth_branch: list[str]) -> None:
    async with FakeTokenEndpoint(response_delay_s=SLOW_S) as endpoint:
        provider, storage, _ = await _hour_grant(endpoint)
        async with _RevokingResource(endpoint) as resource:
            request = asyncio.create_task(resource.get(provider))
            deadline = time.monotonic() + 5
            while resource.bearers != ["access-0"] and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert resource.bearers == ["access-0"], "the 401 must have been served"
            await asyncio.sleep(0.1)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            assert await auth_mod.drain_refresh_exchanges(timeout_s=5)
        assert auth_branch == []
        assert len(endpoint.requests) == 1
        assert endpoint.reuse_attempts == 0
        assert (await storage.get_tokens()).refresh_token == "refresh-1"
        assert not storage.send_unconfirmed()
        await _assert_lock_free()


@pytest.mark.asyncio
async def test_teardown_during_the_wait_presents_nothing(auth_branch: list[str]) -> None:
    leaving = False
    async with FakeTokenEndpoint(response_delay_s=SLOW_S) as endpoint:
        provider, storage, _ = await _hour_grant(endpoint, leaving=lambda: leaving)
        async with _RevokingResource(endpoint) as resource:
            request = asyncio.create_task(resource.get(provider))
            await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
            await asyncio.sleep(0.4)
            leaving = True
            with pytest.raises(_AuthorizationBranchEntered):
                await request
        assert await auth_mod.drain_refresh_exchanges(timeout_s=5)
        # The leaving session neither re-POSTs nor adopts; the detached exchange
        # still persists the rotation for the next session.
        assert provider.context.current_tokens.refresh_token is None
        assert len(endpoint.requests) == 1
        assert endpoint.reuse_attempts == 0
        assert (await storage.get_tokens()).refresh_token == "refresh-1"


class _SlowDeadGrant(FakeTokenEndpoint):
    """Rejects the refresh with ``invalid_grant`` — a grant really revoked server-side."""

    def _decide(self, form: dict[str, str]) -> tuple[int, dict[str, Any]]:
        self.requests.append(form)
        return 400, {"error": "invalid_grant"}


@pytest.mark.asyncio
async def test_slow_dead_grant_still_reaches_authorization(auth_branch: list[str]) -> None:
    # Negative control: waiting for the exchange must not hide a dead grant. The
    # 401 reaches the authorization branch on the exchange's verdict (the
    # tombstone it wrote), with no second POST of the rejected token.
    async with _SlowDeadGrant(response_delay_s=SLOW_S) as endpoint:
        provider, storage, _ = await _hour_grant(endpoint)
        # The grant was revoked server-side, access token included: without
        # this the still-valid access-0 is served and no 401 ever happens.
        endpoint.access_token = "revoked-server-side"
        async with _RevokingResource(endpoint) as resource:
            with pytest.raises(_AuthorizationBranchEntered):
                await resource.get(provider)
        assert resource.bearers == ["access-0"]
        assert len(auth_branch) == 1
        assert len(endpoint.requests) == 1
        assert storage.grant_is_dead()
        assert not storage.send_unconfirmed()
        await _assert_lock_free()


@pytest.mark.asyncio
async def test_never_confirmed_exchange_keeps_its_refusal(
    auth_branch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative control: a SENT exchange whose answer never arrives (the read
    # grace runs out first) leaves the marker armed, and the 401 that waited for
    # it gets the existing unconfirmed refusal: no replay, no silent SDK
    # authorization, no guessed grant death.
    #
    # Both orderings this rests on are EVENTS, not margins. The endpoint used to
    # answer after a fixed 2.0 s against the 0.8 s grace, and the request used to
    # rely on the 250 ms early wait outlasting the path to the POST; full-suite
    # run 48509505357 failed here with ``DID NOT RAISE``, which is what either
    # margin losing looks like (the second is the one that reproduces when
    # forced: an early wait of 0.1 ms gives status 200 and zero POSTs).
    monkeypatch.setattr(auth_mod, "REFRESH_LATE_RESPONSE_GRACE_S", 0.8)
    # Never set before the refusal has been observed: "the answer never arrives
    # inside the grace" is then true by construction, however slow the host.
    answer = asyncio.Event()
    async with FakeTokenEndpoint(response_gate=answer) as endpoint:
        try:
            provider, storage, _ = await _hour_grant(endpoint)
            premise_broken = _early_wait_gives_up_only_after_rotation(provider, endpoint)
            async with _RevokingResource(endpoint) as resource:
                with pytest.raises(auth_mod.McpRefreshUnconfirmedError):
                    await resource.get(provider)
            assert premise_broken == []
            assert (
                auth_mod.REFRESH_CONTENTION.pop(SERVER_URL) == auth_mod.REFRESH_REFUSAL_UNCONFIRMED
            )
            assert resource.bearers == ["access-0"]
            assert auth_branch == []
            assert len(endpoint.requests) == 1
            assert endpoint.reuse_attempts == 0
            assert storage.send_unconfirmed("refresh-0")
            assert not storage.grant_is_dead()
            await _assert_lock_free()
        finally:
            # The fixture's handler is parked on the gate, and the endpoint's
            # exit waits for its handlers: release it whatever happened above.
            answer.set()


@pytest.mark.asyncio
async def test_foreign_lock_holder_costs_only_the_ordinary_wait(auth_branch: list[str]) -> None:
    # Another PROCESS's exchange is invisible to this loop: only the ordinary
    # lock bound applies, and the contended path presents nothing.
    async with FakeTokenEndpoint() as endpoint:
        provider, storage, _ = await _hour_grant(endpoint)
        endpoint.access_token = "access-revoked-elsewhere"
        fd = os.open(auth_mod._oauth_refresh_lock_path(SERVER_URL), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            async with _RevokingResource(endpoint) as resource:
                start = time.monotonic()
                with pytest.raises(_AuthorizationBranchEntered):
                    await resource.get(provider)
                elapsed = time.monotonic() - start
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        assert LOCK_S <= elapsed < LOCK_S + 4.0
        assert endpoint.requests == []
        assert not storage.send_unconfirmed()


@pytest.mark.asyncio
async def test_persist_wait_is_per_server_and_cut_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A lock bound far wider than the 0.3 s this exchange has left past it, so
    # "cut one lock bound short of the deadline" and "cut at the deadline" are
    # 30 s apart on the loop clock: no stall between two adjacent lines in the
    # product can move the recorded cut point across that gap.
    lock_s = 30.0
    monkeypatch.setattr(auth_mod, "LOCK_ACQUIRE_TIMEOUT_S", lock_s)
    loop = asyncio.get_running_loop()
    parked = asyncio.Event()

    async def _stuck() -> Any:
        await parked.wait()

    other = asyncio.create_task(_stuck())
    ours = asyncio.create_task(_stuck())
    # WHERE the wait is cut is read off the wait itself, not off a stopwatch:
    # the spy records which exchanges were awaited, and the loop-time point the
    # wait was told to stop at. The old `< 0.1` / `< 0.6` wall ceilings measured
    # the runner's scheduling as much as the cut (docs/TEST_TIME_ASSERTIONS.md).
    waits: list[tuple[set[Any], float]] = []
    real_wait = asyncio.wait

    async def spy_wait(fs: Any, *args: Any, timeout: float | None = None, **kwargs: Any) -> Any:
        fs = set(fs)
        if fs & {other, ours}:
            assert timeout is not None, "the persist wait must be bounded"
            waits.append((fs, loop.time() + timeout))
        return await real_wait(fs, *args, timeout=timeout, **kwargs)

    monkeypatch.setattr(asyncio, "wait", spy_wait)
    try:
        auth_mod._detach_refresh_exchange(
            other, "https://other.test/mcp", persist_deadline=loop.time() + 60
        )
        ours_deadline = loop.time() + lock_s + 0.3
        auth_mod._detach_refresh_exchange(ours, SERVER_URL, persist_deadline=ours_deadline)
        start = time.monotonic()
        # Another server's exchange is not waited for: nothing at all is
        # awaited, so the call finishes on its first step.
        unrelated = auth_mod._await_detached_persist("https://unrelated.test/mcp")
        with pytest.raises(StopIteration):
            unrelated.send(None)
        assert waits == [], "another server's exchange is not waited for"
        await auth_mod._await_detached_persist(SERVER_URL)
        # The wait stops one lock bound short of the exchange's deadline: the
        # caller's ordinary acquire covers the rest, so the total never exceeds
        # the deadline itself.
        assert [fs for fs, _ in waits] == [{ours}], "only this server's exchange is awaited"
        # The spy reads the loop clock AFTER the product computed its timeout,
        # so the recorded cut can only sit at or past the true one; the upper
        # side is half the lock bound, which only a cut at (or past) the
        # exchange's own deadline reaches.
        cut = waits[0][1]
        assert (
            ours_deadline - lock_s - 1e-6 <= cut < ours_deadline - lock_s / 2
        ), f"cut {cut - (ours_deadline - lock_s):+.3f}s from deadline - lock bound"
        # A lower bound: load can only stretch a wait, never shorten it.
        assert time.monotonic() - start >= 0.2
        assert not ours.done(), "the wait must never cancel the exchange"
    finally:
        parked.set()
        await asyncio.gather(other, ours)
    assert auth_mod._DETACHED_REFRESH_EXCHANGES.isdisjoint({other, ours})
    assert auth_mod._DETACHED_REFRESH_PERSIST.get(other) is None
    assert auth_mod._DETACHED_REFRESH_PERSIST.get(ours) is None


@pytest.mark.asyncio
async def test_401_adopts_still_attached_rotation(auth_branch: list[str]) -> None:
    # Core #3425 R1-1 regression: starter's refresh stays ATTACHED (never enters
    # _DETACHED_REFRESH_EXCHANGES) while taking SLOW_S > LOCK_S inside
    # REFRESH_HTTP_TIMEOUT_S. A sibling hitting 401 must wait for the attached
    # exchange to persist instead of timing out on LOCK_ACQUIRE_TIMEOUT_S and
    # entering the SDK's authorization branch.
    async with FakeTokenEndpoint(response_delay_s=SLOW_S) as endpoint:
        starter, sibling, storage, _ = await _attached_starter_and_sibling(endpoint)
        async with _RevokingResource(endpoint) as resource:
            starter_task = asyncio.create_task(resource.get(starter))
            await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES, "starter exchange must stay attached"
            assert not starter_task.done()
            sibling_status = await resource.get(sibling)
            starter_status = await starter_task
        assert starter_status == 200
        assert sibling_status == 200
        assert resource.bearers == ["access-0", "access-1", "access-1"]
        assert auth_branch == []
        assert len(endpoint.requests) == 1
        assert endpoint.reuse_attempts == 0
        assert not endpoint.revoked
        assert (await storage.get_tokens()).refresh_token == "refresh-1"
        assert not storage.send_unconfirmed()
        assert not auth_mod._DETACHED_REFRESH_EXCHANGES
        assert not auth_mod._DETACHED_REFRESH_PERSIST
        await _assert_lock_free()


@pytest.mark.asyncio
async def test_401_survives_attached_to_detached_handoff(
    auth_branch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Starter begins attached, sibling hits 401 and begins waiting while the
    # exchange is still attached, then starter overruns REFRESH_HTTP_TIMEOUT_S
    # and detaches mid-flight. The sibling must stay on the same exchange past
    # LOCK_S and adopt refresh-1/access-1 once the detached exchange lands.
    monkeypatch.setattr(auth_mod, "REFRESH_HTTP_TIMEOUT_S", 1.4)
    answer = asyncio.Event()
    async with FakeTokenEndpoint(response_gate=answer) as endpoint:
        _, sibling, storage, store = await _attached_starter_and_sibling(endpoint)

        async def _discover(_url: str) -> Any:
            return _endpoints_for(endpoint.token_endpoint)

        monkeypatch.setattr(auth_mod, "discover_oauth_endpoints", _discover)
        try:
            async with _RevokingResource(endpoint) as resource:
                starter_task = asyncio.create_task(
                    auth_mod.ensure_mcp_oauth_fresh(SERVER_URL, _cfg(), store=store)
                )
                await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
                assert not auth_mod._DETACHED_REFRESH_EXCHANGES
                assert len(auth_mod._DETACHED_REFRESH_PERSIST) == 1
                sibling_task = asyncio.create_task(resource.get(sibling))
                await _wait_for_bearer_401(resource)
                # Starter overruns its 1.4 s budget (> LOCK_S = 1.0 s) and detaches.
                await starter_task
                assert len(auth_mod._DETACHED_REFRESH_EXCHANGES) == 1
                assert (
                    not sibling_task.done()
                ), "sibling must wait across attached->detached handoff"
                answer.set()
                sibling_status = await sibling_task
            assert sibling_status == 200
            assert resource.bearers == ["access-0", "access-1"]
            assert auth_branch == []
            assert len(endpoint.requests) == 1
            assert endpoint.reuse_attempts == 0
            assert not endpoint.revoked
            assert (await storage.get_tokens()).refresh_token == "refresh-1"
            assert not storage.send_unconfirmed()
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES
            assert not auth_mod._DETACHED_REFRESH_PERSIST
            await _assert_lock_free()
        finally:
            answer.set()


@pytest.mark.asyncio
async def test_attached_exchange_wait_is_per_server(
    auth_branch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative control: a 401 on server B must not wait on server A's attached
    # exchange, while server A's own 401 sees it.
    answer = asyncio.Event()
    async with FakeTokenEndpoint(response_gate=answer) as endpoint:
        _, _, storage, store = await _attached_starter_and_sibling(endpoint)

        async def _discover(_url: str) -> Any:
            return _endpoints_for(endpoint.token_endpoint)

        monkeypatch.setattr(auth_mod, "discover_oauth_endpoints", _discover)
        try:
            starter_task = asyncio.create_task(
                auth_mod.ensure_mcp_oauth_fresh(SERVER_URL, _cfg(), store=store)
            )
            await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES
            assert len(auth_mod._DETACHED_REFRESH_PERSIST) == 1

            unrelated = auth_mod._await_detached_persist("https://other-server.test/mcp")
            with pytest.raises(StopIteration):
                unrelated.send(None)

            waited: list[set[Any]] = []
            real_wait = asyncio.wait

            async def _spy_wait(fs: Any, *args: Any, **kwargs: Any) -> Any:
                waited.append(set(fs))
                answer.set()
                return await real_wait(fs, *args, **kwargs)

            monkeypatch.setattr(asyncio, "wait", _spy_wait)
            await auth_mod._await_detached_persist(SERVER_URL)
            await starter_task
            assert len(waited) == 1 and len(waited[0]) == 1
            assert (await storage.get_tokens()).refresh_token == "refresh-1"
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES
            assert not auth_mod._DETACHED_REFRESH_PERSIST
            await _assert_lock_free()
        finally:
            answer.set()


@pytest.mark.asyncio
async def test_cancelled_sibling_401_wait_leaves_attached_exchange_to_persist(
    auth_branch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative control: cancelling a sibling parked in _await_detached_persist
    # on an attached exchange must never cancel that exchange.
    answer = asyncio.Event()
    wait_entered = asyncio.Event()
    real_wait = asyncio.wait

    async def _spy_wait(fs: Any, *args: Any, **kwargs: Any) -> Any:
        wait_entered.set()
        return await real_wait(fs, *args, **kwargs)

    monkeypatch.setattr(asyncio, "wait", _spy_wait)
    async with FakeTokenEndpoint(response_gate=answer) as endpoint:
        starter, sibling, storage, _ = await _attached_starter_and_sibling(endpoint)
        try:
            async with _RevokingResource(endpoint) as resource:
                starter_task = asyncio.create_task(resource.get(starter))
                await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
                assert not auth_mod._DETACHED_REFRESH_EXCHANGES
                sibling_task = asyncio.create_task(resource.get(sibling))
                await _wait_for_bearer_401(resource)
                await asyncio.wait_for(wait_entered.wait(), 5)
                sibling_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await sibling_task
                assert not auth_mod._DETACHED_REFRESH_EXCHANGES
                assert not starter_task.done()
                answer.set()
                starter_status = await starter_task
            assert starter_status == 200
            assert resource.bearers == ["access-0", "access-1"]
            assert auth_branch == []
            assert len(endpoint.requests) == 1
            assert endpoint.reuse_attempts == 0
            assert (await storage.get_tokens()).refresh_token == "refresh-1"
            assert not storage.send_unconfirmed()
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES
            assert not auth_mod._DETACHED_REFRESH_PERSIST
            await _assert_lock_free()
        finally:
            answer.set()


@pytest.mark.asyncio
async def test_unconfirmed_attached_exchange_keeps_its_refusal(
    auth_branch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Negative control: an attached exchange whose response never arrives inside
    # read grace (> LOCK_S, < REFRESH_HTTP_TIMEOUT_S so it stays attached) still
    # leaves the send marker armed and causes the waiting 401 sibling to raise
    # McpRefreshUnconfirmedError instead of entering authorization or replaying.
    monkeypatch.setattr(auth_mod, "REFRESH_LATE_RESPONSE_GRACE_S", 1.5)
    answer = asyncio.Event()
    async with FakeTokenEndpoint(response_gate=answer) as endpoint:
        _, sibling, storage, store = await _attached_starter_and_sibling(endpoint)

        async def _discover(_url: str) -> Any:
            return _endpoints_for(endpoint.token_endpoint)

        monkeypatch.setattr(auth_mod, "discover_oauth_endpoints", _discover)
        try:
            async with _RevokingResource(endpoint) as resource:
                starter_task = asyncio.create_task(
                    auth_mod.ensure_mcp_oauth_fresh(SERVER_URL, _cfg(), store=store)
                )
                await asyncio.wait_for(endpoint.rotation_applied.wait(), 5)
                assert not auth_mod._DETACHED_REFRESH_EXCHANGES
                assert len(auth_mod._DETACHED_REFRESH_PERSIST) == 1
                with pytest.raises(auth_mod.McpRefreshUnconfirmedError):
                    await resource.get(sibling)
                await starter_task
            assert (
                auth_mod.REFRESH_CONTENTION.pop(SERVER_URL) == auth_mod.REFRESH_REFUSAL_UNCONFIRMED
            )
            assert resource.bearers == ["access-0"]
            assert auth_branch == []
            assert len(endpoint.requests) == 1
            assert endpoint.reuse_attempts == 0
            assert storage.send_unconfirmed("refresh-0")
            assert not storage.grant_is_dead()
            assert not auth_mod._DETACHED_REFRESH_EXCHANGES
            assert not auth_mod._DETACHED_REFRESH_PERSIST
            await _assert_lock_free()
        finally:
            answer.set()


def test_persist_registry_scrubs_done_and_closed_loop_entries_and_ignores_other_open_loop() -> None:
    # Sync test: needs a closed loop, a still-open foreign loop, and a third
    # loop running _await_detached_persist.
    closed_loop = asyncio.new_event_loop()
    other_loop = asyncio.new_event_loop()
    closed_parked = asyncio.Event()
    other_parked = asyncio.Event()

    async def _parked(ev: asyncio.Event) -> Any:
        await ev.wait()

    try:
        closed_task = closed_loop.create_task(_parked(closed_parked))
        closed_loop.run_until_complete(asyncio.sleep(0))
        auth_mod._DETACHED_REFRESH_PERSIST[closed_task] = (SERVER_URL, closed_loop.time() + 60.0)
    finally:
        closed_loop.close()
    _ABANDONED_TASKS.append(closed_task)

    other_task = other_loop.create_task(_parked(other_parked))
    other_loop.run_until_complete(asyncio.sleep(0))
    auth_mod._DETACHED_REFRESH_PERSIST[other_task] = (SERVER_URL, other_loop.time() + 60.0)

    try:
        assert closed_task in auth_mod._DETACHED_REFRESH_PERSIST
        assert other_task in auth_mod._DETACHED_REFRESH_PERSIST

        async def _run_lookup() -> None:
            loop = asyncio.get_running_loop()

            async def _noop() -> Any:
                return "refreshed"

            done_task = asyncio.create_task(_noop())
            await done_task
            auth_mod._DETACHED_REFRESH_PERSIST[done_task] = (SERVER_URL, loop.time() + 60.0)
            coro = auth_mod._await_detached_persist(SERVER_URL)
            with pytest.raises(StopIteration):
                coro.send(None)
            assert done_task not in auth_mod._DETACHED_REFRESH_PERSIST

        asyncio.run(_run_lookup())
        assert closed_task not in auth_mod._DETACHED_REFRESH_PERSIST
        assert other_task in auth_mod._DETACHED_REFRESH_PERSIST
    finally:
        auth_mod._DETACHED_REFRESH_PERSIST.pop(other_task, None)
        other_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            other_loop.run_until_complete(other_task)
        other_loop.close()


@pytest.mark.asyncio
async def test_await_persist_skips_zero_wait_info_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # R1-4: when remaining persist time is already covered by
    # LOCK_ACQUIRE_TIMEOUT_S (wait_s <= 0), _await_detached_persist must not
    # emit the noisy "waiting up to 0.0s" INFO log line.
    monkeypatch.setattr(auth_mod, "LOCK_ACQUIRE_TIMEOUT_S", LOCK_S)
    loop = asyncio.get_running_loop()
    parked = asyncio.Event()

    async def _stuck() -> Any:
        await parked.wait()

    task = asyncio.create_task(_stuck())
    try:
        auth_mod._detach_refresh_exchange(
            task, SERVER_URL, persist_deadline=loop.time() + LOCK_S - 0.2
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="local_operator.mcp.auth"):
            coro = auth_mod._await_detached_persist(SERVER_URL)
            with pytest.raises(StopIteration):
                coro.send(None)
        assert not any("waiting up to" in rec.getMessage() for rec in caplog.records), [
            rec.getMessage() for rec in caplog.records
        ]

        # Positive control: when wait_s > 0, the INFO log line IS emitted.
        auth_mod._DETACHED_REFRESH_PERSIST[task] = (SERVER_URL, loop.time() + LOCK_S + 2.0)

        async def _instant_wait(fs: Any, *args: Any, **kwargs: Any) -> tuple[set[Any], set[Any]]:
            return set(), set(fs)

        monkeypatch.setattr(asyncio, "wait", _instant_wait)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="local_operator.mcp.auth"):
            await auth_mod._await_detached_persist(SERVER_URL)
        assert any(
            "waiting up to" in rec.getMessage() and "[writer: 401 recovery]" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        parked.set()
        await task
    assert task not in auth_mod._DETACHED_REFRESH_EXCHANGES
    assert task not in auth_mod._DETACHED_REFRESH_PERSIST
