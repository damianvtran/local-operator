"""OAuth flow tests: PKCE vectors, callback-server round trip, device-code
polling, JWT identity decoding, endpoint validation. No network."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import json
import socket
import urllib.parse
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest

from local_operator.harness.types import AbortSignal
from local_operator.providers.oauth.callback_server import (
    CallbackFlowOptions,
    ConfigurationError,
    InvalidGrantError,
    LoginCallbacks,
    LoginCancelledError,
    LoginError,
    OAuthCallbackFlow,
    is_terminal_grant_response,
    raise_for_refresh_failure,
)
from local_operator.providers.oauth.device_code import (
    DevicePollResult,
    poll_device_code_flow,
)
from local_operator.providers.oauth.kimi import refresh_kimi_token
from local_operator.providers.oauth.openai import (
    decode_jwt_claims,
    identity_from_id_token,
)
from local_operator.providers.oauth.pkce import create_pkce_challenge, create_pkce_pair
from local_operator.providers.oauth.radient import refresh_radient_token
from local_operator.providers.oauth.xai import validate_xai_endpoint

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# PKCE
# ---------------------------------------------------------------------------


def test_pkce_challenge_rfc7636_known_vector() -> None:
    """The RFC 7636 appendix B vector must round-trip exactly."""
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    assert create_pkce_challenge(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_pkce_pair_verifier_shape() -> None:
    verifier, challenge = create_pkce_pair()
    # 96 random bytes → 128 base64url chars, no padding.
    raw = base64.urlsafe_b64decode(verifier + "=" * (-len(verifier) % 4))
    assert len(raw) == 96
    assert "=" not in verifier and "+" not in verifier and "/" not in verifier
    digest = hashlib.sha256(verifier.encode()).digest()
    assert challenge == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


# ---------------------------------------------------------------------------
# Callback server
# ---------------------------------------------------------------------------


class _EchoFlow(OAuthCallbackFlow):
    """Test flow: captures state/redirect_uri, returns the code verbatim."""

    def __init__(
        self, options: CallbackFlowOptions, callbacks: LoginCallbacks, **kwargs: Any
    ) -> None:
        kwargs.setdefault("open_browser", lambda url: None)
        super().__init__(options, callbacks, **kwargs)
        self.generated: dict[str, str] = {}

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        self.generated = {"state": state, "redirect_uri": redirect_uri}
        return f"https://idp.example/authorize?state={state}&redirect_uri={redirect_uri}"

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        return {"code": code, "state": state, "redirect_uri": redirect_uri}


async def test_callback_server_captures_code_from_simulated_redirect() -> None:
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks())
    flow.options.preferred_port = 0

    async def run_and_redirect() -> tuple[dict[str, Any], str]:
        task = asyncio.create_task(flow.run())
        # Wait until the server bound AND the auth URL was generated
        # (the server starts BEFORE the URL so the bound port lands in it).
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        assert flow.bound_port is not None and flow.generated
        state = flow.generated["state"]
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={"code": "auth-code-123", "state": state},
            )
        assert response.status_code == 200
        return await task, state

    result, state = await asyncio.wait_for(run_and_redirect(), timeout=10)
    assert result["code"] == "auth-code-123"
    assert result["state"] == state
    # redirect_uri carried the ACTUALLY bound port.
    assert f":{flow.bound_port}/callback" in result["redirect_uri"]


async def test_launch_route_redirects_to_auth_url() -> None:
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks())
    visited: dict[str, Any] = {}

    async def drive() -> None:
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient(follow_redirects=False) as client:
            visited["launch"] = await client.get(f"http://127.0.0.1:{flow.bound_port}/launch")
            # Complete the flow so run() returns.
            await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={"code": "c", "state": flow.generated["state"]},
            )
        await task

    await asyncio.wait_for(drive(), timeout=10)
    assert visited["launch"].status_code == 302
    location = visited["launch"].headers["location"]
    assert location.startswith("https://idp.example/authorize")


async def test_manual_input_only_pastes_code_without_server() -> None:
    pasted = asyncio.Event()

    async def paste() -> str:
        await asyncio.sleep(0.05)
        pasted.set()
        return "manual-code#manual-state"  # fragment splits into code#state

    callbacks = LoginCallbacks(on_manual_code_input=paste)
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, manual_input_only=True), callbacks)
    result = await asyncio.wait_for(flow.run(), timeout=10)
    assert result["code"] == "manual-code"
    assert result["state"] == "manual-state"
    assert flow.bound_port is None  # no server in manual mode


#: Backstop for the squatter's read, in seconds. NOT a timing assertion and
#: not a bound on the behaviour under test: the read is normally ended by the
#: peer closing (the flow's ``GET /cancel`` probe closes its writer in its own
#: ``finally`` after a 2s read timeout, so the peer is gone within ~4s). This
#: exists so that a FUTURE peer that connects and never closes cannot turn the
#: double back into the unbounded wait it was written to remove -- the same
#: shape ``tests/e2e/watchdog.py`` describes, where the deadline is there "so a
#: genuine hang fails the run instead of blocking forever. It is a backstop,
#: not the assertion." 60s is ~15x the worst measured peer-close (3.85s single
#: test call on 3.12), so a healthy run can never reach it.
_PEER_CLOSE_BACKSTOP_S = 60.0


class _PortSquatter:
    """A server that occupies a port and answers nothing — without hanging.

    Used as the ``client_connected_cb`` for the port-blocking doubles below.

    WHY A HANDLER IS NOT OPTIONAL. ``Server.wait_closed()`` returns only when
    the server is closed AND every connection it ACCEPTED has been released.
    A handler that never closes its writer pins that count for the life of the
    event loop, so ``await server.wait_closed()`` in a test's ``finally`` never
    returns. That was this file's ``lambda r, w: None``: the flow's
    best-effort ``GET /cancel`` probe is what connects here, the probe always
    closes its own side, and on CPython 3.12 a closed peer is not enough —
    ``StreamReaderProtocol.eof_received()`` returns True (a half-close is
    legal HTTP), so the transport stays open and the server never detaches it.

    WHAT THE INTERPRETERS ACTUALLY DIFFER ON, because the version number is not
    the property and naming the property is what makes this readable on the
    next machine. ``Server`` tracks accepted connections with
    ``self._active_count = 0`` on 3.12 -- a plain counter, decremented only by
    ``Server._detach()``, which runs from the transport's ``connection_lost``.
    A handler that never closes its writer leaves the transport open, so
    ``connection_lost`` never arrives, the counter stays at 1 and
    ``wait_closed()`` waits for the life of the loop. From **3.13** the same
    field is ``self._clients = weakref.WeakSet()``, and the server holds its
    accepted transports only WEAKLY, so a connection nothing else keeps alive
    stops counting against the waiter -- which is why ``wait_closed()`` returns
    there even though the socket was never released.

    Verified against the interpreters' own sources, not recalled:
    ``3.12.13 asyncio/base_events.py:281`` has ``_active_count`` while
    ``3.13.12`` and ``3.14.3`` both have ``_clients`` at ``:283``, and the same
    probe returns on 3.13.12 and 3.14.3 and does not on 3.12.13. So the
    divergence is 3.12 versus 3.13-and-later, and it is the WEAK reference --
    not the version -- that decides it.

    Measured consequence, because this is the reason it went unnoticed: with
    ``lambda r, w: None``, ``test_pinned_port_fails_before_browser_when_busy``
    hangs and is killed by ``timeout 45`` on **3.12.13, 3 of 3 runs** (its
    coroutine parked on an idle event loop, its stack a bare
    ``await blocker.wait_closed()``), while the identical code passes on 3.13
    and 3.14. On CI that difference is a 20-minute ``timeout-minutes`` cancel
    with no failing assertion and a ~6-minute silent tail -- the stall the shard
    watchdog (``tests/shard_stall_watchdog.py``) named in run 34558244102, job
    103135419093 -- so the double, not the product, is the defect here.

    Reading to EOF before closing keeps the double FAITHFUL as well as safe:
    it still answers nothing, so the probe still has to wait out its own read
    timeout, which is the behaviour under test. The read is bounded by the peer
    closing first, with :data:`_PEER_CLOSE_BACKSTOP_S` as a backstop so the
    double cannot itself become the unbounded wait it exists to prevent.
    """

    def __init__(self) -> None:
        self.accepted: list[asyncio.StreamWriter] = []
        # Deliberately STICKY: it means "at least one handler finished", which
        # is all the guard's fast-path assertion needs, because a leak of any
        # ADDITIONAL connection is caught by that guard's ``wait_for`` bound
        # rather than by this flag. A count would only sharpen the failure
        # message in a case that cannot arise at either call site (each accepts
        # exactly one connection, the flow's cancel probe).
        self.released = False

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.accepted.append(writer)
        try:
            await asyncio.wait_for(reader.read(-1), timeout=_PEER_CLOSE_BACKSTOP_S)
        except Exception:  # a reset or the backstop: either way the peer is gone
            pass
        finally:
            writer.close()
            self.released = True


async def test_the_port_squatter_double_releases_what_it_accepts() -> None:
    """Pin the double's contract, so the hang cannot come back unnoticed.

    The regression this guards is real and costly: the previous
    ``lambda r, w: None`` left the accepted connection attached forever, and
    the only symptom was a shard cancelled at the workflow's 20-minute cap with
    the suite at 99% and no failure anywhere.

    What it catches, precisely -- mutation-tested, both interpreters: removing
    the handler's ``writer.close()`` (so the connection is accepted, tracked and
    never released) fails this guard in 5.32s on 3.12 AND on 3.14, because the
    bounded ``wait_closed()`` below cannot return while a connection is still
    attached. What it does NOT catch is a call site that stops using
    ``_PortSquatter`` at all -- the literal ``lambda r, w: None`` binds at the
    ``start_server`` call, not here. That case is covered by the test that owns
    the behaviour instead: it hangs on 3.12, so the shard watchdog reports it in
    four minutes rather than the workflow cap reporting it in twenty.
    """
    squatter = _PortSquatter()
    blocker = await asyncio.start_server(squatter, "127.0.0.1", 0)
    busy_port = int(blocker.sockets[0].getsockname()[1])
    _reader, writer = await asyncio.open_connection("127.0.0.1", busy_port)
    writer.write(b"GET /cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    await writer.drain()
    writer.close()
    await writer.wait_closed()

    assert squatter.accepted, "nothing connected, so this guard would prove nothing"
    for _ in range(200):
        if squatter.released:
            break
        await asyncio.sleep(0.01)
    assert squatter.released, "the squatter kept an accepted connection attached"

    blocker.close()
    await asyncio.wait_for(blocker.wait_closed(), timeout=5.0)


async def test_pinned_port_fails_before_browser_when_busy() -> None:
    """A provider-pinned port that is busy must fail fast — no browser."""
    blocker = await asyncio.start_server(_PortSquatter(), "127.0.0.1", 0)
    busy_port = int(blocker.sockets[0].getsockname()[1])
    opened: list[str] = []
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(preferred_port=busy_port, allow_port_fallback=False),
            LoginCallbacks(),
            open_browser=opened.append,
        )
        with pytest.raises(ConfigurationError):
            await flow.run()
        assert opened == []  # browser never opened
    finally:
        blocker.close()
        await blocker.wait_closed()


async def test_port_fallback_when_allowed() -> None:
    blocker = await asyncio.start_server(_PortSquatter(), "127.0.0.1", 0)
    busy_port = int(blocker.sockets[0].getsockname()[1])
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(preferred_port=busy_port, allow_port_fallback=True),
            LoginCallbacks(),
        )

        async def drive() -> dict[str, Any]:
            task = asyncio.create_task(flow.run())
            for _ in range(400):
                if flow.bound_port is not None and flow.generated:
                    break
                await asyncio.sleep(0.01)
            assert flow.bound_port != busy_port  # fell back to an OS port
            assert flow.generated
            async with httpx.AsyncClient() as client:
                await client.get(
                    f"http://127.0.0.1:{flow.bound_port}/callback",
                    params={"code": "c", "state": flow.generated["state"]},
                )
            return await task

        result = await asyncio.wait_for(drive(), timeout=10)
        assert result["code"] == "c"
    finally:
        blocker.close()
        await blocker.wait_closed()


async def test_abort_signal_cancels_login() -> None:
    signal = AbortSignal()
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks(), signal=signal)

    async def drive() -> None:
        task = asyncio.create_task(flow.run())
        for _ in range(200):
            if flow.bound_port is not None:
                break
            await asyncio.sleep(0.01)
        signal.abort("user hit ctrl-c")
        with pytest.raises(LoginCancelledError):
            await task

    await asyncio.wait_for(drive(), timeout=10)


# ---------------------------------------------------------------------------
# Device code polling
# ---------------------------------------------------------------------------


async def test_device_poll_pending_slow_down_success() -> None:
    outcomes = [
        DevicePollResult.pending(),
        DevicePollResult.slow_down(),
        DevicePollResult.complete({"access_token": "tok"}),
    ]
    calls: list[float] = []
    import time

    async def poll() -> DevicePollResult[dict[str, Any]]:
        calls.append(time.monotonic())
        return outcomes[len(calls) - 1]

    result = await poll_device_code_flow(poll, interval_seconds=1, expires_in_seconds=60)
    assert result == {"access_token": "tok"}
    assert len(calls) == 3
    # First poll immediate; second after ≥1s; third after slow_down (+5s ⇒ ≥6s
    # from poll 2). Use generous bounds: slow_down MUST add 5s.
    assert calls[1] - calls[0] >= 0.9
    assert calls[2] - calls[1] >= 5.5


async def test_device_poll_denied_and_expired() -> None:
    async def denied() -> DevicePollResult[dict[str, Any]]:
        return DevicePollResult.failed("access_denied")

    with pytest.raises(LoginError, match="access_denied"):
        await poll_device_code_flow(denied, interval_seconds=1, expires_in_seconds=60)


async def test_device_poll_expiry_raises_timeout() -> None:
    async def pending_forever() -> DevicePollResult[dict[str, Any]]:
        return DevicePollResult.pending()

    with pytest.raises(Exception) as excinfo:
        await poll_device_code_flow(pending_forever, interval_seconds=1, expires_in_seconds=0.2)
    from local_operator.providers.oauth.callback_server import LoginTimeoutError

    assert isinstance(excinfo.value, LoginTimeoutError)


async def test_device_poll_abort() -> None:
    signal = AbortSignal()

    async def pending_forever() -> DevicePollResult[dict[str, Any]]:
        return DevicePollResult.pending()

    async def abort_soon() -> None:
        await asyncio.sleep(0.1)
        signal.abort("cancelled")

    task = asyncio.create_task(abort_soon())
    with pytest.raises(LoginCancelledError):
        await poll_device_code_flow(
            pending_forever, interval_seconds=5, expires_in_seconds=60, signal=signal
        )
    await task


# ---------------------------------------------------------------------------
# JWT identity (no signature verification — never add PyJWT)
# ---------------------------------------------------------------------------


def _jwt(payload: dict[str, Any]) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{header}.{body}.sig"


def test_decode_jwt_claims_without_verification() -> None:
    token = _jwt({"sub": "user-1", "email": "user@example.com"})
    claims = decode_jwt_claims(token)
    assert claims["sub"] == "user-1"
    assert claims["email"] == "user@example.com"


def test_openai_identity_from_id_token() -> None:
    token = _jwt(
        {
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acc-42",
                "chatgpt_plan_type": "pro",
            },
            "https://api.openai.com/profile": {"email": "user@example.com"},
        }
    )
    identity = identity_from_id_token(token)
    assert identity["account_id"] == "acc-42"
    assert identity["org_id"] == "acc-42"  # orgId = accountId (required)
    assert identity["org_name"] == "pro"
    assert identity["email"] == "user@example.com"


def test_openai_identity_requires_account_id() -> None:
    token = _jwt({"https://api.openai.com/profile": {"email": "user@example.com"}})
    with pytest.raises(LoginError, match="account id"):
        identity_from_id_token(token)


# ---------------------------------------------------------------------------
# xAI endpoint validation (https-only, host-pinned)
# ---------------------------------------------------------------------------


def test_validate_xai_endpoint_accepts_x_ai_hosts() -> None:
    assert (
        validate_xai_endpoint("https://auth.x.ai/oauth2/token") == "https://auth.x.ai/oauth2/token"
    )
    assert validate_xai_endpoint("https://sso.x.ai/token").startswith("https://")


def test_validate_xai_endpoint_rejects_other_hosts_and_http() -> None:
    with pytest.raises(LoginError):
        validate_xai_endpoint("http://auth.x.ai/oauth2/token")  # not https
    with pytest.raises(LoginError):
        validate_xai_endpoint("https://evil.example/oauth2/token")  # wrong host
    with pytest.raises(LoginError):
        validate_xai_endpoint("https://notx.ai/token")  # suffix trick


# ---------------------------------------------------------------------------
# Terminal grant classification (RFC 6749 §5.2)
# ---------------------------------------------------------------------------


class TestATerminalGrantIsToldFromAnOutage:
    """A refresh that can never succeed vs one that might on the next try.

    The distinction is the whole point: a transient failure keeps the existing
    retry/backoff behaviour, while a dead grant has to stop retrying and tell
    the user to sign in again. Observed against auth.kimi.com, which answered
    a stored refresh token with `400 {"error":"invalid_grant"}` for two days
    while `/usage` reported `usage unavailable — last known 2d ago`.
    """

    @pytest.mark.parametrize(
        "code",
        ["invalid_grant", "invalid_client", "unauthorized_client"],
    )
    def test_terminal_error_codes_are_terminal(self, code: str) -> None:
        body = f'{{"error":"{code}","error_description":"nope"}}'
        assert is_terminal_grant_response(400, body) is True

    def test_unsupported_grant_type_is_a_config_error_not_a_dead_grant(self) -> None:
        """Review R4. The endpoint is refusing the `grant_type` PARAMETER, which
        says nothing about the stored grant — and a token-endpoint config change
        would otherwise darken every account on the provider at once, telling
        each of them to run a `/login` that cannot fix it."""
        assert is_terminal_grant_response(400, '{"error":"unsupported_grant_type"}') is False

    @pytest.mark.parametrize(
        "body",
        [
            # Review R3: the excluded code is the VERDICT; the terminal codes
            # appear only in prose or in an RFC-permitted `error_uri` anchor.
            '{"error":"invalid_request","error_description":'
            '"invalid_grant_type: expected refresh_token"}',
            '{"error":"invalid_request","error_description":'
            '"the invalid_client_id parameter is unknown"}',
            '{"error":"invalid_request",'
            '"error_uri":"https://docs.example.com/errors#invalid_grant"}',
            '{"error":"invalid_request","error_description":'
            '"the invalid_grant parameter was malformed"}',
        ],
    )
    def test_a_mentioned_terminal_code_does_not_override_the_error_field(self, body: str) -> None:
        """`invalid_client` is a substring of `invalid_client_id`, so a raw scan
        matched the EXCLUDED code through an INCLUDED one and told the user to
        re-authenticate over a malformed request of ours."""
        assert is_terminal_grant_response(400, body) is False

    @pytest.mark.parametrize(
        "body",
        [
            "error=invalid_grant&error_description=dead",  # form-encoded
            "<html><body>error: invalid_grant</body></html>",  # unparseable
            '{"error":{"code":"invalid_grant"}}',  # wrapped envelope
        ],
    )
    def test_non_json_and_wrapped_bodies_still_classify(self, body: str) -> None:
        """Parsing must not silently downgrade a real dead grant to a retry loop
        that can never end, so the substring scan stays as the fallback."""
        assert is_terminal_grant_response(400, body) is True

    def test_the_live_kimi_body_is_terminal(self) -> None:
        """The exact response the defect was root-caused from."""
        body = (
            '{"error":"invalid_grant","error_description":'
            '"The provided authorization grant is invalid"}'
        )
        assert is_terminal_grant_response(400, body) is True

    #: The exact body the operator's own endpoint returned for a refresh token
    #: it had revoked, recorded when the connector crash-looped for ~9 hours on
    #: it (870 restarts, one identical sentence each). Prose in the `error`
    #: FIELD rather than an RFC 6749 code -- which every code-shaped rule reads
    #: as retryable, and retrying a revoked grant is exactly the loop.
    RADIENT_DEAD_GRANT = '{"error": "Token refresh failed: refresh token is expired or revoked"}'

    def test_the_live_radient_body_is_terminal(self) -> None:
        assert is_terminal_grant_response(401, self.RADIENT_DEAD_GRANT) is True

    @pytest.mark.parametrize(
        "error_field",
        [
            # The direction the incident's body uses, and the one the first
            # version handled.
            "Token refresh failed: refresh token is expired or revoked",
            # ...and the ordinary English paraphrase, which the first version
            # still read as RETRYABLE (review round 1, m1) — one wording away
            # from the same nine-hour crash loop.
            "Invalid refresh token",
            "Expired refresh token",
            "The refresh token was revoked",
            # Separators and the joined form: a provider's field can carry any
            # of the three, and the first version accepted only `_` and a
            # space.
            "refresh-token-expired",
            "refresh_token no longer valid",
            "refresh token expired",
        ],
    )
    def test_every_spelling_of_a_dead_refresh_token_is_terminal(self, error_field: str) -> None:
        """A dead grant is a dead grant whichever way the field spells it.

        Every case here is a 401 with prose in the `error` FIELD, which is how
        Radient states it; the point of the widening is that the RULE (a free
        text field that names a refresh token and calls it dead) does not depend
        on the word order or the punctuation the provider happened to choose.
        """
        body = json.dumps({"error": error_field})
        assert is_terminal_grant_response(401, body) is True

    @pytest.mark.parametrize(
        "error_field",
        [
            # The PLURAL, which is the shape a policy sentence takes: the grant
            # is fine, and the tokens are rotated. Neither half of the
            # verdict-first alternative was anchored to a word end, so this read
            # as a dead grant (review round 2, m4 — measured on the round-2 head).
            "the session expired; refresh tokens are rotated per use",
            "expired refresh tokens are pruned nightly",
        ],
    )
    def test_a_plural_refresh_token_is_not_the_dead_singular(self, error_field: str) -> None:
        """`\b` after `token`, on the verdict-first alternative only.

        The FIRST alternative deliberately has no boundary there —
        `refresh[-_ ]?token` has to reach the joined camel spelling, which has no
        boundary after `token` — but the second one matches both halves as WORDS,
        so nothing stopped it matching a longer word — and a false PERMANENT
        verdict is the expensive direction, as the class docstring below prices
        it: `CredentialInvalidError` deprioritises a LIVE account in `/usage`, the
        routing cascade and `model/configure.py` until the operator re-logs in.
        The singular form of the same sentence is asserted right beside it, so
        the boundary is pinned as a boundary rather than as a narrower rule.
        """
        body = json.dumps({"error": error_field})
        assert is_terminal_grant_response(401, body) is False
        singular = error_field.replace("tokens", "token")
        assert is_terminal_grant_response(401, json.dumps({"error": singular})) is True

    @pytest.mark.parametrize(
        "error_field",
        [
            "refresh token is not expired yet",
            "the refresh token isn't expired",
            # ...and the typographic apostrophe, which is what a UI copy-paste
            # or a smart-quoting client actually sends. The contraction has no
            # word boundary before its `n`, which is why the guard keys on the
            # apostrophe rather than on `\\bn't\\b`.
            "the refresh token isn\u2019t expired",
            "refresh token was not revoked",
        ],
    )
    def test_a_grant_being_described_as_still_good_is_not_a_verdict(self, error_field: str) -> None:
        """The mirror case the widening has to keep out: a NEGATED verdict.

        "... refresh token is not expired yet" describes a working grant, and a
        rule that matched the verdict word wherever it found it would deprioritise
        a live account in `/usage`, the routing cascade and `model/configure.py`
        until the operator re-logged in — the expense the narrowness of this
        pattern exists to avoid, arriving from the other direction.
        """
        body = json.dumps({"error": error_field})
        assert is_terminal_grant_response(401, body) is False

    def test_a_joined_camel_case_field_is_read_as_an_unknown_code_not_as_prose(self) -> None:
        """The one spelling this widening deliberately does NOT reach, pinned.

        `{"error": "RefreshTokenExpired"}` is a joined verdict, and the field
        parser lowercases the value it returns (`_oauth_error_code` — RFC 6749
        codes are lowercase), so by the time a rule reads it, `refreshtokenexpired`
        is shape-identical to a machine code. The accepted rule for those is that
        an UNRECOGNISED code stays retryable: a code we do not know is one we
        cannot judge, and treating every long lowercase token as a verdict is how
        a provider's `ratelimited` becomes a dead account in `/usage`.

        The joined form IS matched where there is no parseable field at all — the
        fallback scan over the whole body — so this is a recorded boundary rather
        than an untested gap, and both halves are asserted.
        """
        joined = json.dumps({"error": "RefreshTokenExpired"})
        assert is_terminal_grant_response(401, joined) is False
        assert is_terminal_grant_response(401, "token endpoint said: RefreshTokenExpired") is True

    @pytest.mark.parametrize(
        "body",
        [
            # The verdict is a CODE: whatever its prose says, the code decides,
            # so `invalid_request` (our bug) is not read as a dead token just
            # because its description mentions one.
            '{"error":"invalid_request","error_description":"refresh token is invalid"}',
            '{"error":"invalid_scope","error_description":"the refresh token was revoked"}',
            # A code we do not know stays retryable, as before.
            '{"error":"ratelimited"}',
            # Prose that says nothing about the refresh token is not a verdict.
            '{"error": "something went wrong"}',
            # A 200-shaped or empty body has no verdict to read.
            "",
        ],
    )
    def test_prose_is_only_a_verdict_when_it_names_a_dead_refresh_token(self, body: str) -> None:
        """The widening is narrow on purpose, and this is the narrowness.

        A false "permanent" verdict is expensive: `CredentialInvalidError`
        deprioritises a LIVE account in `/usage`, the routing cascade and
        `model/configure/` until the operator re-logs-in, so only a body that
        names a refresh token AND calls it dead may produce one -- and a body
        that names a code at all keeps that code's meaning.
        """
        assert is_terminal_grant_response(400, body) is False

    @pytest.mark.parametrize("status", [429, 500, 502, 503])
    def test_a_dead_refresh_token_in_prose_is_not_read_on_a_provider_fault(
        self, status: int
    ) -> None:
        """The 4xx gate holds for prose exactly as it does for codes: a 5xx is
        the provider being unwell, and its body is not a verdict about anyone's
        grant."""
        assert is_terminal_grant_response(status, self.RADIENT_DEAD_GRANT) is False

    async def test_radient_refresh_raises_the_terminal_type(self) -> None:
        """The provider path end to end, against the real incident body: the
        refusal has to reach the store as `InvalidGrantError`, because that is
        what becomes `CredentialInvalidError` and what stops the retrying."""

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text=self.RADIENT_DEAD_GRANT)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(InvalidGrantError) as caught:
                await refresh_radient_token({"refresh": "revoked"}, http_client=client)
        # The wording a user greps for is unchanged: classification does not
        # restyle anyone's error string.
        assert "Radient refresh failed: HTTP 401" in str(caught.value)

    @pytest.mark.parametrize(
        "status, body",
        [
            (500, '{"error":"internal_error"}'),
            (502, "<html>bad gateway</html>"),
            (503, "temporarily unavailable"),
            (429, '{"error":"rate_limited"}'),
        ],
    )
    def test_server_side_failures_stay_transient(self, status: int, body: str) -> None:
        """A 5xx/429 is the provider being unwell; the grant is not implicated."""
        assert is_terminal_grant_response(status, body) is False

    def test_a_5xx_carrying_the_word_invalid_grant_is_still_transient(self) -> None:
        """Status gates which bodies are read at all.

        A 500 whose stack trace happens to mention the code must not retire a
        live credential — the verdict only means something on a 4xx.
        """
        assert is_terminal_grant_response(500, '{"error":"invalid_grant"}') is False

    @pytest.mark.parametrize(
        "body",
        ['{"error":"invalid_request"}', '{"error":"invalid_scope"}', "", "Bad Request"],
    )
    def test_other_4xx_bodies_are_not_dead_grants(self, body: str) -> None:
        """`invalid_request` is our bug, not the user's login: it must not be
        turned into "your sign-in expired"."""
        assert is_terminal_grant_response(400, body) is False

    def test_the_raiser_picks_the_error_class(self) -> None:
        with pytest.raises(InvalidGrantError) as terminal:
            raise_for_refresh_failure("Kimi", 400, '{"error":"invalid_grant"}')
        # The message shape is unchanged: it is what a user searches for.
        assert "Kimi refresh failed (400)" in str(terminal.value)

        with pytest.raises(LoginError) as transient:
            raise_for_refresh_failure("Kimi", 503, "unavailable")
        assert not isinstance(transient.value, InvalidGrantError)

    def test_invalid_grant_error_is_still_a_login_error(self) -> None:
        """Every existing `except LoginError` handler must keep working."""
        assert issubclass(InvalidGrantError, LoginError)

    async def test_kimi_refresh_raises_the_terminal_type(self) -> None:
        """The provider path end to end, against the real 400 body."""

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                json={
                    "error": "invalid_grant",
                    "error_description": "The provided authorization grant is invalid",
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(InvalidGrantError):
                await refresh_kimi_token({"refresh": "dead"}, http_client=client)

    async def test_kimi_refresh_keeps_a_5xx_transient(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="upstream unavailable")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(LoginError) as caught:
                await refresh_kimi_token({"refresh": "r"}, http_client=client)
            assert not isinstance(caught.value, InvalidGrantError)

    async def test_a_network_error_is_never_a_dead_grant(self) -> None:
        """A dropped connection never reaches the classifier at all: there is
        no response to read a verdict out of."""

        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ConnectError):
                await refresh_kimi_token({"refresh": "r"}, http_client=client)

    @pytest.mark.parametrize(
        "module_name, refresh_fn",
        [
            ("openai", "refresh_openai_token"),
            ("anthropic", "refresh_anthropic_token"),
            ("xai", "refresh_xai_token"),
        ],
    )
    async def test_every_provider_classifies_the_same_way(
        self, module_name: str, refresh_fn: str
    ) -> None:
        """A dead grant is a property of OAuth2, not of one vendor.

        kimi is covered above; this pins that the others were converted too,
        so the panel's re-login note is reachable for every OAuth provider
        rather than only the one the defect was reported against.
        """
        import importlib

        module = importlib.import_module(f"local_operator.providers.oauth.{module_name}")
        fn = getattr(module, refresh_fn)

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": "invalid_grant"})

        creds = {"refresh": "dead", "token_endpoint": "https://accounts.x.ai/oauth2/token"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(InvalidGrantError):
                await fn(creds, http_client=client)


# ---------------------------------------------------------------------------
# Registry wiring: login thunks resolve to real flows lazily
# ---------------------------------------------------------------------------


async def test_registry_login_thunks_import_lazily() -> None:
    from local_operator.providers.registry import get_provider_definition

    for provider_id in ("openai", "anthropic", "kimi", "xai-oauth"):
        definition = get_provider_definition(provider_id)
        assert definition is not None and definition.login is not None


# ---------------------------------------------------------------------------
# PR-26 fidelity pins
# ---------------------------------------------------------------------------


async def test_anthropic_authorize_uses_claude_ai_host() -> None:
    """The authorize URL must be claude.ai (issues inference scopes), never
    platform.claude.com (issues console tokens without user:inference)."""
    from local_operator.providers.oauth.anthropic import AnthropicOAuthFlow

    flow = AnthropicOAuthFlow(LoginCallbacks(), open_browser=lambda url: None)
    url = await flow.generate_auth_url("state-1", "http://localhost:54545/callback")
    assert url.startswith("https://claude.ai/oauth/authorize")
    assert "user%3Ainference" in url  # scope list is url-encoded


async def test_openai_redirect_uri_pinned_to_1455() -> None:
    """OpenAI allowlists the literal http://localhost:1455/auth/callback;
    no port fallback, no 127.0.0.1 rewrite."""
    from local_operator.providers.oauth.openai import REDIRECT_URI, OpenAIOAuthFlow

    flow = OpenAIOAuthFlow(LoginCallbacks(), open_browser=lambda url: None)
    assert REDIRECT_URI == "http://localhost:1455/auth/callback"
    assert flow.redirect_uri() == REDIRECT_URI
    url = await flow.generate_auth_url("state-1", flow.redirect_uri())
    assert "localhost%3A1455%2Fauth%2Fcallback" in url


async def test_callback_server_rejects_state_mismatch() -> None:
    """PR-13: a code returned with the wrong state fails the login."""
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks())

    async def drive() -> None:
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={"code": "stolen-code", "state": "attacker-state"},
            )
        with pytest.raises(LoginError, match="state mismatch"):
            await task

    await asyncio.wait_for(drive(), timeout=10)


async def test_openai_exchange_omits_state() -> None:
    """OpenAI's token endpoint rejects unknown parameters outright (400
    ``invalid_request_error`` / ``unknown_parameter: state``), so the browser
    exchange must NOT send ``state``. The device-code flow never did. CSRF
    protection is unaffected: state is verified at the callback, before the code
    is trusted (:func:`test_callback_server_rejects_state_mismatch`)."""
    from local_operator.providers.oauth.openai import (
        REDIRECT_URI,
        TOKEN_URL,
        OpenAIOAuthFlow,
    )

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = dict(urllib.parse.parse_qsl(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "access_token": "a",
                "refresh_token": "r",
                "expires_in": 3600,
                "id_token": _jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_account_id": "acct-1",
                            "chatgpt_plan_type": "pro",
                        },
                        "https://api.openai.com/profile": {"email": "u@example.com"},
                    }
                ),
            },
        )

    transport = httpx.MockTransport(handler)
    flow = OpenAIOAuthFlow(
        LoginCallbacks(),
        open_browser=lambda url: None,
        http_client=httpx.AsyncClient(transport=transport),
    )
    # Drive the real pair so the PKCE verifier exists, as it does in the flow.
    await flow.generate_auth_url("state-xyz", REDIRECT_URI)
    result = await flow.exchange_token("code-1", "state-xyz", REDIRECT_URI)
    assert "state" not in captured["body"]
    assert captured["body"]["code_verifier"]
    assert captured["url"] == TOKEN_URL
    assert result["org_id"] == "acct-1"


async def test_callback_pages_are_the_shared_branded_document() -> None:
    """The browser lands on the same Local Operator page the MCP flow serves.

    Not a styling snapshot — what is pinned is that the listener's outcomes
    answer with the shared ``callback_page`` document (identity mark + outcome
    heading) and that the provider's display name rides in its labelled trough
    on real outcomes only. This test covers success, state mismatch, code-less
    redirect, and the favicon 404; the provider-denial trough is pinned in
    ``test_provider_denial_lands_in_the_data_trough`` and the ``/launch``
    no-pending 404 in
    ``test_launch_with_no_pending_login_serves_the_branded_404``. A regression
    to the old bare ``<h1>Login complete</h1>`` bodies passes every
    flow-mechanics test in this file, which is exactly why these assertions
    exist.
    """
    pages: dict[str, httpx.Response] = {}

    async def drive_success() -> None:
        # Any settled outcome stops the server, so the mismatch (which settles
        # the error future and fails run()) gets its own flow below.
        flow = _EchoFlow(
            CallbackFlowOptions(preferred_port=0, provider_label="Anthropic"),
            LoginCallbacks(),
        )
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        base = f"http://127.0.0.1:{flow.bound_port}"
        async with httpx.AsyncClient() as client:
            # A speculative browser fetch is not an outcome and must not be.
            pages["favicon"] = await client.get(f"{base}/favicon.ico")
            # /launch after run() has generated the auth URL redirects; the
            # no-pending branch needs a flow that has not generated one, which
            # drive_no_pending below covers.
            # The real redirect completes the flow.
            pages["success"] = await client.get(
                f"{base}/callback",
                params={"code": "c", "state": flow.generated["state"]},
            )
        await task

    async def drive_mismatch() -> None:
        flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks())
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            # A forged/stale redirect: wrong state alongside a real-looking code.
            pages["mismatch"] = await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={"code": "c", "state": "not-the-state"},
            )
        with pytest.raises(LoginError, match="state mismatch"):
            await task

    async def drive_no_code() -> None:
        flow = _EchoFlow(
            CallbackFlowOptions(preferred_port=0, provider_label="Anthropic"),
            LoginCallbacks(),
        )
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            pages["no_code"] = await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback", params={}
            )
        with pytest.raises(LoginError, match="neither a code nor an error"):
            await task

    await asyncio.wait_for(drive_success(), timeout=10)
    await asyncio.wait_for(drive_mismatch(), timeout=10)
    await asyncio.wait_for(drive_no_code(), timeout=10)

    success = pages["success"].text
    # "Authorization complete", not "Signed in": served on code receipt,
    # before the token exchange (D1, PR #177 design round 1).
    assert "<h1>Authorization complete</h1>" in success
    assert 'class="mark"' in success  # the shared branded document, not bare HTML
    assert 'class="label">Provider<' in success
    assert 'class="trough">Anthropic<' in success
    assert "close this tab" in success

    mismatch = pages["mismatch"].text
    assert "<h1>Sign-in failed</h1>" in mismatch
    assert 'class="mark"' in mismatch

    no_code = pages["no_code"].text
    assert "<h1>No authorization code</h1>" in no_code
    assert 'class="mark"' in no_code

    favicon = pages["favicon"]
    assert favicon.status_code == 404
    assert "<h1>Nothing here</h1>" in favicon.text
    # A non-event carries no provider trough: a speculative fetch given the
    # outcome grammar would read as if something happened with that provider
    # (F2/D2, PR #177 round 1).
    assert 'class="label">Provider<' not in favicon.text


async def test_launch_with_no_pending_login_serves_the_branded_404() -> None:
    """/launch before an auth URL exists is a dead end, and it must say so in
    the same branded document as every other page — without the provider
    trough, because nothing happened with the provider (F1/F2, PR #177).

    The window where the server is up but no auth URL is pending cannot be
    reached through run() (it generates the URL immediately after binding), so
    the server is started directly, the way run() starts it.
    """
    flow = _EchoFlow(
        CallbackFlowOptions(preferred_port=0, provider_label="Anthropic"), LoginCallbacks()
    )
    await flow._start_server()
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{flow.bound_port}/launch")
        assert response.status_code == 404
        assert "<h1>No login in progress</h1>" in response.text
        assert 'class="mark"' in response.text
        assert 'class="label">Provider<' not in response.text
    finally:
        await flow._stop_server()


async def test_provider_denial_lands_in_the_data_trough() -> None:
    """`error_description` is the provider's text: labelled trough, escaped,
    never spliced into the sentence spoken in Local Operator's voice."""
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0), LoginCallbacks())

    async def drive() -> httpx.Response:
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={
                    "error": "access_denied",
                    "error_description": "<b>User denied</b>",
                },
            )
        with pytest.raises(LoginError, match="access_denied"):
            await task
        return response

    response = await asyncio.wait_for(drive(), timeout=10)
    page = response.text
    assert 'class="label">Provider response<' in page
    assert "&lt;b&gt;User denied&lt;/b&gt;" in page  # escaped, not injected
    assert "<b>User denied</b>" not in page


async def test_callback_missing_code_fails_promptly() -> None:
    """PR-14: a redirect carrying neither code nor error fails the login
    immediately — no 300 s hang."""
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, timeout_seconds=120), LoginCallbacks())

    async def drive() -> None:
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and flow.generated:
                break
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            await client.get(f"http://127.0.0.1:{flow.bound_port}/callback", params={})
        with pytest.raises(LoginError, match="neither a code nor an error"):
            await task

    await asyncio.wait_for(drive(), timeout=10)


def test_openai_credentials_apply_five_minute_skew() -> None:
    """PR-08: minted expiry is expires_in minus the 5-minute skew."""
    import time

    from local_operator.providers.oauth.openai import (
        EXPIRY_SKEW_MS,
        _credentials_from_token,
    )

    now = int(time.time() * 1000)
    creds = _credentials_from_token(
        {
            "access_token": "a",
            "refresh_token": "r",
            "expires_in": 3600,
            "id_token": _jwt(
                {
                    "https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"},
                }
            ),
        }
    )
    assert creds["expires"] <= now + 3600 * 1000 - EXPIRY_SKEW_MS + 5000
    assert creds["org_id"] == "acct-1"


def test_openai_login_fails_hard_without_identity() -> None:
    """PR-08: no id_token ⇒ no account id ⇒ login fails, no stored row."""
    from local_operator.providers.oauth.openai import _credentials_from_token

    with pytest.raises(LoginError, match="id_token"):
        _credentials_from_token({"access_token": "a", "refresh_token": "r", "expires_in": 3600})


def test_kimi_device_id_created_0600(tmp_path: Any) -> None:
    """PR-11: the persisted device id file is 0600 and stable."""
    import os
    import stat

    from local_operator.providers.oauth.kimi import get_or_create_device_id

    first = get_or_create_device_id(tmp_path)
    second = get_or_create_device_id(tmp_path)
    assert first == second
    mode = stat.S_IMODE(os.stat(tmp_path / "kimi-device-id").st_mode)
    assert mode == 0o600


def test_kimi_common_headers_carry_device_identity() -> None:
    """PR-26: the X-Msh-* fingerprint headers are complete."""
    from local_operator.providers.oauth.kimi import kimi_common_headers

    headers = kimi_common_headers(device_id="dev-id-1")
    for name in (
        "User-Agent",
        "X-Msh-Platform",
        "X-Msh-Version",
        "X-Msh-Device-Name",
        "X-Msh-Device-Model",
        "X-Msh-Os-Version",
        "X-Msh-Device-Id",
    ):
        assert name in headers, name
    assert headers["X-Msh-Device-Id"] == "dev-id-1"
    assert headers["X-Msh-Platform"] == "kimi_cli"


async def test_kimi_slow_down_updates_poller_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR-10: a slow_down payload with a larger interval raises the poller's
    interval via the mutable holder."""
    from local_operator.providers.oauth.kimi import (
        DEVICE_AUTHORIZATION_PATH,
        TOKEN_PATH,
        login_kimi,
    )

    polls: list[float] = []
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == DEVICE_AUTHORIZATION_PATH:
            return httpx.Response(
                200,
                json={
                    "device_code": "dc-1",
                    "user_code": "ABCD",
                    "verification_uri": "https://auth.kimi.com/verify",
                    "interval": 1,
                    "expires_in": 120,
                },
            )
        assert request.url.path == TOKEN_PATH
        polls.append(asyncio.get_running_loop().time())
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(400, json={"error": "slow_down", "interval": 2})
        return httpx.Response(
            200, json={"access_token": "a", "refresh_token": "r", "expires_in": 3600}
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", "/tmp/kimi-test-config")
    creds = await login_kimi(
        LoginCallbacks(),
        http_client=httpx.AsyncClient(transport=transport),
        config_dir=None,
    )
    assert creds["access"] == "a"
    assert len(polls) == 2
    # slow_down bumped the interval from 1s to the provider's 2s.
    assert polls[1] - polls[0] >= 1.9


# ---------------------------------------------------------------------------
# Kimi host split: kimi.ai is the default login; kimi.com is the WeChat entry.
# ---------------------------------------------------------------------------


def _clear_kimi_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ambient overrides would silently redirect every host assertion below."""
    for name in ("KIMI_CODE_OAUTH_HOST", "KIMI_OAUTH_HOST"):
        monkeypatch.delenv(name, raising=False)


async def test_kimi_login_defaults_to_kimi_ai_and_records_the_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """The unqualified sign-in is the Western one, and the row remembers it."""
    from local_operator.providers.oauth.kimi import (
        AUTH_HOST_KEY,
        DEFAULT_AUTH_HOST,
        DEVICE_AUTHORIZATION_PATH,
        TOKEN_PATH,
        login_kimi,
    )

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []
    fingerprint_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        fingerprint_headers.append(request.headers.get("X-Msh-Device-Id", ""))
        if request.url.path == DEVICE_AUTHORIZATION_PATH:
            return httpx.Response(
                200,
                json={
                    "device_code": "dc-1",
                    "user_code": "NGV7-PX0G",
                    "verification_uri": "https://www.kimi.ai/code/authorize_device",
                    "interval": 1,
                    "expires_in": 120,
                },
            )
        assert request.url.path == TOKEN_PATH
        return httpx.Response(
            200, json={"access_token": "a", "refresh_token": "r", "expires_in": 3600}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        creds = await login_kimi(LoginCallbacks(), http_client=client, config_dir=tmp_path)

    assert DEFAULT_AUTH_HOST == "https://auth.kimi.ai"
    assert creds[AUTH_HOST_KEY] == DEFAULT_AUTH_HOST
    assert urls == [
        f"{DEFAULT_AUTH_HOST}{DEVICE_AUTHORIZATION_PATH}",
        f"{DEFAULT_AUTH_HOST}{TOKEN_PATH}",
    ]
    # Both the start and the poll carry the fingerprint: it is a trap, not a
    # detail of the first request only.
    assert all(fingerprint_headers), fingerprint_headers


async def test_kimi_wechat_login_posts_to_kimi_com_and_records_the_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from local_operator.providers.oauth.kimi import (
        AUTH_HOST_KEY,
        DEVICE_AUTHORIZATION_PATH,
        TOKEN_PATH,
        WECHAT_AUTH_HOST,
        login_kimi_wechat,
    )

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.path == DEVICE_AUTHORIZATION_PATH:
            return httpx.Response(
                200,
                json={
                    "device_code": "dc-cn",
                    "user_code": "CN-1234",
                    "verification_uri": "https://www.kimi.com/code/authorize_device",
                    "verification_uri_complete": (
                        "https://www.kimi.com/code/authorize_device?user_code=CN-1234"
                    ),
                    "interval": 1,
                    "expires_in": 120,
                },
            )
        assert request.url.path == TOKEN_PATH
        return httpx.Response(
            200, json={"access_token": "cn", "refresh_token": "cn-r", "expires_in": 3600}
        )

    async def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen_urls.append(url)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        creds = await login_kimi_wechat(
            LoginCallbacks(on_auth_url=on_auth_url),
            http_client=client,
            config_dir=tmp_path,
        )

    assert WECHAT_AUTH_HOST == "https://auth.kimi.com"
    assert creds[AUTH_HOST_KEY] == WECHAT_AUTH_HOST
    assert urls == [
        f"{WECHAT_AUTH_HOST}{DEVICE_AUTHORIZATION_PATH}",
        f"{WECHAT_AUTH_HOST}{TOKEN_PATH}",
    ]
    # The user-facing site comes from the mocked response, not from a hardcoded
    # rewrite of the OAuth host.
    assert seen_urls == ["https://www.kimi.com/code/authorize_device?user_code=CN-1234"]


def test_kimi_wechat_is_a_login_flavour_of_one_kimi_credential_slot() -> None:
    """Two entries, one row: both store under ``kimi`` and kimi owns refresh."""
    from local_operator.providers import login_catalog as catalog
    from local_operator.providers.registry import (
        PROVIDER_REGISTRY,
        get_provider_definition,
    )

    base = get_provider_definition("kimi")
    wechat = get_provider_definition("kimi-wechat")
    assert base is not None and wechat is not None
    assert wechat.store_credentials_as == "kimi"
    assert base.name != wechat.name
    assert catalog.picker_label("kimi") != catalog.picker_label("kimi-wechat")
    assert catalog.picker_label("kimi-wechat") == "Kimi WeChat"
    # ONE refresh path: the base definition, which _refresh_fn resolves from
    # the STORAGE id. A flavour refresh would be a second, drifting fork of the
    # host-recording and one-host refresh semantics.
    assert wechat.refresh_token is None
    owners = [
        definition.id
        for definition in PROVIDER_REGISTRY
        if definition.refresh_token is not None
        and (definition.id == "kimi" or definition.store_credentials_as == "kimi")
    ]
    assert owners == ["kimi"]


@pytest.mark.parametrize(
    "recorded_host, env_host, expected",
    [
        # A recorded host outranks both the env override and today's default.
        ("https://auth.kimi.ai", "https://auth.kimi.com", "https://auth.kimi.ai"),
        ("https://auth.kimi.com", "https://auth.kimi.ai", "https://auth.kimi.com"),
        # No recorded host + no env retains the historical .com default.
        (None, None, "https://auth.kimi.com"),
        # A hostless explicit override can select .ai and is persisted on success.
        (None, "https://auth.kimi.ai", "https://auth.kimi.ai"),
    ],
)
async def test_kimi_refresh_uses_the_recorded_host_then_env_then_legacy(
    monkeypatch: pytest.MonkeyPatch,
    recorded_host: str | None,
    env_host: str | None,
    expected: str,
) -> None:
    from local_operator.providers.oauth.kimi import AUTH_HOST_KEY, TOKEN_PATH

    _clear_kimi_host_env(monkeypatch)
    if env_host is not None:
        monkeypatch.setenv("KIMI_OAUTH_HOST", env_host)
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            200, json={"access_token": "new", "refresh_token": "r2", "expires_in": 3600}
        )

    creds: dict[str, Any] = {"refresh": "r", "access": "old", "type": "oauth"}
    if recorded_host is not None:
        creds[AUTH_HOST_KEY] = recorded_host
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        merged = await refresh_kimi_token(creds, http_client=client)

    assert urls == [f"{expected}{TOKEN_PATH}"]
    assert merged[AUTH_HOST_KEY] == expected


async def test_a_hostless_kimi_row_never_discovers_a_sibling_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal refusal cannot send the grant to a second guessed IdP."""
    from local_operator.providers.oauth.kimi import LEGACY_AUTH_HOST, TOKEN_PATH

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        assert request.url.host == "auth.kimi.com"
        return httpx.Response(400, json={"error": "invalid_grant"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(InvalidGrantError):
            await refresh_kimi_token({"refresh": "r"}, http_client=client)

    assert urls == [f"{LEGACY_AUTH_HOST}{TOKEN_PATH}"]


@pytest.mark.parametrize("status", [500, 429])
async def test_a_transient_failure_never_probes_the_sibling_host(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """5xx/429 is the provider's minute, not a verdict that the grant moved."""
    from local_operator.providers.oauth.kimi import LEGACY_AUTH_HOST, TOKEN_PATH

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(status, text="upstream unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LoginError) as caught:
            await refresh_kimi_token({"refresh": "r"}, http_client=client)

    assert not isinstance(caught.value, InvalidGrantError)
    assert urls == [f"{LEGACY_AUTH_HOST}{TOKEN_PATH}"]


async def test_a_recorded_host_is_never_repointed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded .com grant stays .com even when the token is rejected."""
    from local_operator.providers.oauth.kimi import (
        AUTH_HOST_KEY,
        TOKEN_PATH,
        WECHAT_AUTH_HOST,
    )

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(400, json={"error": "invalid_grant"})

    creds = {"refresh": "dead", "type": "oauth", AUTH_HOST_KEY: WECHAT_AUTH_HOST}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(InvalidGrantError):
            await refresh_kimi_token(creds, http_client=client)

    assert urls == [f"{WECHAT_AUTH_HOST}{TOKEN_PATH}"]


async def test_a_tampered_auth_host_is_never_contacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allowlist, not URL validation: a payload cannot exfiltrate its token."""
    from local_operator.providers.oauth.kimi import (
        AUTH_HOST_KEY,
        LEGACY_AUTH_HOST,
        TOKEN_PATH,
    )

    _clear_kimi_host_env(monkeypatch)
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(
            200, json={"access_token": "a", "refresh_token": "r2", "expires_in": 3600}
        )

    creds = {"refresh": "secret", "type": "oauth", AUTH_HOST_KEY: "https://evil.example"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        merged = await refresh_kimi_token(creds, http_client=client)

    assert urls == [f"{LEGACY_AUTH_HOST}{TOKEN_PATH}"]
    assert merged[AUTH_HOST_KEY] == LEGACY_AUTH_HOST


@pytest.mark.parametrize("env_host", [None, "https://auth.kimi.ai"])
async def test_a_tampered_auth_host_uses_the_override_or_legacy_host(
    monkeypatch: pytest.MonkeyPatch, env_host: str | None
) -> None:
    from local_operator.providers.oauth.kimi import AUTH_HOST_KEY, TOKEN_PATH

    _clear_kimi_host_env(monkeypatch)
    if env_host is not None:
        monkeypatch.setenv("KIMI_CODE_OAUTH_HOST", env_host)
    expected = env_host or "https://auth.kimi.com"
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json={"access_token": "a", "expires_in": 3600})

    creds = {"refresh": "r", AUTH_HOST_KEY: "https://evil.example"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        merged = await refresh_kimi_token(creds, http_client=client)
    assert urls == [f"{expected}{TOKEN_PATH}"]
    assert merged[AUTH_HOST_KEY] == expected


@pytest.mark.parametrize(
    ("status", "body", "terminal"),
    [(400, '{"error":"invalid_grant"}', True), (503, "upstream unavailable", False)],
)
async def test_kimi_store_preserves_one_host_grant_classification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, status: int, body: str, terminal: bool
) -> None:
    """Through AuthStore, no sibling result can misattribute or create a tombstone."""
    from local_operator.providers.auth_store import (
        AuthStore,
        AuthStoreError,
        CredentialInvalidError,
    )
    from local_operator.providers.oauth.kimi import LEGACY_AUTH_HOST, TOKEN_PATH

    _clear_kimi_host_env(monkeypatch)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.url.host == "auth.kimi.com"
        return httpx.Response(status, text=body)

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(transport=transport),
    )
    store = AuthStore(tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "kimi", {"refresh": "synthetic-r", "access": "stale", "expires": 0}
        )
        with pytest.raises(AuthStoreError) as caught:
            await store.ensure_oauth_fresh_or_raise(row.id)
        assert isinstance(caught.value, CredentialInvalidError) is terminal
        if not terminal:
            assert isinstance(caught.value.__cause__, LoginError)
        assert calls == [f"{LEGACY_AUTH_HOST}{TOKEN_PATH}"]
        assert store.grant_is_dead(row.id) is terminal
        stored = store.get_credential(row.id)
        assert stored is not None
        assert (stored.data.get("grant_dead_at") is not None) is terminal
    finally:
        store.close()


async def test_kimi_refresh_keeps_the_old_refresh_token_when_response_omits_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trap preserved explicitly for kimi: rotation is not guaranteed."""
    from local_operator.providers.oauth.kimi import AUTH_HOST_KEY, DEFAULT_AUTH_HOST

    _clear_kimi_host_env(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "new", "expires_in": 3600})

    creds = {
        "refresh": "old-refresh",
        "type": "oauth",
        AUTH_HOST_KEY: DEFAULT_AUTH_HOST,
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        merged = await refresh_kimi_token(creds, http_client=client)

    assert merged["refresh"] == "old-refresh"
    assert merged["access"] == "new"
    assert merged[AUTH_HOST_KEY] == DEFAULT_AUTH_HOST


def test_xai_refresh_keeps_old_refresh_token_when_response_omits_one() -> None:
    """PR-09: xai refresh falls back to the stored refresh token."""
    import time

    from local_operator.providers.oauth.xai import _credentials_from_token

    creds = _credentials_from_token(
        {"access_token": "new-access", "expires_in": 3600},
        "https://auth.x.ai/oauth2/token",
        old_refresh="old-refresh",
    )
    assert creds["refresh"] == "old-refresh"
    assert creds["expires"] < int(time.time() * 1000) + 3600_000


async def test_paste_prompt_gated_to_providers_that_accept_one() -> None:
    """PR-02: the CLI attaches the paste prompt to providers that ACCEPT one,
    and to no others, and it is async (loop-friendly).

    Three cases, because there are three and reading them as two is the defect:
    a provider whose login IS the paste (``alibaba``), Anthropic's optional
    fallback beside its loopback flow, and a loopback-only provider where a
    prompt would race the HTTP callback and block the terminal.
    """
    from local_operator.providers.auth_cli import _callbacks_interactive
    from local_operator.providers.registry import get_provider_definition

    anthropic_def = get_provider_definition("anthropic")
    assert anthropic_def is not None and anthropic_def.paste_code_flow
    paste_callbacks = _callbacks_interactive(anthropic_def)
    assert paste_callbacks.on_manual_code_input is not None
    assert asyncio.iscoroutinefunction(paste_callbacks.on_manual_code_input)

    # The regression this file previously asserted the wrong way round: a
    # paste-a-key provider has no loopback path at all, so a host that attaches
    # no prompt makes its login fail every single time.
    alibaba_def = get_provider_definition("alibaba")
    assert alibaba_def is not None and alibaba_def.paste_prompt_required
    key_callbacks = _callbacks_interactive(alibaba_def)
    assert key_callbacks.on_manual_code_input is not None
    assert asyncio.iscoroutinefunction(key_callbacks.on_manual_code_input)

    openai_def = get_provider_definition("openai")
    assert openai_def is not None and not openai_def.accepts_paste_prompt
    assert _callbacks_interactive(openai_def).on_manual_code_input is None


async def test_every_paste_key_provider_can_actually_be_logged_into(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The class-level regression: `/login <provider>` must never be a flow
    that can only fail.

    Enumerates every provider offering an interactive login and drives each
    one's registered login callable with the CLI's own callbacks, rather than
    checking the two the bug report happened to name. The reported failure
    ("QwenCloud Token Plan login requires an interactive key prompt") was one
    of EIGHT providers in this state, and a test naming providers individually
    is exactly what let the other seven ship.

    Only the paste-a-key providers are driven to completion here: they are the
    ones whose whole login is local. A loopback/device provider is asserted to
    be offered no prompt, which is the other half of the contract.
    """
    from local_operator.providers import key_check
    from local_operator.providers.auth_cli import _callbacks_interactive
    from local_operator.providers.registry import PROVIDER_REGISTRY

    # Stub the live key probe so synthetic keys do not hit real provider APIs.
    async def _accept_key(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.KeyCheck(True, None)

    monkeypatch.setattr(key_check, "check_api_key", _accept_key)

    drivable = [
        p
        for p in PROVIDER_REGISTRY
        # The QwenCloud Token Plan requires a paste too, but continues into a
        # device flow that would reach the network; it is driven with a mock
        # transport in ``test_qwencloud_token_plan_login_captures_key_and_device_grant``.
        if p.login is not None and p.paste_prompt_required and p.id != "alibaba-token-plan-oauth"
        # Reads a service-account JSON key and mints a token over the network;
        # driven end to end in ``test_vertex_oauth`` with a mock transport.
        and p.id != "google-vertex-sa"
    ]
    # A non-zero control: if the filter ever matches nothing (a renamed field, a
    # registry refactor) the loop below would pass by doing nothing at all.
    assert len(drivable) >= 8, [p.id for p in drivable]

    for definition in drivable:
        callbacks = _callbacks_interactive(definition)
        assert callbacks.on_manual_code_input is not None, definition.id
        # Substitute the terminal read; everything else is the shipped path,
        # including the registry's own login callable.
        callbacks.on_manual_code_input = lambda: "sk-pasted-key"
        login = definition.login
        assert login is not None, definition.id
        assert await login(callbacks) == "sk-pasted-key", definition.id


def test_cli_hides_an_api_key_and_echoes_an_oauth_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 1 F2: an API key must not be echoed into the terminal scrollback.

    The credential prompt and the web-search CLI already read this same class of
    value through ``getpass``; the login prompt used ``input()``, and making the
    paste-a-key providers work is what made that path reachable for nine real
    provider keys.

    The OAuth code branch deliberately stays echoed: it is single-use, expires
    in minutes, and is a long opaque string the user needs to read back to check
    the paste landed whole. Asserting BOTH is what makes this a discriminating
    test rather than one that would pass on a blanket change either way.
    """
    import getpass as getpass_mod

    from local_operator.providers.auth_cli import _callbacks_interactive
    from local_operator.providers.registry import get_provider_definition

    used: list[str] = []
    # An interactive terminal: the getpass branch is the TTY branch. A PIPED
    # key (no tty) reads the line directly instead — first-run Q10, pinned in
    # ``test_a_piped_key_is_read_without_getpass_noise`` below.
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass_mod, "getpass", lambda *a, **k: used.append("getpass") or "sk-x")
    monkeypatch.setattr("builtins.input", lambda *a, **k: used.append("input") or "code#state")

    key_def = get_provider_definition("alibaba")
    assert key_def is not None
    prompt = _callbacks_interactive(key_def).on_manual_code_input
    assert prompt is not None
    assert asyncio.run(_maybe(prompt())) == "sk-x"
    assert used == ["getpass"], used

    used.clear()
    code_def = get_provider_definition("anthropic")
    assert code_def is not None
    prompt = _callbacks_interactive(code_def).on_manual_code_input
    assert prompt is not None
    assert asyncio.run(_maybe(prompt())) == "code#state"
    assert used == ["input"], used


async def _maybe(value: Any) -> Any:
    """Await ``value`` when it is awaitable; the prompts are coroutines."""
    if inspect.isawaitable(value):
        return await value
    return value


async def test_paste_key_login_treats_an_empty_paste_as_a_cancel() -> None:
    """An empty submit must not become a stored blank credential.

    A blank ``api_key`` row is worse than no row: it shadows a working
    environment key in the stream-time cascade, so every later request fails to
    authenticate with nothing on screen to explain why.
    """
    from local_operator.providers.oauth.callback_server import LoginCancelledError
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition("alibaba")
    assert definition is not None and definition.login is not None

    for pasted in ("", "   ", None):
        callbacks = LoginCallbacks(
            on_auth_url=lambda url, instructions=None: None,
            on_manual_code_input=lambda value=pasted: value,
        )
        with pytest.raises(LoginCancelledError):
            await definition.login(callbacks)


async def test_paste_key_login_reports_a_missing_prompt_without_opening_a_browser() -> None:
    """A host that provides no prompt is told which hook it is missing, and the
    user is not first sent to a dashboard to fetch a key that will be refused.

    The ordering is the assertion: before this, the URL was surfaced and only
    then did the flow discover it could not read anything.
    """
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition("alibaba")
    assert definition is not None and definition.login is not None

    urls: list[str] = []
    callbacks = LoginCallbacks(on_auth_url=lambda url, instructions=None: urls.append(url))
    with pytest.raises(ValueError, match="on_manual_code_input"):
        await definition.login(callbacks)
    assert urls == [], "the browser must not be opened for a login that cannot complete"


async def test_anthropic_login_via_browser_redirect_without_paste(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-02 end-to-end: an anthropic login completes from the simulated
    browser redirect alone, with NO paste callback attached."""
    from local_operator.providers.oauth.anthropic import AUTHORIZE_URL, TOKEN_URL

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == TOKEN_URL
        return httpx.Response(
            200,
            json={
                "access_token": "oauth-token",
                "refresh_token": "refresh-1",
                "expires_in": 3600,
                "account": {"uuid": "acct-1", "email_address": "user@example.com"},
                "organization": {"uuid": "org-1", "name": "Claude"},
            },
        )

    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    auth_urls: list[str] = []
    opened: list[str] = []

    # Port 54545 may be busy on CI; allow fallback via a subclass run.
    from local_operator.providers.oauth.anthropic import AnthropicOAuthFlow

    flow = AnthropicOAuthFlow(
        LoginCallbacks(on_auth_url=lambda url, instructions=None: auth_urls.append(url)),
        open_browser=opened.append,
        http_client=http,
    )
    flow.options.preferred_port = 0  # test-local port; redirect_uri carries it

    async def drive() -> Any:
        task = asyncio.create_task(flow.run())
        for _ in range(400):
            if flow.bound_port is not None and auth_urls:
                break
            await asyncio.sleep(0.01)
        state = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_urls[0]).query)["state"][0]
        async with httpx.AsyncClient() as browser:
            response = await browser.get(
                f"http://127.0.0.1:{flow.bound_port}/callback",
                params={"code": "auth-code", "state": state},
            )
        assert response.status_code == 200
        return await task

    creds = await asyncio.wait_for(drive(), timeout=15)
    assert creds["access"] == "oauth-token"
    assert creds["org_id"] == "org-1"
    assert auth_urls[0].startswith(AUTHORIZE_URL)
    await http.aclose()


# -- the loopback is the real path; no human types a code --------------------


@pytest.mark.asyncio
async def test_the_loopback_completes_a_login_with_no_manual_input() -> None:
    """The whole point of the callback server: authorize in the browser and the
    flow finishes on its own.

    Reported defect: `/login anthropic` printed a URL and then demanded a pasted
    code. Anthropic IS a loopback provider — it redirects to
    `http://localhost:54545/callback` — so a code prompt should never be the
    path. This drives the real flow with a stubbed token endpoint and supplies
    NO manual-input callback at all.
    """
    from local_operator.providers.oauth.anthropic import login_anthropic
    from local_operator.providers.oauth.callback_server import LoginCallbacks

    seen: dict[str, str] = {}
    progress: list[str] = []

    def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen["url"] = url

    async def browser() -> int:
        for _ in range(200):
            if "url" in seen:
                break
            await asyncio.sleep(0.02)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(seen["url"]).query)
        # The redirect target must be a loopback URL the browser can actually
        # reach, not a provider-hosted page that shows a code.
        assert query["redirect_uri"][0].startswith("http://localhost:")
        async with httpx.AsyncClient(timeout=10.0) as http:
            response = await http.get(
                query["redirect_uri"][0],
                params={"code": "auth-code", "state": query["state"][0]},
            )
        return response.status_code

    class StubTokens(httpx.AsyncClient):
        async def post(self, url, **kwargs):  # noqa: ANN001, ANN003
            return httpx.Response(
                200,
                json={
                    "access_token": "at",
                    "refresh_token": "rt",
                    "expires_in": 3600,
                    "account": {"uuid": "u1", "email_address": "you@example.com"},
                },
                request=httpx.Request("POST", url),
            )

        async def get(self, url, **kwargs):  # noqa: ANN001, ANN003
            return httpx.Response(200, json={}, request=httpx.Request("GET", url))

    credentials, status = await asyncio.gather(
        login_anthropic(
            LoginCallbacks(on_auth_url=on_auth_url, on_progress=progress.append),
            open_browser=lambda _url: None,
            http_client=StubTokens(),
        ),
        browser(),
    )

    assert status == 200, "the browser's redirect must be answered by our server"
    assert credentials["access"] == "at"
    assert credentials["refresh"], "a refresh token must be stored or the session dies at expiry"
    assert credentials["email"] == "you@example.com"


def test_only_browser_signin_flows_race_a_pasted_code_against_their_callback() -> None:
    """`paste_code_flow` is a FALLBACK marker, and ONLY that.

    It marks a loopback provider that ALSO accepts a pasted code (for a browser
    on another machine), raced against the callback rather than awaited.
    Attaching such a prompt to any other loopback provider blocks the terminal
    on a line nobody will type.

    Two providers qualify, and both are browser sign-ins whose redirect lands on
    a loopback port: Anthropic, and Z.AI's GLM Coding Plan sign-in (which mirrors
    the Anthropic wiring). A provider whose login is "paste your API key" is NOT
    one of these -- that is ``paste_prompt_required``, asserted in the companion
    test.
    the Anthropic wiring, as omp's `zai-coding-plan` does). A provider whose
    login is "paste your API key" is NOT one of these -- that is
    ``paste_prompt_required``, asserted in the companion test.

    This test used to assert something wider and false in its name and
    docstring — that no provider REQUIRES a paste — while asserting only the
    narrow set below. Eight providers require one: their whole login is
    "open the dashboard, paste the key", which is a different property with a
    different field (``requires_paste_prompt``), asserted in the companion test.
    Reading the two as one is what shipped `/login alibaba` unable to succeed.
    """
    from local_operator.providers.registry import PROVIDER_REGISTRY

    paste = {p.id for p in PROVIDER_REGISTRY if p.login is not None and p.paste_code_flow}
    # Google Vertex AI's Cloud sign-in is the third: a Google OAuth loopback
    # redirect with the same paste-the-redirect fallback for remote browsers.
    assert paste == {"anthropic", "zai-oauth", "google-vertex"}, paste


def test_paste_key_providers_declare_that_they_require_a_prompt() -> None:
    """Every paste-a-key login carries the flag hosts gate on.

    Derived from the login callable rather than declared per provider, so this
    also pins the derivation: a new ``create_api_key_login`` provider must show
    up here without anyone remembering to set a field.
    """
    from local_operator.providers.registry import PROVIDER_REGISTRY

    required = {p.id for p in PROVIDER_REGISTRY if p.login is not None and p.paste_prompt_required}
    assert required == {
        "xai",
        "deepseek",
        "together",
        "google",
        "mistral",
        "openrouter-key",
        "radient-key",
        "alibaba",
        "alibaba-token-plan",
        "alibaba-token-plan-oauth",
        "zai",
        # TypeSafe's Jev joined this set with the classification layer: its key
        # is pasted from the console, and the provider is decision-only, which
        # changes WHERE the credential is used (never chat) rather than how it
        # is obtained.
        "typesafe",
        # The chat API-key logins (first-run onboarding, audit Q1): a plain
        # OpenAI or Anthropic key, pasted, stored under the chat provider.
        "openai-api-key",
        "anthropic-key",
        # ElevenLabs joined with the mobile voice path: same story one flag
        # over — its key is pasted from the console, and speech-only changes
        # WHERE the credential is used (speech-to-text, never chat) rather
        # than how it is obtained.
        "elevenlabs",
        # The OpenAI speech key: pasted from the platform console, stored under
        # its own namespace, speech-only like ElevenLabs.
        "openai-key",
        # FAL joined with the image-generation cascade: same story two flags
        # over — its key is pasted from the FAL dashboard, and media-only
        # changes WHERE the credential is used (the image cascade, never chat)
        # rather than how it is obtained.
        "fal",
        # Google Vertex AI: an express-mode API key, and a service-account JSON
        # key (or path) -- the one REQUIRED paste that is not an API key.
        "google-vertex-key",
        "google-vertex-sa",
        # Meta Model API: a pay-as-you-go key pasted from dev.meta.ai. Its
        # subscription sibling ``meta-muse`` is a device login and stays out.
        "meta",
    }, required

    # And the union a host actually gates on: required plus the browser
    # sign-ins' optional fallback, and nothing else. A loopback-only provider
    # appearing here would mean a prompt racing its HTTP callback.
    accepts = {p.id for p in PROVIDER_REGISTRY if p.login is not None and p.accepts_paste_prompt}
    # OpenRouter's `manual_code_fallback` screen-code prompt is for headless/SSH
    # only; `login_openrouter` detaches it in local loopback mode so it never
    # races the HTTP callback there.
    assert accepts == required | {
        "anthropic",
        "zai-oauth",
        "google-vertex",
        "openrouter",
    }, accepts

    # Bedrock's structured AWS flow owns its questions; a generic paste card
    # would race that flow and falsely treat profile/SSO auth as an API key.
    bedrock = next(p for p in PROVIDER_REGISTRY if p.id == "bedrock")
    assert bedrock.login_kind == "aws"
    assert not bedrock.accepts_paste_prompt


@pytest.mark.asyncio
async def test_qwencloud_token_plan_login_captures_key_and_device_grant() -> None:
    """The one credential row carries BOTH halves: the pasted sk-sp key the
    wire spends, and the device-flow management token only usage spends."""
    import time

    from local_operator.providers.oauth.qwencloud import (
        DEVICE_CODE_PATH,
        DEVICE_TOKEN_PATH,
        login_qwencloud_token_plan,
    )

    auth_urls: list[str] = []
    callbacks = LoginCallbacks(
        on_auth_url=lambda url, instructions=None: auth_urls.append(url),
        on_progress=lambda message: None,
        on_manual_code_input=lambda: "sk-sp-test",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == DEVICE_CODE_PATH:
            # The init URL must carry the S256 challenge (RFC 7636).
            assert request.url.params["code_challenge_method"] == "S256"
            return httpx.Response(
                200,
                json={
                    "Success": True,
                    "Data": {
                        "Token": "device-token",
                        "VerificationUrl": "https://account.qwencloud.com/sso/OIDCAuth",
                        "ExpiresIn": 300,
                        "Interval": 1,
                    },
                },
            )
        assert request.url.path == DEVICE_TOKEN_PATH
        assert request.url.params["token"] == "device-token"
        assert "code_verifier" in request.url.params
        return httpx.Response(
            200,
            json={
                "Success": True,
                "Data": {
                    "Status": "complete",
                    "Credentials": {
                        "AccessToken": "mgmt-access",
                        "RefreshToken": "mgmt-refresh",
                        "ExpireTime": "2030-01-01T00:00:00Z",
                        "User": {
                            "AliyunId": "damian-aliyun",
                            "Email": "damian@example.com",
                        },
                    },
                },
            },
        )

    creds = await login_qwencloud_token_plan(
        callbacks, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    assert creds["access"] == "mgmt-access"
    assert creds["refresh"] == "mgmt-refresh"
    assert creds["api_key"] == "sk-sp-test"
    assert creds["account_id"] == "damian-aliyun"
    assert creds["email"] == "damian@example.com"
    assert creds["expires"] == int(datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    assert creds["authorized_at"] <= int(time.time() * 1000)
    assert auth_urls == ["https://account.qwencloud.com/sso/OIDCAuth"]


@pytest.mark.asyncio
async def test_qwencloud_token_plan_login_rejects_non_token_plan_keys() -> None:
    """A key that is not sk-… cannot be a Token Plan key; fail with guidance
    rather than storing a credential the wire will 401 on."""
    from local_operator.providers.oauth.qwencloud import login_qwencloud_token_plan

    callbacks = LoginCallbacks(on_manual_code_input=lambda: "not-a-qwencloud-key")
    with pytest.raises(Exception, match="Token Plan key"):
        await login_qwencloud_token_plan(callbacks)


@pytest.mark.asyncio
async def test_qwencloud_token_plan_login_expired_device_code_is_terminal() -> None:
    from local_operator.providers.oauth.qwencloud import (
        DEVICE_CODE_PATH,
        login_qwencloud_token_plan,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == DEVICE_CODE_PATH:
            return httpx.Response(
                200,
                json={
                    "Success": True,
                    "Data": {
                        "Token": "device-token",
                        "VerificationUrl": "https://account.qwencloud.com/sso/OIDCAuth",
                        "ExpiresIn": 300,
                        "Interval": 1,
                    },
                },
            )
        return httpx.Response(200, json={"Success": True, "Data": {"Status": "expired_token"}})

    callbacks = LoginCallbacks(on_manual_code_input=lambda: "sk-sp-test")
    with pytest.raises(Exception, match="expired"):
        await login_qwencloud_token_plan(
            callbacks,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )


class TestZaiSignInMintsADurableKey:
    """Z.AI's sign-in is only useful if it ends with the key the WIRE accepts.

    The short-lived OAuth token from the token exchange is rejected by the
    inference endpoint, so a flow that stored it would log in successfully and
    then fail every request. These tests pin the whole sequence:
    token exchange -> business login -> org/project -> find-or-create key ->
    read the secret from the copy endpoint.
    """

    @staticmethod
    def _transport(calls: list[str], *, existing_key: bool) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            calls.append(f"{request.method} {path}")
            if path.endswith("/oauth/token"):
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "zai": {"access_token": "short-lived-oauth"},
                            "user": {"email": "damian@example.com", "id": 4242},
                        },
                    },
                )
            if path.endswith("/api/auth/z/login"):
                assert json.loads(request.content)["token"] == "short-lived-oauth"
                return httpx.Response(200, json={"code": 200, "data": {"access_token": "biz-tok"}})
            if path.endswith("/getCustomerInfo"):
                assert request.headers["Authorization"] == "Bearer biz-tok"
                return httpx.Response(
                    200,
                    json={
                        "code": 200,
                        "data": {
                            "organizations": [
                                {"organizationId": "org-other", "projects": []},
                                {
                                    "organizationId": "org-1",
                                    "isDefault": True,
                                    "projects": [
                                        {"projectId": "proj-other"},
                                        {"projectId": "proj-1", "isDefault": True},
                                    ],
                                },
                            ]
                        },
                    },
                )
            if path.endswith("/api_keys") and request.method == "GET":
                listed = [{"name": "local-operator", "apiKey": "key-id"}] if existing_key else []
                return httpx.Response(200, json={"code": 200, "data": {"list": listed}})
            if path.endswith("/api_keys") and request.method == "POST":
                assert json.loads(request.content)["name"] == "local-operator"
                return httpx.Response(200, json={"code": 200, "data": {"apiKey": "key-id"}})
            if "/api_keys/copy/" in path:
                return httpx.Response(200, json={"code": 200, "data": {"secretKey": "sec-ret"}})
            raise AssertionError(f"unexpected request: {request.method} {path}")

        return httpx.MockTransport(handler)

    async def test_exchange_mints_and_stores_the_durable_key(self) -> None:
        from local_operator.providers.oauth.zai import ZaiOAuthFlow

        calls: list[str] = []
        flow = ZaiOAuthFlow(
            http_client=httpx.AsyncClient(transport=self._transport(calls, existing_key=False))
        )
        creds = await flow.exchange_token(
            "the-code", "the-state", "http://localhost:54548/callback"
        )

        # The MINTED `id.secret` key, never the short-lived OAuth token.
        assert creds["access"] == "key-id.sec-ret"
        assert creds["email"] == "damian@example.com"
        # The user id is recorded for display under its OWN key. It must not
        # land on `account_id`, which is the dedupe identity: the `user` block
        # it comes from is optional per response, so an identity sourced from it
        # changes between sign-ins and the store writes a duplicate row.
        assert creds["user_id"] == "4242"
        # `expires: None` is AuthStore's "static token" marker: no refresh is
        # ever attempted, so the row persists across sessions.
        assert creds["expires"] is None
        # The dedupe identity, resolved on every sign-in because a key cannot be
        # minted without an org and a project. See the alternating-`user` test.
        assert creds["account_id"] == "org-1/proj-1"
        assert creds["project_id"] == "proj-1"
        # NOT `org_id`: on an OAuth row that field is a ROUTING signal, and a
        # credential carrying one is sent to ChatGPT's private Codex Responses
        # endpoint. Pinned because the obvious name for this value is the
        # dangerous one. See `test_the_identity_does_not_route_to_codex`.
        assert "org_id" not in creds
        # The secret always comes from the copy endpoint -- list entries mask it.
        assert any("/api_keys/copy/" in call for call in calls), calls

    async def test_an_existing_key_is_reused_rather_than_duplicated(self) -> None:
        """Signing in twice must not litter the console with one key per login."""
        from local_operator.providers.oauth.zai import ZaiOAuthFlow

        calls: list[str] = []
        flow = ZaiOAuthFlow(
            http_client=httpx.AsyncClient(transport=self._transport(calls, existing_key=True))
        )
        creds = await flow.exchange_token("c", "s", "http://localhost:54548/callback")

        assert creds["access"] == "key-id.sec-ret"
        assert "POST /api/biz/v1/organization/org-1/projects/proj-1/api_keys" not in calls, calls

    async def test_an_envelope_error_is_raised_not_stored(self) -> None:
        """Z.AI reports failures with HTTP 200 and a `code` field, so a caller
        that trusted the status would persist an error body as a credential."""
        from local_operator.providers.oauth.zai import ZaiOAuthFlow

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"code": 401, "msg": "authorization expired"})

        flow = ZaiOAuthFlow(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        with pytest.raises(LoginError, match="authorization expired"):
            await flow.exchange_token("c", "s", "http://localhost:54548/callback")

    async def test_the_authorize_url_carries_no_pkce(self) -> None:
        """The provider's own client sends none and the endpoint rejects the
        extra parameters, so adding PKCE "for safety" breaks the login."""
        from local_operator.providers.oauth.zai import CLIENT_ID, ZaiOAuthFlow

        flow = ZaiOAuthFlow()
        url = await flow.generate_auth_url("st-1", "http://localhost:54548/callback")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)

        assert query["client_id"] == [CLIENT_ID]
        assert query["state"] == ["st-1"]
        assert query["response_type"] == ["code"]
        assert "code_challenge" not in query

    async def test_the_stored_credential_is_readable_by_the_cascade(self, tmp_path: Any) -> None:
        """R21: the join nothing tested -- sign in, then RESOLVE what was stored.

        Two green tests used to sit either side of this gap: one asserted the
        registry's `zai-oauth` fields, the other asserted the login flow's
        return dict. Neither stored a real payload and asked the AuthStore for
        it back, so a credential shape that no cascade tier could read shipped
        as a working sign-in: the login reported success and every subsequent
        request failed without one HTTP call being made.

        This walks the real path end to end -- `ZaiOAuthFlow.exchange_token` ->
        the exact `upsert_credential` call `ProviderController.login` makes ->
        `get_api_key` / `get_oauth_access` -- because each of those three
        components was individually correct while their composition was not.
        """
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.oauth.zai import ZaiOAuthFlow
        from local_operator.providers.registry import get_provider_definition

        calls: list[str] = []
        flow = ZaiOAuthFlow(
            http_client=httpx.AsyncClient(transport=self._transport(calls, existing_key=False))
        )
        creds = await flow.exchange_token("c", "s", "http://localhost:54548/callback")

        # `store_credentials_as` is what makes the sign-in and the pasted key
        # share one row, so the test must store under the alias the controller
        # resolves rather than under the provider id it was invoked with.
        definition = get_provider_definition("zai-oauth")
        assert definition is not None
        storage = definition.store_credentials_as or "zai-oauth"
        assert storage == "zai"

        store = AuthStore(db_path=tmp_path / "auth.db")
        creds.setdefault("authorized_at", 1)
        store.upsert_credential(storage, creds)

        # The bearer the wire actually receives. `None` here is the R21 failure:
        # a row present, typed `api_key`, secret under `access`, unreadable.
        assert await store.get_api_key("zai") == "key-id.sec-ret"

        access = await store.get_oauth_access("zai")
        assert access is not None
        assert access.access_token == "key-id.sec-ret"
        # Typed `oauth` so tier 3 can see it, and so the row carries the signed-in
        # identity that `_FETCHERS["zai-oauth"]` needs for quota reporting.
        assert access.kind == "oauth"
        assert access.email == "damian@example.com"

    async def test_identity_survives_a_response_with_no_user_block(self, tmp_path) -> None:
        """Z6: Z.AI's `user` block is optional PER RESPONSE, not per account.

        Keying dedupe on `email`/`account_id` therefore gives an identity that
        appears and disappears between logins: sign in five times with the block
        arriving only every other time and the store writes a SECOND row for the
        account it already holds, leaving a stale key in rotation.

        Org and project are resolved on every sign-in -- key provisioning cannot
        proceed without them -- so they are the stable identity, and
        `_identity_key_for` reads `org_id` ahead of `email`.
        """
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.oauth.zai import ZaiOAuthFlow

        store = AuthStore(db_path=tmp_path / "auth.db")
        for attempt in range(5):
            calls: list[str] = []
            transport = self._transport(calls, existing_key=True)
            if attempt % 2:
                # Strip the `user` block, as the provider sometimes does.
                inner = transport

                def handler(request: httpx.Request, _inner: Any = inner) -> httpx.Response:
                    response = _inner.handler(request)
                    if request.url.path.endswith("/oauth/token"):
                        body = json.loads(response.content)
                        body["data"].pop("user", None)
                        return httpx.Response(200, json=body)
                    return response

                transport = httpx.MockTransport(handler)

            flow = ZaiOAuthFlow(http_client=httpx.AsyncClient(transport=transport))
            creds = await flow.exchange_token("c", "s", "http://localhost:54548/callback")
            creds["authorized_at"] = attempt
            store.upsert_credential("zai", creds)

        rows = store.list_credentials("zai")
        assert len(rows) == 1, [(r.id, r.data.get("email")) for r in rows]
        assert await store.get_api_key("zai") == "key-id.sec-ret"

    async def test_the_identity_does_not_route_to_codex(self, tmp_path) -> None:
        """The identity must not be stored under `org_id`, however natural the name.

        `OpenAICompatClient` treats an OAuth credential carrying an `org_id` as
        a ChatGPT subscription grant: it sends the request to ChatGPT's private
        Codex Responses endpoint and adds a `chatgpt-account-id` header. Storing
        Z.AI's organization id under that key therefore breaks inference while
        looking like a naming choice, so this asserts the wire result rather
        than the field name alone.
        """
        from local_operator.harness.types import ChatRequest, Message, TextContent
        from local_operator.model.configure import build_model_spec
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.clients import client_for_spec
        from local_operator.providers.oauth.zai import ZaiOAuthFlow

        calls: list[str] = []
        flow = ZaiOAuthFlow(
            http_client=httpx.AsyncClient(transport=self._transport(calls, existing_key=True))
        )
        creds = await flow.exchange_token("c", "s", "http://localhost:54548/callback")
        creds["authorized_at"] = 1

        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential("zai", creds)
        access = await store.get_oauth_access("zai")
        assert access is not None
        assert access.org_id is None, "an org_id here routes Z.AI traffic to ChatGPT"

        seen: dict[str, Any] = {}

        def wire(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["codex_header"] = request.headers.get("chatgpt-account-id")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"pong"}}]}\n\ndata: [DONE]\n\n',
            )

        spec = build_model_spec("zai", "glm-4.6")
        client = client_for_spec(
            spec, http_client=httpx.AsyncClient(transport=httpx.MockTransport(wire))
        )
        request = ChatRequest(
            model=spec,
            messages=[Message(role="user", content=[TextContent(text="ping")])],
        )
        events = [
            event
            async for event in client.stream(request, access.access_token, oauth_access=access)
        ]

        assert seen["url"] == "https://api.z.ai/api/coding/paas/v4/chat/completions"
        assert seen["codex_header"] is None
        assert "".join(getattr(e, "delta", "") for e in events) == "pong"


class TestPastedCallbackParsing:
    """Z2: the "paste the redirect URL" fallback has to accept a redirect URL.

    This prompt is the escape hatch for a browser that cannot reach this
    machine's loopback port (a remote or headless session), and what a user
    copies in that situation is the address bar. The handler only understood
    `code#state` and a bare code, so a pasted URL was forwarded to the token
    endpoint verbatim AS the authorization code: the advertised fallback could
    not complete a login at all.
    """

    def test_a_pasted_redirect_url_yields_its_code_and_state(self) -> None:
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        assert _parse_pasted_callback("http://localhost:54548/callback?code=abc123&state=st-1") == (
            "abc123",
            "st-1",
        )

    def test_a_url_without_state_still_yields_the_code(self) -> None:
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        assert _parse_pasted_callback("http://localhost:54548/callback?code=abc123") == (
            "abc123",
            "",
        )

    def test_state_carried_in_the_fragment_is_found(self) -> None:
        """Some providers keep `state` out of the query so it stays out of logs."""
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        assert _parse_pasted_callback("https://example.com/cb?code=c1#state=s9") == (
            "c1",
            "s9",
        )

    def test_percent_encoding_is_decoded(self) -> None:
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        code, _ = _parse_pasted_callback("http://localhost:54548/callback?code=sp%20ace&state=s")
        assert code == "sp ace"

    def test_the_anthropic_code_hash_state_shape_is_unchanged(self) -> None:
        """The regression guard: Anthropic renders one `code#state` copy target,
        and adding URL parsing must not disturb it."""
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        assert _parse_pasted_callback("the-code#the-state") == ("the-code", "the-state")

    def test_a_bare_code_is_unchanged(self) -> None:
        from local_operator.providers.oauth.callback_server import (
            _parse_pasted_callback,
        )

        assert _parse_pasted_callback("bare-code-only") == ("bare-code-only", "")

    def test_an_error_redirect_is_reported_rather_than_sent_as_a_code(self) -> None:
        """A denied grant redirects with `error` and no `code`. Forwarding that
        URL as the code produces an opaque provider-side rejection a minute
        later, naming nothing the user can act on.

        The parser raises; the CALLER decides what that means. In the loopback
        race it is reported and the task re-parks, which
        `TestABadPasteDoesNotEndTheLogin` pins -- an unusable paste must not be
        able to lose a login the browser can still finish."""
        from local_operator.providers.oauth.callback_server import (
            LoginError,
            _parse_pasted_callback,
        )

        with pytest.raises(LoginError, match="access_denied"):
            _parse_pasted_callback(
                "http://localhost:54548/callback?error=access_denied"
                "&error_description=User+said+no"
            )

    def test_a_url_with_no_code_at_all_is_reported(self) -> None:
        from local_operator.providers.oauth.callback_server import (
            LoginError,
            _parse_pasted_callback,
        )

        with pytest.raises(LoginError, match="no authorization code"):
            _parse_pasted_callback("http://localhost:54548/callback")


class TestABadPasteDoesNotEndTheLogin:
    """The paste prompt is a FALLBACK, so it must never be able to lose a login.

    `_manual()` races the loopback callback: it exists for a browser that cannot
    reach this machine, and the module already encodes that rule where a
    DECLINED paste re-parks rather than failing. Reporting an unusable paste by
    raising would break the same rule from the other side -- a mistyped or
    half-copied URL would kill a sign-in the browser was about to complete.

    These drive `_await_code` itself, with a simulated browser callback landing
    shortly after the paste, because the property only exists in the race: a
    direct call to the parser cannot see it.
    """

    @staticmethod
    def _flow(paste: str | None, progress: list[str]) -> Any:
        from local_operator.providers.oauth import callback_server as cs

        class _Flow(cs.OAuthCallbackFlow):
            provider_id = "test"

            async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
                return "https://example.invalid/auth"

            async def exchange_token(
                self, code: str, state: str, redirect_uri: str
            ) -> dict[str, Any]:
                return {"access": code}

        return _Flow(
            cs.CallbackFlowOptions(preferred_port=54999, timeout_seconds=2.0),
            cs.LoginCallbacks(
                on_manual_code_input=lambda: paste,
                on_progress=progress.append,
            ),
        )

    async def _race(self, paste: str | None) -> tuple[tuple[str, str], list[str]]:
        loop = asyncio.get_running_loop()
        progress: list[str] = []
        flow = self._flow(paste, progress)
        flow._captured = loop.create_future()
        flow._capture_error = loop.create_future()

        async def browser() -> None:
            await asyncio.sleep(0.05)
            if not flow._captured.done():
                flow._captured.set_result(("browser-code", "browser-state"))

        task = asyncio.create_task(browser())
        try:
            return await flow._await_code(), progress
        finally:
            task.cancel()

    async def test_an_error_redirect_paste_lets_the_browser_still_win(self) -> None:
        got, progress = await self._race("http://localhost:54548/cb?error=access_denied")

        assert got == ("browser-code", "browser-state")
        # The reason is not swallowed: it reaches the user through the same
        # channel as the flow's other status messages.
        assert any("access_denied" in line for line in progress), progress

    async def test_a_url_with_no_code_lets_the_browser_still_win(self) -> None:
        got, progress = await self._race("http://localhost:54548/cb")

        assert got == ("browser-code", "browser-state")
        assert any("no authorization code" in line for line in progress), progress

    async def test_a_usable_paste_still_wins_the_race(self) -> None:
        """The control: re-parking on a BAD paste must not have broken a good one."""
        got, _ = await self._race("http://localhost:54548/cb?code=good&state=s1")

        assert got == ("good", "s1")

    async def test_a_declined_paste_still_re_parks(self) -> None:
        """Unchanged pre-existing behaviour, pinned because this change is
        adjacent to it."""
        got, _ = await self._race(None)

        assert got == ("browser-code", "browser-state")

    async def test_a_raising_host_sink_cannot_kill_the_login(self) -> None:
        """Agent review round 4, Z8: a host whose reporting sink raises took the
        sign-in down with it.

        `on_warning` and `on_input_rejected` are REPORTING hooks -- they tell
        the user what happened and take no part in deciding the login. Letting
        one propagate out of `_manual` broke this class's premise from a third
        direction: an embedder with a broken message sink would lose a grant
        the browser callback was about to deliver. `on_manual_code_input` is
        deliberately not covered by that guard, since its return value is acted
        on.
        """
        from local_operator.providers.oauth import callback_server as cs

        def _boom(*_args: Any) -> None:
            raise RuntimeError("this host cannot render messages")

        for hook in ("on_warning", "on_input_rejected", "on_progress"):
            loop = asyncio.get_running_loop()
            flow = self._flow("http://localhost:54548/cb?error=access_denied", [])
            callbacks = cs.LoginCallbacks(
                on_manual_code_input=lambda: ("http://localhost:54548/cb?error=access_denied"),
            )
            # Reporting hooks are callable; capability flags are not. Explicit
            # assignments keep this fixture typed as the callback contract grows.
            assert callbacks.displays_warnings is False
            if hook == "on_warning":
                callbacks.on_warning = _boom
            elif hook == "on_input_rejected":
                callbacks.on_input_rejected = _boom
            else:
                callbacks.on_progress = _boom
            flow.callbacks = callbacks
            flow._captured = loop.create_future()
            flow._capture_error = loop.create_future()

            async def browser() -> None:
                await asyncio.sleep(0.05)
                if not flow._captured.done():
                    flow._captured.set_result(("browser-code", "browser-state"))

            task = asyncio.create_task(browser())
            try:
                got = await asyncio.wait_for(flow._await_code(), timeout=5.0)
            finally:
                task.cancel()

            assert got == ("browser-code", "browser-state"), hook

    async def test_re_prompting_does_not_starve_the_event_loop(self) -> None:
        """Design round 1 D1(a) re-prompts after a rejected paste, and the loop
        that does it must yield.

        `on_manual_code_input` may be written SYNCHRONOUSLY -- the contract
        allows it and the CLI host does it -- and `maybe_await` does not
        suspend on a plain value. A `while True:` with no other await point
        therefore never returns control to the scheduler, so the loopback
        callback future cannot be resolved and the flow's own timeout cannot
        fire: one bad paste hangs the login forever instead of merely failing
        it. This is the whole class's premise ("the browser can still win")
        stated as a liveness property, which is why a re-prompt test that only
        counts prompts would not catch it.

        Driven on its OWN loop in a worker thread, and joined from this one,
        because the failure it pins is total loop starvation: an
        ``asyncio.wait_for`` placed on the starved loop can never fire its own
        timeout either, so an in-loop timeout turns this regression into a hung
        suite rather than a failing test. The thread gives the assertion an
        observer the starvation cannot reach.
        """
        import threading

        result: list[Any] = []

        def drive() -> None:
            try:
                result.append(
                    asyncio.run(self._race("http://localhost:54548/cb?error=access_denied"))
                )
            except BaseException as exc:  # pragma: no cover - diagnostic only
                result.append(exc)

        worker = threading.Thread(target=drive, daemon=True)
        worker.start()
        worker.join(timeout=10.0)

        assert not worker.is_alive(), (
            "the re-prompt loop starved its event loop: the browser callback "
            "could not be delivered and the flow's timeout could not fire"
        )
        got, _ = result[0]
        assert got == ("browser-code", "browser-state")


# ---------------------------------------------------------------------------
# Bounded port allowlist (OpenAI 1455 -> /cancel -> retry -> 1457)
# ---------------------------------------------------------------------------


async def _occupy(port: int = 0) -> asyncio.base_events.Server:
    """Bind 127.0.0.1:port with a server that never answers /cancel.

    Stands in for the real squatters (Cursor, Codex Desktop): something that
    holds the port and is NOT a login server of ours, so the cancel poke is
    correctly ignored and the ladder has to move on.

    Port 0 asks the OS for a free one. These tests deliberately do NOT bind the
    real 1455/1457/54545: this repo is worked through many concurrent
    worktrees, and a developer running Cursor, Codex Desktop or Claude Code has
    those ports legitimately occupied — a test that needs them is a test that
    fails for reasons that have nothing to do with the code. The ladder logic
    is port-agnostic, so it is exercised on ephemeral ports; that the LITERAL
    ports are the right ones is a separate, binding-free assertion (see
    ``test_openai_uses_the_allowlisted_port_pair``).
    """

    async def _sink(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read(1024)
        finally:
            writer.close()

    return await asyncio.start_server(_sink, "127.0.0.1", port)


def _port_of(server: asyncio.base_events.Server) -> int:
    assert server.sockets
    return int(server.sockets[0].getsockname()[1])


def _free_port() -> int:
    """An ephemeral port that is free right now (racy by nature, adequate here)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def test_fallback_ports_reject_pinned_redirect_uri() -> None:
    """A ladder plus a literal URI would advertise a port we did not bind."""
    with pytest.raises(ValueError, match="pinned redirect_uri"):
        CallbackFlowOptions(
            preferred_port=1455,
            fallback_ports=(1457,),
            allow_port_fallback=False,
            redirect_uri="http://localhost:1455/auth/callback",
        )


async def test_fallback_ports_reject_os_assigned_fallback() -> None:
    """The ladder IS the allowlist; an OS-assigned port would defeat it."""
    with pytest.raises(ValueError, match="allow_port_fallback=False"):
        CallbackFlowOptions(preferred_port=1455, fallback_ports=(1457,))


async def test_candidate_ports_dedupe_preserving_order() -> None:
    opts = CallbackFlowOptions(
        preferred_port=1455, fallback_ports=(1457, 1455), allow_port_fallback=False
    )
    assert opts.candidate_ports == (1455, 1457)


async def test_openai_uses_the_allowlisted_port_pair() -> None:
    """The literal ports are the contract: 1455 then 1457, both server-side
    allowlisted for this client id (upstream commit 8d5da3f). Asserted without
    binding anything, so a developer running Cursor cannot fail it."""
    from local_operator.providers.oauth.openai import OpenAIOAuthFlow

    flow = OpenAIOAuthFlow(LoginCallbacks(), open_browser=lambda url: None)
    assert flow.options.candidate_ports == (1455, 1457)
    assert flow.options.allow_port_fallback is False
    # No literal redirect_uri: it must name whichever of the two we bound.
    assert flow.options.redirect_uri is None


async def test_port_ladder_falls_back_to_second_allowlisted_port() -> None:
    """Preferred busy => bind the fallback rung and ADVERTISE it. The
    redirect_uri must name the port actually bound, or the IdP sends the
    browser to a closed socket."""
    squatter = await _occupy()
    busy = _port_of(squatter)
    spare = _free_port()
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(
                preferred_port=busy,
                fallback_ports=(spare,),
                allow_port_fallback=False,
                callback_path="/auth/callback",
                provider_label="OpenAI",
            ),
            LoginCallbacks(),
        )
        await flow._start_server()
        try:
            assert flow.bound_port == spare
            assert flow.redirect_uri() == f"http://localhost:{spare}/auth/callback"
        finally:
            await flow._stop_server()
    finally:
        squatter.close()
        await squatter.wait_closed()


async def test_port_ladder_fails_when_every_allowlisted_port_is_busy() -> None:
    """Both busy => fail BEFORE the browser opens, naming both ports. An
    OS-assigned port is never substituted for a validated redirect URI."""
    held = [await _occupy(), await _occupy()]
    first, second = (_port_of(server) for server in held)
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(
                preferred_port=first,
                fallback_ports=(second,),
                allow_port_fallback=False,
                callback_path="/auth/callback",
                provider_label="OpenAI",
            ),
            LoginCallbacks(),
        )
        with pytest.raises(ConfigurationError) as excinfo:
            await flow._start_server()
        message = str(excinfo.value)
        assert str(first) in message and str(second) in message
        assert "OpenAI" in message
        # The message must give the user a way to find the squatter.
        assert "lsof" in message
        assert flow.bound_port is None
    finally:
        for server in held:
            server.close()
            await server.wait_closed()


async def test_a_real_sibling_login_stands_down_when_poked() -> None:
    """The claim the retry ladder is built on, tested against a REAL sibling.

    This must not use a hand-written responder that closes its own listener:
    such a stand-in asserts only that we SEND `/cancel`, which was true even
    when our server answered it with a 404 and kept the port. The regression
    that hid behind exactly that shape is what this test exists to catch, so
    the incumbent here is a genuine OAuthCallbackFlow with `run()` pending.
    """
    port = _free_port()
    sibling = _EchoFlow(
        CallbackFlowOptions(
            preferred_port=port,
            allow_port_fallback=False,
            callback_path="/auth/callback",
            timeout_seconds=30.0,
        ),
        LoginCallbacks(),
    )
    sibling_run = asyncio.create_task(sibling.run())
    for _ in range(400):  # let the sibling actually bind before we compete
        if sibling.bound_port is not None and sibling.generated:
            break
        await asyncio.sleep(0.01)

    # PRECONDITION: the sibling really holds the port and its login is really
    # pending. Without this, "the newcomer got the port" could just mean the
    # sibling never started, which is a passing test for a broken feature.
    assert sibling.bound_port == port
    assert not sibling_run.done(), "sibling login should still be pending"
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError):
            probe.bind(("127.0.0.1", port))
    finally:
        probe.close()

    try:
        newcomer = _EchoFlow(
            CallbackFlowOptions(
                preferred_port=port,
                allow_port_fallback=False,
                callback_path="/auth/callback",
            ),
            LoginCallbacks(),
        )
        await newcomer._start_server()
        try:
            # The newcomer won the PREFERRED port, which is only possible if
            # the sibling honoured `/cancel` and released it.
            assert newcomer.bound_port == port
        finally:
            await newcomer._stop_server()

        # And the sibling ended as a CANCELLATION, not as a generic failure:
        # it was superseded, which is not something the user did wrong.
        with pytest.raises(LoginCancelledError):
            await asyncio.wait_for(sibling_run, timeout=10)
    finally:
        sibling_run.cancel()
        with contextlib.suppress(asyncio.CancelledError, LoginError):
            await sibling_run


async def _await_outcome(flow: OAuthCallbackFlow, resolve: list[tuple[str, Any]]) -> str:
    """Drive `_await_code` with several futures resolving in ONE event-loop pass.

    The race this guards is co-resolution: `asyncio.wait` reports every future
    that settled before the waiter was rescheduled, and `done` is a SET, so
    iterating it lets hash order pick the outcome. Resolving without awaiting
    in between is what actually holds that window open — a test that yields
    between the two resolutions can never lose the race and therefore proves
    nothing about it.
    """
    loop = asyncio.get_running_loop()
    flow._captured = loop.create_future()
    flow._capture_error = loop.create_future()
    flow._cancelled = loop.create_future()
    task = asyncio.create_task(flow._await_code())
    await asyncio.sleep(0)  # let `_await_code` reach `asyncio.wait`
    for which, value in resolve:  # deliberately no await between these
        getattr(flow, which).set_result(value)
    try:
        got = await asyncio.wait_for(task, timeout=5)
        return "SUCCESS" if got == ("real-code", "st") else f"UNEXPECTED:{got}"
    except LoginCancelledError:
        return "CANCELLED"
    except LoginError:
        return "ERROR"


@pytest.mark.parametrize(
    "resolve",
    [
        [("_captured", ("real-code", "st")), ("_cancelled", "superseded")],
        [("_cancelled", "superseded"), ("_captured", ("real-code", "st"))],
    ],
    ids=["code-first", "cancel-first"],
)
async def test_a_captured_code_survives_a_concurrent_cancel(
    resolve: list[tuple[str, Any]],
) -> None:
    """A `/cancel` racing a successful callback must NOT discard the code.

    The user already approved in the browser and the provider already issued a
    code; a sibling login wanting the port does not un-approve that. Losing it
    here would be worse than the bug the `/cancel` route fixes, so this is
    asserted over repeated trials in BOTH resolution orders — a single trial
    can pass on set order alone.
    """
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, timeout_seconds=5.0), LoginCallbacks())
    outcomes = {await _await_outcome(flow, resolve) for _ in range(40)}
    assert outcomes == {"SUCCESS"}, f"a captured code was lost to a cancel: {outcomes}"


@pytest.mark.parametrize(
    "resolve",
    [
        [("_capture_error", "state mismatch"), ("_cancelled", "superseded")],
        [("_cancelled", "superseded"), ("_capture_error", "state mismatch")],
    ],
    ids=["error-first", "cancel-first"],
)
async def test_a_real_error_is_not_downgraded_to_a_cancellation(
    resolve: list[tuple[str, Any]],
) -> None:
    """A genuine failure racing a cancel must still surface AS a failure.

    Distinct from the code-loss case above and tested separately: hosts render
    `LoginCancelledError` as a quiet outcome offering no remedy, so a
    forged-redirect/state-mismatch silently downgraded to "login cancelled"
    tells the user nothing about a security-relevant event.
    """
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, timeout_seconds=5.0), LoginCallbacks())
    outcomes = {await _await_outcome(flow, resolve) for _ in range(40)}
    assert outcomes == {"ERROR"}, f"a real error was silenced as a cancel: {outcomes}"


async def test_a_cancel_alone_is_still_a_cancellation() -> None:
    """The control: ranking outcomes must not have broken the plain cancel."""
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, timeout_seconds=5.0), LoginCallbacks())
    outcomes = {await _await_outcome(flow, [("_cancelled", "superseded")]) for _ in range(20)}
    assert outcomes == {"CANCELLED"}


async def test_cancel_route_answers_200_not_404() -> None:
    """The route itself: our server must ANSWER `/cancel`, not 404 it.

    Pinned directly because the 404 is what made the poke a no-op, and a 404
    here is indistinguishable from "route missing" at the ladder's call site.
    """
    flow = _EchoFlow(CallbackFlowOptions(preferred_port=0, timeout_seconds=30.0), LoginCallbacks())
    run = asyncio.create_task(flow.run())
    for _ in range(400):
        if flow.bound_port is not None and flow.generated:
            break
        await asyncio.sleep(0.01)
    assert flow.bound_port is not None

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{flow.bound_port}/cancel")
        assert response.status_code == 200
        with pytest.raises(LoginCancelledError):
            await asyncio.wait_for(run, timeout=10)
    finally:
        run.cancel()
        with contextlib.suppress(asyncio.CancelledError, LoginError):
            await run


async def test_the_fallback_rung_is_never_poked() -> None:
    """Upstream gates the poke on `!using_fallback_port`; so do we.

    An incumbent on a rung we merely MAY use has as much claim to it as we do,
    so standing it down to save ourselves a fallback would be taking someone
    else's login for our own convenience.
    """
    poked: list[str] = []

    async def _watch(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw = await reader.read(256)
        poked.append(raw.decode("latin-1").split("\r\n", 1)[0])
        writer.close()

    preferred = await asyncio.start_server(_watch, "127.0.0.1", 0)
    fallback = await asyncio.start_server(_watch, "127.0.0.1", 0)
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(
                preferred_port=_port_of(preferred),
                fallback_ports=(_port_of(fallback),),
                allow_port_fallback=False,
                callback_path="/auth/callback",
            ),
            LoginCallbacks(),
        )
        with pytest.raises(ConfigurationError):
            await flow._start_server()
        assert (
            poked.count("GET /cancel HTTP/1.1") == 1
        ), f"expected exactly one poke (the preferred rung), saw {poked}"
    finally:
        for server in (preferred, fallback):
            server.close()
            await server.wait_closed()


async def test_single_pinned_port_message_names_the_port() -> None:
    """Anthropic's case: one port, no ladder, and a message worth reading."""
    squatter = await _occupy()
    port = _port_of(squatter)
    try:
        flow = _EchoFlow(
            CallbackFlowOptions(
                preferred_port=port,
                allow_port_fallback=False,
                provider_label="Anthropic",
            ),
            LoginCallbacks(),
        )
        with pytest.raises(ConfigurationError) as excinfo:
            await flow._start_server()
        message = str(excinfo.value)
        assert str(port) in message
        assert "Anthropic" in message
        assert "lsof" in message
    finally:
        squatter.close()
        await squatter.wait_closed()


# ---------------------------------------------------------------------------
# OpenAI device flow + refresh encoding (first tests for the device path)
# ---------------------------------------------------------------------------


class _BodyRecorder:
    """Captures the RAW request bytes and Content-Type of every call.

    Encoding claims are the point of these tests, so nothing here inspects a
    parsed convenience view: JSON vs form-encoded is a property of the wire
    bytes, and asserting on `request.content` is what makes the claim checkable
    rather than assumed.
    """

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            {
                "url": str(request.url),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content.decode(),
            }
        )
        return self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


def _id_token(account_id: str = "acct_1") -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
    payload = {
        "https://api.openai.com/auth": {
            "chatgpt_account_id": account_id,
            "chatgpt_plan_type": "plus",
        },
        "https://api.openai.com/profile": {"email": "user@example.com"},
    }
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"{header}.{body}.sig"


async def test_openai_refresh_sends_json_not_form() -> None:
    """Upstream refreshes with JSON (auth/manager.rs request_chatgpt_token_refresh)
    while the code exchange stays form-encoded. The asymmetry is the server's,
    not ours -- assert the wire bytes so nobody 'tidies' it into consistency."""
    from local_operator.providers.oauth.openai import refresh_openai_token

    recorder = _BodyRecorder(
        [httpx.Response(200, json={"access_token": "at_new", "expires_in": 3600})]
    )
    async with recorder.client() as client:
        merged = await refresh_openai_token(
            {"refresh": "rt_old", "access": "at_old", "org_id": "org_keep"},
            http_client=client,
        )

    call = recorder.calls[0]
    assert call["content_type"].startswith("application/json")
    assert json.loads(call["body"]) == {
        "grant_type": "refresh_token",
        "refresh_token": "rt_old",
        "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
    }
    assert "grant_type=refresh_token" not in call["body"]  # not form-encoded
    assert merged["access"] == "at_new"
    assert merged["org_id"] == "org_keep"  # org fields are never rewritten


async def test_openai_device_flow_sends_json_with_user_code() -> None:
    """The three device-flow defects at once: JSON encoding on both requests,
    `user_code` present in the poll body (upstream TokenPollReq), and a bare
    403 treated as 'keep polling' rather than as a hard failure."""
    from local_operator.providers.oauth.openai import login_openai_device

    recorder = _BodyRecorder([])
    responses = iter(
        [
            # 1. usercode
            httpx.Response(
                200, json={"device_auth_id": "dev_1", "user_code": "ABCD-1234", "interval": 0}
            ),
            # 2/3. pending -- the statuses that used to abort the login on the
            # very first poll, before the user could have typed anything.
            httpx.Response(403),
            httpx.Response(404),
            # 4. authorized
            httpx.Response(200, json={"authorization_code": "ac_1", "code_verifier": "cv_1"}),
            # 5. token exchange
            httpx.Response(
                200,
                json={
                    "access_token": "at_1",
                    "refresh_token": "rt_1",
                    "id_token": _id_token(),
                    "expires_in": 3600,
                },
            ),
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        recorder.calls.append(
            {
                "url": str(request.url),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content.decode(),
            }
        )
        return next(responses)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        creds = await asyncio.wait_for(
            login_openai_device(LoginCallbacks(), http_client=client), timeout=30
        )

    usercode, first_poll, second_poll, third_poll, exchange = recorder.calls

    # (a) JSON, not form-encoded, on the OpenAI-private endpoints.
    assert usercode["content_type"].startswith("application/json")
    assert json.loads(usercode["body"]) == {"client_id": "app_EMoamEEZ73f0CkXaXp7hrann"}

    # (b) the poll carries user_code -- upstream TokenPollReq{device_auth_id,
    # user_code}. client_id is NOT part of that struct.
    for poll in (first_poll, second_poll, third_poll):
        assert poll["content_type"].startswith("application/json")
        assert json.loads(poll["body"]) == {
            "device_auth_id": "dev_1",
            "user_code": "ABCD-1234",
        }

    # (c) 403 and 404 kept the flow polling instead of ending it.
    assert len([c for c in recorder.calls if c["url"].endswith("deviceauth/token")]) == 3

    # The code exchange stays FORM-encoded (upstream exchange_code_for_tokens).
    assert exchange["content_type"].startswith("application/x-www-form-urlencoded")
    exchanged = dict(urllib.parse.parse_qsl(exchange["body"]))
    assert exchanged["grant_type"] == "authorization_code"
    assert exchanged["code"] == "ac_1"
    assert exchanged["redirect_uri"] == "https://auth.openai.com/deviceauth/callback"
    assert exchanged["code_verifier"] == "cv_1"

    assert creds["access"] == "at_1"
    assert creds["account_id"] == "acct_1"


async def test_openai_device_flow_still_fails_on_a_real_error() -> None:
    """403/404 meaning 'pending' must not swallow genuine failures."""
    from local_operator.providers.oauth.openai import login_openai_device

    responses = iter(
        [
            httpx.Response(
                200, json={"device_auth_id": "dev_1", "user_code": "ABCD-1234", "interval": 0}
            ),
            httpx.Response(400, json={"error": "expired_token", "error_description": "gone"}),
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return next(responses)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LoginError, match="gone"):
            await asyncio.wait_for(
                login_openai_device(LoginCallbacks(), http_client=client), timeout=30
            )


# ---------------------------------------------------------------------------
# Paste fallback: reachable, announced, and honest about failure
# ---------------------------------------------------------------------------


# NOTE: the shapes `_parse_pasted_callback` accepts (bare code, `code#state`,
# full redirect URL, state-in-fragment) are already pinned by
# TestPastedCallbackParsing above; re-verified against this change, unchanged.


async def test_pending_login_announces_the_paste_fallback() -> None:
    """A user watching a browser that will never redirect must be able to SEE
    that pasting is available, without hunting. The prompt was always attached;
    nothing on screen said so."""
    seen: dict[str, Any] = {}

    def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen["url"] = url
        seen["instructions"] = instructions

    callbacks = LoginCallbacks(
        on_auth_url=on_auth_url,
        on_manual_code_input=lambda: None,  # attached, declines -> parks
    )
    flow = _EchoFlow(
        CallbackFlowOptions(preferred_port=0, timeout_seconds=0.2, provider_label="Anthropic"),
        callbacks,
    )
    with pytest.raises(LoginError):
        await asyncio.wait_for(flow.run(), timeout=10)

    instructions = seen["instructions"]
    assert instructions is not None
    assert "paste" in instructions.lower()
    assert "redirect URL" in instructions


async def test_no_paste_prompt_means_no_paste_promise() -> None:
    """Loopback-only providers get no prompt, so promising one would lie."""
    seen: dict[str, Any] = {}

    def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen["instructions"] = instructions

    flow = _EchoFlow(
        CallbackFlowOptions(preferred_port=0, timeout_seconds=0.2),
        LoginCallbacks(on_auth_url=on_auth_url),
    )
    with pytest.raises(LoginError):
        await asyncio.wait_for(flow.run(), timeout=10)

    assert "paste" not in (seen["instructions"] or "").lower()


async def test_timeout_with_a_paste_path_names_the_recovery() -> None:
    """The reported symptom -- browser stays on the provider's site -- times out
    here. The generic 'check your system clock' message serves the wrong cause."""
    from local_operator.providers.oauth.callback_server import LoginTimeoutError

    flow = _EchoFlow(
        CallbackFlowOptions(preferred_port=0, timeout_seconds=0.2, provider_label="Anthropic"),
        LoginCallbacks(on_manual_code_input=lambda: None),
    )
    with pytest.raises(LoginTimeoutError) as excinfo:
        await asyncio.wait_for(flow.run(), timeout=10)

    message = str(excinfo.value)
    assert "Anthropic" in message
    assert "paste" in message.lower()
    assert "clock" in message  # the WSL/VM note is kept, not replaced


async def test_anthropic_pins_its_callback_port() -> None:
    """54545 is allowlisted by Anthropic; inheriting the default port fallback
    meant a busy 54545 minted a random-port redirect_uri that the allowlist
    rejects at the IdP, after the browser had opened, with an error the user
    cannot act on. The pin is what makes the module docstring's claim true.

    Asserted on configuration rather than by binding 54545: the operator may
    well have a real Claude login open, and the busy-port BEHAVIOUR is covered
    on an ephemeral port by test_single_pinned_port_message_names_the_port.
    """
    from local_operator.providers.oauth.anthropic import AnthropicOAuthFlow

    flow = AnthropicOAuthFlow(LoginCallbacks(), open_browser=lambda url: None)
    assert flow.options.allow_port_fallback is False
    assert flow.options.candidate_ports == (54545,)
    assert flow.options.redirect_uri is None  # built from the bound port


async def test_a_cancel_at_any_point_of_the_bind_never_leaves_a_listener() -> None:
    """QA round 2, Q1: ``asyncio.start_server`` binds and listens, then yields
    once before returning the server. A flow cancelled on THAT yield (a desktop
    sign-in superseded inside its first steps) never recorded the server, so
    ``run``'s ``_stop_server`` had nothing to close and the port stayed bound for
    the life of the process -- on a fixed port, every later login then fell back
    to an ephemeral redirect.

    Cancelled after 0, 1, 2 ... N event-loop turns, so every yield inside the
    bind is hit rather than whichever one a scheduler happens to produce; the
    unfixed bind leaked at exactly one of them. The port must be bindable again
    after every cancel."""

    def _bindable(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                return False
            return True

    leaked: list[int] = []
    for turns in range(24):
        port = _free_port()
        flow = _EchoFlow(
            CallbackFlowOptions(preferred_port=port, timeout_seconds=30.0), LoginCallbacks()
        )
        task = asyncio.create_task(flow.run())
        for _ in range(turns):
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if not _bindable(port):
            leaked.append(turns)
    assert leaked == [], f"a listener survived a cancel after {leaked} loop turns"


async def test_a_listen_failure_closes_the_bound_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review round 3, NIT 1: ``_listen`` records the server and then awaits
    ``start_serving()``, which is where ``listen()`` runs. When that raised
    ``OSError`` the caller retried or fell back to ``_listen(0)`` and overwrote
    ``self._server`` without closing it, so the bound socket leaked. The failed
    server must be closed, and the fallback must still produce a working one."""
    closed: list[asyncio.Server] = []
    real_start_serving = asyncio.Server.start_serving
    real_close = asyncio.Server.close
    failures = iter([True])

    async def flaky_start_serving(self: asyncio.Server) -> None:
        if next(failures, False):
            raise OSError("listen failed")
        await real_start_serving(self)

    def recording_close(self: asyncio.Server) -> None:
        closed.append(self)
        real_close(self)

    monkeypatch.setattr(asyncio.Server, "start_serving", flaky_start_serving)
    monkeypatch.setattr(asyncio.Server, "close", recording_close)
    port = _free_port()
    flow = _EchoFlow(
        CallbackFlowOptions(preferred_port=port, timeout_seconds=30.0), LoginCallbacks()
    )
    await flow._start_server()
    try:
        assert len(closed) == 1, "the server whose listen() failed was never closed"
        assert closed[0] is not flow._server
        assert closed[0].sockets == (), "the failed server still holds its socket"
        assert flow._server is not None and flow._server.is_serving()
    finally:
        await flow._stop_server()


def test_a_piped_key_is_read_without_getpass_noise(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``echo $KEY | lop login deepseek``: no ``GetPassWarning``, no echo claim.

    ``getpass`` on a pipe falls back with a warning and "Password input may be
    echoed" — noise in exactly the unattended runs that cannot ask what it
    meant (first-run audit Q10). With no tty the line is read directly.
    """
    import getpass as getpass_mod
    import io

    from local_operator.providers.auth_cli import _callbacks_interactive
    from local_operator.providers.registry import get_provider_definition

    monkeypatch.setattr("sys.stdin", io.StringIO("sk-piped\n"))
    monkeypatch.setattr(
        getpass_mod, "getpass", lambda *a, **k: pytest.fail("getpass must not run on a pipe")
    )
    key_def = get_provider_definition("deepseek")
    assert key_def is not None
    prompt = _callbacks_interactive(key_def).on_manual_code_input
    assert prompt is not None
    assert asyncio.run(_maybe(prompt())) == "sk-piped"
    assert "echoed" not in capsys.readouterr().err
