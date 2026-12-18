"""Native tunnel-grant manager: PKCE + MFA step-up for ``wss://`` tunnel hosts.

The edge gate in front of a run-scoped tunnel host admits a WebSocket upgrade
only with a short-lived grant JWT in a ``__Host-radient-grant`` cookie plus an
exact ``Origin: https://<hostname>``. This module is the native client's half
of that grant flow (design: ``edge-gate-native-stepup-design.md``, steps 1-8):

1. derive ``(tunnel_id, hostname)`` from the ``wss://`` host,
2. serve a still-valid access token from memory,
3. silently refresh from the stored 30 d refresh token,
4. otherwise run PKCE S256 against ``POST /v1/tunnels/session/code`` with the
   owner-pinned Radient bearer,
5. on ``401 stepup_required`` surface a typed error (interactive callers relay
   the code to the desktop route, which completes the step-up and retries),
6. exchange the code for ``(access_token, refresh_token)`` JSON — the token
   endpoints answer JSON, never ``Set-Cookie``,
7. hand the dialer a ``Cookie`` + ``Origin`` pair.

Storage rules are part of the contract: the 300 s access token lives in memory
only; the refresh token goes to the OS credential store (Keychain /
secret-tool) and otherwise stays memory-only — never a plaintext file.

Failure vocabulary, one type per remedy (server bodies are never echoed —
they may carry a bearer; only status + the server's own ``code`` literal are
read):

* :class:`StepUpRequiredError` — interactive step-up pending; carries
  ``code``/``max_age``/``methods`` from the gate's answer.
* :class:`TunnelBillingRequiredError` — ``402``: the account is not
  tunnel-billing eligible. Preview enrollment does not confer it. Non-retryable.
* :class:`ReauthRequiredError` — ``403 reauth_required``: a sid-less legacy
  token cannot step up; the remedy is ``lop login radient``.
* :class:`StepUpInvalidCodeError` — ``401 invalid_code``/``code_replayed``.
  Ten consecutive wrong codes revoke the whole ``sid`` chain (S-6a), so
  callers re-prompt, never loop.
* :class:`MfaLockedError` — ``429 mfa_locked`` with ``Retry-After`` honoured.
* :class:`TunnelGrantRefusedError` — any other refusal, typed by status.
"""

from __future__ import annotations

import asyncio
import math
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any, Final, NamedTuple, Protocol

import httpx

from local_operator.providers.oauth.pkce import create_pkce_pair
from local_operator.tunnels.config import DEFAULT_API_URL

__all__ = [
    "KEYCHAIN_SERVICE",
    "GRANT_COOKIE_NAME",
    "TunnelHostMatch",
    "match_tunnel_host",
    "StepUpRequiredError",
    "TunnelBillingRequiredError",
    "ReauthRequiredError",
    "StepUpInvalidCodeError",
    "MfaLockedError",
    "TunnelGrantRefusedError",
    "RefreshTokenStore",
    "KeychainRefreshTokenStore",
    "MemoryRefreshTokenStore",
    "default_refresh_token_store",
    "TunnelGrantManager",
    "RECOVERY_CODE_WARNING",
]

#: The cookie the edge gate reads the grant JWT from. ``__Host-`` requires
#: Secure + Path=/ + no Domain, which is why the client formats it itself.
GRANT_COOKIE_NAME = "__Host-radient-grant"

#: Keychain / Secret Service service name for tunnel refresh tokens. Distinct
#: from ``mobile.auth``'s ``lop-mobile``: a tunnel grant is a different secret
#: with a different owner, and deleting the mobile password must not strand it.
KEYCHAIN_SERVICE = "lop-tunnel-grant"

#: Absolute path on macOS so a PATH-shadowed ``security`` cannot intercept tokens.
SECURITY_BIN: Final = "/usr/bin/security"

#: An access token inside this many seconds of expiry is treated as expired:
#: a dial that starts now must still be valid when the upgrade lands.
EXPIRY_SKEW_S = 60.0

#: How long a ``stepup_required`` answer is negative-cached per
#: ``(credential_id, hostname)``. Background redials (relay probe, doctor,
#: network tool) must not hammer ``/session/code`` into its rate limit while
#: the operator has not completed step-up; within the window the typed error
#: is re-raised from cache with no upstream call. An explicit interactive
#: completion clears the entry (see :meth:`TunnelGrantManager.complete_step_up`).
STEPUP_NEGATIVE_CACHE_S = 60.0

#: The tunnel-host pattern: ``<32 hex>-(lop|oc).<domain>``. Matches the edge
#: gate's own derivation; the domain part is a valid DNS suffix chain
#: (``radienthq.com``, a dev domain, …) without port, path, query, or whitespace.
_TUNNEL_HOST_RE = re.compile(
    r"^([a-f0-9]{32})-(lop|oc)\."
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?\Z"
)


class TunnelHostMatch(NamedTuple):
    """``(tunnel_id, kind, hostname)`` parsed from a tunnel ``wss://`` host."""

    tunnel_id: str
    kind: str
    hostname: str


def match_tunnel_host(host: str) -> TunnelHostMatch | None:
    """Parse a tunnel hostname, or ``None`` for any non-tunnel host.

    ``None`` is the common case for mesh dials: a plain ``wss://`` peer host
    must never acquire grant headers, so callers ask here first and only a
    match enters the grant flow.
    """
    text = str(host or "").strip().lower()
    found = _TUNNEL_HOST_RE.match(text)
    if found is None:
        return None
    return TunnelHostMatch(found.group(1), found.group(2), text)


#: The sentence every recovery-code surface must carry: using one revokes all
#: OTHER sessions, grants and trusted browsers (agent-server sends this in its
#: own refusal copy; the native prompt repeats it before submission).
RECOVERY_CODE_WARNING = (
    "Using a recovery code will sign out your other Radient sessions, grants and "
    "trusted browsers. If you only meant to confirm it's you on this device, use "
    "your authenticator app code instead."
)


class StepUpRequiredError(RuntimeError):
    """The server demands MFA step-up before minting a tunnel grant.

    Carries the gate's own ``code``/``max_age``/``methods`` so a route can
    surface them verbatim. Non-interactive callers (background redial,
    ``doctor``, the network tool) raise this immediately — never block, never
    retry in a loop — and the operator completes step-up in the desktop app.
    """

    def __init__(self, *, max_age: int | None = None, methods: tuple[str, ...] = ()) -> None:
        super().__init__(
            "Radient needs you to confirm it's you (MFA) before this tunnel can "
            "connect. Confirm in the desktop app, then connect again."
        )
        self.code = "stepup_required"
        self.max_age = max_age
        self.methods = methods


class TunnelBillingRequiredError(RuntimeError):
    """``402``: the account is not eligible for tunnel billing.

    A preview-cohort account can hold runs without being tunnel-eligible;
    preview enrollment does not confer it. Non-retryable — retrying the same
    account only re-earns the same refusal, so callers surface it once.
    """

    def __init__(self) -> None:
        super().__init__(
            "This Radient account isn't set up for tunnel connections (no tunnel "
            "billing), so the tunnel can't be reached from here. Preview access "
            "doesn't include tunnels — enable tunnel billing on the account first."
        )
        self.code = "tunnel_billing_required"
        self.status = 402
        self.retryable = False


class ReauthRequiredError(RuntimeError):
    """``403 reauth_required``: the bearer carries no ``sid``, so it cannot step up.

    Only a fresh ``lop login radient`` mints a sid-carrying token; no code the
    operator types can fix this one.
    """

    def __init__(self) -> None:
        super().__init__(
            "This Radient sign-in is too old to confirm MFA from here. Run "
            "`lop login radient` to sign in again, then connect."
        )
        self.code = "reauth_required"
        self.status = 403


class StepUpInvalidCodeError(RuntimeError):
    """``401 invalid_code`` / ``code_replayed`` from ``/v1/auth/mfa/step-up``.

    Re-prompt with this error. ``attempts_left`` is ``None`` when the server
    did not say; ten consecutive wrong codes revoke the whole ``sid`` session
    and refresh chain (S-6a), which is why callers warn and never loop blindly.
    """

    def __init__(self, server_code: str, attempts_left: int | None = None) -> None:
        self.server_code = server_code
        self.code = server_code
        self.attempts_left = attempts_left
        warning = (
            " After 10 wrong codes in a row Radient revokes this sign-in entirely, "
            "so stop and check the code before trying again."
            if attempts_left is None
            else ""
        )
        super().__init__(f"That confirmation code wasn't accepted ({server_code}).{warning}")


class MfaLockedError(RuntimeError):
    """``429 mfa_locked``: too many wrong codes; wait ``retry_after`` seconds."""

    def __init__(self, retry_after: float | None) -> None:
        self.code = "mfa_locked"
        self.status = 429
        self.retry_after = retry_after
        super().__init__(
            "Radient has locked confirmation codes for a while after too many "
            "wrong tries. Wait for the lock to expire, then try again."
        )


class TunnelGrantRefusedError(RuntimeError):
    """Any other grant/step-up refusal, typed by HTTP status, body never echoed."""

    def __init__(self, status: int, server_code: str | None = None) -> None:
        self.status = status
        self.server_code = server_code
        self.code = server_code or "grant_refused"
        super().__init__(f"Radient refused the tunnel grant (HTTP {status}).")


# ---------------------------------------------------------------------------
# Refresh-token storage: OS credential store, else memory-only. Never a file.
# ---------------------------------------------------------------------------


class RefreshTokenStore(Protocol):
    """Where the 30 d tunnel refresh token lives, keyed by ``(account, host)``."""

    def load(self, account_id: str, hostname: str) -> str | None: ...

    def save(self, account_id: str, hostname: str, refresh_token: str) -> None: ...

    def delete(self, account_id: str, hostname: str) -> None: ...


def _escape_keychain_arg(value: str) -> str:
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError("credential store argument must not contain newlines or NUL bytes")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _account_key(account_id: str, hostname: str) -> str:
    key = f"{account_id}@{hostname.lower()}"
    if "\n" in key or "\r" in key or "\x00" in key:
        raise ValueError("account key must not contain newlines or NUL bytes")
    return key


class MemoryRefreshTokenStore:
    """Process-memory refresh tokens — the headless fallback.

    On a host with no Keychain/Secret Service/DPAPI the choice is memory-only
    (re-run PKCE on restart) or a plaintext file. The design takes memory.
    """

    def __init__(self) -> None:
        self._tokens: dict[str, str] = {}
        self._lock = threading.Lock()

    def load(self, account_id: str, hostname: str) -> str | None:
        with self._lock:
            return self._tokens.get(_account_key(account_id, hostname))

    def save(self, account_id: str, hostname: str, refresh_token: str) -> None:
        with self._lock:
            self._tokens[_account_key(account_id, hostname)] = refresh_token

    def delete(self, account_id: str, hostname: str) -> None:
        with self._lock:
            self._tokens.pop(_account_key(account_id, hostname), None)


class KeychainRefreshTokenStore:
    """OS credential store via ``security`` / ``secret-tool``, stdin-carried.

    Mirrors ``mobile.auth``'s transports (value on stdin, never argv) under
    this module's own service name, one entry per ``(account, hostname)``.
    Windows DPAPI deliberately routes to the memory store: ``mobile.auth``'s
    DPAPI helper is bound to its own file path and account, and reusing it for
    a second secret would couple two unrelated stores; a Windows process
    simply re-runs PKCE on restart until a DPAPI home exists here.
    """

    def __init__(self, *, platform: str | None = None, runner: Any = None) -> None:
        self._platform = platform if platform is not None else sys.platform
        self._runner = runner or subprocess.run

    def _secret_tool(self) -> str | None:
        if self._platform in ("win32", "darwin"):
            return None
        return shutil.which("secret-tool")

    def available(self) -> bool:
        return self._platform == "darwin" or self._secret_tool() is not None

    def _run(self, argv: list[str], *, input_text: str | None = None) -> Any:
        return self._runner(argv, input=input_text, capture_output=True, text=True, timeout=10)

    def load(self, account_id: str, hostname: str) -> str | None:
        account = _account_key(account_id, hostname)
        try:
            if self._platform == "darwin":
                result = self._run(
                    [
                        SECURITY_BIN,
                        "find-generic-password",
                        "-s",
                        KEYCHAIN_SERVICE,
                        "-a",
                        account,
                        "-w",
                    ]
                )
            else:
                binary = self._secret_tool()
                if binary is None:
                    return None
                result = self._run(
                    [binary, "lookup", "service", KEYCHAIN_SERVICE, "account", account]
                )
        except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
            return None
        if result.returncode != 0:
            return None
        value = (result.stdout or "").strip()
        return value or None

    def save(self, account_id: str, hostname: str, refresh_token: str) -> None:
        if "\n" in refresh_token or "\r" in refresh_token or "\x00" in refresh_token:
            raise ValueError("refresh token must not contain newlines or NUL bytes")
        account = _account_key(account_id, hostname)
        try:
            if self._platform == "darwin":
                escaped_account = _escape_keychain_arg(account)
                escaped_secret = _escape_keychain_arg(refresh_token)
                script = (
                    f'delete-generic-password -s {KEYCHAIN_SERVICE} -a "{escaped_account}"\n'
                    f'add-generic-password -s {KEYCHAIN_SERVICE} -a "{escaped_account}" '
                    f'-w "{escaped_secret}"\n'
                )
                result = self._run([SECURITY_BIN, "-i"], input_text=script)
            else:
                binary = self._secret_tool()
                if binary is None:
                    raise OSError("secret-tool is not available")
                result = self._run(
                    [
                        binary,
                        "store",
                        "--label",
                        "lop tunnel grant",
                        "service",
                        KEYCHAIN_SERVICE,
                        "account",
                        account,
                    ],
                    input_text=refresh_token,
                )
        except (OSError, subprocess.TimeoutExpired):
            raise
        if result.returncode != 0:
            raise OSError(f"credential store write failed: {(result.stderr or '').strip()[:200]}")

    def delete(self, account_id: str, hostname: str) -> None:
        account = _account_key(account_id, hostname)
        try:
            if self._platform == "darwin":
                self._run(
                    [SECURITY_BIN, "delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account]
                )
            else:
                binary = self._secret_tool()
                if binary is not None:
                    self._run([binary, "clear", "service", KEYCHAIN_SERVICE, "account", account])
        except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
            return


def default_refresh_token_store() -> RefreshTokenStore:
    """The platform's store, or memory-only where none exists (never a file)."""
    store = KeychainRefreshTokenStore()
    if store.available():
        return store
    return MemoryRefreshTokenStore()


# ---------------------------------------------------------------------------
# The grant manager
# ---------------------------------------------------------------------------


def _body_code(payload: Any) -> str | None:
    if isinstance(payload, dict):
        code = payload.get("code")
        if isinstance(code, str) and code:
            return code
        error = payload.get("error")
        if isinstance(error, dict):
            nested = error.get("code")
            if isinstance(nested, str) and nested:
                return nested
    return None


def _result_of(payload: Any) -> dict[str, Any]:
    """The agent-server envelope's ``result`` object, or ``{}``."""
    if isinstance(payload, dict):
        result = payload.get("result")
        if isinstance(result, dict):
            return result
    return {}


def _retry_after(response: httpx.Response, payload: Any = None) -> float | None:
    from local_operator.tunnels.api import MAX_RETRY_AFTER_S, retry_after_seconds

    header_value = retry_after_seconds(response)
    if header_value is not None:
        return header_value
    sources = (
        payload if isinstance(payload, dict) else {},
        _result_of(payload),
    )
    for source in sources:
        raw = source.get("retry_after")
        if (
            isinstance(raw, (int, float))
            and not isinstance(raw, bool)
            and math.isfinite(raw)
            and 0 < raw <= MAX_RETRY_AFTER_S
        ):
            return float(raw)
    return None


class TunnelGrantManager:
    """Resolve ``(Cookie, Origin)`` grant headers for one tunnel host.

    ``credential_id`` pins the owner Radient OAuth row (the same pin
    ``tunnels.api.RadientTunnels`` uses); ``bearer`` is an async callable
    returning a fresh owner access token string. In production the route
    layer builds it from ``AuthStore.ensure_oauth_fresh_or_raise``; tests
    inject a literal. ``client`` is the httpx client all four endpoints go
    through — injected so tests drive a ``MockTransport`` and no bearer ever
    leaves via a host override: every URL is ``DEFAULT_API_URL`` + path.

    Single-flight: concurrent resolves for one ``(credential_id, hostname)``
    share one in-flight task, so a redial burst costs one PKCE exchange, not
    one per caller. ``stepup_required`` answers are negative-cached for
    :data:`STEPUP_NEGATIVE_CACHE_S` unless ``interactive=True``.
    """

    def __init__(
        self,
        *,
        credential_id: int,
        bearer: Any,
        client: httpx.AsyncClient,
        account_id: str = "",
        refresh_store: RefreshTokenStore | None = None,
        clock: Any = None,
    ) -> None:
        self.credential_id = credential_id
        self._bearer = bearer
        self._client = client
        clean_account = account_id.strip() if isinstance(account_id, str) else ""
        # Never persist a refresh token into the OS-user-global Keychain keyed
        # only by a local SQLite autoincrement row ID (credential_id): without a
        # verified immutable account binding, keep refresh tokens memory-only.
        self._account_id = clean_account or str(credential_id)
        if refresh_store is not None:
            self._store: RefreshTokenStore = refresh_store
        elif clean_account:
            self._store = default_refresh_token_store()
        else:
            self._store = MemoryRefreshTokenStore()
        self._initial_store: RefreshTokenStore = self._store
        self._clock = clock or time.time
        self._grants: dict[str, tuple[str, float]] = {}
        self._negative: dict[str, tuple[StepUpRequiredError, float]] = {}
        self._known_hosts: set[str] = set()
        self._flights: dict[str, asyncio.Task[str]] = {}
        self._lock = threading.Lock()

    # -- storage keys -------------------------------------------------------

    def _current_store(self) -> RefreshTokenStore:
        with self._lock:
            return self._store

    def _grant_key(self, hostname: str) -> str:
        return f"{self.credential_id}@{hostname.lower()}"

    # -- public surface -----------------------------------------------------

    async def grant_headers(
        self, hostname: str, *, interactive: bool = False
    ) -> tuple[dict[str, str], str]:
        """``({"Cookie": ...}, "https://<hostname>")`` for the ``wss://`` dial.

        ``interactive=False`` (the relay probe/dial, doctor, network tool):
        raise :class:`StepUpRequiredError` immediately when step-up is owed.
        ``interactive=True`` (a user-initiated connect that has just completed
        step-up via :meth:`complete_step_up`): bypasses the negative cache.
        """
        match = match_tunnel_host(hostname)
        if match is None:
            raise ValueError(f"{hostname!r} is not a Radient tunnel hostname")
        host = match.hostname
        cached = self._cached_access(host)
        if cached is not None:
            return self._headers(cached, host)
        if not interactive:
            self._raise_if_negatively_cached(host)
        token = await self._flight(host)
        return self._headers(token, host)

    def _headers(self, access_token: str, hostname: str) -> tuple[dict[str, str], str]:
        return (
            {"Cookie": f"{GRANT_COOKIE_NAME}={access_token}"},
            f"https://{hostname}",
        )

    def cached_access_token(self, hostname: str) -> str | None:
        return self._cached_access(hostname.strip().lower())

    def _cached_access(self, hostname: str) -> str | None:
        with self._lock:
            entry = self._grants.get(self._grant_key(hostname))
        if entry is None:
            return None
        token, exp = entry
        if self._clock() < exp - EXPIRY_SKEW_S:
            return token
        return None

    def _raise_if_negatively_cached(self, hostname: str) -> None:
        with self._lock:
            entry = self._negative.get(self._grant_key(hostname))
        if entry is not None and self._clock() < entry[1]:
            raise entry[0]

    def _remember_negative(self, hostname: str, error: StepUpRequiredError) -> None:
        with self._lock:
            self._negative[self._grant_key(hostname)] = (
                error,
                self._clock() + STEPUP_NEGATIVE_CACHE_S,
            )

    def _clear_negative(self, hostname: str) -> None:
        with self._lock:
            self._negative.pop(self._grant_key(hostname), None)

    async def _flight(self, hostname: str) -> str:
        key = self._grant_key(hostname)
        existing = self._flights.get(key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)
        task = asyncio.ensure_future(self._resolve(hostname))
        self._flights[key] = task

        def _cleanup(done: asyncio.Task[str]) -> None:
            if self._flights.get(key) is done:
                self._flights.pop(key, None)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def _resolve(self, hostname: str) -> str:
        match = match_tunnel_host(hostname)
        if match is None:
            raise ValueError(f"{hostname!r} is not a Radient tunnel hostname")
        with self._lock:
            self._known_hosts.add(match.hostname)
        # Step 3: silent refresh first — no step-up is owed on that path.
        refreshed = await self._try_refresh(hostname)
        if refreshed is not None:
            return refreshed
        # Steps 4-6: PKCE. One step-up completion retries /session/code once
        # inside complete_step_up; a plain resolve never loops.
        return await self._pkce_exchange(match)

    async def _try_refresh(self, hostname: str) -> str | None:
        store = self._current_store()
        refresh_token = await asyncio.to_thread(store.load, self._account_id, hostname)
        if not refresh_token:
            return None
        response = await self._client.post(
            DEFAULT_API_URL + "/v1/tunnels/session/refresh",
            json={"refresh_token": refresh_token, "hostname": hostname},
            timeout=30,
            follow_redirects=False,
        )
        if response.status_code == 402:
            raise TunnelBillingRequiredError()
        if response.status_code == 401:
            # Expired/revoked/version-bumped: drop the stale token, fall to PKCE.
            await asyncio.to_thread(store.delete, self._account_id, hostname)
            return None
        if not 200 <= response.status_code < 300:
            raise TunnelGrantRefusedError(response.status_code, _body_code(self._json(response)))
        return await self._accept_token_response(response, hostname)

    async def _pkce_exchange(self, match: TunnelHostMatch) -> str:
        verifier, challenge = create_pkce_pair()
        state = secrets.token_urlsafe(32)
        body = {
            "tunnel_id": match.tunnel_id,
            "hostname": match.hostname,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        response = await self._request_code(body)
        if response.status_code == 402:
            raise TunnelBillingRequiredError()
        if response.status_code == 401 and _body_code(self._json(response)) == "stepup_required":
            error = self._stepup_error(response)
            self._remember_negative(match.hostname, error)
            raise error
        if not 200 <= response.status_code < 300:
            raise TunnelGrantRefusedError(response.status_code, _body_code(self._json(response)))
        code = _result_of(self._json(response)).get("code")
        if not isinstance(code, str) or not code:
            raise TunnelGrantRefusedError(response.status_code, "code_missing")
        return await self._exchange_code(code, verifier, match.hostname)

    async def _request_code(self, body: dict[str, Any]) -> httpx.Response:
        token = await self._owner_token()
        return await self._client.post(
            DEFAULT_API_URL + "/v1/tunnels/session/code",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
            follow_redirects=False,
        )

    async def _exchange_code(self, code: str, verifier: str, hostname: str) -> str:
        response = await self._client.post(
            DEFAULT_API_URL + "/v1/tunnels/session/token",
            json={"code": code, "code_verifier": verifier, "hostname": hostname},
            timeout=30,
            follow_redirects=False,
        )
        if response.status_code == 402:
            raise TunnelBillingRequiredError()
        if not 200 <= response.status_code < 300:
            raise TunnelGrantRefusedError(response.status_code, _body_code(self._json(response)))
        return await self._accept_token_response(response, hostname)

    async def _accept_token_response(self, response: httpx.Response, hostname: str) -> str:
        payload = self._json(response)
        flat = payload if isinstance(payload, dict) else {}
        result = _result_of(payload)
        merged: dict[str, Any] = {**flat, **result}
        access = merged.get("access_token")
        if not isinstance(access, str) or not access:
            raise TunnelGrantRefusedError(response.status_code, "token_missing")
        exp = merged.get("exp")
        expires = (
            float(exp)
            if isinstance(exp, (int, float)) and not isinstance(exp, bool)
            else self._clock() + 300.0
        )
        with self._lock:
            self._known_hosts.add(hostname)
            self._grants[self._grant_key(hostname)] = (access, expires)
            self._negative.pop(self._grant_key(hostname), None)
        refresh = merged.get("refresh_token")
        if isinstance(refresh, str) and refresh:
            store = self._current_store()
            try:
                await asyncio.to_thread(store.save, self._account_id, hostname, refresh)
            except Exception:  # noqa: BLE001 — memory-only fallback keeps the grant usable
                with self._lock:
                    if self._store is store:
                        self._store = MemoryRefreshTokenStore()
                    fallback = self._store
                fallback.save(self._account_id, hostname, refresh)
        return access

    async def _owner_token(self) -> str:
        bearer = self._bearer
        if callable(bearer):
            token = bearer()
            if asyncio.iscoroutine(token):
                token = await token
        else:
            token = bearer
        if not isinstance(token, str) or not token:
            raise TunnelGrantRefusedError(401, "owner_token_unavailable")
        return token

    def _stepup_error(self, response: httpx.Response) -> StepUpRequiredError:
        payload = self._json(response)
        flat = payload if isinstance(payload, dict) else {}
        max_age = flat.get("max_age")
        methods = flat.get("methods")
        return StepUpRequiredError(
            max_age=(
                int(max_age)
                if isinstance(max_age, (int, float)) and not isinstance(max_age, bool)
                else None
            ),
            methods=(
                tuple(m for m in methods if isinstance(m, str)) if isinstance(methods, list) else ()
            ),
        )

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            return None

    # -- step-up completion (the desktop route's write) ---------------------

    async def complete_step_up(
        self,
        hostname: str,
        *,
        code: str | None = None,
        recovery_code: str | None = None,
    ) -> dict[str, Any]:
        """POST ``/v1/auth/mfa/step-up`` on the pinned credential, then retry once.

        Exactly one of ``code`` / ``recovery_code``. On success the negative
        cache entry clears and the PKCE exchange is retried ONCE (the fresh
        ``stepup_at`` stamp on the same ``sid`` admits ``/session/code``).
        Returns the step-up result plus ``hostname``: ``method``,
        ``stepup_fresh_until``, ``recovery_codes_left`` when the server sent
        them. No upstream body is echoed back beyond those fields.
        """
        clean_code = code.strip() if code is not None else None
        clean_recovery = recovery_code.strip() if recovery_code is not None else None
        if bool(clean_code) == bool(clean_recovery):
            raise ValueError("Submit exactly one of code or recovery_code.")
        match = match_tunnel_host(hostname)
        if match is None:
            raise ValueError(f"{hostname!r} is not a Radient tunnel hostname")
        host = match.hostname
        token = await self._owner_token()
        body: dict[str, Any] = (
            {"code": clean_code} if clean_code else {"recovery_code": clean_recovery}
        )
        response = await self._client.post(
            DEFAULT_API_URL + "/v1/auth/mfa/step-up",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
            follow_redirects=False,
        )
        payload = self._json(response)
        server_code = _body_code(payload)
        status = response.status_code
        if status == 429 or server_code == "mfa_locked":
            raise MfaLockedError(_retry_after(response, payload))
        if status == 403 and server_code == "reauth_required":
            raise ReauthRequiredError()
        if status == 401 and server_code in ("invalid_code", "code_replayed"):
            attempts = None
            if isinstance(payload, dict):
                raw = payload.get("attempts_left")
                if isinstance(raw, int) and not isinstance(raw, bool):
                    attempts = raw
            raise StepUpInvalidCodeError(server_code, attempts)
        if not 200 <= status < 300:
            raise TunnelGrantRefusedError(status, server_code)
        result = _result_of(payload)
        flat = payload if isinstance(payload, dict) else {}
        merged: dict[str, Any] = {**flat, **result}
        self._clear_negative(host)
        with self._lock:
            self._known_hosts.add(host)
        # Coordinate with _flights so a concurrent dial shares this post-step-up
        # PKCE exchange rather than launching a second one. Wait out any older
        # pre-step-up flight first if one is still settling.
        key = self._grant_key(host)
        existing = self._flights.get(key)
        if existing is not None and not existing.done():
            try:
                await asyncio.shield(existing)
                out: dict[str, Any] = {"hostname": host}
                for field in ("method", "stepup_fresh_until", "recovery_codes_left"):
                    if field in merged:
                        out[field] = merged[field]
                return out
            except StepUpRequiredError:
                pass
        flight = self._flights.get(key)
        if flight is None or flight.done():
            flight = asyncio.ensure_future(self._pkce_exchange(match))
            self._flights[key] = flight

            def _cleanup(done: asyncio.Task[str]) -> None:
                if self._flights.get(key) is done:
                    self._flights.pop(key, None)
                if not done.cancelled():
                    done.exception()

            flight.add_done_callback(_cleanup)
        await asyncio.shield(flight)
        out = {"hostname": host}
        for field in ("method", "stepup_fresh_until", "recovery_codes_left"):
            if field in merged:
                out[field] = merged[field]
        return out

    def forget(self, hostname: str) -> None:
        """Drop cached grant, negative entry, and stored refresh token (sign-out/revocation)."""
        host = hostname.strip().lower()
        with self._lock:
            self._grants.pop(self._grant_key(host), None)
            self._negative.pop(self._grant_key(host), None)
            self._known_hosts.discard(host)
            store = self._store
            initial_store = self._initial_store
        store.delete(self._account_id, host)
        if initial_store is not store:
            try:
                initial_store.delete(self._account_id, host)
            except Exception:  # noqa: BLE001 — primary fallback delete must not block forget
                pass

    def forget_all(self) -> None:
        """Drop every cached grant, negative entry, and known refresh token for this manager."""
        with self._lock:
            hosts = set(self._known_hosts)
            for key in list(self._grants) + list(self._negative):
                if "@" in key:
                    hosts.add(key.split("@", 1)[1])
            self._grants.clear()
            self._negative.clear()
            self._known_hosts.clear()
        for host in hosts:
            self.forget(host)


def bearer_from_auth_store(store: Any, credential_id: int) -> Any:
    """An async bearer callable over ``AuthStore.ensure_oauth_fresh_or_raise``.

    The seam the daemon route uses: it pins the credential, refreshes it the
    same way ``tunnels.api.RadientTunnels.request`` does, and never lets a
    token reach a response body. Raises ``TunnelGrantRefusedError`` / ``LoginRequired``
    wrapped by the caller (see the route's refusal mapping).
    """

    async def _bearer() -> str:
        from local_operator.providers.auth_store import (
            AuthStoreError,
            CredentialInvalidError,
        )
        from local_operator.tunnels.errors import LoginRequired

        try:
            credentials = await store.ensure_oauth_fresh_or_raise(credential_id)
        except CredentialInvalidError as failure:
            raise LoginRequired("The tunnel's Radient login could not be refreshed.") from failure
        except AuthStoreError as failure:
            raise TunnelGrantRefusedError(502, "auth_store_error") from failure
        token = credentials.get("access") if isinstance(credentials, Mapping) else None
        if not isinstance(token, str) or not token:
            raise LoginRequired("The tunnel's Radient login expired; log in again.")
        return token

    return _bearer
