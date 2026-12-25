"""Radient OAuth 2.0 PKCE flow.

Provides interactive browser-based OAuth authentication for Radient via
console.radienthq.com/oauth/authorize and api.radienthq.com/v1/auth/oauth/token.
Supports rolling refresh tokens to keep the user signed in indefinitely as long
as they remain active.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import time
import urllib.parse
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, SupportsIndex

import httpx

from local_operator.async_http import tls_options
from local_operator.clients.radient_attribution import radient_client_headers
from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
from local_operator.harness.types import AbortSignal
from local_operator.providers.oauth.callback_server import (
    CallbackFlowOptions,
    LoginCallbacks,
    LoginCancelledError,
    LoginError,
    OAuthCallbackFlow,
    RefreshNotSentError,
    raise_for_refresh_failure,
)
from local_operator.providers.oauth.pkce import create_pkce_pair

if TYPE_CHECKING:
    from local_operator.vault_agent.transfer_signin import (
        TransferSignIn,
        _PendingInstall,
    )


def _env(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val else default


logger = logging.getLogger(__name__)

CLIENT_ID = _env("RADIENT_OAUTH_CLIENT_ID", "lop")
_NATIVE_AUTHORIZE_URL = "https://console.radienthq.com/oauth/authorize"
AUTHORIZE_URL = _env("RADIENT_OAUTH_AUTHORIZE_URL", _NATIVE_AUTHORIZE_URL)
TOKEN_URL = _env("RADIENT_OAUTH_TOKEN_URL", "https://api.radienthq.com/v1/auth/oauth/token")

CALLBACK_PORT = 54549
CALLBACK_PATH = "/callback"
_IDENTITY_TIMEOUT = 10.0
EXPIRY_SKEW_MS = 5 * 60 * 1000  # 5 minutes skew
#: 10-minute loopback callback timeout so users prompted for inline org MFA
#: enrollment (install authenticator app + verify TOTP + save recovery codes +
#: authorize) can finish in one pass (RFC §5.3 / D-11). Bounded below
#: DesktopAuth.LOGIN_TIMEOUT_S (900 s).
RADIENT_OAUTH_TIMEOUT_SECONDS = 600.0


def _refresh_skew_ms(expires_in_ms: int) -> int:
    """Bound refresh skew proportionally to token lifetime (RFC GAP-3 / §5.3).

    Near an org MFA grace deadline, agent-server clamps short-lived access
    tokens below 1 hour. Subtracting a fixed 5-minute skew from a <=5-minute
    token immediately marks it expired and triggers a refresh loop; capping
    skew at 25% of lifetime keeps the token usable until the server's
    skew-refusal floor takes over.
    """
    if expires_in_ms <= 0:
        return 0
    return min(EXPIRY_SKEW_MS, expires_in_ms // 4)


class RadientLoginDisabled(LoginError):
    """Known local preserved-disable outcome; hosts must not expose raw errors."""

    def __init__(self) -> None:
        # Round 2, D2: "unavailable" belongs to retained/unverified rows. This
        # row is disabled, and the message is the only text a generic host can
        # print, so it names the real outcome and says nothing else moved.
        super().__init__(
            "Sign-in verified. This Radient sign-in stays disabled; "
            "its saved state was preserved."
        )


_LOGIN_ISSUER = object()


class _VerifiedRadientLogin(dict[str, Any]):
    """Ephemeral flow provenance, deliberately lost on dict/JSON copying.

    This is not a persistent proof flag or a boundary against arbitrary Python
    execution. Only a successful canonical exchange + authenticated /me response
    issues it; hosts consume it after their cancellation check, once.
    """

    def __init__(self, payload: dict[str, Any], signal: AbortSignal | None, issuer: object) -> None:
        if issuer is not _LOGIN_ISSUER:
            raise LoginError("Radient login completion was not verified")
        super().__init__(payload)
        self._issued = deepcopy(payload)
        self._signal = signal
        self._consumed = False
        # Not a payload field. Only the actual credential commit can publish
        # a verified transfer set; copying or discarding a login loses it.
        self._transfer_commit: Callable[[int, str], None] | None = None
        # A host must finish the login promptly, not retain authority for a
        # later unrelated UI action after the account/session context changes.
        self._deadline = time.monotonic() + 60.0

    def __copy__(self) -> dict[str, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return deepcopy(dict(self), memo)

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:
        # Background transports may copy credentials, not completion authority.
        raise TypeError("A verified Radient completion cannot be serialized")

    def consume(self) -> dict[str, Any]:
        return self._consume_for_storage()[0]

    def _consume_for_storage(self) -> tuple[dict[str, Any], Callable[[int, str], None] | None]:
        if self._consumed:
            raise LoginError("Radient login completion was already consumed")
        self._consumed = True
        commit, self._transfer_commit = self._transfer_commit, None
        if self._signal is not None and self._signal.aborted:
            raise LoginCancelledError(self._signal.reason or "Login cancelled")
        if time.monotonic() > self._deadline:
            raise LoginError("Radient login completion expired; sign in again")
        if self != self._issued:
            raise LoginError("Radient login completion changed after verification")
        return deepcopy(self._issued), commit


def _consume_for_storage(
    result: dict[str, Any],
) -> tuple[dict[str, Any], Callable[[int, str], None] | None]:
    if not isinstance(result, _VerifiedRadientLogin) or type(result) is not _VerifiedRadientLogin:
        raise LoginError("Radient login requires a verified interactive completion")
    return result._consume_for_storage()


def consume_verified_login(result: dict[str, Any]) -> dict[str, Any]:
    return _consume_for_storage(result)[0]


class RadientOAuthFlow(OAuthCallbackFlow):
    """Authorization-code + PKCE against Radient with a loopback callback."""

    def __init__(
        self,
        callbacks: LoginCallbacks | None = None,
        *,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
        manual_input_only: bool = False,
        http_client: httpx.AsyncClient | None = None,
        transfer_signin: TransferSignIn | None = None,
    ) -> None:
        super().__init__(
            CallbackFlowOptions(
                preferred_port=CALLBACK_PORT,
                callback_path=CALLBACK_PATH,
                timeout_seconds=RADIENT_OAUTH_TIMEOUT_SECONDS,
                manual_input_only=manual_input_only,
                provider_label="Radient",
            ),
            callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        self._verifier: str | None = None
        self._http = http_client
        # Capture the actual exchange destination, not a later config/default
        # lookup. Only the published canonical issuer-to-hub contract is known.
        self._token_url = TOKEN_URL
        self._hub = canonical_hub_for_token_url(self._token_url)
        self._transfer = transfer_signin
        self._pending: tuple[str, _PendingInstall] | None = None
        self._attempt = object()

    def _native(self, attempt: object, redirect_uri: str) -> bool:
        from local_operator.vault_agent.transfer_signin import (
            NATIVE_CLIENT,
            NATIVE_REDIRECT,
        )

        # Existing OAuth overrides and loopback port fallback remain available
        # for ordinary login, but can never redirect the protected transcript.
        return (
            self._attempt is attempt
            and not (self._signal and self._signal.aborted)
            and self._hub == DEFAULT_RADIENT_API_BASE_URL
            and AUTHORIZE_URL == _NATIVE_AUTHORIZE_URL
            and CLIENT_ID == NATIVE_CLIENT
            and redirect_uri == NATIVE_REDIRECT
        )

    async def run(self) -> dict[str, Any]:
        try:
            return await super().run()
        finally:
            # Includes timeout and cancellation before token exchange.
            self._pending = None
            self._verifier = None

    async def _await_code(self) -> tuple[str, str]:
        code, state = await super()._await_code()
        if not state:
            # The ordinary paste fallback substitutes the sent state for an
            # omitted one. That is not a state-bound protected callback.
            self._pending = None
        return code, state

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        verifier, challenge = create_pkce_pair()
        self._verifier = verifier
        self._pending = None
        self._attempt = attempt = object()
        params = {
            "response_type": "code",
            "client_id": CLIENT_ID,
            "redirect_uri": redirect_uri,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "scope": "openid profile email offline_access",
        }
        if self._transfer is not None and state and self._native(attempt, redirect_uri):
            try:
                # The proof cannot outlive this callback. Bound each optional
                # port call like /me, not by the entire interactive window.
                lifetime = self.options.timeout_seconds
                async with asyncio.timeout(min(lifetime, _IDENTITY_TIMEOUT)):
                    pending = await self._transfer._begin(
                        hashlib.sha256(verifier.encode("ascii")).digest(),
                        int(time.time() + lifetime),
                        lambda: self._native(attempt, redirect_uri),
                    )
                if pending is not None and self._native(attempt, redirect_uri):
                    self._pending = (state, pending)
                    params["inbox_commitment"] = pending.commitment
            except Exception:  # noqa: BLE001 - never expose private failure details
                logger.debug("Native transfer registration unavailable")
        return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        if not self._verifier:
            raise LoginError("PKCE verifier is missing from session state")

        # Detach before the first await: failure, concurrent redemption or a
        # second login must not be able to complete this installation later.
        verifier, self._verifier = self._verifier, None
        pending, self._pending = self._pending, None
        attempt = self._attempt
        if self._signal is not None and self._signal.aborted:
            raise LoginCancelledError(self._signal.reason or "Login cancelled")
        hub = self._hub
        token_url = self._token_url
        if hub is None or token_url != hub + "/auth/oauth/token":
            raise LoginError("Radient token endpoint has no trusted API hub binding")

        payload = {
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        }

        async def _call(client: httpx.AsyncClient) -> httpx.Response:
            return await client.post(
                token_url,
                json=payload,
                headers={"Content-Type": "application/json", **radient_client_headers()},
                timeout=30.0,
                follow_redirects=False,
            )

        try:
            if self._http is not None:
                resp = await _call(self._http)
            else:
                async with httpx.AsyncClient(**tls_options()) as client:
                    resp = await _call(client)
        except httpx.HTTPError as failure:
            if self._signal is not None and self._signal.aborted:
                raise LoginCancelledError(self._signal.reason or "Login cancelled") from failure
            raise LoginError("Radient token exchange did not complete") from failure

        if self._signal is not None and self._signal.aborted:
            raise LoginCancelledError(self._signal.reason or "Login cancelled")
        if resp.status_code != 200:
            # A provider error body can contain credential material.
            raise LoginError(f"Radient token exchange failed: HTTP {resp.status_code}")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("object required")
            lifetime = data.get("expires_in", 3600)
            if isinstance(lifetime, bool) or not isinstance(lifetime, (int, str)):
                raise ValueError("invalid lifetime")
            expires_in = int(lifetime)
            if expires_in <= 0:
                raise ValueError("invalid lifetime")
        except (ValueError, TypeError) as failure:
            raise LoginError("Radient token exchange returned an invalid response") from failure
        access_token = data.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            raise LoginError("Radient token response missing access_token")

        expires_in_ms = expires_in * 1000
        expires_at = int(time.time() * 1000) + expires_in_ms - _refresh_skew_ms(expires_in_ms)

        account_id = await verify_canonical_account(
            access_token, http_client=self._http, signal=self._signal
        )

        refresh_token = data.get("refresh_token")
        credentials = {
            **identity_from_token_response(data),
            "account_id": account_id,
            "api_endpoint": hub,
            # Declared type avoids structural guessing in AuthStore.upsert_credential.
            "type": "oauth",
            # AuthStore standard keys.
            "access": access_token,
            "refresh": refresh_token,
            # Retain OAuth token response keys for compatibility.
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires": expires_at,
            "authorized_at": int(time.time() * 1000),
            "token_type": data.get("token_type", "Bearer"),
            "scope": data.get("scope", ""),
        }
        # Construct this before the optional handoff: a slow protected port
        # cannot extend the existing host admission window.
        result = _VerifiedRadientLogin(credentials, self._signal, _LOGIN_ISSUER)
        if (
            pending is not None
            and self._transfer is not None
            and state == pending[0]
            and code
            and self._native(attempt, redirect_uri)
            and pending[1].s256 == hashlib.sha256(verifier.encode("ascii")).digest()
        ):
            try:
                # Lookup uses digests only. The redeemed verifier is needed
                # solely for Console activation after pinned prepare verification;
                # never forward the code, token, labels or token-response fields.
                deadline = result._deadline
                remaining = min(_IDENTITY_TIMEOUT, pending[1].expires_at - time.time())
                bind_session: Callable[[str], contextlib.AbstractContextManager[Any]] | None = (
                    getattr(self._transfer.backchannel, "_bind_native_session", None)
                )
                session_cm: contextlib.AbstractContextManager[Any] = (
                    bind_session(access_token)
                    if callable(bind_session)
                    else contextlib.nullcontext()
                )
                async with asyncio.timeout(remaining):
                    with session_cm:
                        result._transfer_commit = await self._transfer._finish(
                            pending[1],
                            hashlib.sha256(code.encode("utf-8")).digest(),
                            verifier.encode("ascii"),
                            account_id,
                            lambda: self._native(attempt, redirect_uri)
                            and time.monotonic() < deadline,
                        )
            except Exception:  # noqa: BLE001 - never retry or expose private failure details
                logger.debug("Native transfer pairing unavailable")
            if self._signal is not None and self._signal.aborted:
                raise LoginCancelledError(self._signal.reason or "Login cancelled")
        return result


def canonical_hub_for_token_url(token_url: str) -> str | None:
    """The one published token-issuer to API-hub binding, with no URL guessing."""
    return (
        DEFAULT_RADIENT_API_BASE_URL
        if token_url == DEFAULT_RADIENT_API_BASE_URL + "/auth/oauth/token"
        else None
    )


async def verify_canonical_account(
    access_token: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    signal: AbortSignal | None = None,
) -> str:
    """Authenticate one local bearer at canonical /me; never a label/JWT proof.

    Shared by login exchange and dormant file-device approval so neither
    can diverge on redirects, response status, or exact account identity.
    This returns an account id, NOT the single-use login completion issuer.
    Callers still own exact-row/incarnation checks around the network await.
    """
    hub = DEFAULT_RADIENT_API_BASE_URL

    # The committed server contract (8c2a35ac, MeHandlerEcho) authenticates
    # this fresh bearer, loads its account, and returns matching IDs. JWT
    # labels are display metadata only, never the account admission proof.
    async def _profile(client: httpx.AsyncClient) -> httpx.Response:
        return await client.get(
            hub + "/me",
            headers={"Authorization": f"Bearer {access_token}", **radient_client_headers()},
            timeout=_IDENTITY_TIMEOUT,
            follow_redirects=False,
        )

    try:
        if http_client is not None:
            profile = await _profile(http_client)
        else:
            async with httpx.AsyncClient(**tls_options()) as client:
                profile = await _profile(client)
        if signal is not None and signal.aborted:
            raise LoginCancelledError(signal.reason or "Login cancelled")
        if profile.status_code != 200:
            raise LoginError(f"Radient identity verification failed: HTTP {profile.status_code}")
        body = profile.json()
        result = body.get("result") if isinstance(body, dict) else None
        identity = result.get("identity") if isinstance(result, dict) else None
        account = result.get("account") if isinstance(result, dict) else None
        account_id = identity.get("account_id") if isinstance(identity, dict) else None
        actual_id = account.get("id") if isinstance(account, dict) else None
        if (
            not isinstance(account_id, str)
            or not account_id.strip()
            or account_id != account_id.strip()
            or account_id != actual_id
        ):
            raise LoginError("Radient identity verification returned an invalid account binding")
    except (httpx.HTTPError, ValueError) as failure:
        if signal is not None and signal.aborted:
            raise LoginCancelledError(signal.reason or "Login cancelled") from failure
        raise LoginError("Radient identity verification did not complete") from failure

    return account_id


def identity_from_token_response(data: dict[str, Any]) -> dict[str, Any]:
    """``email``/``name``/``account_id`` from the token response's ``id_token``.

    Radient's token endpoint mints an ``id_token`` on both the
    authorization-code and the refresh grant, carrying ``sub`` (the Radient
    account id), ``email`` and ``name`` (``agent-server``
    ``internal/services/auth_service.go``, the ``idTokenClaims`` maps). The
    login used to drop it, so the install knew WHO had signed in only by
    asking — and Aida's first conversation asked for an email the sign-in had
    just proved (audit A5/A6). Decoded WITHOUT signature verification for the
    reason ``openai.decode_jwt_claims`` documents (straight from the IdP's own
    token endpoint over TLS); the claims are an identity LABEL, never an
    authorization input.

    ``account_id`` also gives the auth store a real dedupe key instead of the
    per-provider ``oauth:radient`` constant, so two Radient accounts on one
    machine stop collapsing onto one row. Best-effort: a missing or malformed
    token answers ``{}`` and the login proceeds exactly as before.
    """
    token = data.get("id_token")
    if not isinstance(token, str) or not token:
        return {}
    try:
        from local_operator.providers.oauth.openai import decode_jwt_claims

        claims = decode_jwt_claims(token)
    except LoginError:
        return {}
    identity: dict[str, Any] = {}
    email = claims.get("email")
    if isinstance(email, str) and email.strip():
        identity["email"] = email.strip()
    name = claims.get("name")
    if isinstance(name, str) and name.strip():
        identity["name"] = name.strip()
    sub = claims.get("sub")
    if isinstance(sub, str) and sub.strip():
        identity["account_id"] = sub.strip()
    return identity


async def refresh_radient_token(
    credentials: dict[str, Any],
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Refresh a Radient access token using rolling refresh token."""
    token_url = TOKEN_URL
    if token_url != DEFAULT_RADIENT_API_BASE_URL + "/auth/oauth/token" or credentials.get(
        "api_endpoint"
    ) not in (None, "", DEFAULT_RADIENT_API_BASE_URL):
        # A background refresh cannot move a grant to another issuer or infer
        # a new hub. Unknown legacy metadata remains unknown until sign-in.
        # Pre-send by construction: nothing below this line has touched a
        # socket, so the store must not keep its send marker over this refusal.
        raise RefreshNotSentError("Radient refresh endpoint has no trusted API hub binding")
    # Check both standard 'refresh' and compatibility 'refresh_token' keys
    refresh_token = credentials.get("refresh") or credentials.get("refresh_token")
    if not refresh_token:
        raise RefreshNotSentError("No refresh token stored for Radient")

    payload = {
        "grant_type": "refresh_token",
        "client_id": CLIENT_ID,
        "refresh_token": refresh_token,
    }

    async def _call(client: httpx.AsyncClient) -> httpx.Response:
        return await client.post(
            token_url,
            json=payload,
            headers={"Content-Type": "application/json", **radient_client_headers()},
            timeout=30.0,
            follow_redirects=False,
        )

    if http_client is not None:
        resp = await _call(http_client)
    else:
        async with httpx.AsyncClient(**tls_options()) as client:
            resp = await _call(client)

    if resp.status_code != 200:
        # Radient's wording predates the shared helper and is preserved
        # verbatim: an error string is what a user greps for and quotes, so
        # classification must not restyle it.
        raise_for_refresh_failure(
            "Radient",
            resp.status_code,
            resp.text,
            message=f"Radient refresh failed: HTTP {resp.status_code} {resp.text}",
        )

    data = resp.json()
    access_token = data.get("access_token")
    if not access_token:
        raise LoginError("Radient refresh response missing access_token")

    raw_expires = data.get("expires_in", 3600)
    if isinstance(raw_expires, bool) or not isinstance(raw_expires, (int, float, str)):
        raw_expires = 3600
    try:
        expires_s = float(raw_expires)
        if not math.isfinite(expires_s):
            raise ValueError("non-finite expires_in")
        expires_in_ms = int(expires_s * 1000)
    except (ValueError, TypeError, OverflowError):
        expires_in_ms = 3600 * 1000
    if expires_in_ms <= 0:
        expires_in_ms = 3600 * 1000
    expires_at = int(time.time() * 1000) + expires_in_ms - _refresh_skew_ms(expires_in_ms)

    # If server rotated the refresh token, save new one; otherwise retain existing
    new_refresh = data.get("refresh_token") or refresh_token

    merged = dict(credentials)
    # The refresh grant re-mints the id_token, so a name changed in the
    # console reaches the stored label on the next refresh.
    labels = identity_from_token_response(data)
    # Refresh can update display labels, not switch or newly admit an account.
    # The verified account/hub binding survives until another explicit login.
    labels.pop("account_id", None)
    merged.update(labels)
    merged.update(
        {
            "type": "oauth",
            "access": access_token,
            "refresh": new_refresh,
            "access_token": access_token,
            "refresh_token": new_refresh,
            "expires": expires_at,
        }
    )
    # Preserve original authorized_at timestamp if present
    if "authorized_at" in credentials:
        merged["authorized_at"] = credentials["authorized_at"]
    return merged


async def login_radient(
    callbacks: LoginCallbacks | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
    signal: AbortSignal | None = None,
    open_browser: Callable[[str], None] | None = None,
    manual_input_only: bool = False,
    config_dir: Path | None = None,
    transfer_signin: TransferSignIn | None = None,
) -> dict[str, Any]:
    """Interactive Radient login via browser OAuth 2.0 PKCE."""
    if transfer_signin is None:
        from local_operator.paths import config_dir as default_config_dir
        from local_operator.vault_agent import transfer_wire
        from local_operator.vault_agent.transfer_runtime import build_transfer_signin
        from local_operator.vault_agent.transfer_signin import NATIVE_CLIENT

        pin = transfer_wire.BRIDGE_PIN
        api_base = canonical_hub_for_token_url(TOKEN_URL)
        if (
            pin is not None
            and api_base is not None
            and api_base == pin.api_base
            and AUTHORIZE_URL == _NATIVE_AUTHORIZE_URL
            and CLIENT_ID == NATIVE_CLIENT
        ):
            root = Path(config_dir) if config_dir is not None else default_config_dir()
            transfer_signin = build_transfer_signin(root, http_client=http_client)
    flow = RadientOAuthFlow(
        callbacks,
        open_browser=open_browser,
        signal=signal,
        manual_input_only=manual_input_only,
        http_client=http_client,
        transfer_signin=transfer_signin,
    )
    return await flow.run()
