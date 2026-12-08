"""Google AI Ultra Desktop grants. Plan OAuth is not Vertex or Gemini API-key auth."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from local_operator.harness.types import AbortSignal
from local_operator.i18n.keys import providers_google_ai_ultra as messages
from local_operator.i18n.messages import render_resolved
from local_operator.i18n.text import active_locale
from local_operator.providers.oauth.callback_server import (
    CallbackFlowOptions,
    ConfigurationError,
    InvalidGrantError,
    LoginCallbacks,
    LoginError,
    OAuthCallbackFlow,
    RefreshNotSentError,
)
from local_operator.providers.oauth.pkce import create_pkce_pair

PROVIDER = "google-ai-ultra"
LABEL = "Google AI Ultra"
CLIENT_ID_ENV = "LOP_GOOGLE_AI_ULTRA_OAUTH_CLIENT_ID"
CLIENT_SECRET_ENV = "LOP_GOOGLE_AI_ULTRA_OAUTH_CLIENT_SECRET"
# Radient-owned Desktop registration in local-operator-oauth-radient. This
# public identifier isn't a secret and does not imply Google production approval.
REGISTERED_DESKTOP_CLIENT_ID: str | None = (
    "87279309237-jpmal73k06f33lslftcksm78tfqu6ba0.apps.googleusercontent.com"
)
_CLIENT_ID = re.compile(r"[A-Za-z0-9_-]+\.apps\.googleusercontent\.com", re.ASCII)
AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
QUOTA_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
SCOPES = f"openid email {QUOTA_SCOPE}"
_ENROLLMENT_TTL_MS = 7 * 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class DesktopClient:
    """Public Desktop client registration; some registrations require a paired value."""

    client_id: str
    client_secret: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not _CLIENT_ID.fullmatch(self.client_id):
            raise ConfigurationError(render_resolved(messages.oauth_client_not_configured()))

    @classmethod
    def configured(cls) -> DesktopClient:
        return cls(
            (os.environ.get(CLIENT_ID_ENV) or REGISTERED_DESKTOP_CLIENT_ID or "").strip(),
            os.environ.get(CLIENT_SECRET_ENV) or None,
        )

    def token_fields(self) -> dict[str, str]:
        result = {"client_id": self.client_id}
        if self.client_secret:
            result["client_secret"] = self.client_secret
        return result


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode(data: str) -> bytes:
    return base64.b64decode(data + "=" * (-len(data) % 4), altchars=b"-_", validate=True)


def _encoded_object(obj: dict[str, Any]) -> str:
    return _encode(json.dumps(obj, separators=(",", ":")).encode())


def _exchange_error() -> LoginError:
    return LoginError(render_resolved(messages.oauth_exchange_failed()))


def _reauth_text() -> str:
    from local_operator.providers.failover import sign_in_required_text

    return sign_in_required_text(PROVIDER, None, locale=active_locale())


def _grant_expired() -> InvalidGrantError:
    return InvalidGrantError(_reauth_text())


def _dpop_proof(key: ec.EllipticCurvePrivateKey, *, code: str | None, nonce: str | None) -> str:
    public = key.public_key().public_numbers()
    jwk = {
        "kty": "EC",
        "crv": "P-256",
        "x": _encode(public.x.to_bytes(32, "big")),
        "y": _encode(public.y.to_bytes(32, "big")),
    }
    # Google requires SHA-256(code) for *code* exchange incl. a nonce challenge;
    # each refresh (including a challenged retry) uses an independent jti.
    claims = {
        "jti": _encode(hashlib.sha256(code.encode()).digest()) if code else secrets.token_urlsafe(),
        "htm": "POST",
        "htu": TOKEN_URL,
        "iat": int(time.time()),
        **({"nonce": nonce} if nonce else {}),
    }
    protected = _encoded_object({"typ": "dpop+jwt", "alg": "ES256", "jwk": jwk})
    signed = f"{protected}.{_encoded_object(claims)}"
    r, s = decode_dss_signature(key.sign(signed.encode("ascii"), ec.ECDSA(hashes.SHA256())))
    return f"{signed}.{_encode(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _seconds(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise _exchange_error()
    try:
        seconds = int(value)
    except ValueError:
        raise _exchange_error() from None
    if seconds < 0:
        raise _exchange_error()
    return seconds


def _grant_deadline(data: dict[str, Any], now_ms: int) -> int | None:
    # An explicit Google deadline wins. A refresh that omits it never extends
    # the original consent window, even if Google rotated the refresh token.
    if "refresh_token_expires_in" not in data:
        return None
    return now_ms + _seconds(data["refresh_token_expires_in"]) * 1000


def _token_string(value: object) -> str | None:
    # Accept only header/form-safe token values, not arbitrary upstream text.
    if isinstance(value, str) and value and all(33 <= ord(c) <= 126 for c in value):
        return value
    return None


async def _token_request(
    http: httpx.AsyncClient,
    form: dict[str, str],
    key: ec.EllipticCurvePrivateKey,
    *,
    nonce: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    code = form.get("code")
    for challenged in (False, True):
        try:
            response = await http.post(
                TOKEN_URL,
                data=form,
                headers={"DPoP": _dpop_proof(key, code=code, nonce=nonce)},
                follow_redirects=False,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            # A nonce challenge is an explicit refusal of the previous POST;
            # a connect/pool failure on this POST didn't consume the grant.
            if code is None:
                raise RefreshNotSentError(str(_exchange_error())) from None
            raise _exchange_error() from None
        except httpx.HTTPError:
            # Uncertain send: let the shared store keep its write-ahead marker.
            if code is None:
                raise RuntimeError(str(_exchange_error())) from None
            raise _exchange_error() from None
        returned_nonce = _token_string(response.headers.get("DPoP-Nonce"))
        data = _json_object(response)
        if response.status_code == 200:
            # OAuth permits omitting scope only when identical to the requested scope.
            scope = data.get("scope")
            if scope is not None and (
                not isinstance(scope, str) or QUOTA_SCOPE not in scope.split()
            ):
                if code is None:
                    raise _grant_expired()
                raise _exchange_error()
            token_type = data.get("token_type")
            if not isinstance(token_type, str) or token_type.casefold() != "bearer":
                raise _exchange_error()
            return data, returned_nonce or nonce
        error = data.get("error")
        if (
            not challenged
            and response.status_code in (400, 401)
            and (
                error == "use_dpop_nonce"
                or "use_dpop_nonce" in response.headers.get("WWW-Authenticate", "")
            )
            and returned_nonce
        ):
            nonce = returned_nonce
            continue
        if (
            code is None
            and response.status_code in (400, 401)
            and error
            in (
                "invalid_grant",
                "unauthorized_client",
            )
        ):
            raise _grant_expired()
        # Neither OAuth callback query values nor upstream error bodies belong
        # in our terminal, server events, browser landing page, or logs.
        raise _exchange_error()
    raise _exchange_error()


async def _verified_identity(
    http: httpx.AsyncClient, token: object, *, client_id: str, nonce: str, access: str
) -> tuple[str, str]:
    """Authenticate the OIDC subject; never decode an unverified ID as a row ID."""
    try:
        if not isinstance(token, str):
            raise ValueError
        head, body, signature = token.split(".")
        header = json.loads(_decode(head))
        claims = json.loads(_decode(body))
        if (
            not isinstance(header, dict)
            or header.get("alg") != "RS256"
            or not isinstance(header.get("kid"), str)
            or not isinstance(claims, dict)
        ):
            raise ValueError
        response = await http.get(JWKS_URL, follow_redirects=False)
        keys = _json_object(response).get("keys")
        if response.status_code != 200 or not isinstance(keys, list):
            raise ValueError
        jwk = next(
            key
            for key in keys
            if isinstance(key, dict) and key.get("kty") == "RSA" and key.get("kid") == header["kid"]
        )
        n, e = (int.from_bytes(_decode(jwk[name]), "big") for name in ("n", "e"))
        rsa.RSAPublicNumbers(e, n).public_key().verify(
            _decode(signature),
            f"{head}.{body}".encode("ascii"),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
        now = time.time()
        subject, email = claims.get("sub"), claims.get("email")
        exp, iat = claims.get("exp"), claims.get("iat")
        at_hash = claims.get("at_hash")
        if (
            claims.get("iss") not in ("accounts.google.com", "https://accounts.google.com")
            or claims.get("aud") != client_id
            or claims.get("azp", client_id) != client_id
            or claims.get("nonce") != nonce
            or type(exp) is not int
            or exp <= now
            or type(iat) is not int
            or iat > now + 60  # accommodate ordinary local clock drift, not a new grant lifetime
            or _token_string(subject) is None
            or not isinstance(email, str)
            or not email.isprintable()
            or "@" not in email
            or (claims.get("email_verified") is not True and claims.get("email_verified") != "true")
            or (
                at_hash is not None
                and at_hash != _encode(hashlib.sha256(access.encode("ascii")).digest()[:16])
            )
        ):
            raise ValueError
        return str(subject), email
    except (InvalidSignature, ValueError, TypeError, KeyError, StopIteration, httpx.HTTPError):
        raise _exchange_error() from None


class GoogleAIUltraFlow(OAuthCallbackFlow):
    def __init__(
        self,
        client: DesktopClient,
        http: httpx.AsyncClient,
        callbacks: LoginCallbacks | None,
        *,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
    ) -> None:
        super().__init__(
            CallbackFlowOptions(
                preferred_port=0,
                callback_hostname="127.0.0.1",
                callback_path="/oauth2callback",
                provider_label=LABEL,
                callback_denial_message=render_resolved(messages.oauth_exchange_failed()),
            ),
            callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        self._client = client
        self._http = http
        self._verifier, self._challenge = create_pkce_pair()
        self._oidc_nonce = secrets.token_urlsafe()
        # Created afresh per enrollment. Reusing a key across accounts joins
        # their trust boundaries; reopening a stored grant reuses only its key.
        self._dpop_key = ec.generate_private_key(ec.SECP256R1())

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        return f"{AUTHORIZE_URL}?" + urlencode(
            {
                "response_type": "code",
                "client_id": self._client.client_id,
                "redirect_uri": redirect_uri,
                "state": state,
                "scope": SCOPES,
                "nonce": self._oidc_nonce,
                "code_challenge": self._challenge,
                "code_challenge_method": "S256",
                "access_type": "offline",
                # Google normally omits a refresh token on repeat approval.
                # Account choice also makes adding a second login intentional.
                "prompt": "select_account consent",
            }
        )

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        data, nonce = await _token_request(
            self._http,
            {
                **self._client.token_fields(),
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": self._verifier,
                "redirect_uri": redirect_uri,
            },
            self._dpop_key,
        )
        now = int(time.time() * 1000)
        access, refresh = _token_string(data.get("access_token")), _token_string(
            data.get("refresh_token")
        )
        if access is None or refresh is None:
            raise _exchange_error()
        expires = now + _seconds(data.get("expires_in")) * 1000
        grant_expires = _grant_deadline(data, now)
        if grant_expires is None:
            # Connect with Gemini uses a seven-day consent window (also used in
            # Hermes #712). OAuth can omit the optional lifetime field.
            grant_expires = now + _ENROLLMENT_TTL_MS
        if expires <= now or grant_expires <= now:
            raise _exchange_error()
        sub, email = await _verified_identity(
            self._http,
            data.get("id_token"),
            client_id=self._client.client_id,
            nonce=self._oidc_nonce,
            access=access,
        )
        return {
            "type": "oauth",
            "account_id": sub,
            "email": email,
            "access": access,
            "refresh": refresh,
            "expires": min(expires, grant_expires),
            "refresh_expires": grant_expires,
            "client_id": self._client.client_id,
            "dpop_nonce": nonce,
            # The store's enrollment hook seals this scalar before writing SQL.
            "dpop_private": f"{self._dpop_key.private_numbers().private_value:064x}",
        }


async def login_google_ai_ultra(
    callbacks: LoginCallbacks | None = None,
    *,
    open_browser: Callable[[str], None] | None = None,
    signal: AbortSignal | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    client = DesktopClient.configured()  # Fail before opening a listener or browser.
    if http_client is not None:
        return await GoogleAIUltraFlow(
            client, http_client, callbacks, open_browser=open_browser, signal=signal
        ).run()
    async with httpx.AsyncClient(timeout=30.0) as http:
        return await GoogleAIUltraFlow(
            client, http, callbacks, open_browser=open_browser, signal=signal
        ).run()


async def refresh_google_ai_ultra(
    credential: dict[str, Any],
    *,
    base: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    from local_operator.providers.google_ai_ultra_credentials import load_key

    try:
        client = DesktopClient.configured()
        if credential.get("client_id") != client.client_id:
            raise ConfigurationError(render_resolved(messages.oauth_client_changed()))
    except ConfigurationError as exc:
        raise RefreshNotSentError(str(exc)) from exc
    deadline = credential.get("refresh_expires")
    if deadline is not None and (type(deadline) is not int or deadline <= int(time.time() * 1000)):
        raise _grant_expired()
    refresh = _token_string(credential.get("refresh"))
    key = load_key(credential, base)
    if refresh is None or key is None:
        # A copied bearer/DB, missing its device's encrypted key, is not usable.
        raise RefreshNotSentError(_reauth_text())
    form = {**client.token_fields(), "grant_type": "refresh_token", "refresh_token": refresh}
    nonce = _token_string(credential.get("dpop_nonce"))
    if http_client is not None:
        data, nonce = await _token_request(http_client, form, key, nonce=nonce)
    else:
        async with httpx.AsyncClient(timeout=30.0) as http:
            data, nonce = await _token_request(http, form, key, nonce=nonce)
    now = int(time.time() * 1000)
    observed_deadline = _grant_deadline(data, now)
    if observed_deadline is not None:
        deadline = observed_deadline
    if deadline is not None and deadline <= now:
        raise _grant_expired()
    access = _token_string(data.get("access_token"))
    new_refresh = _token_string(data.get("refresh_token", refresh))
    if access is None or new_refresh is None:
        raise _exchange_error()
    expires = now + _seconds(data.get("expires_in")) * 1000
    if expires <= now:
        raise _exchange_error()
    return {
        "access": access,
        "refresh": new_refresh,
        "expires": min(expires, deadline) if deadline is not None else expires,
        "refresh_expires": deadline,
        "dpop_nonce": nonce,
    }
