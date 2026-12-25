"""OpenRouter OAuth (RFC 7636 PKCE) — browser sign-in that mints a durable API key.

OpenRouter's OAuth flow exchanges an authorization code for a standard, static
``sk-or-v1-...`` OpenRouter API key owned by the user (their own credits, not a
Local Operator subscription):

1. ``GET https://openrouter.ai/auth`` with ``callback_url``, S256 ``code_challenge``
   and ``key_label`` (never ``limit`` or ``expiration`` — omitting them keeps
   OpenRouter's defaults of no credit limit and no expiry — and never the
   ``code_verifier`` itself).
2. ``POST https://openrouter.ai/api/v1/auth/keys`` with JSON
   ``{"code", "code_verifier", "code_challenge_method": "S256"}`` (no Authorization
   header) returns ``{"key": "sk-or-v1-...", "user_id": "user_..."}``.

The minted key never expires and there is no refresh token, so the credential is
stored as ``{"type": "oauth", "access": <key>, "expires": None, ...}``: ``type``
keeps it on the OAuth row tier (so ``account_id`` dedupes per user and multiple
OpenRouter accounts coexist), while ``expires=None`` makes
:meth:`AuthStore._needs_refresh` treat it as a static token and never attempt a
refresh. ``account_id`` is the identity key — never ``org_id``, which the wire
client treats as a ChatGPT subscription routing signal (see ``oauth/zai.py``).

WHY ``callback_url`` POINTS AT ``https://local-operator.com/oauth/openrouter``
=============================================================================
Two verified facts about OpenRouter's production ``/auth`` flow rule out both
naive alternatives:

- ``callback_url=http://localhost:<port>/callback`` makes OpenRouter name and
  title the OAuth application ``localhost:<port>`` on the consent screen and
  binds it to a localhost app record excluded from OpenRouter rankings, even
  when ``key_label="Local Operator"`` is passed.
- Omitting ``callback_url`` (OpenRouter's stock headless screen-code flow) does
  NOT preserve attribution either: OpenRouter's frontend substitutes
  ``https://headless.openrouter.ai/`` when ``callback_url`` is missing, binding
  the minted key to that generic app.

Using the public bridge page ``https://local-operator.com/oauth/openrouter`` for
BOTH modes binds the OAuth application to Local Operator's canonical
``https://local-operator.com`` app record in every mode:

- Loopback mode passes ``?port=<bound_port>`` on ``callback_url``. After the user
  approves, OpenRouter appends ``&code=...&state=...`` (preserving existing query
  params) and our bridge page redirects the browser to
  ``http://localhost:<port>/callback?code=...&state=...``. The local
  ``OAuthCallbackFlow`` server validates ``state`` with ``compare_digest`` and
  exchanges the code — one click, zero copy-paste. Because OpenRouter echoes
  ``state`` on this redirect, an unsolicited or stale redirect is rejected.
- Headless / SSH mode (``manual_input_only=True``) passes the same bridge URL
  WITHOUT ``port``: the bridge page renders the authorization code to copy into
  the terminal. ``state`` is still sent on the URL so a pasted full address-bar
  URL carries it back, while bare-code pastes work too (``OAuthCallbackFlow``
  substitutes the flow's own ``state`` when a paste omits one, and token exchange
  itself needs only ``code`` + ``code_verifier``).

In all cases the PKCE ``code_verifier`` never leaves this process except in the
TLS POST body to ``openrouter.ai`` — it is never placed in any URL.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
import urllib.parse
from typing import Any, Callable

import httpx

from local_operator.harness.types import AbortSignal
from local_operator.providers.oauth.callback_server import (
    CallbackFlowOptions,
    LoginCallbacks,
    LoginCancelledError,
    LoginError,
    OAuthCallbackFlow,
    maybe_await,
)
from local_operator.providers.oauth.pkce import create_pkce_pair
from local_operator.providers.openrouter_attribution import OPENROUTER_APP_TITLE

AUTHORIZE_URL = "https://openrouter.ai/auth"
TOKEN_URL = "https://openrouter.ai/api/v1/auth/keys"
KEY_INFO_URL = "https://openrouter.ai/api/v1/key"
PUBLIC_CALLBACK_URL = "https://local-operator.com/oauth/openrouter"

CALLBACK_PATH = "/callback"

#: Code exchange budget (user is watching the terminal/browser after approving).
EXCHANGE_TIMEOUT_S = 30.0
#: Short best-effort identity-enrichment budget when exchange omitted `user_id`.
ENRICH_TIMEOUT_S = 5.0


def _msg(key: Any) -> str:
    """Render an OpenRouter catalogue message in the resolved locale.

    ``render_resolved`` (rather than active-locale ``tr``) matches ``key_check``
    and ``usage.py``: login runs in CLI, TUI, and server alike, and the caller
    prints the finished string. Never pass upstream bodies or secrets in params.
    """
    from local_operator.i18n.messages import render_resolved

    return render_resolved(key)


class OpenRouterOAuthFlow(OAuthCallbackFlow):
    """OpenRouter authorization-code + S256 PKCE flow (loopback or manual code)."""

    def __init__(
        self,
        callbacks: LoginCallbacks | None = None,
        *,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
        manual_input_only: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            CallbackFlowOptions(
                # Port 0 asks the OS for a free ephemeral loopback port; the
                # bridge page bounces the browser to whatever port we bound.
                preferred_port=0,
                callback_path=CALLBACK_PATH,
                # OpenRouter authorization codes live 10 minutes (600 s). 570 s
                # (9.5 min) lets a slow phone/2FA approval finish without a local
                # timeout while the code is still valid, keeping a 30 s exchange
                # safety margin before OpenRouter expires the code at 10 min.
                timeout_seconds=570.0,
                # Loopback uses CallbackFlowOptions's "localhost" default; omitting a
                # module-level CALLBACK_HOSTNAME constant keeps test_sync_copy_set's
                # path-shaped-constant classifier from treating it as a session entry.
                allow_port_fallback=True,
                manual_input_only=manual_input_only,
                provider_label="OpenRouter",
            ),
            callbacks,
            open_browser=open_browser,
            signal=signal,
        )
        self._code_verifier: str | None = None
        self._http = http_client

    def _instructions(self) -> str | None:
        if self.options.manual_input_only:
            from local_operator.i18n.keys import providers_openrouter as k

            return _msg(k.login_manual_instructions())
        return super()._instructions()

    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        verifier, challenge = create_pkce_pair()
        self._code_verifier = verifier

        if self.options.manual_input_only:
            # NEVER omit callback_url: OpenRouter falls back to its generic
            # `headless.openrouter.ai` app when it is absent. Without `port`,
            # our bridge page renders a copy-code screen instead of redirecting.
            callback_url = PUBLIC_CALLBACK_URL
        else:
            # `generate_auth_url` runs after `_start_server()` in `run()`, so
            # `redirect_uri` names the actual bound ephemeral port.
            try:
                port = urllib.parse.urlsplit(redirect_uri).port
            except ValueError:
                port = None
            if not isinstance(port, int) or not 1 <= port <= 65535:
                # Internal invariant failure (`redirect_uri()` always carries
                # the bound port); never send a bridge URL without a real port.
                raise LoginError("OpenRouter loopback callback port is not bound")
            callback_url = f"{PUBLIC_CALLBACK_URL}?{urllib.parse.urlencode({'port': port})}"

        params = {
            "callback_url": callback_url,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "key_label": OPENROUTER_APP_TITLE,
            # Deliberately NO `limit` or `expiration`: OpenRouter's defaults
            # (no credit cap, no expiry) apply when they are omitted.
            # `code_verifier` is NEVER placed in a URL.
        }
        return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"

    async def _lookup_user_id(self, http: httpx.AsyncClient, key: str) -> str | None:
        """Best-effort stable user id from `/api/v1/key` (`creator_user_id`).

        Only called when token exchange omitted `user_id`, so the normal login
        makes one exchange POST and zero extra round-trips. Fully non-fatal:
        never raises, never logs or returns anything derived from the key.
        """
        try:
            resp = await http.get(
                KEY_INFO_URL,
                headers={"Authorization": f"Bearer {key}"},
                timeout=ENRICH_TIMEOUT_S,
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception:  # noqa: BLE001 — identity enrichment never fails a login
            return None
        if not isinstance(payload, dict):
            return None
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        # `creator_user_id` is documented as the user's own ID for individual
        # keys; `user_id` is accepted too if a deployment echoes it. Never read
        # `organization_id`/`org_id`: org_id on an OAuth row changes wire routing.
        for field in ("creator_user_id", "user_id"):
            value = data.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        # Never mint an OpenRouter key for a login the user already cancelled.
        if self._signal is not None and self._signal.aborted:
            raise LoginCancelledError(self._signal.reason or "Login cancelled")

        from local_operator.i18n.keys import providers_openrouter as k

        verifier = self._code_verifier
        if not verifier:
            raise LoginError(_msg(k.oauth_exchange_unreachable()))

        owns_client = self._http is None
        http = self._http or httpx.AsyncClient(timeout=EXCHANGE_TIMEOUT_S)
        try:
            try:
                response = await http.post(
                    TOKEN_URL,
                    json={
                        "code": code,
                        "code_verifier": verifier,
                        "code_challenge_method": "S256",
                    },
                    # Explicit JSON content type and NO Authorization header:
                    # PKCE verifier is the proof, the code is not yet a key.
                    headers={"Content-Type": "application/json"},
                    timeout=EXCHANGE_TIMEOUT_S,
                )
            except httpx.HTTPError:
                # `from None` keeps httpx's request-bearing exception out of
                # `__context__` so nothing can surface the verifier or code.
                raise LoginError(_msg(k.oauth_exchange_unreachable())) from None

            # 400/403 cover invalid code, already-used code, mismatched verifier
            # and expired code (OpenRouter codes expire after 10 minutes). Raise
            # LoginError — NOT LoginDeniedError, which hosts render as a quiet
            # user cancellation and would hide this actionable retry reason.
            if response.status_code in (400, 403):
                raise LoginError(_msg(k.oauth_exchange_invalid_code()))
            if response.status_code != 200:
                raise LoginError(_msg(k.oauth_exchange_failed(status=str(response.status_code))))

            try:
                body = response.json()
            except ValueError:
                raise LoginError(_msg(k.oauth_exchange_unreachable())) from None
            if not isinstance(body, dict):
                raise LoginError(_msg(k.oauth_exchange_unreachable()))
            raw_key = body.get("key")
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise LoginError(_msg(k.oauth_exchange_unreachable()))
            key = raw_key.strip()

            raw_user_id = body.get("user_id")
            account_id = (
                raw_user_id.strip()
                if isinstance(raw_user_id, str) and raw_user_id.strip()
                else None
            )
            if account_id is None:
                account_id = await self._lookup_user_id(http, key)
            if account_id is None:
                # Last-resort non-secret fallback when neither exchange nor
                # /key exposes a user id: fingerprint THIS key. Normal OpenRouter
                # responses carry `user_id`, which is the stable account dedupe
                # identity; this branch keeps a null-user_id deployment working
                # without ever storing the raw key in identity metadata.
                account_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]

            return {
                # Explicit "oauth" so upsert_credential stores on the OAuth tier
                # with `account_id` identity dedupe (multi-account friendly).
                "type": "oauth",
                "access": key,
                # Static API key: expires=None disables AuthStore refresh and
                # there is deliberately no `refresh` token.
                "expires": None,
                "account_id": account_id,
                "authorized_at": int(time.time() * 1000),
            }
        finally:
            if owns_client:
                await http.aclose()


async def login_openrouter(
    callbacks: LoginCallbacks | None = None,
    *,
    signal: AbortSignal | None = None,
    http_client: httpx.AsyncClient | None = None,
    open_browser: Callable[[str], None] | None = None,
    manual_input_only: bool | None = None,
) -> dict[str, Any]:
    """Run interactive OpenRouter sign-in; returns the OAuthCredentials dict.

    ``manual_input_only=None`` (default) auto-selects screen-code mode when a
    browser opened here cannot reach the person (`headless_display()`: SSH
    session, or Linux without DISPLAY/WAYLAND) AND the host supplied a paste
    prompt to read the code with. An explicit True/False overrides. When the
    host has no ``on_manual_code_input`` callable (non-interactive controller,
    service/CI runner without DISPLAY), auto mode never picks paste-only mode —
    which could only fail on the missing prompt — and runs loopback instead.
    Explicit ``manual_input_only=True`` without a prompt still fails fast with
    the API-key remedy.

    Loopback mode detaches `on_manual_code_input` on the flow's callback copy so
    no paste prompt races the HTTP redirect (CLI stdin and TUI transcript stay
    clean on the one-click path). Manual-only mode has no loopback server, so it
    wraps the host's manual prompt to treat an empty/declined paste as an
    immediate cancellation rather than parking forever for a browser callback
    that can never arrive. `signal` cancellation unwinds through
    `OAuthCallbackFlow` and releases any bound loopback port in `finally`.
    """
    from local_operator.providers.login_catalog import headless_display

    base_callbacks = callbacks if callbacks is not None else LoginCallbacks()
    prompt = base_callbacks.on_manual_code_input
    if manual_input_only is None:
        use_manual = headless_display() and prompt is not None
    else:
        use_manual = bool(manual_input_only)

    if use_manual:
        if prompt is None:
            from local_operator.i18n.keys import providers_openrouter as k

            raise LoginError(_msg(k.oauth_manual_prompt_required()))

        async def _manual_code_input() -> str:
            pasted = await maybe_await(prompt())
            if pasted is None or not str(pasted).strip():
                raise LoginCancelledError()
            return str(pasted).strip()

        flow_callbacks = dataclasses.replace(
            base_callbacks, on_manual_code_input=_manual_code_input
        )
    else:
        flow_callbacks = dataclasses.replace(base_callbacks, on_manual_code_input=None)

    flow = OpenRouterOAuthFlow(
        flow_callbacks,
        open_browser=open_browser,
        signal=signal,
        manual_input_only=use_manual,
        http_client=http_client,
    )
    return await flow.run()
