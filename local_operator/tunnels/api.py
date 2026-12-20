"""Owner-pinned Radient API calls. Never use the model-routing key cascade."""

from __future__ import annotations

import asyncio
import email.utils
import re
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

import httpx

from local_operator.providers.account_successor import (
    same_account_successor as _successor,
)
from local_operator.providers.auth_store import (
    AuthStore,
    AuthStoreBusyError,
    AuthStoreError,
    CredentialInvalidError,
)
from local_operator.tunnels.config import DEFAULT_API_URL
from local_operator.tunnels.errors import (
    ClientUpgradeRequired,
    LoginRequired,
    RecordNotFound,
    RequestFailed,
)

#: Pauses before re-opening the store after `AuthStoreBusyError`. Why retry at
#: all: the bootstrap guard is held only while another `lop` process opens the
#: same database (milliseconds when the machine is idle), so the contention is
#: over long before the tunnel supervisor's 10 s restart floor would bring the
#: unit back — on 2026-11-11 one such timeout at cold start cost a 15 s outage
#: (one observation, n=1; no distribution exists yet). Why so short and so few:
#: each attempt already waits the store's own 5 s guard deadline, so two extra
#: tries bound the added wait at ~1.5 s of sleep plus 10 s of guard, still
#: inside the poller's 10 s cadence plus one attempt, and a store that stays
#: busy that long surfaces as "local credential store busy" rather than hanging.
STORE_BUSY_RETRY_DELAYS: tuple[float, ...] = (0.5, 1.0)

#: The longest wait a control-plane answer may ask for and still be believed. A
#: hint is a hint, not an instruction to go dark: the edge WAF's own hint is 300 s
#: (radient-infra `waf.py` `RATE_LIMIT_BODY`, "retry in 300 seconds"), so an hour
#: is generous for any honest answer while a garbled or hostile value (a year)
#: is ignored and the caller falls back to its own backoff.
MAX_RETRY_AFTER_S = 3600.0

#: The edge WAF's 429 body. Two shapes are live, and both must be read:
#:
#: - before radient-infra #138 (deployed 2026-11-17 16:24Z): only
#:   `{"error": {"code": "rate_limited", "message": "... retry in 300 seconds."}}`,
#:   with NO `Retry-After` header, so the sentence was the only statement of the
#:   wait;
#: - from #138: a `Retry-After` header, the same nested `error` object byte for
#:   byte, plus a top-level `"code": "rate_limited"` and
#:   `"details": {"retry_after_seconds": 300}` (60 for the tunnel-session rule).
#:
#: The header wins (it is the HTTP contract); the body is the fallback for the
#: old shape, for a proxy that strips the header, and for a header nobody can
#: parse. `details.retry_after_seconds` is preferred over the sentence because
#: it is the structured statement of the same number.
_WAF_RETRY_IN = re.compile(r"retry in (\d{1,5}) seconds?", re.IGNORECASE)


def _header_retry_after(response: httpx.Response) -> float | None:
    """`Retry-After` as seconds (delta-seconds or an HTTP date), or ``None``."""
    header = response.headers.get("retry-after", "").strip()
    if not header:
        return None
    if header.isdigit():
        return float(header)
    try:
        when = email.utils.parsedate_to_datetime(header)
    except (TypeError, ValueError):
        return None
    if when is None or when.tzinfo is None:
        return None
    return (when - datetime.now(UTC)).total_seconds()


def _waf_body_retry_after(response: httpx.Response) -> float | None:
    """The WAF body's own statement of the wait, in either shape, or ``None``."""
    try:
        answer = response.json()
    except ValueError:
        return None
    if not isinstance(answer, dict):
        return None
    details = answer.get("details")
    hinted = details.get("retry_after_seconds") if isinstance(details, dict) else None
    # `bool` is an `int`: `true` must not read as one second.
    if isinstance(hinted, (int, float)) and not isinstance(hinted, bool):
        return float(hinted)
    error = answer.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    found = _WAF_RETRY_IN.search(message) if isinstance(message, str) else None
    return float(found.group(1)) if found else None


def retry_after_seconds(response: httpx.Response) -> float | None:
    """The wait, in seconds, an error answer asked for, or ``None``.

    `Retry-After` first (delta-seconds or an HTTP date, RFC 9110 §10.2.3), then —
    for a 429 only, and also when the header is present but unparseable — the
    WAF body (`_waf_body_retry_after`, both shapes). Only a NUMBER leaves this
    function: the body itself is never returned or logged, because a provider
    body may echo a bearer (see `request`). Anything unparseable or outside
    `(0, MAX_RETRY_AFTER_S]` is ``None``, so the caller's own backoff applies
    rather than a value nobody can vouch for.
    """
    seconds = _header_retry_after(response)
    if seconds is None and response.status_code == 429:
        seconds = _waf_body_retry_after(response)
    if seconds is None or not 0 < seconds <= MAX_RETRY_AFTER_S:
        return None
    return seconds


async def _open_store_on_thread() -> AuthStore:
    """`AuthStore()` on a worker thread, closed if nobody is left to receive it.

    Cancelling the awaiting task (connector shutdown, a `wait_for` around
    `/connect`) cannot stop the worker thread: the constructor finishes anyway
    and its open sqlite connection would be dropped on the floor until GC
    (round 1, R1-2). Shielding the thread's future keeps it observable after the
    cancellation, so the store it eventually returns is closed here instead.
    """
    opening = asyncio.ensure_future(asyncio.to_thread(AuthStore))
    try:
        return await asyncio.shield(opening)
    except asyncio.CancelledError:
        opening.add_done_callback(_close_orphaned_store)
        raise


def _close_orphaned_store(opening: asyncio.Future[AuthStore]) -> None:
    if opening.cancelled() or opening.exception() is not None:
        return
    opening.result().close()


async def _open_store() -> AuthStore:
    """`AuthStore()`, retried briefly while another process holds its bootstrap guard.

    Opened on a worker thread: the guard wait is a blocking sleep of up to its 5 s
    deadline, and on the event loop it froze the relay connector's pings and
    stream pipes for that long (measured: one contended open held the loop
    5.0 s). The store's connection is `check_same_thread=False` behind its own
    mutex, so using it back on the loop thread is safe.
    """
    for delay in STORE_BUSY_RETRY_DELAYS:
        try:
            return await _open_store_on_thread()
        except AuthStoreBusyError:
            await asyncio.sleep(delay)
    try:
        return await _open_store_on_thread()
    except AuthStoreBusyError as failure:
        # A ValueError, chained, like every other failure `request` reports: the
        # poller and `service.main` catch ValueError, and a bare AuthStoreError
        # used to escape both — killing the poller task (a unit restart) or
        # crashing a cold start with a traceback (the 2026-11-11 16:58 outage).
        # `service.authorization_failure_reason` reads the busy type off the chain.
        raise ValueError("This computer's credential store was busy.") from failure


def credential_id(selected: int | None = None) -> int:
    with closing(AuthStore()) as store:
        rows = [r for r in store.list_credentials("radient") if r.credential_type == "oauth"]
        if selected is not None:
            rows = [row for row in rows if row.id == selected]
        if len(rows) != 1:
            # The shell spelling: this travels out of `lop tunnel status`/`install`
            # through the `except ValueError → return str(exc)` path, so `/login
            # radient` here was a TUI command handed to a shell (review round 2,
            # m5 — the same rule as `config.load`'s message one module over).
            raise ValueError(
                "Log in with lop login radient first. If multiple accounts are signed in, "
                "select one with --credential-id from lop login-status."
            )
        return rows[0].id


#: The hub every tunnel request goes to (``RadientTunnels.request`` below posts to
#: ``DEFAULT_API_URL + "/v1/tunnels"``), in the spelling a Radient sign-in stamps
#: into a row's ``api_endpoint`` (``https://api.radienthq.com/v1``). A successor
#: row must be bound to THIS hub: an account label on another hub is a different
#: binding (``auth_store._radient_account_identity``), and re-pointing the tunnel
#: at it would send this tunnel's requests with a bearer minted elsewhere.
TUNNEL_HUB = DEFAULT_API_URL + "/v1"


def same_account_successor(
    pin: object,
    *,
    owner_account: object = None,
    fresh_id: int | None = None,
    read_only: bool = False,
) -> int | None:
    """The live row that should own this tunnel instead of a dead ``pin``, if PROVABLE.

    The proof (and why re-pointing on it is safe) is
    :func:`local_operator.providers.account_successor.same_account_successor`,
    shared with the Team Bridge enrollment heal so the two owners cannot drift.
    This wrapper supplies what is the TUNNEL's: the ambient credential store and
    :data:`TUNNEL_HUB`, the only hub a tunnel request ever goes to.

    ``read_only`` exists for the desktop's setup POLL (issue #3520). That poll is
    metadata-only by contract: it may not create the auth database, its WAL or
    its schema while merely opening the affordance, which the writable
    ``AuthStore()`` constructor does. The successor proof is nothing but store
    reads, so it runs unchanged over a ``mode=ro`` handle; an absent database
    reads there as an empty store and answers ``None``.
    """
    if not isinstance(pin, int) or isinstance(pin, bool):
        return None  # before the open, as it always was: no pin, no store read
    with closing(AuthStore(read_only=read_only)) as store:
        return _successor(
            pin, store=store, hub=TUNNEL_HUB, owner_account=owner_account, fresh_id=fresh_id
        )


def usable_credential_id(selected: object, *, owner_account: object = None) -> int | None:
    """``selected`` when it names a Radient oauth row this device still has.

    The predicate the tunnel commands' DEFAULT selection needs before trusting a
    pinned id: `credential_id(selected)` filters the store by an exact id and
    fails when nothing matches, so handing it a pin whose row is gone asks the
    operator to "log in first" while a current login sits right there — the
    loop issue #1711 describes (nothing re-points the configuration at the new
    row). Callers use this to drop a DEAD pin and fall back to the current login
    (``credential_id(None)``'s own rule); an EXPLICIT ``--credential-id`` is
    deliberately not routed through it, because selecting an id that names
    nothing is a typo or a stale note, and it must keep failing loudly.

    A PIN THAT IS PRESENT BUT DEAD, or gone, yields to its provable same-account
    successor (:func:`same_account_successor`) first: a dead-grant pin used to be
    returned as-is, so bare `lop tunnel configure` re-proposed the very row the
    IdP refused, and with two Radient logins on the device ``credential_id(None)``
    could not pick one either. ``owner_account`` is the cached record's
    ``owner_account_id``, the only same-account evidence left for a gone pin.
    """
    if not isinstance(selected, int) or isinstance(selected, bool):
        return None
    successor = same_account_successor(selected, owner_account=owner_account)
    if successor is not None:
        return successor
    with closing(AuthStore()) as store:
        row = store.get_credential(selected)
    if row is None or row.provider != "radient" or row.credential_type != "oauth":
        return None
    return selected


class RadientTunnels:
    """A connector stays bound to the credential chosen at enrollment.

    The inference resolver deliberately rotates credentials and may fall back
    to environment API keys. That policy is unsuitable for owning a tunnel:
    neither a quota event nor an expired login may switch the owning account.
    """

    def __init__(self, selected: int, client: httpx.AsyncClient) -> None:
        self.selected = selected
        self.client = client

    async def request(
        self,
        method: str,
        path: str = "",
        *,
        body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        api_path: str | None = None,
    ) -> Any:
        """One owner-authenticated call to the Radient control plane.

        ``path`` is relative to ``/v1/tunnels`` (every tunnel command's family).
        ``api_path`` instead names an ABSOLUTE API path (``/v1/push/register``,
        ``/v1/push/credentials``) for the mobile push lane, which authenticates
        with this same pinned login but lives outside the tunnel family
        (agent-server ``docs/SESSION-PUSH.md`` §4.1). It is a path, never a URL:
        the bearer may only ever go to :data:`DEFAULT_API_URL`, so there is
        deliberately no host override here or in the environment — tests inject
        the ``httpx`` client instead.

        An ``api_path`` call is STATUS-ONLY on success: the push routes' callers
        act on 2xx alone (the cloud owns the device row, the machine keeps
        nothing from the answer), and §3.4 spells their bodies without the API
        envelope, so a 2xx returns ``result`` when the envelope is present and
        the bare body (or ``None`` for an empty one) otherwise. The tunnel family
        keeps its strict envelope check below.
        """
        # Concatenated onto the host, so a value not starting with "/v1/" could
        # re-point the bearer: "@evil.example/x" parses as userinfo + a foreign
        # host. Refused before the credential is even read.
        if api_path is not None and not api_path.startswith("/v1/"):
            raise ValueError("Radient API path must start with /v1/.")
        with closing(await _open_store()) as store:
            row = store.get_credential(self.selected)
            if row is None or row.provider != "radient" or row.credential_type != "oauth":
                # LoginRequired, not ValueError: no retry can conjure a credential
                # row back, and the connector's supervisor must be told to stop
                # retrying rather than to keep trying every 10 seconds forever.
                raise LoginRequired("The tunnel's Radient login is unavailable; log in again.")
            try:
                credentials = await store.ensure_oauth_fresh_or_raise(self.selected)
            except AuthStoreError as failure:
                # Chained, never flattened. A refresh that could not REACH the
                # token endpoint and a grant the IdP rejected both arrive here,
                # and only a caller that reads the chain can tell an operator
                # whether the fault is their network or their login: reporting
                # the first as an expired login is what sent a lost network to
                # /login. `authorization_failure_reason` reads `__cause__`.
                #
                # The store names a dead grant with its own type (the store-level
                # face of a token-endpoint refusal the classifier could name), and
                # that distinction is carried in the CLASS the supervisor sees, so
                # the one terminal case is never inferred from this sentence --
                # which is deliberately the same for both, because the redaction
                # rule below forbids echoing what the provider actually said.
                #
                # A DEFERRED refresh (`RefreshUnconfirmedError`) gets the same
                # treatment, and deliberately: this sentence is not where the
                # distinction lives, the chain is, and it survives there because
                # this raise uses `from failure`. `service.authorization_failure_reason`
                # and `service.classify_failure` read the chain rather than the prose,
                # so the relay can say "the refresh is deferred and is being retried"
                # instead of blaming a login nothing has happened to.
                if isinstance(failure, CredentialInvalidError):
                    raise LoginRequired(
                        "The tunnel's Radient login could not be refreshed."
                    ) from failure
                raise ValueError("The tunnel's Radient login could not be refreshed.") from failure
        token = credentials.get("access") if credentials else None
        if not isinstance(token, str) or not token:
            raise LoginRequired("The tunnel's Radient login expired; log in again.")
        headers = {"Authorization": f"Bearer {token}"}
        if api_path is None:
            from local_operator.tunnels import config as tunnel_config
            from local_operator.tunnels.relay.connector import PROTOCOL

            # Advertising support is opt-in on the wire, not inferred from a
            # User-Agent version: old servers ignore it and dual-run stays intact.
            # The explicit Cloudflare kill switch must never promise a relay-only
            # bootstrap that this device has been told not to use.
            if tunnel_config.transport_override() != tunnel_config.TRANSPORT_CLOUDFLARE:
                headers["X-Radient-Tunnel-Protocol"] = PROTOCOL
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        response = await self.client.request(
            method,
            DEFAULT_API_URL + (api_path if api_path is not None else "/v1/tunnels" + path),
            json=body,
            headers=headers,
            timeout=30,
            follow_redirects=False,
        )
        # Never surface provider error bodies: they may echo a bearer, client
        # secret, or connector token. The status is enough for a useful retry.
        if response.status_code >= 400:
            # Only the tunnel-family contract owns this status. Never reflect its
            # body (even JSON claiming to be a helpful upgrade instruction).
            if response.status_code == 426 and api_path is None:
                raise ClientUpgradeRequired()
            # Hybrid org-MFA 403 on an unexpired access token: inspect JSON ONLY
            # for the closed org-MFA code allowlist + sanitized org_name (never
            # reflect raw body prose), and raise LoginRequired with CLI re-login
            # guidance so tunnel commands direct the operator to `lop login radient`.
            if response.status_code == 403:
                try:
                    err_body = response.json()
                except ValueError:
                    err_body = None
                if isinstance(err_body, dict):
                    from local_operator.providers.oauth.callback_server import (
                        ORG_MFA_403_CODES,
                        extract_org_mfa_org_name,
                    )

                    raw_code = err_body.get("code")
                    nested_err = err_body.get("error")
                    if not isinstance(raw_code, str) and isinstance(nested_err, dict):
                        raw_code = nested_err.get("code")
                    if isinstance(raw_code, str) and raw_code in ORG_MFA_403_CODES:
                        from local_operator.providers.auth_cli import (
                            org_mfa_cli_guidance,
                        )

                        clean_org = extract_org_mfa_org_name(err_body)
                        raise LoginRequired(
                            org_mfa_cli_guidance(raw_code, org_name=clean_org),
                            code=raw_code,
                            org_name=clean_org,
                        )
            # 404 gets a TYPE, not just the generic sentence: it is the one status
            # the tunnel commands translate, because under an owner-pinned
            # request it usually means the selected login does not own this
            # tunnel (the message is composed where the local record and the
            # selected login meet — see `errors.RecordNotFound`).
            if response.status_code == 404:
                raise RecordNotFound("Radient has no record of this tunnel for the selected login.")
            raise RequestFailed(
                f"Radient tunnel request failed (HTTP {response.status_code}).",
                status=response.status_code,
                retry_after=retry_after_seconds(response),
            )
        if api_path is not None:
            try:
                answer = response.json()
            except ValueError:
                return None
            if isinstance(answer, dict) and "result" in answer:
                return answer["result"]
            return answer
        envelope = response.json()
        if not isinstance(envelope, dict) or "result" not in envelope:
            raise ValueError("Radient returned an invalid tunnel response.")
        return envelope["result"]

    async def account_id(self) -> str | None:
        """The selected login's Radient account id, read live from `GET /v1/me`.

        Used only to explain a 404 on this tunnel's record: `result.account.id`
        is the same identifier the cloud writes into a tunnel record's
        `owner_account_id` (with `result.identity.account_id` carrying it for an
        account object without an id). Every failure on the way — a store read,
        a refresh, transport, a non-200, an unparseable body, an absent field —
        answers `None` on purpose: a comparison this module cannot make must
        degrade to the sentence that names BOTH possibilities, never claim one.
        Never raises, and never echoes a provider body (see `request` above for
        the redaction rule this shares).
        """
        with closing(AuthStore()) as store:
            row = store.get_credential(self.selected)
            if row is None or row.provider != "radient" or row.credential_type != "oauth":
                return None
            try:
                credentials = await store.ensure_oauth_fresh_or_raise(self.selected)
            except AuthStoreError:
                return None
        token = credentials.get("access") if credentials else None
        if not isinstance(token, str) or not token:
            return None
        try:
            response = await self.client.get(
                DEFAULT_API_URL + "/v1/me",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            return None
        for source in (result.get("account"), result.get("identity")):
            if not isinstance(source, dict):
                continue
            identifier = source.get("id") or source.get("account_id")
            if isinstance(identifier, str) and identifier:
                return identifier
        return None
