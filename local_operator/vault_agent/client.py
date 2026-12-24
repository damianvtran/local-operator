"""agent-server's Vault routes 1, 15, 27 and 29, spoken with the PERSON's bearer.

Every call here authenticates as the signed-in person (the stored Radient OAuth
access token, resolved by ``hub_org.eligibility.person_client``), never an
application key: Vault decisions are per person (VAULT.md §6.12 refuses
application keys with ``401``), and the agent proof on route 15 rides ON TOP of
that bearer rather than replacing it.

TRANSPORT RULES, each one a contract item:

* ``allow_redirects=False`` and a 3xx is a failure, as ``RadientClient``'s org
  calls do: a followed redirect re-sends the bearer wherever it points.
* No body is ever logged, and a route-15 answer is handed back to exactly one
  caller (``resolve.py``), which puts the value into the session credential
  store and nowhere else (VAULT.md §4: never in a message, log, summary or
  memory).
* No retry anywhere. A route-27 challenge is single-use, so a retried route-15
  call would re-present a burned challenge; a retry is a new mint, decided by
  the caller.

Refusals surface as ``clients._http.APIError`` (status, code, scrubbed details)
built by the shared ``api_error_from_response``, so the vault path classifies
the same error shape as every other Radient client.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Callable, Mapping
from uuid import UUID

#: Route-27 answer shapes for a ``resolve`` mint (VAULT.md §1a step 2). The local
#: id rides in ``X-Vault-Challenge``; the authority id goes inside the commitment.
LOCAL_CHALLENGE_RE = re.compile(r"^vch_[0-9a-f]{64}$")
AUTHORITY_CHALLENGE_RE = re.compile(r"^vch_[0-9a-f]{32}$")
#: Ids interpolated into a URL path. Restricted so a model-supplied id cannot
#: smuggle a path segment or a query into the request.
VAULT_ID_RE = re.compile(r"^vlt_[0-9A-Za-z_-]{1,128}$")
ITEM_ID_RE = re.compile(r"^vit_[0-9A-Za-z_-]{1,128}$")
#: Closed identifier grammar for upstream Vault error codes (S-2).
_SAFE_ERROR_CODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")

#: Route 29 pagination guard. The authority pages by a byte budget (VAULT.md
#: §6.20: 16 live grants can take four pages at any limit), so "every page" is
#: the rule; this cap only stops a server bug from looping a client forever.
MAX_DELEGATION_PAGES = 32

_TIMEOUT_SECONDS = 30.0

#: Bounds for the enrolment settings answer: one short printable id and secret.
_MAX_ENROL_CONFIG_BYTES = 4_096
_OAUTH_CLIENT_VALUE_RE = re.compile(r"[\x21-\x7e]{1,256}")

Request = Callable[..., Any]


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A second identity or decision must not silently win during JSON decoding."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate Vault field")
    return obj


def guided_retry_after(value: str | None) -> str | None:
    """Keep only delay-seconds or a canonical HTTP date, never proxy prose."""
    if not value:
        return None
    if re.fullmatch(r"[0-9]+", value):
        return value
    from email.utils import format_datetime, parsedate_to_datetime

    try:
        if format_datetime(parsedate_to_datetime(value), usegmt=True) == value:
            return value
    except (ValueError, OverflowError):
        pass
    return None


def user_agent() -> str:
    """``local-operator/<version>``, sent on Vault calls. Nothing else may be added.

    Radient has to see which versions still use Vault before it retires a signing key. The
    version is that of the code this process loaded: an in-place update can replace the
    files under a running session, which still trusts only the keys it started with.
    """

    from local_operator.session.runtime.build_skew import loaded_version

    return f"local-operator/{loaded_version() or 'unknown'}"


class VaultClient:
    """One person's view of the Vault routes this harness uses.

    ``request`` is ``requests.request``-shaped and injectable so tests drive the
    real request construction through a stub transport.
    """

    def __init__(
        self,
        *,
        base_url: str,
        bearer_headers: Mapping[str, str],
        secrets: list[str] | None = None,
        request: Request | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {**bearer_headers, "User-Agent": user_agent()}
        self._secrets = list(secrets or [])
        if request is None:
            import requests

            request = requests.request
        self._request = request

    @classmethod
    def for_person(cls, radient_client: Any) -> "VaultClient":
        """Build from ``hub_org.eligibility.person_client``'s ``RadientClient``."""

        return cls(
            base_url=radient_client.base_url,
            bearer_headers=radient_client.bearer_headers(),
            secrets=radient_client._credential_values(),
        )

    # -- transport ---------------------------------------------------------

    def _call(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        action: str,
        extra_secrets: Sequence[str | None] | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        import requests

        from local_operator.clients._http import APIError, api_error_from_response

        scrub_secrets = list(self._secrets)
        if extra_secrets:
            scrub_secrets.extend(secret for secret in extra_secrets if secret)
        merged = dict(self._headers)
        if headers:
            merged.update(headers)
        try:
            response = self._request(
                method,
                f"{self.base_url}{path}",
                params=dict(params) if params else None,
                json=dict(json_body) if json_body is not None else None,
                headers=merged,
                allow_redirects=False,
                timeout=_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException as exc:
            # No response at all: status None, which every caller treats as
            # "outcome unknown", never as a refusal. Suppress the chained
            # exception when per-call secrets rode in the body so a traceback
            # cannot retain request payloads.
            cause = None if extra_secrets else exc
            raise APIError(f"Could not {action}", status_code=None) from cause
        status = int(getattr(response, "status_code", 0) or 0)
        if 300 <= status < 400:
            raise APIError(
                f"Radient returned an unexpected redirect while trying to {action}",
                status_code=status,
                code="unexpected_redirect",
            )
        if status >= 400 or status < 200:
            err = api_error_from_response(
                response, fallback_message=f"Could not {action}", secrets=scrub_secrets
            )
            # S-2: constrain upstream error ``code`` to a closed snake_case
            # identifier grammar so a misbehaving proxy can never reflect raw
            # request bytes or arbitrary prose through ``APIError.code``.
            if err.code is not None and not _SAFE_ERROR_CODE_RE.fullmatch(err.code):
                err = APIError(
                    str(err),
                    status_code=err.status_code,
                    code="error",
                    details=err.details,
                )
            raise err
        if max_response_bytes is not None:
            raw_content = getattr(response, "content", None)
            if (
                isinstance(raw_content, (bytes, bytearray))
                and len(raw_content) > max_response_bytes
            ):
                raise APIError(
                    f"Radient response exceeded maximum wire cap ({max_response_bytes} B) "
                    f"while trying to {action}",
                    status_code=status,
                    code="payload_too_large",
                )
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise APIError(
                f"Radient returned an unrecognised response while trying to {action}",
                status_code=status,
            )
        return body

    # -- route 1 -------------------------------------------------------------

    def status(self, tenant_id: str) -> dict[str, Any]:
        """``GET /v1/vaults/status?tenant_id=`` (route 1)."""

        return self._call(
            "GET", "/vaults/status", params={"tenant_id": tenant_id}, action="read Vault status"
        )

    def guided_readiness(self, tenant_id: str) -> bool:
        """Return the server starts switch only on a verified, admissible display read.

        Unlike ordinary status this read cannot trigger a tenant freeze. Never
        fall back to status, accept generic 2xx, or parse an upstream error body.
        """
        import requests

        from local_operator.clients._http import APIError

        if tenant_id != str(UUID(tenant_id)):
            raise ValueError("Expected canonical tenant UUID")
        error = "Could not verify Vault guided readiness"
        try:
            response = self._request(
                "GET",
                f"{self.base_url}/vaults/status/guided-readiness",
                params={"tenant_id": tenant_id},
                headers=dict(self._headers),
                allow_redirects=False,
                timeout=_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException:
            raise APIError(error, status_code=None) from None
        status = response.status_code
        if status != 200:
            details = {}
            if status == 429:
                retry = guided_retry_after(response.headers.get("Retry-After"))
                if retry is not None:
                    details["retry_after"] = retry
            raise APIError(error, status_code=status, details=details)
        try:
            body = json.loads(response.content.decode("utf-8"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            raise APIError(error, status_code=status) from None
        if (
            not isinstance(body, dict)
            or body.keys() != {"version", "tenant_id", "guided_admissible", "starts_enabled"}
            or type(body["version"]) is not int
            or body["version"] != 1
            or body["tenant_id"] != tenant_id
            or body["guided_admissible"] is not True
            or type(body["starts_enabled"]) is not bool
        ):
            raise APIError(error, status_code=status)
        return body["starts_enabled"]

    # -- route 29 ------------------------------------------------------------

    def list_delegations(self, tenant_id: str) -> list[dict[str, Any]]:
        """Every row of ``GET /v1/vault-delegations`` (route 29), all pages.

        The cursor is opaque and contains a ``.``; it is passed as a query
        parameter (``requests`` encodes it) and never validated or rewritten
        here, which is the bug the console BFF had (design §1.2 item 1).
        """

        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(MAX_DELEGATION_PAGES):
            params = {"tenant_id": tenant_id}
            if cursor:
                params["cursor"] = cursor
            body = self._call(
                "GET", "/vault-delegations", params=params, action="list Vault agent access"
            )
            page = body.get("delegations")
            if isinstance(page, list):
                rows.extend(row for row in page if isinstance(row, dict))
            nxt = body.get("next_cursor")
            if not isinstance(nxt, str) or not nxt:
                return rows
            cursor = nxt
        from local_operator.clients._http import APIError

        raise APIError("Vault agent access list did not terminate", status_code=None)

    # -- routes 27 + 15 ------------------------------------------------------

    def mint_resolve(self, *, vault_id: str, item_id: str) -> dict[str, Any]:
        """``POST /v1/vaults/challenges {op:"resolve", vault_id, item_id}`` (route 27)."""

        return self._call(
            "POST",
            "/vaults/challenges",
            json_body={"op": "resolve", "vault_id": vault_id, "item_id": item_id},
            action="start a Vault resolve",
        )

    def resolve_as_agent(
        self,
        *,
        vault_id: str,
        item_id: str,
        endpoint_id: str,
        challenge_id: str,
        delegation_id: str,
        timestamp: int,
        proof: str,
    ) -> dict[str, Any]:
        """``POST /v1/vault-items/:id/resolve?as=agent&endpoint_id=&vault_id=`` (route 15).

        ``endpoint_id`` goes on the wire EXACTLY as the proof signed it.
        """

        if not ITEM_ID_RE.fullmatch(item_id) or not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id/item_id are not Vault ids")
        return self._call(
            "POST",
            f"/vault-items/{item_id}/resolve",
            params={"as": "agent", "endpoint_id": endpoint_id, "vault_id": vault_id},
            headers={
                "X-Vault-Challenge": challenge_id,
                "X-Vault-Delegation": delegation_id,
                "X-Vault-Agent-Ts": str(int(timestamp)),
                "X-Vault-Agent-Proof": proof,
            },
            action="resolve a Vault item",
        )

    # -- item.create (blind agent share, S-10) -------------------------------

    def mint_item_create(
        self, *, tenant_id: str, vault_id: str, typed_params: Sequence[str]
    ) -> dict[str, Any]:
        """``POST /v1/vaults/challenges {op:"item.create", tenant_id, vault_id, typed_params}``."""

        if not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id is not a Vault id")
        return self._call(
            "POST",
            "/vaults/challenges",
            json_body={
                "op": "item.create",
                "tenant_id": tenant_id,
                "vault_id": vault_id,
                "typed_params": list(typed_params),
            },
            action="start a Vault share",
        )

    def create_item_as_agent(
        self,
        *,
        vault_id: str,
        endpoint_id: str,
        challenge_id: str,
        delegation_id: str,
        timestamp: int,
        proof: str,
        name: str,
        kind: str,
        value: str,
        value_mac_key: str,
        username: str | None = None,
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        """``POST /v1/vaults/:vaultid/items?as=agent&endpoint_id=`` (single shot).

        Never retries (the route-27 challenge is single-use), never logs the
        body, disables redirects, and scrubs ``[value, username, value_mac_key]``
        from any error returned by the server (S-10).
        """

        if not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id is not a Vault id")
        body: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "value": value,
            "value_mac_key": value_mac_key,
        }
        if username:
            body["username"] = username
        if ttl_seconds is not None and ttl_seconds > 0:
            body["ttl_seconds"] = int(ttl_seconds)
        return self._call(
            "POST",
            f"/vaults/{vault_id}/items",
            params={"as": "agent", "endpoint_id": endpoint_id},
            json_body=body,
            headers={
                "X-Vault-Challenge": challenge_id,
                "X-Vault-Delegation": delegation_id,
                "X-Vault-Agent-Ts": str(int(timestamp)),
                "X-Vault-Agent-Proof": proof,
            },
            action="share a Vault item",
            extra_secrets=[value, username, value_mac_key],
        )

    # -- metadata-only reads (desktop vault proxy, S-10) ---------------------

    def item_status(self, *, vault_id: str, item_id: str) -> dict[str, Any]:
        """``GET /v1/vaults/:vaultid/items/:itemid/status`` (metadata/state only)."""

        if not VAULT_ID_RE.fullmatch(vault_id) or not ITEM_ID_RE.fullmatch(item_id):
            raise ValueError("vault_id/item_id are not Vault ids")
        return self._call(
            "GET",
            f"/vaults/{vault_id}/items/{item_id}/status",
            action="read Vault item status",
        )

    def list_vaults(
        self, *, tenant_id: str, cursor: str | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        """``GET /v1/vaults?tenant_id=...`` (metadata only)."""

        params: dict[str, str] = {"tenant_id": tenant_id}
        if cursor:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = str(int(limit))
        return self._call(
            "GET",
            "/vaults",
            params=params,
            action="list Vaults",
        )

    def vault_detail(self, vault_id: str) -> dict[str, Any]:
        """``GET /v1/vaults/:vaultid`` (route 5): metadata plus the live member list."""

        if not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id is not a Vault id")
        return self._call(
            "GET",
            f"/vaults/{vault_id}",
            action="read who can open a Vault",
            max_response_bytes=1_048_576,
        )

    def vault_readers(self, vault_id: str) -> dict[str, Any]:
        """``GET /v1/vaults/:vaultid/readers`` (route 48), as the signed-in person.

        On a Gen 2 manual vault the server reads the Authority's own roster and says
        whether the answer is ``complete``. Agent identities are refused, and an older
        server answers 403 or 404. The route takes no query, body or extra header.
        """

        if not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id is not a Vault id")
        return self._call(
            "GET",
            f"/vaults/{vault_id}/readers",
            action="prove who can open a Vault",
            max_response_bytes=65_536,
        )

    def list_items(
        self, *, vault_id: str, cursor: str | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        """``GET /v1/vaults/:vaultid/items`` (metadata only; never returns values)."""

        if not VAULT_ID_RE.fullmatch(vault_id):
            raise ValueError("vault_id is not a Vault id")
        params: dict[str, str] = {}
        if cursor:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = str(int(limit))
        return self._call(
            "GET",
            f"/vaults/{vault_id}/items",
            params=params or None,
            action="list Vault items",
        )

    def freeze_card(self, *, vault_id: str, item_id: str) -> dict[str, Any]:
        """``POST /v1/vaults/:vaultid/cards/:itemid/freeze`` (monotone-reducing; no step-up)."""

        if not VAULT_ID_RE.fullmatch(vault_id) or not ITEM_ID_RE.fullmatch(item_id):
            raise ValueError("vault_id/item_id are not Vault ids")
        return self._call(
            "POST",
            f"/vaults/{vault_id}/cards/{item_id}/freeze",
            action="freeze a Vault virtual card",
        )

    # -- Agent Delegate v2.1 opaque relay routes (Spec §5.2) -----------------

    def agent_bootstrap(self) -> dict[str, Any]:
        """``GET /v1/vaults/agent/bootstrap`` (signed beacon, certs, KRL, floor)."""

        return self._call(
            "GET",
            "/vaults/agent/bootstrap",
            action="fetch Vault v2.1 trust bootstrap",
            max_response_bytes=65_536,
        )

    def agent_enrol_google_config(self) -> tuple[str, str]:
        """``GET /v1/vaults/agent/enrol/config``: Google's ``(client_id, client_secret)``.

        Accepts only the exact v1 shape. Every failure is a fixed message with the HTTP
        status and never the upstream body, which could carry the secret.
        """
        import requests

        from local_operator.clients._http import APIError

        error = "Could not read Vault enrolment settings"
        try:
            response = self._request(
                "GET",
                f"{self.base_url}/vaults/agent/enrol/config",
                headers=dict(self._headers),
                allow_redirects=False,
                timeout=_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException:
            raise APIError(error, status_code=None) from None
        status = response.status_code
        if status != 200 or len(response.content) > _MAX_ENROL_CONFIG_BYTES:
            raise APIError(error, status_code=status)
        try:
            body = json.loads(response.content.decode("utf-8"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            raise APIError(error, status_code=status) from None
        google = body.get("google") if isinstance(body, dict) else None
        if (
            not isinstance(google, dict)
            or body.keys() != {"version", "google"}
            or type(body["version"]) is not int
            or body["version"] != 1
            or google.keys() != {"client_id", "client_secret"}
            or not all(
                isinstance(value, str) and _OAUTH_CLIENT_VALUE_RE.fullmatch(value)
                for value in google.values()
            )
        ):
            raise APIError(error, status_code=status)
        return google["client_id"], google["client_secret"]

    def agent_enrol_submit(
        self,
        payload: Mapping[str, Any],
        *,
        extra_secrets: Sequence[str | None] | None = None,
    ) -> dict[str, Any]:
        """``POST /v1/vaults/agent/enrol`` (HPKE-sealed enrolment submission)."""

        return self._call(
            "POST",
            "/vaults/agent/enrol",
            json_body=payload,
            action="submit Vault device enrolment",
            extra_secrets=extra_secrets,
            max_response_bytes=4_096,
        )

    def agent_enrol_status(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/enrol/status`` (device-signed read-only poll)."""

        return self._call(
            "POST",
            "/vaults/agent/enrol/status",
            json_body=payload,
            action="poll Vault enrolment status",
            max_response_bytes=8_192,
        )

    def agent_challenge(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/challenge`` (device-signed v2.1 op challenge)."""

        return self._call(
            "POST",
            "/vaults/agent/challenge",
            json_body=payload,
            action="mint Vault v2.1 challenge",
            max_response_bytes=8_192,
        )

    def agent_share(
        self,
        payload: Mapping[str, Any],
        *,
        extra_secrets: Sequence[str | None] | None = None,
    ) -> dict[str, Any]:
        """``POST /v1/vaults/agent/share`` (HPKE-sealed blind share; single shot)."""

        return self._call(
            "POST",
            "/vaults/agent/share",
            json_body=payload,
            action="share a Vault item",
            extra_secrets=extra_secrets,
            max_response_bytes=4_096,
        )

    def agent_resolve(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/resolve`` (HPKE-sealed resolve; enforces 32,768 B cap)."""

        from local_operator.vault_agent.wire import MAX_RESOLVE_RESPONSE_BYTES

        return self._call(
            "POST",
            "/vaults/agent/resolve",
            json_body=payload,
            action="resolve a Vault item",
            max_response_bytes=MAX_RESOLVE_RESPONSE_BYTES,
        )

    def agent_op_status(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/op-status`` (device-signed read-only status)."""

        return self._call(
            "POST",
            "/vaults/agent/op-status",
            json_body=payload,
            action="check Vault operation status",
            max_response_bytes=8_192,
        )

    # -- Vault session setup v1 (no browser, no Console) ----------------------

    def agent_device_enrol(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/device`` (device-signed; idempotent per key)."""

        return self._call(
            "POST",
            "/vaults/agent/device",
            json_body=payload,
            action="set up this device for Vault",
            max_response_bytes=4_096,
        )

    def agent_pair_open(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``POST /v1/vaults/agent/pair`` (device-signed; one vault, one hour)."""

        return self._call(
            "POST",
            "/vaults/agent/pair",
            json_body=payload,
            action="open a two-person Vault",
            max_response_bytes=4_096,
        )

    def agent_device_revoke(
        self,
        *,
        tenant_id: str,
        eid: str,
        this_device: bool = False,
        confirm_sign_out: bool = False,
    ) -> dict[str, Any]:
        """``POST /v1/vaults/agent/device/revoke``. Not device-signed: the key may be lost.

        ``this_device`` ends only this sign-in; without it the server ends every one.
        ``confirm_sign_out`` is the person's yes to being signed out for a device Radient
        has no record of. Each is sent only when true.
        """

        body: dict[str, Any] = {"tenant_id": tenant_id, "eid": eid}
        if this_device:
            body["this_device"] = True
        if confirm_sign_out:
            body["confirm_sign_out"] = True
        return self._call(
            "POST",
            "/vaults/agent/device/revoke",
            json_body=body,
            action="remove a Vault device",
            max_response_bytes=4_096,
        )
