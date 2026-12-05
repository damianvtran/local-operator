"""The one agent resolve flow: mint (route 27), prove, resolve (route 15).

Called by the ``secret`` tool's ``vault_resolve`` verb and nothing else. Each
step is a contract item (VAULT.md §4.1 step 4, §6.9); the order matters:

1. Re-check the gate, the cached grant and the seed BEFORE any network call,
   so a closed gate or a missing grant never mints a challenge it cannot use.
2. Mint a ``resolve`` challenge with the person's bearer and validate the
   answer's shape: ``tenant_id`` must be the owner's tenant (a challenge minted
   for another organization can never verify), a 64-hex local id, a 32-hex
   authority id, and ``ledger_version`` as a canonical decimal STRING.
3. Sign the agent-proof message over the commitment with the CURRENT Unix
   seconds (the authority's window is ±60 s inclusive).
4. One route-15 call. **Never retried**: the challenge is single-use, and a
   ``503`` can follow a burned row, so a retry is a new mint the agent decides
   on, not something this flow does behind its back.

The value is returned to the caller (the tool), which lands it in the session
credential store; nothing here logs or formats it.

REFUSALS ARE MODEL-FACING (English by design, like every tool result) and each
one names the remedy, because the agent has to tell its person what to do and
"something went wrong" leaves both of them stuck (design §7 risk 6).
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlsplit

from local_operator.vault_agent import eligibility, keys, wire
from local_operator.vault_agent.client import (
    AUTHORITY_CHALLENGE_RE,
    ITEM_ID_RE,
    LOCAL_CHALLENGE_RE,
    VAULT_ID_RE,
    VaultClient,
)

#: The one sentence for the dark state (production today: the delegation port is
#: unwired, so routes 27-30 answer 503 and route 1 says delegations_available
#: false). Not an error loop: the agent is told plainly and to stop.
UNAVAILABLE = (
    "Agent access to Radient Vault isn't available yet (the service answered "
    "'unavailable'). Do not retry now; tell the user it is not available yet."
)
NOT_CONNECTED = (
    "This agent has no live Radient Vault access. Ask the user to run "
    "`lop vault connect` in a terminal and approve it in the console, then try again."
)

INVALID_ID = (
    "Radient Vault couldn't use an id in this request. Ask the user to run "
    "`lop vault connect` again."
)
KEY_UNREADABLE = (
    "This machine's Radient Vault agent key could not be read. Ask the user to run "
    "`lop vault disconnect` and then `lop vault connect` to create a new one."
)

_CONSOLE_ITEM_PATH = re.compile(
    r"/dashboard/vaults/(vlt_[0-9A-Za-z_-]+)/items/(vit_[0-9A-Za-z_-]+)/?$"
)


class VaultAgentRefusal(Exception):
    """A resolve that did not produce a value. ``str(exc)`` is the model message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Resolved:
    value: str
    username: str | None
    expires_at: str | None


def parse_reference(vault_id: str | None, item_id: str | None) -> tuple[str, str]:
    """``(vault_id, item_id)`` from the two ids, or a console item URL in either.

    Agent access is manual-vault only, so in v1 the ids come from the person or a
    console link (``…/dashboard/vaults/<vlt_>/items/<vit_>``); the model passes
    them through and never invents either (VAULT.md §4).
    """

    from local_operator.vault_agent.cli import CONSOLE_ORIGIN

    for candidate in (item_id, vault_id):
        text = (candidate or "").strip()
        if "://" in text:
            # THE console link, from the console's exact origin only. The ids
            # alone would be harmless from any host (the request always goes to
            # the configured API and the authority enforces the grant's scope),
            # but a foreign host is a provenance signal: the link did not come
            # from the console, so the model should ask rather than follow it.
            parts = urlsplit(text)
            match = _CONSOLE_ITEM_PATH.search(parts.path)
            if f"{parts.scheme}://{parts.netloc}" != CONSOLE_ORIGIN or not match:
                raise VaultAgentRefusal(
                    "invalid_reference",
                    f"Only a console item link from {CONSOLE_ORIGIN} is accepted. Ask the "
                    "user for the link or for both ids (vlt_... and vit_...).",
                )
            return match.group(1), match.group(2)
    vault = (vault_id or "").strip()
    item = (item_id or "").strip()
    if not VAULT_ID_RE.fullmatch(vault) or not ITEM_ID_RE.fullmatch(item):
        raise VaultAgentRefusal(
            "invalid_reference",
            "vault_resolve needs both ids the user shared: vault_id (vlt_...) and "
            "item_id (vit_...), or the console item link. Never guess an id.",
        )
    return vault, item


def default_client_factory(config_dir: Path) -> VaultClient | None:
    from local_operator.hub_org.eligibility import person_client

    resolved = person_client(config_dir)
    return None if resolved is None else VaultClient.for_person(resolved[0])


#: Closed snake_case identifier grammar for upstream error codes (S-2).
_SAFE_ERROR_CODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")


def _sanitize_error_code(raw: Any) -> str | None:
    if isinstance(raw, str) and _SAFE_ERROR_CODE_RE.fullmatch(raw):
        return raw
    return None


def _code(exc: BaseException) -> tuple[int | None, str | None, dict[str, Any]]:
    details = getattr(exc, "details", None)
    return (
        getattr(exc, "status_code", None),
        _sanitize_error_code(getattr(exc, "code", None)),
        details if isinstance(details, dict) else {},
    )


def refusal_for(
    config_dir: Path,
    exc: BaseException,
    *,
    operation: Literal["resolve", "share"] = "resolve",
) -> VaultAgentRefusal:
    """Map an upstream refusal to its model message, applying its side effect.

    The side effects are the point of mapping here rather than in the tool:
    ``delegation_required`` forgets the cached grant (revoked, expired, a
    re-enrolment or a key the authority does not hold all look the same, and all
    mean "connect again"), and a plan refusal closes the gate at once instead of
    waiting for the next boundary refresh.
    """

    status, code, details = _code(exc)
    if status == 503 or code == "vault_unavailable":
        return VaultAgentRefusal("unavailable", UNAVAILABLE)
    if code == "delegation_required":
        eligibility.clear_grant(config_dir)
        return VaultAgentRefusal("delegation_required", NOT_CONNECTED)
    if code == "assertion_invalid" and details.get("reason") == "proof_invalid":
        return VaultAgentRefusal(
            "proof_invalid",
            "Radient Vault rejected the agent proof as out of window or for the wrong "
            "endpoint. Ask the user to check this computer's clock is set automatically, "
            "then try once more.",
        )
    if code == "vault_no_access":
        if operation == "share":
            return VaultAgentRefusal(
                "vault_no_access",
                "The user does not have write access to that vault, so their agent cannot "
                "share items into it. Ask them to check their vault membership and "
                "delegation permissions in the console.",
            )
        return VaultAgentRefusal(
            "vault_no_access",
            "The user is no longer a member of that vault, so their agent cannot read "
            "it. Ask them to check they still have access in the console.",
        )
    if status == 401:
        return VaultAgentRefusal(
            "identity_required",
            "Radient refused the user's sign-in (signed out, or this machine's Team "
            "Bridge endpoint is paused). Ask the user to run `lop login radient` and "
            "check Team Bridge is on.",
        )
    if code in ("vault_not_available", "plan_required"):
        eligibility.close(config_dir, reason=code)
        return VaultAgentRefusal(
            code,
            "Radient Vault isn't available for this account's organization (it needs a "
            "Team plan). Use the local secret store instead.",
        )
    if code == "conversation_vaults_disabled":
        return VaultAgentRefusal(code, "Conversation vaults aren't available yet.")
    if status == 410 or code in ("secret_expired", "vault_item_expired"):
        return VaultAgentRefusal(
            code or "expired", "That Vault item has expired. Ask the user to share it again."
        )
    if status == 404:
        if operation == "share":
            return VaultAgentRefusal(
                code or "not_found",
                "No such Radient Vault for this user (check vault_id in the console).",
            )
        return VaultAgentRefusal(
            code or "not_found",
            "No such Vault item for this user (check both ids, or ask the user for the "
            "console link).",
        )
    if code == "rate_limited" or status == 429:
        return VaultAgentRefusal(
            "rate_limited", "Radient Vault is rate limiting requests; wait a minute."
        )
    if code == "vault_quota_exceeded" or status == 409:
        return VaultAgentRefusal(
            code or "vault_quota_exceeded",
            "That Radient Vault has reached its item limit or conflicted with an existing "
            "operation. Ask the user to clear old items or try a different vault.",
        )
    if code == "payload_too_large" or status == 413:
        return VaultAgentRefusal(
            "payload_too_large",
            "That secret is too large for Radient Vault (max 16 KiB value, 1 KiB username).",
        )
    if code in ("vault_frozen", "vault_disabled"):
        return VaultAgentRefusal(
            code,
            "That organization's Radient Vaults are currently frozen or disabled. "
            "Ask the user to check their organization's Vault status in the console.",
        )
    label = code or (f"HTTP {status}" if status else "no response")
    if operation == "share":
        return VaultAgentRefusal(
            code or "error",
            f"Radient Vault did not accept the shared item ({label}); the outcome is unknown. "
            "Do not retry in a loop.",
        )
    return VaultAgentRefusal(
        code or "error",
        f"Radient Vault did not return the item ({label}); the outcome is unknown. "
        "Do not retry in a loop.",
    )


def _validated_mint(answer: dict[str, Any], *, tenant_id: str) -> tuple[str, str, int]:
    challenge_id = answer.get("challenge_id")
    authority_id = answer.get("authority_challenge_id")
    if answer.get("tenant_id") != tenant_id:
        raise VaultAgentRefusal(
            "wrong_tenant",
            "That vault belongs to a different organization than this machine's Team "
            "Bridge endpoint, so this agent cannot read it.",
        )
    try:
        ledger = wire.parse_ledger_version(answer.get("ledger_version"))
    except ValueError:
        ledger = None
    if (
        not isinstance(challenge_id, str)
        or not LOCAL_CHALLENGE_RE.fullmatch(challenge_id)
        or not isinstance(authority_id, str)
        or not AUTHORITY_CHALLENGE_RE.fullmatch(authority_id)
        or ledger is None
    ):
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault answered in a shape this version of Local Operator does not "
            "understand. Ask the user to update (`lop update`).",
        )
    return challenge_id, authority_id, ledger


def resolve_item(
    config_dir: Path,
    *,
    vault_id: str,
    item_id: str,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    clock: Callable[[], float] = time.time,
) -> Resolved:
    """Resolve one item as this machine's agent. Raises :class:`VaultAgentRefusal`."""

    config_dir = Path(config_dir)
    gate = eligibility.gate(config_dir)
    if gate is None:
        # Defence in depth: the verb is not on the schema when the gate is
        # closed, so reaching here means a stale schema or a forged call.
        raise VaultAgentRefusal(
            "not_available",
            "Radient Vault agent access is not available on this machine (it needs a "
            "signed-in Radient Team plan and Team Bridge). Use the local secret store.",
        )
    try:
        seed = keys.load_seed(gate.endpoint_id, config_dir)
    except Exception:  # noqa: BLE001 - a damaged row or a store/broker failure
        # Fail closed with a remedy rather than a traceback: no value is
        # produced either way, and the person can mint a fresh key.
        raise VaultAgentRefusal("key_unreadable", KEY_UNREADABLE) from None
    if seed is None:
        raise VaultAgentRefusal("not_connected", NOT_CONNECTED)

    # Check known identifiers for NFC BEFORE any network call (including a
    # route-29 refresh): a non-NFC id could never verify (wire.s refuses it).
    if any(
        unicodedata.normalize("NFC", value) != value
        for value in (gate.tenant_id, gate.endpoint_id, vault_id, item_id)
    ):
        raise VaultAgentRefusal("invalid_id", INVALID_ID)

    fingerprint = keys.fingerprint_for_seed(seed)
    cached = eligibility.read_grants(
        config_dir,
        tenant_id=gate.tenant_id,
        endpoint_id=gate.endpoint_id,
        fingerprint=fingerprint,
    )
    grant: eligibility.Grant | None = None
    if eligibility.has_cached_scope(config_dir):
        grant = eligibility.select_read_grant(
            cached,
            vault_id=vault_id,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
        )

    client: VaultClient | None = None
    if grant is None:
        # Refresh route-29 delegations once when the cache predates multi-grant
        # scope caching or does not yet carry a grant covering ``vault_id``.
        try:
            client = client_factory(config_dir)
        except Exception:  # noqa: BLE001 - an unreadable sign-in record reads as signed out
            client = None
        if client is None:
            raise VaultAgentRefusal(
                "identity_required",
                "The user is not signed in to Radient on this machine. Ask them to run "
                "`lop login radient`.",
            )
        try:
            refreshed = pick_up_all(
                client,
                tenant_id=gate.tenant_id,
                endpoint_id=gate.endpoint_id,
                fingerprint=fingerprint,
            )
        except Exception as exc:  # noqa: BLE001 - classified
            raise refusal_for(config_dir, exc) from None
        if refreshed:
            eligibility.write_grant(config_dir, refreshed[0], grants=refreshed)
        else:
            eligibility.clear_grant(config_dir)
            raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
        grant = eligibility.select_read_grant(
            refreshed,
            vault_id=vault_id,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
        )
        if grant is None:
            raise VaultAgentRefusal(
                "no_access",
                f"This agent has no live Radient Vault grant covering vault {vault_id}. "
                "Ask the user to run `lop vault connect` to approve access to that vault, "
                "then try again.",
            )

    if client is None:
        try:
            client = client_factory(config_dir)
        except Exception:  # noqa: BLE001 - an unreadable sign-in record reads as signed out
            client = None
        if client is None:
            raise VaultAgentRefusal(
                "identity_required",
                "The user is not signed in to Radient on this machine. Ask them to run "
                "`lop login radient`.",
            )

    # Also check the selected delegation_id for NFC before spending a single-use
    # challenge on route 27.
    if unicodedata.normalize("NFC", grant.delegation_id) != grant.delegation_id:
        raise VaultAgentRefusal("invalid_id", INVALID_ID)

    try:
        answer = client.mint_resolve(vault_id=vault_id, item_id=item_id)
    except VaultAgentRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 - classified
        raise refusal_for(config_dir, exc) from None
    challenge_id, authority_id, ledger = _validated_mint(answer, tenant_id=gate.tenant_id)

    timestamp = int(clock())
    try:
        commitment = wire.resolve_commitment(
            tenant_id=gate.tenant_id,
            vault_id=vault_id,
            item_id=item_id,
            authority_challenge_id=authority_id,
            ledger_version=ledger,
        )
        message = wire.agent_proof_message(
            commitment=commitment,
            delegation_id=grant.delegation_id,
            endpoint_id=gate.endpoint_id,
            timestamp=timestamp,
        )
    except ValueError:
        # A non-NFC id (wire.s): the authority would sign other bytes, so the
        # proof could never verify. Refused locally, before route 15.
        raise VaultAgentRefusal("invalid_id", INVALID_ID) from None
    proof = keys.sign_proof(seed, message)
    try:
        body = client.resolve_as_agent(
            vault_id=vault_id,
            item_id=item_id,
            endpoint_id=gate.endpoint_id,
            challenge_id=challenge_id,
            delegation_id=grant.delegation_id,
            timestamp=timestamp,
            proof=proof,
        )
    except Exception as exc:  # noqa: BLE001 - classified; never retried (single-use challenge)
        raise refusal_for(config_dir, exc) from None
    value = body.get("value")
    if not isinstance(value, str) or not value.strip():
        raise VaultAgentRefusal("protocol_error", "Radient Vault returned no value for that item.")
    username = body.get("username")
    expires_at = body.get("expires_at")
    return Resolved(
        value=value,
        username=username if isinstance(username, str) and username else None,
        expires_at=expires_at if isinstance(expires_at, str) else None,
    )


def pick_up_all(
    client: VaultClient, *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> list[eligibility.Grant]:
    """One route-29 read (every page) returning all matching live grants."""

    rows = client.list_delegations(tenant_id)
    return eligibility.select_grants(
        rows, tenant_id=tenant_id, endpoint_id=endpoint_id, fingerprint=fingerprint
    )


def pick_up(
    client: VaultClient, *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> eligibility.Grant | None:
    """One route-29 read (every page) and the §6.20 selection."""

    grants = pick_up_all(
        client, tenant_id=tenant_id, endpoint_id=endpoint_id, fingerprint=fingerprint
    )
    return grants[0] if grants else None
