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

import os
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Protocol
from urllib.parse import unquote, urlsplit

from local_operator.clients._http import APIError
from local_operator.vault_agent import crypto, eligibility, keys, trust, wire
from local_operator.vault_agent.client import (
    AUTHORITY_CHALLENGE_RE,
    ITEM_ID_RE,
    LOCAL_CHALLENGE_RE,
    VAULT_ID_RE,
    VaultClient,
)

#: A closed local eligibility gate and a service refusal are different facts.
#: Neither determines whether another runtime, account or device has access.
GATE_CLOSED = (
    "Radient Vault is not available to this agent now. Check `lop vault status --json` "
    "as in guide://credentials. If available, check the tools in a fresh session. "
    "Do not send the value or switch channels."
)
UNAVAILABLE = (
    "Radient Vault returned 'unavailable' for this request. Stop and report that refusal; "
    "do not retry now."
)
NOT_CONNECTED = (
    "This agent has no live Radient Vault access. Ask the user to run "
    "`lop vault connect` in a terminal and approve it in the console, then try again."
)

NATIVE_APPROVAL_GUIDANCE = (
    "Ask the user to approve access for this enrolled device in Radient Console’s Agent access, "
    "then run `lop vault connect --sync` and retry once."
)
NATIVE_NOT_CONNECTED = "This device has no live Radient Vault access. " + NATIVE_APPROVAL_GUIDANCE
#: Model-facing. Starting the command is delegable; signing in and approving never are.
ENROLL_GUIDANCE = (
    "If the user asked you to set up this device and it has a browser, run `lop vault enroll` "
    "yourself in the background with `timeout=1800` and relay its fingerprint; otherwise ask them "
    "to run it. Only the user completes the sign-in, compares the fingerprint and activates the "
    "device in Console."
)
_NATIVE_REENROLL = (
    ENROLL_GUIDANCE + " They then approve access again, and the same command picks it up; if it "
    "stopped first, run `lop vault connect --sync`."
)
NATIVE_KEY_UNREADABLE = "This device's Radient Vault key could not be read. " + _NATIVE_REENROLL
NATIVE_EPOCH_GUIDANCE = "This device's Radient Vault activation is out of date. " + _NATIVE_REENROLL

INVALID_ID = (
    "Radient Vault couldn't use an id in this request. Ask the user to run "
    "`lop vault connect` again."
)
KEY_UNREADABLE = (
    "This machine's Radient Vault agent key could not be read. Ask the user to run "
    "`lop vault disconnect` and then `lop vault connect` to create a new one."
)
LOCAL_STOPPED = (
    "This device has stopped sending Vault requests (local stop). Ask the user to "
    "re-enable or re-enroll this device before retrying."
)
#: Hard refusal for ``kind == "payment_card"`` (RFC v2 R-3): virtual payment cards
#: never resolve into ``VariableStore`` or shell environment variables.
PAYMENT_CARD_RESOLVE_REFUSED = (
    "Virtual payment cards (kind='payment_card') cannot be resolved with "
    '`secret(op="vault_resolve")` into session credentials or shell variables. '
    "Use the virtual card checkout flow instead, or ask the user to open the "
    "card in Radient Console."
)

#: Vault Authority Gen 2 kind code for ``payment_card`` (RFC v2 §3.1).
_PAYMENT_CARD_KIND_CODE = 6

_CONSOLE_ITEM_PATH = re.compile(
    r"^/dashboard/vaults/(vlt_[0-9A-Za-z_-]+)/items/(vit_[0-9A-Za-z_-]+)/?$"
)
_CONSOLE_CARD_PATH = re.compile(
    r"^/dashboard/vault-cards/(vlt_[0-9A-Za-z_-]+)/(vit_[0-9A-Za-z_-]+)(?:/.*)?$"
)


def is_payment_card_kind(raw: Any) -> bool:
    """True when ``raw`` names ``payment_card`` (any case/whitespace or Gen 2 code 6)."""

    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw == _PAYMENT_CARD_KIND_CODE
    return isinstance(raw, str) and raw.strip().lower() == "payment_card"


class VaultAgentRefusal(Exception):
    """A resolve that did not produce a value. ``str(exc)`` is the model message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Resolved:
    # Never in a repr: a debugger, log line or assertion must not print them.
    value: str = field(repr=False)
    username: str | None = field(repr=False)
    expires_at: str | None
    name: str | None = None
    kind: str | None = None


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
            origin = f"{parts.scheme.lower()}://{parts.netloc.lower()}"
            decoded_path = unquote(parts.path)
            if origin == CONSOLE_ORIGIN.lower() and (
                decoded_path.lower().startswith("/dashboard/vault-cards/")
                or _CONSOLE_CARD_PATH.fullmatch(decoded_path)
            ):
                # R-3: Console virtual card links (/dashboard/vault-cards/...) are
                # never resolvable via vault_resolve; refuse before any HTTP call.
                raise VaultAgentRefusal(
                    "payment_card_resolve_refused",
                    PAYMENT_CARD_RESOLVE_REFUSED,
                )
            match = _CONSOLE_ITEM_PATH.fullmatch(parts.path)
            if origin != CONSOLE_ORIGIN.lower() or not match:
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
    native: bool = False,
    cache_revision: int | None = None,
) -> VaultAgentRefusal:
    """Apply legacy cache invalidation and current plan closures when appropriate.

    A native refusal proves nothing about another (grant, vault) pair. This
    mapper cannot safely infer that the rest of the cached candidates are dead.
    """

    status, code, details = _code(exc)
    if status == 403 and code in ("org_mfa_enrollment_required", "org_mfa_reauth_required"):
        from local_operator.providers.failover import org_mfa_guidance
        from local_operator.providers.oauth.callback_server import (
            extract_org_mfa_org_name,
        )

        # Hybrid org-MFA 403 on an unexpired access token: guide re-login
        # WITHOUT clearing cached grants or closing Vault eligibility (the
        # delegation is intact once the user completes MFA sign-in).
        return VaultAgentRefusal(
            code,
            org_mfa_guidance(
                code,
                org_name=extract_org_mfa_org_name(details),
                surface="wire",
                locale="en",
            ),
        )
    if code in ("payment_card_resolve_refused", "payment_card_not_resolvable") or (
        code in ("vault_denied", "unsupported_item_kind")
        and (
            is_payment_card_kind(details.get("kind")) or is_payment_card_kind(details.get("reason"))
        )
    ):
        return VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)
    if code == "endpoint_revoked":
        # Clear cached grant only — never permanently overwrite enrollment.json
        # to state="revoked" from an unsigned HTTP 409 without a signed
        # endpoint_receipt (S-11).
        if not native:
            eligibility.clear_grant(config_dir, expected_revision=cache_revision)
        return VaultAgentRefusal(
            "endpoint_revoked",
            "This device's Radient Vault endpoint has been revoked at the Authority. "
            "It needs a new device key. " + ENROLL_GUIDANCE,
        )
    if code == "endpoint_paused":
        return VaultAgentRefusal(
            "endpoint_paused",
            "This device's Radient Vault endpoint is paused at the Authority. "
            "Ask the user to resume it in the Console Devices page and grant fresh access.",
        )
    if code == "endpoint_limit":
        return VaultAgentRefusal(
            "endpoint_limit",
            "This account has reached the maximum number of enrolled Vault endpoints. "
            "Ask the user to revoke an unused device in the Console Devices page.",
        )
    if code == "floor_unavailable":
        return VaultAgentRefusal(
            "floor_unavailable",
            "Radient Vault's generation floor verification is unavailable; refusing to "
            "proceed or downgrade. Try again later.",
        )
    if code == "outcome_unknown":
        return VaultAgentRefusal(
            "outcome_unknown",
            "Radient Vault operation outcome is unknown. Do not resubmit the same challenge.",
        )
    if status == 503 or code == "vault_unavailable":
        return VaultAgentRefusal("unavailable", UNAVAILABLE)
    if code == "delegation_required":
        if not native:
            eligibility.clear_grant(config_dir, expected_revision=cache_revision)
        return VaultAgentRefusal(
            "delegation_required", NATIVE_NOT_CONNECTED if native else NOT_CONNECTED
        )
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
    if code == "team_trial_ended":
        # Close the cached gate immediately so subsequent turns stop minting
        # doomed challenges, while telling the user their items are preserved
        # until an organization owner subscribes (no purge countdown).
        eligibility.close(config_dir, reason=code)
        return VaultAgentRefusal(
            code,
            "This organization's free Radient Team trial has ended, so Radient Vault access "
            "is paused. Existing vault items are kept and will unlock once an organization "
            "owner subscribes to a Team plan in the console.",
        )
    if code in ("vault_not_available", "plan_required"):
        eligibility.close(config_dir, reason=code)
        return VaultAgentRefusal(
            code,
            "Radient Vault isn't available for this account's organization (it needs a "
            "Team plan or active free trial). Stop; the local store cannot replace this handoff.",
        )
    if code == "conversation_vaults_disabled":
        return VaultAgentRefusal(code, "Conversation vaults are disabled. Stop this handoff.")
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


def is_ambiguous_transport_error(exc: BaseException) -> bool:
    """True when an in-flight submit may have reached the Authority without a clear response."""

    status, code, _ = _code(exc)
    return status is None or status in (502, 504) or code == "outcome_unknown"


def query_op_status(
    client: VaultClient,
    *,
    anchor: trust.TrustAnchor,
    bootstrap: trust.VerifiedBootstrap,
    seed: bytes,
    op_id: str,
    eid: str,
    config_dir: Path | None = None,
    clock: Callable[[], float] = time.time,
) -> trust.VerifiedOpStatus:
    """Device-signed read-only ``op_status`` query (Spec §1.3 #4, Annex §A3.2)."""

    ts = int(clock())
    sig = keys.sign_proof(
        seed,
        wire.op_status_req_sig_message(op_id=op_id, eid=eid, ts_unix=ts),
    )
    body = client.agent_op_status({"op": op_id, "eid": eid, "ts": ts, "sig": sig})
    active_bootstrap = bootstrap
    if isinstance(body.get("bootstrap"), dict):
        purpose = "share-op" if wire.OP_SHARE_ID_RE.fullmatch(op_id) else "resolve-op"
        active_bootstrap = anchor.verify_bootstrap(
            body["bootstrap"],
            config_dir=config_dir,
            now=clock(),
            required_purposes=(purpose,),
        )
    return anchor.verify_op_status_response(
        body,
        bootstrap=active_bootstrap,
        expected_op_id=op_id,
        eid=eid,
        config_dir=config_dir,
        now=clock(),
    )


def endpoint_is_retired(client: VaultClient, *, seed: bytes, eid: str) -> bool:
    """Whether the Authority says this device itself is revoked or paused.

    A refused challenge cannot say so: an expired or missing approval on a live device gets
    the same 403. ``op_status`` involves no approval. It answers "none" for an op that never
    existed while the endpoint is active, and refuses only when the endpoint is not. Pausing
    ends the activation as surely as revoking, so neither can be used again. Any other
    failure is not evidence. A device that was paused AND resumed looks active here.
    """

    from local_operator.clients._http import APIError

    op_id, ts = f"vrv_{secrets.token_hex(16)}", int(time.time())
    sig = keys.sign_proof(seed, wire.op_status_req_sig_message(op_id=op_id, eid=eid, ts_unix=ts))
    try:
        client.agent_op_status({"op": op_id, "eid": eid, "ts": ts, "sig": sig})
    except APIError as exc:
        return exc.code in ("endpoint_revoked", "endpoint_paused") or (
            exc.status_code == 403 and exc.code == "delegation_required"
        )
    except Exception:  # noqa: BLE001 - no answer is not an answer
        return False
    return False


def refusal_for_ambiguous_op(
    client: VaultClient,
    *,
    anchor: trust.TrustAnchor,
    bootstrap: trust.VerifiedBootstrap,
    seed: bytes,
    op_id: str,
    eid: str,
    challenge_exp: int,
    operation: Literal["resolve", "share"],
    config_dir: Path | None = None,
    clock: Callable[[], float] = time.time,
) -> VaultAgentRefusal:
    """Classify an ambiguous submit via read-only ``op_status`` (Annex §A3.3).

    NEVER auto-resubmits the same challenge or starts a fresh operation.
    Reports ``unknown`` as unknown, and expired ``started`` as "possibly released"
    (resolve) / "possibly released/committed" (share).
    """

    try:
        st = query_op_status(
            client,
            anchor=anchor,
            bootstrap=bootstrap,
            seed=seed,
            op_id=op_id,
            eid=eid,
            config_dir=config_dir,
            clock=clock,
        )
    except Exception:  # noqa: BLE001 - unreadable/unverified status stays unknown
        return VaultAgentRefusal(
            "outcome_unknown",
            f"Radient Vault {operation} outcome is unknown (op_status unavailable). "
            "Do not resubmit the same challenge.",
        )

    now_unix = int(clock())
    if st.state == "released":
        return VaultAgentRefusal(
            "already_released",
            "Radient Vault already released that resolve operation; values cannot be "
            "re-fetched on the same operation. Do not resubmit the same challenge.",
        )
    if st.state == "committed":
        return VaultAgentRefusal(
            "already_committed",
            "Radient Vault already committed that share operation. Do not resubmit.",
        )
    if st.state == "aborted":
        return VaultAgentRefusal(
            "op_aborted",
            f"Radient Vault confirmed the {operation} operation aborted without completing.",
        )
    if st.state == "started":
        if now_unix >= challenge_exp:
            if operation == "resolve":
                return VaultAgentRefusal(
                    "possibly_released",
                    "Radient Vault operation remained 'started' after challenge expiry — "
                    "unconfirmed; treat as possibly released. Do not resubmit the same challenge.",
                )
            return VaultAgentRefusal(
                "possibly_released",
                "Radient Vault share remained 'started' after challenge expiry — "
                "unconfirmed; treat as possibly released/committed. "
                "Do not resubmit the same challenge.",
            )
        return VaultAgentRefusal(
            "outcome_unknown",
            f"Radient Vault {operation} operation is still in progress (unknown outcome). "
            "Do not resubmit the same challenge.",
        )
    # st.state == "none"
    if now_unix < challenge_exp:
        return VaultAgentRefusal(
            "outcome_unknown",
            f"Radient Vault has not recorded the {operation} operation yet (outcome unknown). "
            "Do not resubmit the same challenge.",
        )
    return VaultAgentRefusal(
        "op_not_recorded",
        f"Radient Vault confirmed the challenge expired without recording the "
        f"{operation} operation.",
    )


def _format_unix_rfc3339(ts_unix: int) -> str | None:
    if ts_unix <= 0:
        return None
    return datetime.fromtimestamp(ts_unix, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class NativeChallengeEpochMismatch(VaultAgentRefusal):
    """Only authenticated, current Authority evidence can diagnose a stale activation."""


class NativeScopeDenied(VaultAgentRefusal):
    """An ambiguous per-scope HTTP refusal; not positive evidence of revocation."""


def native_resolve_bootstrap(
    config_dir: Path,
    client: VaultClient,
    *,
    trust_anchor: trust.TrustAnchor | None = None,
    clock: Callable[[], float] = time.time,
) -> tuple[trust.TrustAnchor, trust.VerifiedBootstrap]:
    try:
        anchor = trust_anchor if trust_anchor is not None else trust.TrustAnchor.default()
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None
    try:
        raw_bootstrap = client.agent_bootstrap()
    except Exception as exc:  # noqa: BLE001
        raise refusal_for(config_dir, exc, operation="resolve", native=True) from None
    try:
        return anchor, anchor.verify_bootstrap(
            raw_bootstrap,
            config_dir=config_dir,
            now=clock(),
            required_purposes=("resolve-op",),
        )
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None


def native_resolve_challenge(
    config_dir: Path,
    *,
    gate: eligibility.Gate,
    grant: eligibility.Grant,
    seed: bytes,
    client: VaultClient,
    vault_id: str,
    trust_anchor: trust.TrustAnchor | None = None,
    clock: Callable[[], float] = time.time,
    admission: tuple[trust.TrustAnchor, trust.VerifiedBootstrap] | None = None,
) -> tuple[trust.TrustAnchor, trust.VerifiedChallenge]:
    """Verify a current Authority admission without submitting a resolve or releasing data."""

    if (
        not gate.is_gen2
        or not grant.is_gen2
        or grant.tenant_wide
        or (grant.tenant_id, grant.endpoint_id, grant.ae, grant.tm_inc, grant.key_fingerprint)
        != (gate.tenant_id, gate.endpoint_id, gate.ae, gate.tm_inc, gate.key_fingerprint)
        or keys.fingerprint_for_seed(seed) != gate.key_fingerprint
        or eligibility.grant_expired(grant, now=clock())
    ):
        raise VaultAgentRefusal("delegation_required", NATIVE_NOT_CONNECTED)
    if vault_id not in grant.vault_ids:
        raise VaultAgentRefusal(
            "no_access",
            f"This agent has no live Gen 2 Radient Vault grant covering vault {vault_id}.",
        )

    # The CLI's multi-scope probe may reuse a verified, still-current trust
    # bundle. Every challenge still checks signature, exact scope, freshness and HWM.
    anchor, bootstrap = admission or native_resolve_bootstrap(
        config_dir, client, trust_anchor=trust_anchor, clock=clock
    )

    # Device-signed challenge request -> verify Authority-signed challenge.
    ts_ch = int(clock())
    ch_sig = keys.sign_proof(
        seed,
        wire.challenge_req_sig_message(
            op_kind="resolve",
            vault=vault_id,
            delegation_id=grant.delegation_id,
            eid=gate.endpoint_id,
            ts_unix=ts_ch,
        ),
    )
    try:
        raw_chal = client.agent_challenge(
            {
                "op_kind": "resolve",
                "vault": vault_id,
                "delegation": grant.delegation_id,
                "eid": gate.endpoint_id,
                "ts": ts_ch,
                "sig": ch_sig,
            }
        )
    except Exception as exc:  # noqa: BLE001
        refusal = refusal_for(config_dir, exc, operation="resolve", native=True)
        # Distinguish a per-scope 403 from transport/server failures using the
        # same code. Neither is evidence that a cached scope is permanently gone.
        if (
            isinstance(exc, APIError)
            and exc.status_code == 403
            and refusal.code in ("delegation_required", "vault_no_access")
        ):
            raise NativeScopeDenied(refusal.code, str(refusal)) from None
        raise refusal from None

    try:
        chal = anchor.verify_challenge_response(
            raw_chal,
            bootstrap=bootstrap,
            expected_op_kind="resolve",
            expected_tenant=gate.tenant_id,
            expected_vault=vault_id,
            expected_eid=gate.endpoint_id,
            expected_ae=gate.ae,
            config_dir=config_dir,
            now=clock(),
        )
    except trust.TrustError as exc:
        if exc.code == "trust_endpoint_epoch_mismatch":
            raise NativeChallengeEpochMismatch(exc.code, NATIVE_EPOCH_GUIDANCE) from None
        raise VaultAgentRefusal(exc.code, str(exc)) from None

    return anchor, chal


def _resolve_item_v2(
    config_dir: Path,
    *,
    gate: eligibility.Gate,
    grant: eligibility.Grant,
    seed: bytes,
    client: VaultClient,
    vault_id: str,
    item_id: str,
    trust_anchor: trust.TrustAnchor | None,
    clock: Callable[[], float],
    ephemeral_key_factory: Callable[[], tuple[Any, bytes]],
    op_id_override: str | None,
) -> Resolved:
    """Gen 2 v2.1 blind resolve: device-signed challenge + ephemeral P-256 rk + sig-before-HPKE."""
    anchor, chal = native_resolve_challenge(
        config_dir,
        gate=gate,
        grant=grant,
        seed=seed,
        client=client,
        vault_id=vault_id,
        trust_anchor=trust_anchor,
        clock=clock,
    )

    # 3. Fresh per-operation ephemeral P-256 key rk + signed resolve request.
    rk_priv, rk_sec1 = ephemeral_key_factory()
    op_id = op_id_override or f"vrv_{os.urandom(16).hex()}"
    ts_op = int(clock())
    try:
        req_digest = wire.resolve_req_digest(
            op_id=op_id,
            challenge_id=chal.challenge_id,
            ledger=chal.ledger,
            vault=vault_id,
            item=item_id,
            delegation_id=grant.delegation_id,
            eid=gate.endpoint_id,
            ae=gate.ae,
            rk_sec1=rk_sec1,
            krl_epoch=chal.bootstrap.krl.krl_epoch,
            floor_serial=chal.bootstrap.floor.serial,
            ts_unix=ts_op,
        )
        ctx = wire.ctx_resolve(
            tenant=gate.tenant_id,
            vault=vault_id,
            item=item_id,
            eid=gate.endpoint_id,
            ae=gate.ae,
            delegation_id=grant.delegation_id,
            challenge_id=chal.challenge_id,
            ledger=chal.ledger,
            rk_sec1=rk_sec1,
            de_epoch=chal.de_epoch,
            dg_epoch=chal.dg_epoch,
            generation=chal.generation,
            floor_serial=chal.bootstrap.floor.serial,
            krl_epoch=chal.bootstrap.krl.krl_epoch,
            challenge_exp=chal.exp_unix,
            req_digest=req_digest,
        )
        info = wire.info_resolve(ctx)
        proof_msg = wire.resolve_proof_message_v2(ctx=ctx, req_digest=req_digest, ts_unix=ts_op)
    except ValueError:
        raise VaultAgentRefusal("invalid_id", INVALID_ID) from None

    sig = keys.sign_proof(seed, proof_msg)
    req_payload = {
        "op": op_id,
        "challenge": chal.challenge_id,
        "ledger": str(chal.ledger),
        "vault": vault_id,
        "item": item_id,
        "delegation": grant.delegation_id,
        "eid": gate.endpoint_id,
        "ae": gate.ae,
        "rk": crypto.b64url_encode(rk_sec1),
        "krl_epoch": chal.bootstrap.krl.krl_epoch,
        "floor_serial": chal.bootstrap.floor.serial,
        "ts": ts_op,
        "sig": sig,
    }

    try:
        body = client.agent_resolve(req_payload)
    except Exception as exc:  # noqa: BLE001 - never auto-resubmit; check op_status if ambiguous
        if is_ambiguous_transport_error(exc):
            raise refusal_for_ambiguous_op(
                client,
                anchor=anchor,
                bootstrap=chal.bootstrap,
                seed=seed,
                op_id=op_id,
                eid=gate.endpoint_id,
                challenge_exp=chal.exp_unix,
                operation="resolve",
                config_dir=config_dir,
                clock=clock,
            ) from None
        raise refusal_for(config_dir, exc, operation="resolve", native=True) from None

    # R-3: Explicitly refuse payment_card BEFORE signature/HPKE unpacking so a
    # misbehaving relay or future server can never unpack card material here.
    if is_payment_card_kind(body.get("kind")):
        raise VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)

    # 4. CRITICAL (Spec §1.3 #3): Verify Authority Ed25519 signature over
    #    ctx || result_digest BEFORE calling HPKE decrypt!
    try:
        header, sealed = anchor.verify_resolve_response_signature(
            body,
            bootstrap=chal.bootstrap,
            ctx=ctx,
            expected_op_id=op_id,
            expected_item_id=item_id,
            expected_krl_epoch=chal.bootstrap.krl.krl_epoch,
            expected_floor_serial=chal.bootstrap.floor.serial,
            expected_generation=chal.generation,
            config_dir=config_dir,
            now=clock(),
        )
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None

    # 5. HPKE-open response with ephemeral rk_priv and strictly parse resolve_inner.
    try:
        plaintext = crypto.hpke_open(sealed, rk_priv, info=info)
        inner = wire.decode_resolve_inner(plaintext)
    except Exception:  # noqa: BLE001 - never leak ciphertext/plaintext details
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault returned a sealed resolve response that failed decryption or framing.",
        ) from None

    if inner.kind != header.kind:
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault sealed resolve kind did not match the signed envelope.",
        )
    if is_payment_card_kind(header.kind) or is_payment_card_kind(inner.kind):
        raise VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)
    if not inner.value.strip():
        raise VaultAgentRefusal("protocol_error", "Radient Vault returned no value for that item.")
    # Trust ONLY authenticated inner.expires_at_unix (0 => durable item, None);
    # never fall back to unsigned outer header.expires_at (S-4 / MINOR-1).
    expires_at = _format_unix_rfc3339(inner.expires_at_unix)
    return Resolved(
        value=inner.value,
        username=inner.username if inner.username else None,
        expires_at=expires_at,
        name=inner.name,
        kind=inner.kind,
    )


def resolve_item(
    config_dir: Path,
    *,
    vault_id: str,
    item_id: str,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    clock: Callable[[], float] = time.time,
    trust_anchor: trust.TrustAnchor | None = None,
    ephemeral_key_factory: Callable[[], tuple[Any, bytes]] = crypto.generate_ephemeral_p256_keypair,
    op_id_override: str | None = None,
) -> Resolved:
    """Resolve one item as this machine's agent. Raises :class:`VaultAgentRefusal`."""

    config_dir = Path(config_dir)
    if eligibility.is_locally_stopped(config_dir):
        raise VaultAgentRefusal("locally_stopped", LOCAL_STOPPED)

    gate = eligibility.gate(config_dir)
    if gate is None:
        # Defence in depth: the verb is not on the schema when the gate is
        # closed, so reaching here means a stale schema or a forged call.
        raise VaultAgentRefusal("not_available", GATE_CLOSED)
    if not gate.is_gen2 and eligibility.is_floor_pinned_gen2(config_dir):
        raise VaultAgentRefusal(
            "floor_unavailable",
            "This device is pinned to Vault Generation 2; refusing Gen 1 fallback. "
            + ENROLL_GUIDANCE,
        )

    try:
        seed = keys.load_seed(gate.endpoint_id, config_dir)
    except Exception:  # noqa: BLE001 - a damaged row or a store/broker failure
        # Fail closed with a remedy rather than a traceback: no value is
        # produced either way, and the person can mint a fresh key.
        raise VaultAgentRefusal(
            "key_unreadable", NATIVE_KEY_UNREADABLE if gate.is_gen2 else KEY_UNREADABLE
        ) from None
    if seed is None:
        raise VaultAgentRefusal(
            "not_connected", NATIVE_NOT_CONNECTED if gate.is_gen2 else NOT_CONNECTED
        )

    # Check known identifiers for NFC BEFORE any network call (including a
    # route-29 refresh): a non-NFC id could never verify (wire.s refuses it).
    if any(
        unicodedata.normalize("NFC", value) != value
        for value in (gate.tenant_id, gate.endpoint_id, vault_id, item_id)
    ):
        raise VaultAgentRefusal("invalid_id", INVALID_ID)

    fingerprint = keys.fingerprint_for_seed(seed)
    expected_ae = gate.ae if gate.is_gen2 else None
    min_gen = 2 if gate.is_gen2 else 1
    cache_revision = None
    if gate.is_gen2:
        from local_operator.vault_agent import native_grants

        views = (
            native_grants.read_views(config_dir, gate)
            if fingerprint == gate.key_fingerprint
            else None
        )
        batches = (views.current, views.retained) if views is not None else ()
    else:
        cache_revision = eligibility.grant_cache_revision(config_dir)
        cached = eligibility.read_grants(
            config_dir,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
        )
        batches = (cached,) if eligibility.has_cached_scope(config_dir) else ()
    grant: eligibility.Grant | None = None
    for batch in batches:
        grant = eligibility.select_read_grant(
            batch,
            vault_id=vault_id,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
            expected_ae=expected_ae,
            min_generation=min_gen,
        )
        if grant is not None:
            break

    client: VaultClient | None = None
    if grant is None:
        if gate.is_gen2:
            # Only the Console handoff can populate native candidates. Never
            # send a native endpoint to the legacy delegation catalogue.
            raise VaultAgentRefusal("not_connected", NATIVE_NOT_CONNECTED)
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
                expected_ae=expected_ae,
                min_generation=min_gen,
            )
        except Exception as exc:  # noqa: BLE001 - classified
            raise refusal_for(config_dir, exc, cache_revision=cache_revision) from None
        if not refreshed:
            eligibility.clear_grant(config_dir, expected_revision=cache_revision)
            raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
        if not eligibility.write_grant(
            config_dir, refreshed[0], grants=refreshed, expected_revision=cache_revision
        ):
            raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
        if cache_revision is not None:
            cache_revision += 1  # A late refusal can clear only the refresh this call wrote.
        grant = eligibility.select_read_grant(
            refreshed,
            vault_id=vault_id,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
            expected_ae=expected_ae,
            min_generation=min_gen,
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
    # challenge.
    if unicodedata.normalize("NFC", grant.delegation_id) != grant.delegation_id:
        raise VaultAgentRefusal("invalid_id", INVALID_ID)

    # Gen 2 v2.1 blind resolve path (never silently downgrades to Gen 1).
    if gate.is_gen2:
        return _resolve_item_v2(
            config_dir,
            gate=gate,
            grant=grant,
            seed=seed,
            client=client,
            vault_id=vault_id,
            item_id=item_id,
            trust_anchor=trust_anchor,
            clock=clock,
            ephemeral_key_factory=ephemeral_key_factory,
            op_id_override=op_id_override,
        )

    # Explicit Gen 1 fallback path (only when gate.generation == 1 and not floor-pinned).
    try:
        answer = client.mint_resolve(vault_id=vault_id, item_id=item_id)
    except VaultAgentRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 - classified
        raise refusal_for(config_dir, exc, cache_revision=cache_revision) from None
    mint_kind = answer.get("kind")
    if is_payment_card_kind(mint_kind):
        raise VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)
    if mint_kind is not None and (
        not isinstance(mint_kind, str) or mint_kind not in wire.ITEM_KIND_CODES
    ):
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault returned an unsupported item kind.",
        )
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
        raise refusal_for(config_dir, exc, cache_revision=cache_revision) from None
    raw_kind = body.get("kind")
    if is_payment_card_kind(raw_kind):
        raise VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)
    if raw_kind is not None and (
        not isinstance(raw_kind, str) or raw_kind not in wire.ITEM_KIND_CODES
    ):
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault returned an unsupported item kind.",
        )
    value = body.get("value")
    if not isinstance(value, str) or not value.strip():
        raise VaultAgentRefusal("protocol_error", "Radient Vault returned no value for that item.")
    username = body.get("username")
    expires_at = body.get("expires_at")
    return Resolved(
        value=value,
        username=username if isinstance(username, str) and username else None,
        expires_at=expires_at if isinstance(expires_at, str) else None,
        kind=raw_kind if isinstance(raw_kind, str) and raw_kind else None,
    )


#: ``save_as`` names are plain identifiers. That keeps them usable unquoted in
#: ``lop secret get``, keeps lookalike spellings out of the store, and leaves the
#: dotted ``inbox.<hex>`` names to the transfer receiver that owns them.
_SAVE_AS_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,199}")


class RedactionSink(Protocol):
    """The session scrubber a saved value must reach before it is written."""

    def register_redaction(self, value: str) -> bool: ...

    def redaction_values(self) -> list[str]: ...


@dataclass(frozen=True)
class SavedItem:
    """What :func:`resolve_and_save` stored. Names and times only, never a value."""

    name: str
    username_name: str | None
    item_expires_at: str | None


def _save_names(save_as: str) -> tuple[str, str]:
    from local_operator.secrets.store import is_reserved_secret_name

    name = save_as.strip()
    if is_reserved_secret_name(unicodedata.normalize("NFKC", name)):
        raise VaultAgentRefusal(
            "reserved_secret",
            "save_as names a harness-managed credential. Pass a different name.",
        )
    if not _SAVE_AS_RE.fullmatch(name):
        raise VaultAgentRefusal(
            "invalid_request",
            "save_as must be letters, digits and underscores, not start with a digit, and be "
            "at most 200 characters.",
        )
    return name, f"{name}_USERNAME"


def _name_taken(name: str) -> VaultAgentRefusal:
    return VaultAgentRefusal(
        "secret_exists",
        f"A stored secret named {name} already exists; it was not replaced and nothing was saved. "
        "Pass a different save_as.",
    )


def _refuse_taken(config_dir: Path, names: tuple[str, ...]) -> None:
    from local_operator.secrets.access import open_store
    from local_operator.secrets.errors import SecretNotFound
    from local_operator.secrets.keys import store_path

    if not store_path(config_dir).exists():
        return
    store = open_store(config_dir)
    for name in names:
        try:
            store.revision(name)  # existence only: opens no record
        except SecretNotFound:
            continue
        raise _name_taken(name)


def resolve_and_save(
    config_dir: Path,
    *,
    vault_id: str,
    item_id: str,
    save_as: str,
    sink: RedactionSink,
    session_id: str | None = None,
) -> SavedItem:
    """Resolve one item straight into the encrypted local store, unread.

    The Vault-item counterpart of the transfer receiver (``vault_agent.inbox``):
    register for redaction first, then create, never overwrite. The value stays
    inside this frame, so the tool has nothing it could print. Everything that
    can be refused locally is refused before the mint spends a challenge.

    The copy outlives the item: Vault expiry, rotation and revocation do not
    reach it. The record's description says so, for whoever lists it later.
    """

    names = _save_names(save_as)
    try:
        # The username's name only matters if the item has one, which is not known
        # yet; the write below still refuses to replace it.
        _refuse_taken(config_dir, names[:1])
    except VaultAgentRefusal:
        raise
    except Exception:  # noqa: BLE001 - a locked or damaged store: spend nothing
        raise VaultAgentRefusal(
            "secret_store_error",
            "The encrypted store could not be opened, so nothing was resolved or saved.",
        ) from None

    resolved = resolve_item(config_dir, vault_id=vault_id, item_id=item_id)
    if is_payment_card_kind(resolved.kind):
        raise VaultAgentRefusal("payment_card_resolve_refused", PAYMENT_CARD_RESOLVE_REFUSED)
    expires_at = resolved.expires_at
    if expires_at and eligibility.parse_instant(expires_at) is None:
        expires_at = "unknown"
    username = resolved.username if (resolved.username or "").strip() else None
    origin = (
        f"Radient Vault {vault_id}/{item_id}, saved unread. "
        + (f"The Vault item expires {expires_at}; this copy does not." if expires_at else "")
    ).strip()

    from local_operator.secrets.access import open_store
    from local_operator.secrets.errors import SecretExists

    try:
        entries = [(names[0], resolved.value, origin)]
        if username is not None:
            entries.append((names[1], username, f"Username for {names[0]}. {origin}"))
        for _, text, _ in entries:
            sink.register_redaction(text)  # False also means already registered
            if text.strip() not in sink.redaction_values():
                raise ValueError("redaction_unavailable")
    except Exception:  # noqa: BLE001 - closed copy: no detail may carry the value
        raise VaultAgentRefusal(
            "save_failed",
            "This session could not protect the value from being printed, so it was not saved.",
        ) from None
    try:
        _refuse_taken(config_dir, tuple(name for name, _, _ in entries))
        open_store(config_dir, create=True).set_together(
            [(name, text.encode("utf-8"), description) for name, text, description in entries],
            session_id=session_id,
        )
    except VaultAgentRefusal:
        raise
    except SecretExists:
        # Taken by another session while this one was resolving.
        raise _name_taken(" or ".join(name for name, _, _ in entries)) from None
    except Exception:  # noqa: BLE001 - closed copy, as above
        raise VaultAgentRefusal(
            "save_failed",
            f"The encrypted store did not confirm saving {names[0]}. The value was not shown. "
            "Check op='list' for that name before trying again.",
        ) from None
    return SavedItem(
        name=names[0],
        username_name=names[1] if username is not None else None,
        item_expires_at=expires_at,
    )


def pick_up_all(
    client: VaultClient,
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    min_generation: int = 1,
) -> list[eligibility.Grant]:
    """One Gen 1 route-29 read (every page) returning all matching grants."""
    if min_generation >= 2 or wire.ENDPOINT_ID_V2_RE.fullmatch(endpoint_id):
        raise VaultAgentRefusal("not_connected", NOT_CONNECTED)

    rows = client.list_delegations(tenant_id)
    return eligibility.select_grants(
        rows,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        fingerprint=fingerprint,
        expected_ae=expected_ae,
        min_generation=min_generation,
    )


def pick_up(
    client: VaultClient,
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    min_generation: int = 1,
) -> eligibility.Grant | None:
    """One route-29 read (every page) and the §6.20 selection."""

    grants = pick_up_all(
        client,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        fingerprint=fingerprint,
        expected_ae=expected_ae,
        min_generation=min_generation,
    )
    return grants[0] if grants else None
