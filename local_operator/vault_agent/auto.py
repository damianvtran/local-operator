"""Vault without clicks: this device sets itself up, and opens two-person vaults.

Contract: Vault session setup v1. Two calls, both signed by the device key and made
with the signed-in person's own Radient session:

* :func:`ensure_device` adds this device to the person's Team. It runs in the
  background after sign-in and at start. It never prompts, opens nothing, and says
  nothing: on an older server, while signed out or without a Team it does nothing.
* :func:`open_pair` gets a one-hour grant for the vault two people share, and returns
  it to the caller. A grant is never written to disk.

NEVER A SECOND DEVICE. The key is stored before the first request, so a lost answer or
a crash repeats the same key, and the Authority answers a repeated key with the same
device.

WHICH TEAM. Team Bridge's, or without Team Bridge the signed-in account's only one. With
several and no Team Bridge it stays quiet, and the first send says how to turn it on.

NEVER UNDO A REMOVAL. A person who revoked, stopped or disconnected this device must not
find it back after a restart. A revoke is remembered per Team and key. Any other trace
of an earlier device without its key, or a record that can't be read, also means "do
nothing": only ``lop vault enroll`` brings a removed device back. This keeps an honest
app from undoing a revoke; the server's own revoke is the security control.

The ``pair_open`` answer is NOT signed. Everything it says is checked against what this
device asked for, and the share or resolve that follows is still held to the
Authority-signed challenge.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import eligibility, keys, trust, wire
from .client import VaultClient
from .resolve import (
    GATE_CLOSED,
    LOCAL_STOPPED,
    NATIVE_APPROVAL_GUIDANCE,
    NATIVE_EPOCH_GUIDANCE,
    NATIVE_KEY_UNREADABLE,
    NATIVE_NOT_CONNECTED,
    SIGN_IN_CODES,
    VaultAgentRefusal,
    _code,
    _format_unix_rfc3339,
    default_client_factory,
    is_ambiguous_transport_error,
    refusal_for,
)

if TYPE_CHECKING:
    from local_operator.hub_org.eligibility import TeamRead

logger = logging.getLogger(__name__)

STATE_NAME = "auto_setup.json"
LOCK_NAME = ".auto_setup.lock"
STATE_LOCK_NAME = f"{LOCK_NAME}.state"
#: Everything setup leaves in the Vault folder when it adds no device. None of it is
#: device state, so the desktop's guided setup must not take it for an unknown device.
SETUP_FILES = frozenset({STATE_NAME, LOCK_NAME, STATE_LOCK_NAME})
_SETUP_LOCK = threading.Lock()

#: Wait after a failed background setup: 5 minutes, doubling to 6 hours. An older server
#: (404) goes straight to the longest wait.
_RETRY_SECONDS = 5 * 60
_RETRY_MAX_SECONDS = 6 * 3600

#: The contract's limits for a two-person vault: a one-hour grant and seven-day items.
PAIR_GRANT_SECONDS = 3600
PAIR_ITEM_TTL_SECONDS = 7 * 24 * 3600
#: The server allows this much clock difference on every signed request.
_CLOCK_SKEW_SECONDS = 60

_REVOKED_CODES = frozenset({"device_revoked", "endpoint_revoked"})
#: Why a background setup failed, when the person can do or wait for something. It stays
#: quiet until they send or save, and then says so.
_TOLD_ON_USE = frozenset(
    {
        "team_not_ready",
        "identity_unsupported",
        "endpoint_limit",
        "roster_full",
        "vault_unavailable",
        "clock_wrong",
        "refused",
        "identity_required",
        *SIGN_IN_CODES,
        trust.UNKNOWN_ROOT_CODE,
    }
)

REMOVED = (
    "This computer's Vault access was removed, so it won't set itself up again. If the user "
    "wants it back, ask them to run `lop vault enroll`."
)
SIGN_IN_AGAIN = (
    "Radient needs the user to sign in again on this computer. Ask them to run `lop login "
    "radient` (and choose Continue with SSO if their Team uses it), then to ask again."
)
CLOCK_WRONG = (
    "This computer's clock is wrong, so Radient Vault refused the request. Ask the user to set "
    "the date and time automatically, then to ask again."
)
NOT_RECOGNISED = (
    "Radient Vault didn't recognize this computer. Usually its clock is wrong: ask the user to "
    "set the date and time automatically, then to ask again. If the clock is right, ask them to "
    "check this computer under Vaults > Devices in Radient Console."
)
#: Also for an answer newer than this build. It never says "try again": nobody knows that.
_REFUSED = (
    "Radient Vault didn't do this, and this version of Local Operator can't tell why. Ask the "
    "user to update it with `lop update`."
)
_OUTAGE_CODES = frozenset(
    {
        "vault_unavailable",
        "org_mfa_unavailable",
        "enterprise_auth_unavailable",
        "outcome_unknown",
    }
)
PAIR_UNSUPPORTED = (
    "Nothing was sent: Radient can't open a vault for two people yet. If this tool offers "
    "op='transfer', use that for the same request. If the user already shares a vault with that "
    "person, pass its vault_id. Otherwise tell them to try again after Radient updates."
)
_PROTOCOL = (
    "Radient Vault's answer didn't match what this computer asked for, so it stopped. Ask the "
    "user to update Local Operator (`lop update`), then try again."
)


@dataclass(frozen=True)
class Person:
    """The signed-in person: their client, and the account the device is signed up to."""

    client: VaultClient = field(repr=False)
    account_id: str
    #: Raises when the sign-in this came from has since changed.
    require_current: Callable[[], None] = field(default=lambda: None, repr=False)


def signed_in_person(config_dir: Path, read: TeamRead | None = None) -> Person | None:
    if read is not None:
        client, account = read.client(), read.login.account
        return Person(VaultClient.for_person(client), account, read.require_current)
    from local_operator.hub_org.eligibility import person_client

    resolved = person_client(config_dir)
    if resolved is None or not resolved[1]:
        return None
    return Person(VaultClient.for_person(resolved[0]), resolved[1])


# -- what this computer remembers ------------------------------------------------


def _read_teams(config_dir: Path) -> dict[str, dict[str, Any]]:
    path = eligibility.vault_dir(config_dir) / STATE_NAME
    if not os.path.lexists(path):
        return {}
    teams = (eligibility._read_json(path) or {}).get("teams")
    if not isinstance(teams, dict) or not all(isinstance(row, dict) for row in teams.values()):
        # It may have recorded a revoke, so it is not the same as having no record.
        raise OSError("Unreadable Vault setup record")
    return teams


def _sweep_torn_writes(config_dir: Path) -> None:
    """Delete what a crash left halfway through writing ``STATE_NAME``.

    Its random name would keep guided setup closed for good. Every writer holds this
    lock, so nothing found here is still being written.
    """

    directory = eligibility.vault_dir(config_dir)
    with trust._file_lock(directory / STATE_LOCK_NAME):
        for torn in directory.glob(f".{STATE_NAME}.*.tmp"):
            torn.unlink(missing_ok=True)


def _remember(config_dir: Path, tenant: str, **changes: Any) -> None:
    from .trust import _file_lock

    # Its own short lock: a revoke is recorded from paths that don't hold the setup lock.
    with _file_lock(eligibility.vault_dir(config_dir) / STATE_LOCK_NAME):
        teams = _read_teams(config_dir)
        teams[tenant] = {**teams.get(tenant, {}), **changes}
        eligibility._write_json(eligibility.vault_dir(config_dir) / STATE_NAME, {"teams": teams})


def remember_revoked(config_dir: Path, tenant: str, fingerprint: str) -> None:
    """Never set this Team's device up again by itself."""
    _remember(config_dir, tenant, revoked=True, fingerprint=fingerprint)


def _sign_in_marker(config_dir: Path) -> str:
    """Changes when someone signs in to Radient here, and not when a token is refreshed."""

    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(config_dir / "auth.db", config_dir=config_dir)
    try:
        rows = [
            (row.id, row.created_at, row.data.get("authorized_at"))
            for row in store.list_credentials("radient")
            if row.credential_type == "oauth"
        ]
    finally:
        store.close()
    return hashlib.sha256(repr(sorted(rows, key=repr)).encode()).hexdigest()


def _setup_key_name(tenant: str, account: str) -> str:
    # Kept under this name until the device has its id, so every retry uses one key.
    return "setup_" + hashlib.sha256(wire.s(tenant) + wire.s(account)).hexdigest()[:32]


# -- setting this device up ------------------------------------------------------


def ensure_device(
    config_dir: Path,
    *,
    force: bool = False,
    read: TeamRead | None = None,
    person_factory: Callable[[Path, TeamRead | None], Person | None] = signed_in_person,
    clock: Callable[[], float] = time.time,
    trust_anchor: trust.TrustAnchor | None = None,
) -> bool:
    """Set this device up if it never was. Never raises, prompts or reports.

    ``force`` (a fresh sign-in) skips the wait after a failure, never a removal.
    Returns whether a device was added, for the caller that refreshes the gate.
    """

    try:
        return _ensure(
            Path(config_dir), force, read, person_factory, clock, trust_anchor, asked=False
        )
    except Exception as exc:  # noqa: BLE001 - background work never fails its caller
        # The type only: an upstream message is not ours to write to the log.
        logger.debug("vault device setup skipped (%s)", type(exc).__name__)
        return False


def _ensure(
    config_dir: Path,
    force: bool,
    read: TeamRead | None,
    person_factory: Callable[[Path, TeamRead | None], Person | None],
    clock: Callable[[], float],
    trust_anchor: trust.TrustAnchor | None,
    *,
    asked: bool,
) -> bool:
    if _team_to_set_up(config_dir) is None:
        if _several_teams(config_dir):
            # Nothing to set up until a send picks the Team, but this did find no device.
            # Leaving our lock says so: 0.130.19 left a lone grant lock on such computers.
            with trust._file_lock(eligibility.vault_dir(config_dir) / LOCK_NAME):
                pass
        return False  # The usual answer, without a lock or a network call.
    with _SETUP_LOCK, trust._file_lock(eligibility.vault_dir(config_dir) / LOCK_NAME):
        _sweep_torn_writes(config_dir)
        # Asked again: another process may have finished while this one waited.
        found = _team_to_set_up(config_dir)
        if found is None:
            return False
        tenant, account = found
        row = _read_teams(config_dir).get(tenant, {})
        if not asked and row.get("sign_in"):
            # Radient wants a new sign-in. Until there is one every answer is the same, and
            # ``force`` also comes from callers that are not a sign-in.
            if row["sign_in"] == _sign_in_marker(config_dir):
                return False
        elif not (force or asked) and clock() < float(row.get("retry_at") or 0):
            return False
        person = person_factory(config_dir, read)
        if person is None or person.account_id != account:
            return False
        return _set_up(config_dir, tenant, person, row, clock, trust_anchor)


def set_up_for_use(
    config_dir: Path,
    *,
    sending: bool,
    person_factory: Callable[[Path, TeamRead | None], Person | None] = signed_in_person,
    clock: Callable[[], float] = time.time,
    trust_anchor: trust.TrustAnchor | None = None,
) -> None:
    """The same setup, now, because someone wants to send or save something.

    Does nothing when this computer is set up. Otherwise it raises what the background
    kept quiet about, in words the person can act on. A removal still holds. It skips
    the retry wait, so a send may call it only after checking who asked.
    """

    from local_operator.hub_org import eligibility as hub

    if eligibility.is_open(config_dir):
        return
    if not hub.eligible_orgs(config_dir):
        hub.refresh(config_dir, boundary="explicit")  # Nothing has looked up the Team yet.
    if _several_teams(config_dir):
        raise bridge_off(config_dir, sending=sending)
    try:
        added = _ensure(config_dir, True, None, person_factory, clock, trust_anchor, asked=True)
    except Exception as exc:  # noqa: BLE001 - classified; no upstream text is repeated
        raise _setup_refusal(config_dir, exc, sending) from None
    if not added and not _recheck_due(config_dir):
        if _team_to_set_up(config_dir) is not None:  # Only a missing sign-in leaves this.
            raise VaultAgentRefusal("identity_required", SIGNED_OUT)
        return
    seen = eligibility.refresh(config_dir, boundary="vault-setup", force=True)
    if seen.state == "error" and not eligibility.is_open(config_dir):
        raise VaultAgentRefusal("unavailable", TEMPORARY[0 if sending else 1])
    if seen.state == "signed_out":
        raise VaultAgentRefusal("identity_required", _said(SIGN_IN_AGAIN, sending))


def _recheck_due(config_dir: Path) -> bool:
    """Set up here, and closed only because the last status check failed or is old.

    One failed check closes Vault until the next timer. That is an outage, not a "no".
    """

    from local_operator.hub_org.eligibility import eligible_orgs

    if eligibility.is_locally_stopped(config_dir) or eligibility.is_open(config_dir):
        return False
    enrollment = eligibility.read_enrollment(config_dir)
    if (
        enrollment is None
        or enrollment.state != "active"
        or enrollment.tenant_id not in {org.tenant_id for org in eligible_orgs(config_dir)}
    ):
        return False
    data = eligibility._read_json(eligibility.vault_dir(config_dir) / eligibility.ELIGIBILITY_NAME)
    return (
        data is None
        or bool(data.get("last_error_at"))
        or data.get("eligible") is True
        or data.get("sign_in_required") is True
    )


def needs_a_send(config_dir: Path) -> bool:
    """Whether a send or a save could finish setup, or say what blocks it.

    Local facts only; never raises. Without it the tool would not offer Vault, and the
    person would never hear the reason.
    """

    try:
        if _several_teams(config_dir) or _recheck_due(config_dir):
            return True
        found = _team_to_set_up(config_dir)
        if found is None:
            return False
        row = _read_teams(config_dir).get(found[0], {})
        return not row or row.get("refusal") in _TOLD_ON_USE  # No row: not tried yet.
    except Exception:  # noqa: BLE001 - an unknown state offers nothing
        return False


def _signed_in_teams(config_dir: Path) -> tuple[list[str], str]:
    """``(teams, account)`` a device here could belong to. More than one is ambiguous.

    Team Bridge's Team wins: it is the one this person's agents send in. Without Team
    Bridge (a terminal, a second computer) it is the signed-in account's own Team.
    """

    from local_operator.hub_org.eligibility import eligible_orgs, team_identity

    owner = eligibility._owner(config_dir)
    if owner is not None:
        teams = {org.tenant_id for org in eligible_orgs(config_dir)} & {owner.tenant_id}
        return list(teams), owner.account_id
    identity = team_identity(config_dir)
    if identity is None:
        return [], ""
    return [tenant for tenant, _ in identity.memberships], identity.account


def _several_teams(config_dir: Path) -> bool:
    return (
        _never_set_up(config_dir)
        and not _had_device(config_dir)
        and len(_signed_in_teams(config_dir)[0]) > 1
    )


def _never_set_up(config_dir: Path) -> bool:
    if eligibility.is_locally_stopped(config_dir):
        return False
    # Raises when unreadable: an unknown state is not an empty one.
    _, enrollment, _ = eligibility._read_enrollment_state(config_dir)
    return enrollment is None and not eligibility._legacy_enrollment_present(config_dir)


def _had_device(config_dir: Path) -> bool:
    """There was a device here, or someone stopped or disconnected it."""

    hwm, _, _ = eligibility._read_enrollment_state(config_dir)
    # Without the grant lock: the file is replaced whole, and taking the lock would create
    # it. On a computer with no device, that lone lock reads as an unknown device.
    return bool(hwm.endpoint_row_revs or eligibility._read_device_revision(config_dir))


def _team_to_set_up(config_dir: Path) -> tuple[str, str] | None:
    """``(team, account)`` that still needs a device here, from local facts only."""

    if not _never_set_up(config_dir):
        return None  # Stopped here, or set up already, by hand or by this module.
    teams, account = _signed_in_teams(config_dir)
    if len(teams) != 1 or not account:
        return None  # Never guess between Teams; see set_up_for_use.
    if _read_teams(config_dir).get(teams[0], {}).get("revoked"):
        return None
    if _had_device(config_dir):
        # Only our own unfinished setup still holds its key; a disconnect erases every key.
        if keys.load_seed(_setup_key_name(teams[0], account), config_dir) is None:
            return None
    return teams[0], account


def _set_up(
    config_dir: Path,
    tenant: str,
    person: Person,
    row: Mapping[str, Any],
    clock: Callable[[], float],
    anchor: trust.TrustAnchor | None,
) -> bool:
    from .enroll import sanitize_device_label

    # No grant lock, as in ``_had_device``. ``_publish`` compares this again under the lock,
    # so a stop or disconnect that is under way now still wins.
    lifecycle = eligibility._read_device_revision(config_dir)
    name = _setup_key_name(tenant, person.account_id)
    seed, _ = keys.load_or_create_seed(name, config_dir)
    label = sanitize_device_label(None)
    try:
        receipt = _enrol(config_dir, tenant, person, seed, label, clock, anchor)
        if receipt.state != "active":
            raise VaultAgentRefusal(
                f"device_{receipt.state}",
                f"This computer is {receipt.state} in Radient Vault. Ask the user to check it "
                "under Vaults > Devices in Radient Console, then try again.",
            )
    except Exception as exc:
        status, code, details = _code(exc)
        if code in _REVOKED_CODES:
            remember_revoked(config_dir, tenant, keys.fingerprint_for_seed(seed))
        else:
            failures = min(int(row.get("failures") or 0), 16)
            wait = min(_RETRY_SECONDS * 2**failures, _RETRY_MAX_SECONDS)
            if code == "team_not_ready":
                # Radient is still creating the Team's record, which takes minutes.
                wait, failures = _RETRY_SECONDS, -1
            elif status == 404 or code in ("identity_unsupported", "roster_full"):
                wait = _RETRY_MAX_SECONDS
            elif isinstance(exc, trust.TrustError) and exc.code == trust.UNKNOWN_ROOT_CODE:
                code = trust.UNKNOWN_ROOT_CODE
            elif is_ambiguous_transport_error(exc) or (status or 0) >= 500:
                code = "vault_unavailable"  # An outage, whatever it was called.
            elif code == "assertion_invalid":
                code = "clock_wrong"  # We signed it with our own key a moment ago.
            elif status == 429:
                wait = max(wait, _retry_after(details))
            if code not in _TOLD_ON_USE and code != "vault_no_access" and status not in (404, 405):
                code = "refused"  # Not an old server or a Team without Vault: say so on use.
            _remember(
                config_dir,
                tenant,
                failures=failures + 1,
                retry_at=clock() + wait,
                refusal=code if code in _TOLD_ON_USE else "",
                sign_in=_sign_in_marker(config_dir) if code in SIGN_IN_CODES else "",
            )
        raise
    _publish(config_dir, receipt, seed, label, lifecycle, person)
    keys.delete_seed(name, config_dir)
    _remember(config_dir, tenant, failures=0, retry_at=0, refusal="", sign_in="")
    return True


def _enrol(
    config_dir: Path,
    tenant: str,
    person: Person,
    seed: bytes,
    label: str,
    clock: Callable[[], float],
    trust_anchor: trust.TrustAnchor | None,
) -> trust.VerifiedEndpointReceipt:
    """One ``device_enrol`` call and its Authority-signed receipt."""

    pk32 = keys.public_key_from_seed(seed)
    ts = int(clock())
    message = wire.device_enrol_sig_message(
        tenant=tenant, account_id=person.account_id, pk32=pk32, label=label, ts_unix=ts
    )
    body = person.client.agent_device_enrol(
        {
            "tenant_id": tenant,
            "pk": wire.b64url(pk32),
            "label": label,
            "ts": ts,
            "sig": keys.sign_proof(seed, message),
        }
    )
    raw = body.get("receipt")
    if not isinstance(raw, Mapping):
        raise VaultAgentRefusal("protocol_error", _PROTOCOL)
    anchor = trust_anchor if trust_anchor is not None else trust.TrustAnchor.default()
    # Not persisted here: pinning this device to Gen 2 before it has a Gen 2 identity
    # would close access it may still have.
    bootstrap = anchor.verify_bootstrap(
        person.client.agent_bootstrap(),
        config_dir=config_dir,
        now=clock(),
        required_purposes=("intake-receipt",),
        persist_hwm=False,
    )
    receipt = anchor.verify_endpoint_receipt(
        raw,
        bootstrap=bootstrap,
        expected_pk32=pk32,
        expected_tenant=tenant,
        now=clock(),
        session_setup=True,
    )
    if receipt.generation != eligibility._NATIVE_ENROLLMENT_GENERATION:
        raise VaultAgentRefusal("protocol_error", _PROTOCOL)
    return receipt


def _publish(
    config_dir: Path,
    receipt: trust.VerifiedEndpointReceipt,
    seed: bytes,
    label: str,
    lifecycle: int,
    person: Person,
) -> None:
    """Store the verified device, unless it was stopped or disconnected meanwhile."""

    # Disconnect holds this same lock for its whole sweep, so it can't be overtaken.
    with eligibility._signer_lifecycle_lock(config_dir):
        with eligibility._grant_lock(config_dir):
            current = eligibility._read_device_revision(config_dir)
        if current != lifecycle or eligibility.is_locally_stopped(config_dir):
            raise VaultAgentRefusal("locally_stopped", LOCAL_STOPPED)
        person.require_current()
        held = keys.load_seed(receipt.eid, config_dir)
        if held is None:
            keys.store_seed(receipt.eid, seed, config_dir)
        elif held != seed:
            raise VaultAgentRefusal("key_unreadable", NATIVE_KEY_UNREADABLE)
        trust.check_and_advance_hwm(
            config_dir,
            krl_epoch=receipt.krl_epoch,
            floor_serial=receipt.floor_serial,
            generation=receipt.generation,
            eid=receipt.eid,
            row_rev=receipt.row_rev,
            ae=receipt.ae,
        )
        eligibility.write_enrollment(
            config_dir,
            eligibility.Enrollment(
                eid=receipt.eid,
                tenant_id=receipt.tenant,
                ae=receipt.ae,
                row_rev=receipt.row_rev,
                tm_inc=receipt.tm_inc,
                generation=receipt.generation,
                key_fingerprint=wire.key_fingerprint(receipt.pk32),
                state=receipt.state,
                label=label,
                claimed_bridge_hint=eligibility.read_claimed_bridge_hint(config_dir),
                authority_time=receipt.authority_time,
                krl_epoch=receipt.krl_epoch,
                floor_serial=receipt.floor_serial,
            ),
        )
    eligibility.clear_eligibility(config_dir)


def _bring_up_to_date(
    config_dir: Path,
    gate: eligibility.Gate,
    seed: bytes,
    person_factory: Callable[[Path, TeamRead | None], Person | None],
    clock: Callable[[], float],
    trust_anchor: trust.TrustAnchor | None,
) -> eligibility.Gate:
    """After ``device_stale``: the same key again, for a person re-admitted to the Team.

    The Authority answers ``device_stale`` only for a live device whose signature it has
    verified, so this can't bring back a revoked one.
    """

    person = person_factory(config_dir, None)
    if person is None:
        raise VaultAgentRefusal("identity_required", SIGNED_OUT)
    enrollment = eligibility.read_enrollment(config_dir)
    if enrollment is None or enrollment.eid != gate.endpoint_id:
        raise VaultAgentRefusal("trust_endpoint_epoch_mismatch", NATIVE_EPOCH_GUIDANCE)
    with eligibility._grant_lock(config_dir):
        lifecycle = eligibility._read_device_revision(config_dir)
    receipt = _enrol(
        config_dir, gate.tenant_id, person, seed, enrollment.label, clock, trust_anchor
    )
    if receipt.eid != gate.endpoint_id or receipt.state != "active":
        raise VaultAgentRefusal("trust_endpoint_epoch_mismatch", NATIVE_EPOCH_GUIDANCE)
    _publish(config_dir, receipt, seed, enrollment.label, lifecycle, person)
    eligibility.refresh(config_dir, boundary="vault-setup", force=True)
    return replace(gate, ae=receipt.ae, row_rev=receipt.row_rev, tm_inc=receipt.tm_inc)


# -- opening a two-person vault ----------------------------------------------------


@dataclass(frozen=True)
class OpenPair:
    """A two-person vault this device may use for an hour. Lives in memory only."""

    gate: eligibility.Gate
    grant: eligibility.Grant
    peer_has_device: bool

    @property
    def vault_id(self) -> str:
        return self.grant.vault_ids[0]


SIGNED_OUT = (
    "The user is not signed in to Radient on this computer. Ask them to run `lop login radient`, "
    "then try again."
)


def open_pair(
    config_dir: Path,
    gate: eligibility.Gate,
    *,
    peer_account_id: str = "",
    vault_id: str = "",
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    person_factory: Callable[[Path, TeamRead | None], Person | None] = signed_in_person,
    clock: Callable[[], float] = time.time,
    trust_anchor: trust.TrustAnchor | None = None,
) -> OpenPair:
    """Open the vault this person shares with one teammate, for an hour.

    To send, pass ``peer_account_id``; the server finds or creates the vault. The caller
    must already hold the person's own verified request for that teammate. To receive,
    pass ``vault_id``; nothing is ever created.
    """

    if bool(peer_account_id) == bool(vault_id):
        raise ValueError("open_pair takes a teammate or a vault, not both")
    config_dir = Path(config_dir)
    if eligibility.is_locally_stopped(config_dir):
        raise VaultAgentRefusal("locally_stopped", LOCAL_STOPPED)
    if not gate.is_gen2:
        raise VaultAgentRefusal("pair_unsupported", PAIR_UNSUPPORTED)
    if vault_id and not eligibility._NATIVE_VAULT_ID.fullmatch(vault_id):
        raise VaultAgentRefusal("not_connected", NATIVE_NOT_CONNECTED)
    try:
        seed = keys.load_seed(gate.endpoint_id, config_dir)
    except Exception:  # noqa: BLE001 - a damaged key or store
        seed = None
    if seed is None or keys.fingerprint_for_seed(seed) != gate.key_fingerprint:
        raise VaultAgentRefusal("key_unreadable", NATIVE_KEY_UNREADABLE)
    try:
        client = client_factory(config_dir)
    except Exception:  # noqa: BLE001 - an unreadable sign-in reads as signed out
        client = None
    if client is None:
        raise VaultAgentRefusal("identity_required", SIGNED_OUT)

    sending = bool(peer_account_id)
    for last in (False, True):
        # Single use, so a repeat always takes a new one.
        grant_id = f"vdl_{os.urandom(16).hex()}"
        ts = int(clock())
        fields: dict[str, Any] = {
            "eid": gate.endpoint_id,
            "grant_id": grant_id,
            "peer_account_id": peer_account_id,
            "vault_id": vault_id,
            "write": sending,
        }
        message = wire.pair_open_sig_message(tenant=gate.tenant_id, ts_unix=ts, **fields)
        payload = {
            "tenant_id": gate.tenant_id,
            **fields,
            "ts": ts,
            "sig": keys.sign_proof(seed, message),
        }
        try:
            body = client.agent_pair_open(payload)
        except Exception as exc:  # noqa: BLE001 - classified; no upstream text is repeated
            code = _code(exc)[1]
            if not last and code == "device_stale":
                try:
                    gate = _bring_up_to_date(
                        config_dir, gate, seed, person_factory, clock, trust_anchor
                    )
                except trust.TrustError as stale:
                    raise VaultAgentRefusal(stale.code, str(stale)) from None
                except VaultAgentRefusal:
                    raise
                except Exception as stale:  # noqa: BLE001 - classified like the call itself
                    raise _refusal(config_dir, gate, stale, sending) from None
                continue
            if not last and (code == "op_conflict" or is_ambiguous_transport_error(exc)):
                continue  # At worst an unused one-hour grant is left behind.
            raise _refusal(config_dir, gate, exc, sending) from None
        return _checked(body, gate, grant_id, vault_id, sending, clock())
    raise AssertionError("unreachable")


def _checked(
    body: Mapping[str, Any],
    gate: eligibility.Gate,
    grant_id: str,
    asked_vault: str,
    sending: bool,
    now: float,
) -> OpenPair:
    """Refuse an answer that is not exactly the grant this device asked for.

    Nothing here is signed. Without these checks a confused or hostile relay could swap
    in another grant or vault, and the credential would go there.
    """

    vault, row, ready = body.get("vault_id"), body.get("grant"), body.get("peer_has_device")
    if not isinstance(row, Mapping) or type(ready) is not bool:
        raise VaultAgentRefusal("protocol_error", _PROTOCOL)
    expires, cap = row.get("expires_at"), row.get("max_ttl")
    if (
        not isinstance(vault, str)
        or not eligibility._NATIVE_VAULT_ID.fullmatch(vault)
        or (asked_vault and vault != asked_vault)
        or row.get("vaults") != [vault]
        or row.get("id") != grant_id
        or row.get("eid") != gate.endpoint_id
        or row.get("fingerprint") != gate.key_fingerprint
        or row.get("write") is not sending
        or type(expires) is not int
        or not now < expires <= now + PAIR_GRANT_SECONDS + _CLOCK_SKEW_SECONDS
        or type(cap) is not int
        or not (eligibility.MIN_ITEM_TTL_SECONDS <= cap <= PAIR_ITEM_TTL_SECONDS)
    ):
        raise VaultAgentRefusal("protocol_error", _PROTOCOL)
    if (row.get("ae"), row.get("tm_inc")) != (gate.ae, gate.tm_inc):
        raise VaultAgentRefusal("trust_endpoint_epoch_mismatch", NATIVE_EPOCH_GUIDANCE)
    return OpenPair(
        gate=gate,
        grant=eligibility.Grant(
            delegation_id=grant_id,
            expires_at=_format_unix_rfc3339(expires) or "",
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            key_fingerprint=gate.key_fingerprint,
            vault_ids=(vault,),
            write=sending,
            max_share_ttl_seconds=cap if sending else 0,
            ae=gate.ae,
            tm_inc=gate.tm_inc,
            generation=gate.generation,
        ),
        peer_has_device=ready,
    )


#: ``(sending, receiving)`` in plain words, each with the next step.
_REFUSALS: dict[str, tuple[str, str]] = {
    "team_not_ready": (
        "Vault is still being set up for the user or this teammate. Nothing was sent. Try again "
        "in a few minutes.",
        "Vault is still being set up for the user's Team. Try again in a few minutes.",
    ),
    "peer_not_in_team": (
        "That person isn't an active member of the user's Team, so nothing was sent. Ask a Team "
        "owner to add them, then try again.",
        "The person who sent this is no longer in the user's Team. Ask them to send it again "
        "after a Team owner adds them back.",
    ),
    # Radient has no page that adds a sign-in to an existing account, so support does it.
    "identity_unsupported": (
        "Nothing was sent: Vault needs a Google or Microsoft sign-in linked to the user's Radient "
        "account, and it has none. Ask the user to email support@radienthq.com to link one, then "
        "to ask again.",
        "Vault needs a Google or Microsoft sign-in linked to the user's Radient account, and it "
        "has none. Ask the user to email support@radienthq.com to link one, then to ask again.",
    ),
    "peer_identity_unsupported": (
        "Nothing was sent: Vault needs a Google or Microsoft sign-in linked to the teammate's "
        "Radient account, and it has none. Tell the user: the teammate can email "
        "support@radienthq.com to link one. Then ask again.",
        "Vault needs a Google or Microsoft sign-in linked to the sender's Radient account, and it "
        "has none. The sender can email support@radienthq.com to link one, then send it again.",
    ),
    "endpoint_limit": (
        "Nothing was sent: the user already has the most Vault devices allowed (8). Ask them to "
        "remove one they no longer use with `lop vault revoke vep_...` (ids are under Vaults > "
        "Devices in Radient Console), then to ask again.",
        "The user already has the most Vault devices allowed (8). Ask them to remove one they no "
        "longer use with `lop vault revoke vep_...` (ids are under Vaults > Devices in Radient "
        "Console), then to ask again.",
    ),
    "pair_unavailable": (
        "The vault between these two people can't be used: it may be frozen. Nothing was sent. "
        "Ask a Team owner to check Vaults in Radient Console.",
        "This item isn't in a vault made for a direct send, or that vault changed. Ask the "
        "sender to send it again. If it is in a shared vault: " + NATIVE_APPROVAL_GUIDANCE,
    ),
    "vault_no_access": (
        "The user's Team can't use Vault now, so nothing was sent. Ask a Team owner to check the "
        "Team plan and that Vault is on.",
        "The user's Team can't use Vault now. Ask a Team owner to check the Team plan and that "
        "Vault is on.",
    ),
    "roster_full": (
        "Nothing was sent: the user's Team already has the most people Vault allows, so no one "
        "can be added. Ask a Team owner to remove people who have left the Team, then try again.",
        "The user's Team already has the most people Vault allows, so no one can be added. Ask a "
        "Team owner to remove people who have left the Team, then try again.",
    ),
}
TEMPORARY = (
    "Radient Vault didn't answer. Nothing was sent. Try again in a few minutes.",
    "Radient Vault didn't answer. Try again in a few minutes.",
)


def _said(text: str, sending: bool) -> str:
    return f"Nothing was sent. {text}" if sending else text


def is_outage(status: int | None, code: str | None) -> bool:
    """No answer, or one that says "not now". An unknown code could mean anything."""

    return status is None or (status >= 500 and (code is None or code in _OUTAGE_CODES))


def _retry_after(details: Mapping[str, Any]) -> int:
    seconds = details.get("retry_after_seconds")
    return seconds if type(seconds) is int and 0 < seconds <= 86_400 else 0


def _refusal(
    config_dir: Path, gate: eligibility.Gate, exc: BaseException, sending: bool
) -> VaultAgentRefusal:
    status, code, _ = _code(exc)
    if code in _REVOKED_CODES:
        # Remember it even though the answer is unsigned: at worst this computer waits
        # for its owner. The device record itself is left alone.
        try:
            remember_revoked(config_dir, gate.tenant_id, gate.key_fingerprint)
        except OSError:
            logger.debug("vault: revoke not recorded")
    if code == "assertion_invalid":  # Or a device Radient doesn't know: not only the clock.
        return VaultAgentRefusal("proof_invalid", _said(NOT_RECOGNISED, sending))
    if status in (404, 405) and code not in _REFUSALS and not sending:
        return VaultAgentRefusal("not_connected", NATIVE_NOT_CONNECTED)
    return _setup_refusal(config_dir, exc, sending)


def _setup_refusal(config_dir: Path, exc: BaseException, sending: bool) -> VaultAgentRefusal:
    """What a refused setup or pair call means. Only an outage is called temporary."""

    if isinstance(exc, VaultAgentRefusal):
        return exc  # Ours already: it says what to do.
    if isinstance(exc, trust.TrustError) and exc.code == trust.UNKNOWN_ROOT_CODE:
        # It has no HTTP status, so below it would read as "didn't answer, try again".
        return VaultAgentRefusal(exc.code, _said(str(exc), sending))
    status, code, details = _code(exc)
    if code in _REVOKED_CODES:
        return VaultAgentRefusal("device_revoked", REMOVED)
    if code in _REFUSALS:
        return VaultAgentRefusal(code, _REFUSALS[code][0 if sending else 1])
    if is_outage(status, code) or code in ("op_conflict", "device_stale"):
        return VaultAgentRefusal(
            code if code == "device_stale" else "unavailable", TEMPORARY[0 if sending else 1]
        )
    if status in (404, 405):  # A server without this contract, or with it switched off.
        return VaultAgentRefusal("pair_unsupported", PAIR_UNSUPPORTED if sending else GATE_CLOSED)
    if status == 401:
        return VaultAgentRefusal("identity_required", _said(SIGN_IN_AGAIN, sending))
    if code == "assertion_invalid":
        return VaultAgentRefusal("clock_wrong", _said(CLOCK_WRONG, sending))
    if status == 429:
        minutes = math.ceil(_retry_after(details) / 60) or 60
        when = "a minute" if minutes == 1 else f"{minutes} minutes"
        return VaultAgentRefusal(
            "rate_limited",
            _said(f"Too many Vault requests in a short time. Try again in {when}.", sending),
        )
    if code in SIGN_IN_CODES or code == "endpoint_paused":
        known = refusal_for(
            config_dir, exc, operation="share" if sending else "resolve", native=True
        )
        return VaultAgentRefusal(known.code, _said(str(known), sending))
    return VaultAgentRefusal("refused", _said(_REFUSED, sending))


def bridge_off(config_dir: Path, *, sending: bool) -> VaultAgentRefusal:
    """Team Bridge is needed and not on: how the person turns it on.

    Only they may. It could be off because they turned it off, so this names the switch
    and never offers to press it.
    """

    from local_operator.team_bridge.setup_cli import _enabled

    try:
        owner = eligibility._owner(config_dir)
    except Exception:  # noqa: BLE001 - unreadable is "not set up here"
        owner = None
    if owner is None:
        how = (
            "Team Bridge isn't on for this computer. Ask the user to open the Local Operator app, "
            "go to Settings > Agent messages and choose Enable, then to ask again in a new session."
        )
    elif not _enabled(config_dir):
        how = (
            "Team Bridge is off on this computer. Ask the user to switch on 'Enabled on this "
            "machine' under Settings > Agent messages in the Local Operator app, then to ask again "
            "in a new session."
        )
    else:
        how = (
            "Team Bridge isn't active in this session. Ask the user to ask again in a new session."
        )
    lead = "Nothing was sent. " if sending else ""
    return VaultAgentRefusal("bridge_off", f"{lead}{how} Don't change that setting yourself.")


__all__ = [
    "OpenPair",
    "Person",
    "bridge_off",
    "ensure_device",
    "needs_a_send",
    "open_pair",
    "remember_revoked",
    "set_up_for_use",
    "signed_in_person",
]
