"""Transfer Inbox v1 HTTP backchannel, row-bound device custody, and host wiring.

Implements the frozen cross-repo Transfer Inbox v1 enrollment wire contract:
- agent-server: ``/v1/vaults/transfers/v1/device/{register,paired,deliver}``,
  ``/v1/messaging/status``, ``/v1/vaults/agent/bootstrap``
- user-console: ``/api/vault/transfers/{inbox-prepare,inbox-activate}``

Security invariants enforced here:
- Private installation and per-Team Ed25519 seeds remain strictly in the
  encrypted delegation secret store (``vault_agent.keys``), never in the
  persisted ``<config_dir>/vault/transfer_devices.json`` metadata file.
- Every signature uses RFC 8032 Ed25519 over ``signing_message(kind, body)``
  with canonical Gen2 wire framing and strict unpadded base64url.
- No HTTP redirect is ever followed (``follow_redirects=False``), and no
  bearer token, PKCE verifier, signature, or private key material is logged.
- ``publish(devices)`` runs ONLY when ``AuthStore.complete_radient_login``
  invokes ``transfer_commit`` after durable credential commit.
- ``load_transfer_device(config_dir, owner)`` fails closed and immediately
  wipes stale state on logout, account switch, login incarnation change,
  local stop/disconnect, missing signer seed, or corrupted state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.atomic_files import stat_is_link
from local_operator.team_bridge.types import OwnerSnapshot, TeamBridgeTypeError
from local_operator.vault_agent import (
    crypto,
    eligibility,
    keys,
    transfer_wire,
    trust,
    wire,
)
from local_operator.vault_agent.client import unique_object, user_agent
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_screen import Witness
from local_operator.vault_agent.transfer_signin import (
    NATIVE_CLIENT,
    LiveRoute,
    ProtectedChild,
    ProtectedPairing,
    SignedChild,
    TransferContinuation,
    TransferSignIn,
    _TeamKey,
)
from local_operator.vault_agent.transfer_wire import (
    _RECORDS,
    BridgePin,
    TransferError,
    _Reader,
    digest,
    domain,
    require,
    signing_message,
)

if TYPE_CHECKING:
    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.vault_agent.transfer_receiver import TransferHost

logger = logging.getLogger(__name__)

DEFAULT_CONSOLE_BASE_URL: Final[str] = "https://console.radienthq.com"
TRANSFER_DEVICES_NAME: Final[str] = "transfer_devices.json"
_TRANSFER_DEVICES_SCHEMA: Final[int] = 1
_HTTP_TIMEOUT_S: Final[float] = 10.0
_MAX_JSON_RESPONSE_BYTES: Final[int] = 65_536
_MAX_CHILDREN: Final[int] = 10
_MAX_EPOCH: Final[int] = (1 << 53) - 1
_LOGIN_ID_RE: Final[re.Pattern[str]] = re.compile(r"^vil_[0-9a-f]{32}$")
_DEPLOYMENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass(frozen=True, repr=False)
class _LiveBinding:
    """In-memory live devices pinned to the exact credential row, incarnation, and revision."""

    credential_id: int
    login_incarnation: str
    device_revision: int
    devices: tuple[Device, ...]


_REGISTRY_LOCK = threading.RLock()
_STATE_FILE_LOCK = threading.Lock()
_LIVE_DEVICES: dict[Path, _LiveBinding] = {}
_PUBLISH_LISTENERS: dict[Path, list[Callable[[tuple[Device, ...]], None]]] = {}


def _canonical_root(config_dir: Path) -> Path:
    return Path(config_dir).expanduser().resolve()


def transfer_devices_path(config_dir: Path) -> Path:
    return eligibility.vault_dir(config_dir) / TRANSFER_DEVICES_NAME


def has_transfer_state(config_dir: Path) -> bool:
    """Fast, zero-DB check: is there any live or persisted transfer device state?"""
    root = _canonical_root(config_dir)
    with _REGISTRY_LOCK:
        if root in _LIVE_DEVICES:
            return True
    try:
        transfer_devices_path(root).lstat()
        return True
    except OSError:
        return False


#: The hub's additive ``/v1/messaging/status`` ``features`` key that says
#: Transfer Inbox v1 is live on this hub. Absent (an older hub, or the flag
#: off) means no client may prompt anyone to set transfers up.
TRANSFER_INBOX_FEATURE: Final[str] = "team_bridge_transfer_inbox"
#: The notification key of the one-time "sign in once more" notice.
SETUP_NOTICE_KEY: Final[str] = "vault-transfer:setup-required"

TransferSetupState = Literal["ready", "signin_required", "unavailable"]
FeatureSource = Mapping[str, Any] | Callable[[OwnerSnapshot], Mapping[str, Any] | None] | None


def transfer_inbox_advertised(features: Any) -> bool:
    """Whether a status ``features`` map advertises Transfer Inbox v1 exactly.

    ``type(...) is int`` so a JSON ``true`` (a bool, an int subclass) is not
    read as version 1, and an unknown version never prompts anybody.
    """
    version = features.get(TRANSFER_INBOX_FEATURE) if isinstance(features, Mapping) else None
    return type(version) is int and version == 1


def _signin_pin_valid() -> BridgePin | None:
    # The same conditions ``build_transfer_signin`` requires: without them a
    # fresh sign-in creates no device, so prompting for one would dead-end.
    pin = transfer_wire.BRIDGE_PIN
    if pin is None or not trust.RELEASE_ROOT_PKS:
        return None
    if not (pin.not_before <= time.time() < pin.valid_until):
        return None
    return pin


def transfer_setup_state(config_dir: Path, *, features: FeatureSource = None) -> TransferSetupState:
    """Is this machine set up to send and receive credential transfers?

    * ``ready`` -- a verified transfer device for the active Team Bridge owner.
    * ``signin_required`` -- Team Bridge is active here, this build can make a
      device, the hub advertises transfers, but no device exists. Devices are
      made ONLY by a fresh Radient browser sign-in (the approved trust
      boundary), so the remedy is ``lop login radient``, never a silent bind.
    * ``unavailable`` -- anything else (signed out, no Bridge owner, unpinned
      build, a different hub, or a hub that does not advertise transfers).

    Read-only apart from ``load_transfer_device``'s existing fail-closed wipe
    of STALE state. ``features`` is the status ``features`` map, or a callable
    given the owner that fetches it; the callable runs only when no device was
    found, so a ``ready`` machine never pays a status read. Never raises.
    """
    try:
        pin = _signin_pin_valid()
        if pin is None:
            return "unavailable"
        root = _canonical_root(config_dir)
        ok, owner = _read_bridge_active_owner(root)
        if not ok or owner is None or owner.canonical_base_url != pin.api_base:
            return "unavailable"
        if has_transfer_state(root) and load_transfer_device(root, owner) is not None:
            return "ready"
        resolved = features(owner) if callable(features) else features
        return "signin_required" if transfer_inbox_advertised(resolved) else "unavailable"
    except Exception:  # noqa: BLE001 - readiness is advice; it never breaks a caller
        logger.debug("transfer setup state unknown code=state_failed")
        return "unavailable"


#: ``via`` recorded when the setup notice is retired because a device now exists.
SETUP_NOTICE_RETIRED_VIA: Final[str] = "vault_transfer_ready"


def sync_setup_notice(config_dir: Path, session_id: str, state: TransferSetupState) -> str:
    """Raise the one-time setup notice, or retire it once transfers are ready.

    Once per inbox (``notify_once`` receipt): an operator who dismissed it is
    not nagged again by every session that admits. A ``ready`` machine retires
    a still-standing notice so the inbox never advises a sign-in already done.
    Chrome: never raises, and the caller's admission never depends on it.
    """
    try:
        from local_operator.notifications.store import NotificationStore

        if state == "signin_required" and session_id:
            from local_operator.i18n.keys import cli_vault as _k
            from local_operator.i18n.text import tr

            t = tr("cli.vault")
            return NotificationStore(config_dir).notify_once(
                session_id,
                key=SETUP_NOTICE_KEY,
                title=t(_k.transfer_setup_title()),
                body_md=t(_k.transfer_setup_body(command="lop login radient")),
                priority=lambda: "normal",
                allow_create=True,
            )
        if state == "ready":
            store = NotificationStore(config_dir)
            if not store.has_notify_once_receipt(SETUP_NOTICE_KEY):
                return "skipped"
            live = [
                (str(item["id"]), int(item["revision"]))
                for item in store.find_by_key(SETUP_NOTICE_KEY)
                if not item.get("dismissed")
            ]
            if live:
                store.apply("dismiss", ids=live, via=SETUP_NOTICE_RETIRED_VIA)
                return "retired"
    except Exception:  # noqa: BLE001 - a notice is chrome
        logger.info("vault transfer: setup notice unrecorded code=notify_failed")
        return "refused"
    return "skipped"


def install_slot_for(deployment: str) -> str:
    return "inbox_install_" + digest(wire.s(deployment)).hex()


def team_slot_for(install_pk: bytes, binding: ProtectedChild) -> str:
    route = wire.s(binding.team) + wire.s(binding.account) + wire.s(binding.bep)
    slot = digest(wire.y(install_pk) + wire.s(binding.principal) + route)
    return "inbox_team_" + slot.hex()


def register_transfer_device_listener(
    config_dir: Path,
    listener: Callable[[tuple[Device, ...]], None],
) -> Callable[[], None]:
    """Subscribe to live in-process transfer device publications for ``config_dir``."""
    root = _canonical_root(config_dir)
    with _REGISTRY_LOCK:
        _PUBLISH_LISTENERS.setdefault(root, []).append(listener)

    def unsubscribe() -> None:
        with _REGISTRY_LOCK:
            listeners = _PUBLISH_LISTENERS.get(root)
            if not listeners:
                return
            with contextlib.suppress(ValueError):
                listeners.remove(listener)
            if not listeners:
                _PUBLISH_LISTENERS.pop(root, None)

    return unsubscribe


def active_transfer_devices(config_dir: Path) -> tuple[Device, ...]:
    """Return currently valid live in-process devices for ``config_dir``."""
    root = _canonical_root(config_dir)
    with _REGISTRY_LOCK:
        entry = _LIVE_DEVICES.get(root)
    if entry is None:
        return ()
    valid: list[Device] = []
    for device in entry.devices:
        try:
            device.check_current()
        except Exception:  # noqa: BLE001
            # Strictly compare-and-wipe the exact stale binding so a racing
            # newer login in this process or another process is never clobbered.
            _wipe_if_same_binding(
                root,
                entry.credential_id,
                entry.login_incarnation,
                expected_revision=entry.device_revision,
            )
            return ()
        valid.append(device)
    return tuple(valid)


def clear_transfer_devices(config_dir: Path) -> None:
    """Evict in-process devices and remove persisted transfer device metadata."""
    root = _canonical_root(config_dir)
    with _STATE_FILE_LOCK:
        _wipe_transfer_devices_file_unlocked(root)
        with _REGISTRY_LOCK:
            _LIVE_DEVICES.pop(root, None)


# -- Canonical Gen2 binary transcript parsers --------------------------------


class _WireCursor:
    """Minimal strict parser for signed install/child/login transcripts."""

    def __init__(self, raw: bytes, kind: str) -> None:
        prefix = domain(kind)
        require(type(raw) is bytes and raw.startswith(prefix))
        self.raw = raw
        self.pos = len(prefix)

    def _take(self, size: int) -> bytes:
        require(size >= 0)
        end = self.pos + size
        require(end <= len(self.raw))
        out = self.raw[self.pos : end]
        self.pos = end
        return out

    def read_s(self) -> str:
        start = self.pos
        require(self._take(1) == b"\x01")
        length = int.from_bytes(self._take(4), "big")
        data = self._take(length)
        require(data.isascii())
        text = data.decode("ascii")
        require(self.raw[start : self.pos] == wire.s(text))
        return text

    def read_n(self) -> int:
        start = self.pos
        require(self._take(1) == b"\x02")
        value = int.from_bytes(self._take(8), "big")
        require(0 <= value <= _MAX_EPOCH)
        require(self.raw[start : self.pos] == wire.n(value))
        return value

    def read_b(self, exact_len: int | None = None) -> bytes:
        start = self.pos
        require(self._take(1) == b"\x04")
        length = int.from_bytes(self._take(4), "big")
        if exact_len is not None:
            require(length == exact_len)
        data = self._take(length)
        require(self.raw[start : self.pos] == wire.y(data))
        return data

    def finish_sig(self) -> tuple[bytes, bytes]:
        body = self.raw[: self.pos]
        sig = self.read_b(64)
        require(self.pos == len(self.raw))
        return body, sig


@dataclass(frozen=True, repr=False)
class _ParsedInstall:
    deployment: str
    login_id: str
    client_id: str
    redirect_digest: bytes
    s256: bytes
    nonce: bytes
    install_pk: bytes
    install_expires_at: int
    install_sig: bytes


@dataclass(frozen=True, repr=False)
class _ParsedChild:
    install_digest: bytes
    team: str
    account: str
    bep: str
    pk: bytes
    expires_at: int
    child_sig: bytes


@dataclass(frozen=True, repr=False)
class _ParsedLogin:
    child_digest: bytes
    sig: bytes


def _parse_install(raw: bytes) -> _ParsedInstall:
    cur = _WireCursor(raw, "install")
    deployment = cur.read_s()
    login_id = cur.read_s()
    client_id = cur.read_s()
    redirect_digest = cur.read_b(32)
    s256 = cur.read_b(32)
    nonce = cur.read_b(32)
    install_pk = cur.read_b(32)
    install_expires_at = cur.read_n()
    body, install_sig = cur.finish_sig()
    require(_DEPLOYMENT_RE.fullmatch(deployment) is not None)
    require(_LOGIN_ID_RE.fullmatch(login_id) is not None)
    require(client_id == NATIVE_CLIENT)
    require(install_expires_at > 0)
    require(crypto.verify_ed25519_strict(install_pk, signing_message("install", body), install_sig))
    return _ParsedInstall(
        deployment=deployment,
        login_id=login_id,
        client_id=client_id,
        redirect_digest=redirect_digest,
        s256=s256,
        nonce=nonce,
        install_pk=install_pk,
        install_expires_at=install_expires_at,
        install_sig=install_sig,
    )


def _parse_child(raw: bytes, install_pk: bytes) -> _ParsedChild:
    cur = _WireCursor(raw, "child")
    install_digest = cur.read_b(32)
    team = cur.read_s()
    account = cur.read_s()
    bep = cur.read_s()
    pk = cur.read_b(32)
    expires_at = cur.read_n()
    body, child_sig = cur.finish_sig()
    require(expires_at > 0 and pk != install_pk)
    require(crypto.verify_ed25519_strict(install_pk, signing_message("child", body), child_sig))
    return _ParsedChild(
        install_digest=install_digest,
        team=team,
        account=account,
        bep=bep,
        pk=pk,
        expires_at=expires_at,
        child_sig=child_sig,
    )


def _parse_login(raw: bytes, team_pk: bytes, expected_child_digest: bytes) -> _ParsedLogin:
    cur = _WireCursor(raw, "login")
    child_digest = cur.read_b(32)
    body, sig = cur.finish_sig()
    require(child_digest == expected_child_digest)
    require(crypto.verify_ed25519_strict(team_pk, signing_message("login", body), sig))
    return _ParsedLogin(child_digest=child_digest, sig=sig)


def _validate_activated_structure(
    raw: bytes,
    *,
    deployment: str,
    login_digest: bytes,
    pending_id: str,
    team: str,
    principal: str,
    account: str,
    bep: str,
    pk: bytes,
    member_inc: int,
    route_epoch: int,
) -> None:
    """Validate canonical framing and bindings of a persisted ``activated`` record."""
    reader = _Reader(raw, "activated")
    row = reader.fields(_RECORDS["activated"])
    sig = reader.fields("@sig")["sig"]
    require(reader.pos == len(raw) and len(sig) == 64)
    require(row["deployment"] == deployment)
    require(row["login_digest"] == login_digest)
    require(row["pending_id"] == pending_id)
    party = row["party"]
    pk_valid = crypto.validate_ed25519_public_key(pk)
    require(
        (
            party.team,
            party.principal,
            party.account,
            party.bep,
            party.key_thumbprint,
            party.member_inc,
            party.route_epoch,
            party.device_epoch,
        )
        == (
            team,
            principal,
            account,
            bep,
            digest(pk_valid),
            member_inc,
            route_epoch,
            1,
        )
    )


# -- Strict HTTP / JSON helpers ----------------------------------------------


def compute_signed_set(login_digests: tuple[bytes, ...] | list[bytes]) -> bytes:
    """Compute ``signed_set = sha256(concat(wire.y(login_digest)))`` matching g2-eligibility."""
    require(bool(login_digests) and len(login_digests) <= _MAX_CHILDREN)
    buf = bytearray()
    for ld in login_digests:
        require(type(ld) is bytes and len(ld) == 32)
        buf += wire.y(ld)
    return digest(bytes(buf))


def build_live_body(
    *,
    deployment: str,
    commitment: bytes,
    code_digest: bytes,
    exchange_digest: bytes,
    signed_set: bytes,
    until_ms: int,
) -> bytes:
    """Build canonical ``radient-vault-inbox-v1/live`` signing body for DeliverLive."""
    require(
        type(deployment) is str
        and _DEPLOYMENT_RE.fullmatch(deployment) is not None
        and type(commitment) is bytes
        and len(commitment) == 32
        and type(code_digest) is bytes
        and len(code_digest) == 32
        and type(exchange_digest) is bytes
        and len(exchange_digest) == 32
        and type(signed_set) is bytes
        and len(signed_set) == 32
        and type(until_ms) is int
        and 0 < until_ms <= _MAX_EPOCH
    )
    return (
        domain("live")
        + wire.s(deployment)
        + wire.s("consume")
        + wire.y(commitment)
        + wire.y(code_digest)
        + wire.y(exchange_digest)
        + wire.y(signed_set)
        + wire.n(until_ms)
    )


def _decode_json_object(raw: bytes) -> dict[str, Any]:
    require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= _MAX_JSON_RESPONSE_BYTES)
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, ValueError) as exc:
        raise TransferError("invalid_transfer") from exc
    require(isinstance(parsed, dict))
    return parsed


def _decode_fixed_b64url(value: Any, length: int) -> bytes:
    require(type(value) is str)
    try:
        raw = crypto.b64url_decode_strict(value)
    except ValueError as exc:
        raise TransferError("invalid_transfer") from exc
    require(len(raw) == length)
    return raw


def _parse_positive_epoch(value: Any, *, default: int = 1) -> int:
    if value is None:
        return default
    require(type(value) is int and 0 < value <= _MAX_EPOCH)
    return value


def _check_active_pin(pin: BridgePin | None) -> BridgePin:
    if pin is None or not trust.RELEASE_ROOT_PKS:
        raise TransferError("transfer_unavailable")
    require(transfer_wire.BRIDGE_PIN == pin)
    require(pin.api_base.startswith("https://"))
    require(pin.not_before <= time.time() < pin.valid_until)
    return pin


# -- AuthStore / Team Bridge local state helpers -----------------------------


def _lookup_live_native_row(
    config_dir: Path,
    api_base: str,
    account_id: str,
    *,
    credential_id: int | None = None,
    incarnation: str | None = None,
) -> tuple[int, str] | None:
    """Return the unique live native Radient OAuth ``(row_id, incarnation)`` or ``None``."""
    from local_operator.providers.auth_store import AuthStore

    db_path = Path(config_dir) / "auth.db"
    rows = AuthStore.native_oauth_inventory(db_path, api_endpoint=api_base, exclude_retired=True)
    if not rows:
        return None
    matches: list[tuple[int, str]] = []
    for provider, row_id, row_incarnation, subject, _, _, mesh, kind in rows:
        if (provider, subject, mesh, kind) != ("radient", account_id, None, "oauth"):
            continue
        if type(row_id) is not int or not isinstance(row_incarnation, str) or not row_incarnation:
            continue
        if credential_id is not None and row_id != credential_id:
            continue
        if incarnation is not None and row_incarnation != incarnation:
            continue
        matches.append((row_id, row_incarnation))
    if len(matches) != 1:
        return None
    return matches[0]


def _existing_radient_access_token(config_dir: Path, api_base: str) -> str | None:
    """Best-effort read-only lookup of a single live Radient bearer for Path 1 register."""
    from local_operator.providers.auth_store import AuthStore

    db_path = Path(config_dir) / "auth.db"
    if not db_path.is_file():
        return None
    rows = AuthStore.native_oauth_inventory(db_path, api_endpoint=api_base, exclude_retired=True)
    if not rows:
        return None
    native_rows = [
        row_id
        for provider, row_id, _inc, _subj, _, _, mesh, kind in rows
        if provider == "radient" and mesh is None and kind == "oauth" and type(row_id) is int
    ]
    if len(native_rows) != 1:
        return None
    row_id = native_rows[0]
    try:
        conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=1.0)
        try:
            row = conn.execute(
                "SELECT data FROM auth_credentials WHERE id = ? AND disabled_cause IS NULL",
                (row_id,),
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    if not row or not isinstance(row[0], str):
        return None
    try:
        payload = json.loads(row[0])
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    token = payload.get("access") or payload.get("access_token")
    if not isinstance(token, str) or not token.strip():
        return None
    expires = payload.get("expires")
    if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires > 0:
        if expires <= int(time.time() * 1000) + 10_000:
            return None
    return token


def _read_bridge_active_owner(config_dir: Path) -> tuple[bool, OwnerSnapshot | None]:
    """Read-only Team Bridge active owner: ``(ok, owner_or_none)``. ``ok=False`` on store error."""
    from local_operator.team_bridge.store import Store, StoreRefused

    try:
        store = Store(config_dir)
        active = store.active_owner_readonly()
        if active is None:
            return True, None
        active = active.validated()
        return True, active
    except (StoreRefused, TeamBridgeTypeError, sqlite3.Error):
        return False, None


# -- Atomic 0600 device metadata persistence ---------------------------------


def _write_transfer_devices_file(
    config_dir: Path,
    payload: Mapping[str, Any],
    *,
    live_binding: _LiveBinding | None = None,
) -> list[Callable[[tuple[Device, ...]], None]]:
    root = _canonical_root(config_dir)
    vdir = eligibility.vault_dir(root)
    target = vdir / TRANSFER_DEVICES_NAME
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")

    with _STATE_FILE_LOCK:
        vdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            vdir_stat = vdir.lstat()
        except OSError as exc:
            raise TransferError("transfer_unavailable") from exc
        if stat_is_link(vdir_stat) or not stat.S_ISDIR(vdir_stat.st_mode):
            raise TransferError("transfer_unavailable")
        with contextlib.suppress(OSError):
            os.chmod(vdir, 0o700)

        try:
            target_stat = target.lstat()
        except FileNotFoundError:
            target_stat = None
        except OSError as exc:
            raise TransferError("transfer_unavailable") from exc
        if target_stat is not None and (
            stat_is_link(target_stat) or not stat.S_ISREG(target_stat.st_mode)
        ):
            raise TransferError("transfer_unavailable")

        tmp = vdir / f".{TRANSFER_DEVICES_NAME}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        fd: int | None = None
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                fd = None
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
            os.chmod(target, 0o600)
        except Exception as exc:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise TransferError("transfer_unavailable") from exc

        listeners: list[Callable[[tuple[Device, ...]], None]] = []
        if live_binding is not None:
            # Update the in-memory live table under the same _STATE_FILE_LOCK
            # so a racing CAS wipe cannot interleave between disk replace and
            # live-table publication (lock order: _STATE_FILE_LOCK -> _REGISTRY_LOCK).
            with _REGISTRY_LOCK:
                _LIVE_DEVICES[root] = live_binding
                listeners.extend(_PUBLISH_LISTENERS.get(root, ()))
        return listeners


def _pop_live_binding_if_matches(
    root: Path,
    credential_id: int,
    login_incarnation: str,
    *,
    expected_revision: int | None = None,
) -> None:
    """Evict ``_LIVE_DEVICES[root]`` only when it still holds the exact stale binding."""
    with _REGISTRY_LOCK:
        live = _LIVE_DEVICES.get(root)
        if (
            live is not None
            and live.credential_id == credential_id
            and live.login_incarnation == login_incarnation
            and (expected_revision is None or live.device_revision == expected_revision)
        ):
            _LIVE_DEVICES.pop(root, None)


def _wipe_if_same_binding(
    config_dir: Path,
    credential_id: int,
    login_incarnation: str,
    *,
    expected_revision: int | None = None,
) -> None:
    """Wipe persisted and live transfer metadata only if they still hold the stale binding."""
    root = _canonical_root(config_dir)
    with _STATE_FILE_LOCK:
        target = transfer_devices_path(root)
        st: os.stat_result | None
        try:
            st = target.lstat()
        except OSError:
            st = None
        if st is not None:
            if stat_is_link(st) or not stat.S_ISREG(st.st_mode):
                _wipe_transfer_devices_file_unlocked(root)
            else:
                try:
                    raw = target.read_bytes()
                    data = _decode_json_object(raw)
                except (OSError, TransferError, ValueError):
                    _wipe_transfer_devices_file_unlocked(root)
                else:
                    if (
                        data.get("credential_id") == credential_id
                        and data.get("login_incarnation") == login_incarnation
                        and (
                            expected_revision is None
                            or data.get("device_revision") == expected_revision
                        )
                    ):
                        _wipe_transfer_devices_file_unlocked(root)
        # Verify the live binding matches BEFORE evicting so a stale caller
        # can never drop a newer login's live devices.
        _pop_live_binding_if_matches(
            root,
            credential_id,
            login_incarnation,
            expected_revision=expected_revision,
        )


def _wipe_if_same_bytes(
    config_dir: Path,
    expected_raw: bytes,
    *,
    binding: tuple[int, str, int] | None = None,
) -> None:
    """Wipe a malformed/tampered file only if disk still holds the exact bytes we read."""
    root = _canonical_root(config_dir)
    with _STATE_FILE_LOCK:
        target = transfer_devices_path(root)
        st: os.stat_result | None
        try:
            st = target.lstat()
        except OSError:
            st = None
        if st is not None:
            if stat_is_link(st) or not stat.S_ISREG(st.st_mode):
                _wipe_transfer_devices_file_unlocked(root)
            else:
                try:
                    current_raw = target.read_bytes()
                except OSError:
                    current_raw = None
                if current_raw == expected_raw:
                    _wipe_transfer_devices_file_unlocked(root)
        if binding is not None:
            cred_id, incarnation, revision = binding
            _pop_live_binding_if_matches(
                root,
                cred_id,
                incarnation,
                expected_revision=revision,
            )


def _read_transfer_devices_snapshot(config_dir: Path) -> tuple[dict[str, Any], bytes] | None:
    root = _canonical_root(config_dir)
    target = transfer_devices_path(root)
    with _STATE_FILE_LOCK:
        try:
            st = target.lstat()
        except FileNotFoundError:
            return None
        except OSError:
            return None
        if stat_is_link(st) or not stat.S_ISREG(st.st_mode):
            _wipe_transfer_devices_file_unlocked(root)
            return None
        if st.st_size <= 0 or st.st_size > 262_144:
            _wipe_transfer_devices_file_unlocked(root)
            return None
        try:
            raw = target.read_bytes()
            parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
        except (OSError, UnicodeDecodeError, ValueError):
            _wipe_transfer_devices_file_unlocked(root)
            return None
        if not isinstance(parsed, dict):
            _wipe_transfer_devices_file_unlocked(root)
            return None
        return parsed, raw


def _wipe_transfer_devices_file_unlocked(root: Path) -> None:
    with contextlib.suppress(OSError):
        transfer_devices_path(root).unlink(missing_ok=True)


# -- HTTP Backchannel & ActivationPort ---------------------------------------


class HttpTransferBackchannel:
    """HTTP implementation of ``TransferBackchannel`` against agent-server & user-console."""

    def __init__(
        self,
        config_dir: Path,
        *,
        deployment: str | None = None,
        api_base: str | None = None,
        console_base: str = DEFAULT_CONSOLE_BASE_URL,
        http_client: httpx.AsyncClient | None = None,
        bridge_client: TeamBridgeClient | None = None,
        on_publish: Callable[[tuple[Device, ...]], None] | None = None,
    ) -> None:
        pin = transfer_wire.BRIDGE_PIN
        resolved_deployment = (
            deployment if deployment is not None else (pin.deployment if pin is not None else "")
        )
        resolved_api_base = (
            api_base if api_base is not None else (pin.api_base if pin is not None else "")
        ).rstrip("/")
        require(
            bool(resolved_deployment) and _DEPLOYMENT_RE.fullmatch(resolved_deployment) is not None
        )
        require(resolved_api_base.startswith("https://"))
        resolved_console_base = console_base.rstrip("/")
        require(resolved_console_base.startswith("https://"))

        self.config_dir = _canonical_root(config_dir)
        self.deployment = resolved_deployment
        self.api_base = resolved_api_base
        self.console_base = resolved_console_base
        self._install_slot = install_slot_for(self.deployment)
        self._http = http_client
        self._bridge_client = bridge_client
        self._on_publish = on_publish
        # Ephemeral native person JWT bound strictly for the duration of
        # RadientOAuthFlow.exchange_token -> TransferSignIn._finish().
        self._native_token: str | None = None
        self._live_routes: tuple[LiveRoute, ...] | None = None

    @contextlib.contextmanager
    def _bind_native_session(self, access_token: str) -> Iterator[None]:
        """Bind the fresh native person JWT strictly for one ``_finish`` call."""
        self._native_token = access_token
        self._live_routes = None
        try:
            yield
        finally:
            self._native_token = None
            self._live_routes = None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Mapping[str, Any] | None = None,
    ) -> httpx.Response:
        async def _send(client: httpx.AsyncClient) -> httpx.Response:
            return await client.request(
                method,
                url,
                headers={**headers, "User-Agent": user_agent()},
                json=dict(json_body) if json_body is not None else None,
                timeout=_HTTP_TIMEOUT_S,
                follow_redirects=False,
            )

        if self._http is not None:
            return await _send(self._http)
        async with httpx.AsyncClient() as client:
            return await _send(client)

    def _sign_install_message(
        self, kind: str, body: bytes, *, expected_pk: bytes | None = None
    ) -> bytes:
        with (
            eligibility._signer_lifecycle_lock(self.config_dir),
            eligibility._grant_lock(self.config_dir),
        ):
            require(not eligibility.is_locally_stopped(self.config_dir))
            seed = keys.load_seed(self._install_slot, self.config_dir)
            if seed is None:
                raise TransferError("transfer_unavailable")
            pk = keys.public_key_from_seed(seed)
            if expected_pk is not None:
                require(pk == expected_pk)
            msg = signing_message(kind, body)
            sig = Ed25519PrivateKey.from_private_bytes(seed).sign(msg)
            require(crypto.verify_ed25519_strict(pk, msg, sig))
            return sig

    async def register(self, signed_install: bytes) -> bytes | None:
        if type(signed_install) is not bytes or not signed_install:
            return None
        expected = digest(signed_install)
        base_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Cache-Control": "no-store",
        }
        url = f"{self.api_base}/vaults/transfers/v1/device/register"
        body = {"install_b64": crypto.b64url_encode(signed_install)}
        # Path 1 fast-path: attach existing active Radient bearer when present.
        existing_token = await asyncio.to_thread(
            _existing_radient_access_token, self.config_dir, self.api_base
        )
        try:
            headers = dict(base_headers)
            if existing_token:
                headers["Authorization"] = f"Bearer {existing_token}"
            resp = await self._request("POST", url, headers=headers, json_body=body)
            # If the cached bearer was revoked server-side or came from an
            # ineligible login method (e.g., email/password), agent-server fails
            # closed 401/403 before staging. Retry ONCE anonymously (Path 2) so
            # inbox_commitment is still staged for the fresh OAuth flow.
            if existing_token and resp.status_code in (401, 403):
                resp = await self._request("POST", url, headers=base_headers, json_body=body)
            if resp.status_code != 200:
                return None
            data = _decode_json_object(resp.content)
            require(set(data) == {"commitment", "expires_at_ms"})
            commitment = _decode_fixed_b64url(data["commitment"], 32)
            expires_at_ms = data["expires_at_ms"]
            require(
                commitment == expected
                and type(expires_at_ms) is int
                and expires_at_ms > int(time.time() * 1000)
            )
            return expected
        except (httpx.HTTPError, TransferError, ValueError):
            # Dark (404/503), unreachable, or malformed response: fail gracefully
            # so ordinary Radient OAuth login continues unbroken.
            return None

    async def _fetch_live_routes(
        self,
        access_token: str,
        children: tuple[ProtectedChild, ...],
        child_epochs: Mapping[str, tuple[int | None, int | None]],
    ) -> tuple[LiveRoute, ...] | None:
        account_id = children[0].account
        try:
            if self._bridge_client is not None:
                from local_operator.providers.auth_store import OAuthAccess

                payload = await self._bridge_client.status(
                    access=OAuthAccess(access_token, 0, account_id=account_id),
                    expected_account_id=account_id,
                )
                status_obj: Mapping[str, Any] = payload
            else:
                resp = await self._request(
                    "GET",
                    f"{self.api_base}/messaging/status",
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json",
                        "Cache-Control": "no-store",
                    },
                )
                if resp.status_code != 200:
                    return None
                envelope = _decode_json_object(resp.content)
                inner = envelope.get("result")
                status_obj = inner if isinstance(inner, Mapping) else envelope
            raw_tenants = status_obj.get("tenants")
            if not isinstance(raw_tenants, list):
                return None
            by_team: dict[str, list[Mapping[str, Any]]] = {}
            for row in raw_tenants:
                if not isinstance(row, Mapping):
                    return None
                tid = row.get("tenant_id")
                if isinstance(tid, str):
                    by_team.setdefault(tid, []).append(row)
            routes: list[LiveRoute] = []
            for child in children:
                matches = by_team.get(child.team, ())
                if len(matches) != 1:
                    return None
                row = matches[0]
                endpoint = row.get("endpoint")
                if (
                    row.get("eligible") is not True
                    or not isinstance(endpoint, Mapping)
                    or endpoint.get("id") != child.bep
                    or endpoint.get("state") != "active"
                ):
                    return None
                paired_inc, paired_route = child_epochs.get(child.team, (None, None))
                member_inc = _parse_positive_epoch(
                    row.get("member_inc", paired_inc),
                    default=1,
                )
                route_epoch = _parse_positive_epoch(
                    endpoint.get("route_epoch", row.get("route_epoch", paired_route)),
                    default=1,
                )
                routes.append(LiveRoute(child, member_inc, route_epoch))
            return tuple(routes)
        except Exception:  # noqa: BLE001
            return None

    async def paired(self, install_digest: bytes, code_digest: bytes) -> ProtectedPairing | None:
        token = self._native_token
        if (
            not token
            or type(install_digest) is not bytes
            or len(install_digest) != 32
            or type(code_digest) is not bytes
            or len(code_digest) != 32
        ):
            return None
        ts = int(time.time())
        body = domain("paired") + wire.y(install_digest) + wire.y(code_digest) + wire.n(ts)
        try:
            sig = await asyncio.to_thread(self._sign_install_message, "paired", body)
            resp = await self._request(
                "POST",
                f"{self.api_base}/vaults/transfers/v1/device/paired",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Cache-Control": "no-store",
                },
                json_body={
                    "commitment": crypto.b64url_encode(install_digest),
                    "code_digest": crypto.b64url_encode(code_digest),
                    "ts": ts,
                    "sig": crypto.b64url_encode(sig),
                },
            )
            if resp.status_code != 200:
                return None
            data = _decode_json_object(resp.content)
            require(set(data) == {"exchange_digest", "children", "expires_at_ms"})
            exchange_digest = _decode_fixed_b64url(data["exchange_digest"], 32)
            expires_at_ms = data["expires_at_ms"]
            require(
                type(expires_at_ms) is int
                and 0 < expires_at_ms <= _MAX_EPOCH
                and expires_at_ms > int(time.time() * 1000)
            )
            raw_children = data["children"]
            require(isinstance(raw_children, list) and 0 < len(raw_children) <= _MAX_CHILDREN)
            children: list[ProtectedChild] = []
            child_epochs: dict[str, tuple[int | None, int | None]] = {}
            account_id: str | None = None
            for item in raw_children:
                require(isinstance(item, Mapping))
                item_keys = set(item.keys())
                require(
                    {"team", "account", "bep", "principal"}
                    <= item_keys
                    <= {"team", "account", "bep", "principal", "member_inc", "route_epoch"}
                )
                team = item["team"]
                account = item["account"]
                bep = item["bep"]
                principal = item["principal"]
                require(
                    type(team) is str
                    and type(account) is str
                    and type(bep) is str
                    and type(principal) is str
                )
                assert (
                    isinstance(team, str)
                    and isinstance(account, str)
                    and isinstance(bep, str)
                    and isinstance(principal, str)
                )
                if account_id is None:
                    account_id = account
                child = ProtectedChild(team=team, principal=principal, account=account, bep=bep)
                require(child.valid_for(account_id))
                inc_raw = item.get("member_inc")
                route_raw = item.get("route_epoch")
                if inc_raw is not None:
                    _parse_positive_epoch(inc_raw)
                if route_raw is not None:
                    _parse_positive_epoch(route_raw)
                child_epochs[team] = (inc_raw, route_raw)
                children.append(child)
            require([c.team for c in children] == sorted({c.team for c in children}))
            child_tuple = tuple(children)
            live_routes = await self._fetch_live_routes(token, child_tuple, child_epochs)
            if live_routes is None:
                return None
            self._live_routes = live_routes
            return ProtectedPairing(
                install_digest=install_digest,
                code_digest=code_digest,
                exchange_digest=exchange_digest,
                children=child_tuple,
                expires_at_ms=expires_at_ms,
            )
        except (httpx.HTTPError, TransferError, ValueError):
            self._live_routes = None
            return None

    def on_paired(self, continuation: TransferContinuation) -> HttpActivationPort | None:
        if (
            self._native_token is None
            or self._live_routes is None
            or tuple(r.binding for r in self._live_routes) != continuation.pairing.children
        ):
            return None
        return HttpActivationPort(
            backchannel=self,
            continuation=continuation,
            routes=self._live_routes,
            on_publish=self._on_publish,
        )


class HttpActivationPort:
    """HTTP implementation of ``ActivationPort`` bound to one ``TransferContinuation``."""

    def __init__(
        self,
        *,
        backchannel: HttpTransferBackchannel,
        continuation: TransferContinuation,
        routes: tuple[LiveRoute, ...],
        on_publish: Callable[[tuple[Device, ...]], None] | None = None,
    ) -> None:
        self._backchannel = backchannel
        self.config_dir = backchannel.config_dir
        self.deployment = backchannel.deployment
        self.api_base = backchannel.api_base
        self.console_base = backchannel.console_base
        self._continuation = continuation
        self._routes = routes
        self._on_publish = on_publish
        self._prepare_called = False
        self._activate_called = False
        self._published = False
        self._prepared: tuple[bytes, ...] | None = None
        self._parsed_install: _ParsedInstall | None = None

    def _require_token(self) -> str:
        token = self._backchannel._native_token
        if not token:
            raise TransferError("transfer_unavailable")
        return token

    def current(self) -> tuple[LiveRoute, ...] | None:
        if eligibility.is_locally_stopped(self.config_dir):
            return None
        ok, active = _read_bridge_active_owner(self.config_dir)
        if not ok:
            return None
        if active is not None:
            for route in self._routes:
                c = route.binding
                if active.tenant_id == c.team:
                    if (
                        active.account_id != c.account
                        or active.endpoint_id != c.bep
                        or active.canonical_base_url != self.api_base
                    ):
                        return None
        return self._routes

    async def bootstrap(self) -> Mapping[str, Any]:
        token = self._require_token()
        resp = await self._backchannel._request(
            "GET",
            f"{self.api_base}/vaults/agent/bootstrap",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "Cache-Control": "no-store",
            },
        )
        if resp.status_code != 200:
            raise TransferError("transfer_unavailable")
        return _decode_json_object(resp.content)

    async def prepare(
        self, signed_children: tuple[SignedChild, ...] | None = None
    ) -> tuple[bytes, ...] | None:
        if self._prepare_called:
            return None
        self._prepare_called = True
        children = self._continuation.children if signed_children is None else signed_children
        if children != self._continuation.children or not children:
            return None
        token = self._require_token()
        pair = self._continuation.pairing
        try:
            parsed_install = _parse_install(self._continuation.signed_install)
            require(
                parsed_install.deployment == self.deployment
                and digest(self._continuation.signed_install) == pair.install_digest
            )
            self._parsed_install = parsed_install

            children_hash_buf = bytearray()
            login_digests: list[bytes] = []
            deliver_children: list[dict[str, Any]] = []
            prepare_frames: list[dict[str, Any]] = []
            until_ms = pair.expires_at_ms
            require(type(until_ms) is int and 0 < until_ms <= _MAX_EPOCH)

            for item in children:
                b = item.binding
                parsed_child = _parse_child(item.signed_child, parsed_install.install_pk)
                require(
                    parsed_child.install_digest == pair.install_digest
                    and parsed_child.team == b.team
                    and parsed_child.account == b.account
                    and parsed_child.bep == b.bep
                    and parsed_child.pk == item.public_key
                    and parsed_child.expires_at <= until_ms // 1000
                )
                child_digest = digest(item.signed_child)
                parsed_login = _parse_login(
                    item.signed_login,
                    parsed_child.pk,
                    child_digest,
                )
                login_digests.append(digest(item.signed_login))
                children_hash_buf += (
                    wire.s(b.team)
                    + wire.s(b.account)
                    + wire.s(b.bep)
                    + wire.s(b.principal)
                    + wire.y(parsed_child.pk)
                    + wire.n(parsed_child.expires_at)
                    + wire.y(parsed_child.child_sig)
                    + wire.y(parsed_login.sig)
                )
                pk_b64 = crypto.b64url_encode(parsed_child.pk)
                child_sig_b64 = crypto.b64url_encode(parsed_child.child_sig)
                login_sig_b64 = crypto.b64url_encode(parsed_login.sig)
                deliver_children.append(
                    {
                        "team": b.team,
                        "account": b.account,
                        "bep": b.bep,
                        "principal": b.principal,
                        "pk": pk_b64,
                        "expires_at": parsed_child.expires_at,
                        "child_sig": child_sig_b64,
                        "sig": login_sig_b64,
                    }
                )
                prepare_frames.append(
                    {
                        "deployment": parsed_install.deployment,
                        "login_id": parsed_install.login_id,
                        "client_id": parsed_install.client_id,
                        "redirect_digest": crypto.b64url_encode(parsed_install.redirect_digest),
                        "s256": crypto.b64url_encode(parsed_install.s256),
                        "nonce": crypto.b64url_encode(parsed_install.nonce),
                        "install_pk": crypto.b64url_encode(parsed_install.install_pk),
                        "install_expires_at": parsed_install.install_expires_at,
                        "install_sig": crypto.b64url_encode(parsed_install.install_sig),
                        "team": b.team,
                        "account": b.account,
                        "bep": b.bep,
                        "pk": pk_b64,
                        "expires_at": parsed_child.expires_at,
                        "child_sig": child_sig_b64,
                        "sig": login_sig_b64,
                    }
                )

            children_hash = digest(bytes(children_hash_buf))
            signed_set = compute_signed_set(login_digests)
            live_body = build_live_body(
                deployment=self.deployment,
                commitment=pair.install_digest,
                code_digest=pair.code_digest,
                exchange_digest=pair.exchange_digest,
                signed_set=signed_set,
                until_ms=until_ms,
            )
            ts = int(time.time())
            deliver_body = (
                domain("deliver")
                + wire.y(pair.install_digest)
                + wire.y(pair.code_digest)
                + wire.y(pair.exchange_digest)
                + wire.y(children_hash)
                + wire.n(ts)
            )
            live_sig = await asyncio.to_thread(
                self._backchannel._sign_install_message,
                "live",
                live_body,
                expected_pk=parsed_install.install_pk,
            )
            deliver_sig = await asyncio.to_thread(
                self._backchannel._sign_install_message,
                "deliver",
                deliver_body,
                expected_pk=parsed_install.install_pk,
            )

            # Step 1: deliver signed children + g2-eligibility live_sig + request sig.
            deliver_resp = await self._backchannel._request(
                "POST",
                f"{self.api_base}/vaults/transfers/v1/device/deliver",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Cache-Control": "no-store",
                },
                json_body={
                    "commitment": crypto.b64url_encode(pair.install_digest),
                    "code_digest": crypto.b64url_encode(pair.code_digest),
                    "exchange_digest": crypto.b64url_encode(pair.exchange_digest),
                    "children": deliver_children,
                    "until_ms": until_ms,
                    "live_sig": crypto.b64url_encode(live_sig),
                    "ts": ts,
                    "sig": crypto.b64url_encode(deliver_sig),
                },
            )
            if deliver_resp.status_code != 200:
                return None
            deliver_data = _decode_json_object(deliver_resp.content)
            require(
                set(deliver_data) == {"ok", "expires_at_ms"}
                and deliver_data["ok"] is True
                and type(deliver_data["expires_at_ms"]) is int
                and deliver_data["expires_at_ms"] > int(time.time() * 1000)
            )

            # Step 2: submit inbox-prepare frames to user-console.
            prepare_resp = await self._backchannel._request(
                "POST",
                f"{self.console_base}/api/vault/transfers/inbox-prepare",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Cache-Control": "no-store",
                },
                json_body={
                    "commitment": crypto.b64url_encode(pair.install_digest),
                    "frames": prepare_frames,
                },
            )
            if prepare_resp.status_code != 200:
                return None
            prepare_data = _decode_json_object(prepare_resp.content)
            require(set(prepare_data) == {"prepared"})
            raw_prepared = prepare_data["prepared"]
            require(isinstance(raw_prepared, list) and len(raw_prepared) == len(children))
            decoded: list[bytes] = []
            for entry in raw_prepared:
                require(type(entry) is str and len(entry) > 0)
                decoded.append(crypto.b64url_decode_strict(entry))
            self._prepared = tuple(decoded)
            return self._prepared
        except (httpx.HTTPError, TransferError, ValueError):
            return None

    async def activate(
        self, signatures: tuple[bytes, ...], verifier: bytes
    ) -> tuple[bytes, ...] | None:
        if self._activate_called or self._prepared is None:
            return None
        self._activate_called = True
        if (
            type(signatures) is not tuple
            or len(signatures) != len(self._prepared)
            or type(verifier) is not bytes
            or not (43 <= len(verifier) <= 128)
        ):
            return None
        token = self._require_token()
        pair = self._continuation.pairing
        exchange_b64 = crypto.b64url_encode(pair.exchange_digest)
        # Never log or interpolate verifier; encode straight into the wire frame.
        verifier_b64 = crypto.b64url_encode(verifier)
        frames: list[dict[str, str]] = []
        for prepared_raw, sig in zip(self._prepared, signatures, strict=True):
            if type(sig) is not bytes or len(sig) != 64:
                return None
            frames.append(
                {
                    "prepared": crypto.b64url_encode(prepared_raw),
                    "verifier": verifier_b64,
                    "exchange_digest": exchange_b64,
                    "sig": crypto.b64url_encode(sig),
                }
            )
        try:
            resp = await self._backchannel._request(
                "POST",
                f"{self.console_base}/api/vault/transfers/inbox-activate",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Cache-Control": "no-store",
                },
                json_body={"frames": frames},
            )
            if resp.status_code != 200:
                return None
            data = _decode_json_object(resp.content)
            require(set(data) == {"activated"})
            raw_activated = data["activated"]
            require(isinstance(raw_activated, list) and len(raw_activated) == len(frames))
            decoded: list[bytes] = []
            for entry in raw_activated:
                require(type(entry) is str and len(entry) > 0)
                decoded.append(crypto.b64url_decode_strict(entry))
            return tuple(decoded)
        except (httpx.HTTPError, TransferError, ValueError):
            return None

    def owners(self) -> tuple[OwnerSnapshot, ...] | None:
        if eligibility.is_locally_stopped(self.config_dir):
            return None
        account_id = self._continuation.pairing.children[0].account
        live_row = _lookup_live_native_row(self.config_dir, self.api_base, account_id)
        if live_row is None:
            return None
        row_id, _incarnation = live_row
        ok, active = _read_bridge_active_owner(self.config_dir)
        if not ok:
            return None
        # On logout -> same-account re-login under a running asyncio loop,
        # AuthStore._after_credential_write schedules heal_credential_pin
        # asynchronously off-thread, while complete_radient_login synchronously
        # invokes transfer_commit -> owners(). Synchronously re-point the dead
        # or deleted pin here (before publish) when it matches the exact same
        # account, team, endpoint, and canonical API base so we bind to the
        # healed enrollment_generation instead of discarding the activation.
        if (
            not self._published
            and active is not None
            and active.credential_id != row_id
            and active.account_id == account_id
            and active.canonical_base_url.rstrip("/") == self.api_base
            and any(
                route.binding.team == active.tenant_id and route.binding.bep == active.endpoint_id
                for route in self._routes
            )
        ):
            from local_operator.team_bridge.heal import (
                TRIGGER_LOGIN,
                heal_credential_pin,
            )

            heal_credential_pin(
                config_dir=self.config_dir,
                trigger=TRIGGER_LOGIN,
                fresh_id=row_id,
            )
            ok, active = _read_bridge_active_owner(self.config_dir)
            if not ok:
                return None
        out: list[OwnerSnapshot] = []
        for route in self._routes:
            c = route.binding
            if active is not None and active.tenant_id == c.team:
                if (
                    active.credential_id != row_id
                    or active.account_id != c.account
                    or active.endpoint_id != c.bep
                    or active.canonical_base_url.rstrip("/") != self.api_base
                ):
                    return None
                out.append(active)
            else:
                out.append(
                    OwnerSnapshot(
                        credential_id=row_id,
                        account_id=c.account,
                        tenant_id=c.team,
                        endpoint_id=c.bep,
                        canonical_base_url=self.api_base,
                        enrollment_generation=1,
                    ).validated()
                )
        return tuple(out)

    def _prepared_records_unexpired(self) -> bool:
        """Re-check pairing & prepared record expiry right before writing disk state."""
        if self._prepared is None or len(self._prepared) != len(self._routes):
            return False
        now_s = int(time.time())
        if self._continuation.pairing.expires_at_ms <= now_s * 1000:
            return False
        for raw_prepared in self._prepared:
            try:
                reader = _Reader(raw_prepared, "prepared")
                row = reader.fields(_RECORDS["prepared"])
                require(
                    row["deployment"] == self.deployment
                    and 0 < row["issued_at"] <= now_s < row["expires_at"]
                )
            except (TransferError, ValueError):
                return False
        return True

    def publish(self, devices: tuple[Device, ...]) -> bool:
        """Persist non-secret row-bound device metadata atomically (0600) and notify listeners.

        Never calls ``check_current`` or ``sign`` inside ``publish``: devices stay
        inert until ``TransferSignIn`` finishes its post-publish checks.
        """
        if (
            type(devices) is not tuple
            or not devices
            or len(devices) != len(self._routes)
            or len(devices) != len(self._continuation.children)
        ):
            return False
        if not self._prepared_records_unexpired() or self.current() != self._routes:
            return False
        parsed_install = self._parsed_install
        if parsed_install is None:
            try:
                parsed_install = _parse_install(self._continuation.signed_install)
            except (TransferError, ValueError):
                return False
        first_owner = devices[0].owner
        live_row = _lookup_live_native_row(
            self.config_dir,
            self.api_base,
            first_owner.account_id,
            credential_id=first_owner.credential_id,
        )
        if live_row is None:
            return False
        row_id, incarnation = live_row
        with eligibility._grant_lock(self.config_dir):
            if eligibility.is_locally_stopped(self.config_dir):
                return False
            device_revision = eligibility._read_device_revision(self.config_dir)

        entries: list[dict[str, Any]] = []
        for device, route, signed_child in zip(
            devices, self._routes, self._continuation.children, strict=True
        ):
            owner = device.owner.validated()
            c = route.binding
            if (
                owner.credential_id != row_id
                or owner.account_id != c.account
                or owner.tenant_id != c.team
                or owner.endpoint_id != c.bep
                or owner.canonical_base_url != self.api_base
                or device.public_key != signed_child.public_key
            ):
                return False
            entries.append(
                {
                    "owner": {
                        "credential_id": owner.credential_id,
                        "account_id": owner.account_id,
                        "tenant_id": owner.tenant_id,
                        "endpoint_id": owner.endpoint_id,
                        "canonical_base_url": owner.canonical_base_url,
                        "enrollment_generation": owner.enrollment_generation,
                    },
                    "principal": c.principal,
                    "member_inc": route.member_inc,
                    "route_epoch": route.route_epoch,
                    "team_slot": team_slot_for(parsed_install.install_pk, c),
                    "public_key": crypto.b64url_encode(device.public_key),
                    "login_digest": crypto.b64url_encode(device.login_digest),
                    "pending_id": device.pending_id,
                    "activated": crypto.b64url_encode(device.activated),
                }
            )

        payload = {
            "schema": _TRANSFER_DEVICES_SCHEMA,
            "deployment": self.deployment,
            "api_base": self.api_base,
            "credential_id": row_id,
            "login_incarnation": incarnation,
            "account_id": first_owner.account_id,
            "device_revision": device_revision,
            "install_slot": self._backchannel._install_slot,
            "install_pk": crypto.b64url_encode(parsed_install.install_pk),
            "devices": entries,
        }
        live_binding = _LiveBinding(
            credential_id=row_id,
            login_incarnation=incarnation,
            device_revision=device_revision,
            devices=devices,
        )
        try:
            listeners = _write_transfer_devices_file(
                self.config_dir, payload, live_binding=live_binding
            )
        except TransferError:
            return False

        self._published = True
        if self._on_publish is not None:
            listeners.append(self._on_publish)
        for listener in listeners:
            try:
                listener(devices)
            except Exception:  # noqa: BLE001
                logger.debug("Transfer device publish listener failed")
        return True


# -- Fail-closed loader for sessions & Team Bridge connector -----------------


def load_transfer_device(config_dir: Path, owner: OwnerSnapshot) -> Device | None:
    """Reconstruct a verified fail-closed ``Device`` for ``owner``, or ``None``.

    Immediately wipes stale persisted state on logout, account switch,
    incarnation mismatch, local stop/disconnect, missing keys, or corruption.
    """
    if not isinstance(owner, OwnerSnapshot):
        return None
    try:
        owner = owner.validated()
        pin = _check_active_pin(transfer_wire.BRIDGE_PIN)
        require(owner.canonical_base_url == pin.api_base)
    except (TransferError, TeamBridgeTypeError, ValueError):
        return None

    root = _canonical_root(config_dir)

    # Fast-path: check live in-process devices first.
    with _REGISTRY_LOCK:
        live_entry = _LIVE_DEVICES.get(root)
    if live_entry is not None:
        for live in live_entry.devices:
            if live.owner == owner:
                try:
                    live.check_current()
                    return live
                except Exception:  # noqa: BLE001
                    # Evict only our stale in-memory entry; disk validation below
                    # decides whether the persisted file is stale or was replaced
                    # by another process's newer login.
                    with _REGISTRY_LOCK:
                        if _LIVE_DEVICES.get(root) is live_entry:
                            _LIVE_DEVICES.pop(root, None)
                    break

    snapshot = _read_transfer_devices_snapshot(root)
    if snapshot is None:
        return None
    data, raw_bytes = snapshot

    try:
        require(
            set(data)
            == {
                "schema",
                "deployment",
                "api_base",
                "credential_id",
                "login_incarnation",
                "account_id",
                "device_revision",
                "install_slot",
                "install_pk",
                "devices",
            }
        )
        require(data["schema"] == _TRANSFER_DEVICES_SCHEMA)
        require(data["deployment"] == pin.deployment and data["api_base"] == pin.api_base)
        stored_cred_id = data["credential_id"]
        stored_incarnation = data["login_incarnation"]
        stored_account = data["account_id"]
        stored_revision = data["device_revision"]
        install_slot = data["install_slot"]
        require(
            type(stored_cred_id) is int
            and isinstance(stored_incarnation, str)
            and bool(stored_incarnation)
            and isinstance(stored_account, str)
            and bool(stored_account)
            and type(stored_revision) is int
            and stored_revision >= 0
            and install_slot == install_slot_for(pin.deployment)
        )
        install_pk = _decode_fixed_b64url(data["install_pk"], 32)
        crypto.validate_ed25519_public_key(install_pk)
        raw_devices = data["devices"]
        require(isinstance(raw_devices, list) and 0 < len(raw_devices) <= _MAX_CHILDREN)
    except (TransferError, ValueError):
        _wipe_if_same_bytes(root, raw_bytes)
        return None

    # Verify the persisted credential row & incarnation are still live in auth.db.
    live_row = _lookup_live_native_row(
        root,
        pin.api_base,
        stored_account,
        credential_id=stored_cred_id,
        incarnation=stored_incarnation,
    )
    if live_row is None:
        # Logout, account switch, re-login incarnation change, or retired grant.
        _wipe_if_same_binding(
            root,
            stored_cred_id,
            stored_incarnation,
            expected_revision=stored_revision,
        )
        return None

    # Verify local device lifecycle revision & non-stop state.
    with eligibility._grant_lock(root):
        if (
            eligibility.is_locally_stopped(root)
            or eligibility._read_device_revision(root) != stored_revision
        ):
            _wipe_if_same_binding(
                root,
                stored_cred_id,
                stored_incarnation,
                expected_revision=stored_revision,
            )
            return None

    # If the requested owner is for a different credential/account, refuse.
    if owner.credential_id != stored_cred_id or owner.account_id != stored_account:
        # If the requested owner's account is now the active owner on this machine,
        # the stored state for a previous account is stale and should be wiped.
        ok, active = _read_bridge_active_owner(root)
        if not ok or (active is not None and active.account_id != stored_account):
            _wipe_if_same_binding(
                root,
                stored_cred_id,
                stored_incarnation,
                expected_revision=stored_revision,
            )
        return None

    # Locate the matching device record for this exact OwnerSnapshot.
    matched: Mapping[str, Any] | None = None
    for entry in raw_devices:
        if not isinstance(entry, Mapping):
            _wipe_if_same_bytes(
                root,
                raw_bytes,
                binding=(stored_cred_id, stored_incarnation, stored_revision),
            )
            return None
        eo = entry.get("owner")
        if not isinstance(eo, Mapping):
            _wipe_if_same_bytes(
                root,
                raw_bytes,
                binding=(stored_cred_id, stored_incarnation, stored_revision),
            )
            return None
        if (
            eo.get("tenant_id") == owner.tenant_id
            and eo.get("account_id") == owner.account_id
            and eo.get("endpoint_id") == owner.endpoint_id
        ):
            matched = entry
            break

    if matched is None:
        return None

    try:
        require(
            set(matched)
            == {
                "owner",
                "principal",
                "member_inc",
                "route_epoch",
                "team_slot",
                "public_key",
                "login_digest",
                "pending_id",
                "activated",
            }
        )
        eo = matched["owner"]
        require(
            isinstance(eo, Mapping)
            and set(eo)
            == {
                "credential_id",
                "account_id",
                "tenant_id",
                "endpoint_id",
                "canonical_base_url",
                "enrollment_generation",
            }
        )
        entry_owner = OwnerSnapshot(
            credential_id=eo["credential_id"],
            account_id=eo["account_id"],
            tenant_id=eo["tenant_id"],
            endpoint_id=eo["endpoint_id"],
            canonical_base_url=eo["canonical_base_url"],
            enrollment_generation=eo["enrollment_generation"],
        ).validated()
        if entry_owner != owner:
            # Generation mismatch (e.g. re-enrollment) or endpoint drift -> fail closed.
            ok, active = _read_bridge_active_owner(root)
            if (
                ok
                and active is not None
                and active == owner
                and active.enrollment_generation != entry_owner.enrollment_generation
            ):
                _wipe_if_same_binding(
                    root,
                    stored_cred_id,
                    stored_incarnation,
                    expected_revision=stored_revision,
                )
            return None

        principal = matched["principal"]
        member_inc = _parse_positive_epoch(matched["member_inc"])
        route_epoch = _parse_positive_epoch(matched["route_epoch"])
        pending_id = matched["pending_id"]
        require(type(principal) is str and type(pending_id) is str)
        binding = ProtectedChild(
            team=owner.tenant_id,
            principal=principal,
            account=owner.account_id,
            bep=owner.endpoint_id,
        )
        require(binding.valid_for(owner.account_id))
        expected_slot = team_slot_for(install_pk, binding)
        require(matched["team_slot"] == expected_slot)
        public_key = _decode_fixed_b64url(matched["public_key"], 32)
        crypto.validate_ed25519_public_key(public_key)
        login_digest = _decode_fixed_b64url(matched["login_digest"], 32)
        activated_raw = crypto.b64url_decode_strict(matched["activated"])
        _validate_activated_structure(
            activated_raw,
            deployment=pin.deployment,
            login_digest=login_digest,
            pending_id=pending_id,
            team=owner.tenant_id,
            principal=principal,
            account=owner.account_id,
            bep=owner.endpoint_id,
            pk=public_key,
            member_inc=member_inc,
            route_epoch=route_epoch,
        )
    except (TransferError, TeamBridgeTypeError, ValueError):
        _wipe_if_same_bytes(
            root,
            raw_bytes,
            binding=(stored_cred_id, stored_incarnation, stored_revision),
        )
        return None

    team_key = _TeamKey(
        base=root,
        revision=stored_revision,
        install_slot=install_slot,
        install_pk=install_pk,
        slot=expected_slot,
        pk=public_key,
    )

    def _verify_live_binding() -> None:
        _check_active_pin(pin)
        row = _lookup_live_native_row(
            root,
            pin.api_base,
            stored_account,
            credential_id=stored_cred_id,
            incarnation=stored_incarnation,
        )
        if row is None:
            _wipe_if_same_binding(
                root,
                stored_cred_id,
                stored_incarnation,
                expected_revision=stored_revision,
            )
            raise TransferError("invalid_transfer")
        ok, active = _read_bridge_active_owner(root)
        if not ok:
            raise TransferError("invalid_transfer")
        if active is not None and active.tenant_id == owner.tenant_id and active != owner:
            _wipe_if_same_binding(
                root,
                stored_cred_id,
                stored_incarnation,
                expected_revision=stored_revision,
            )
            raise TransferError("invalid_transfer")

    def check_current() -> None:
        _verify_live_binding()
        try:
            team_key.check_and_sign(None)
        except TransferError:
            _wipe_if_same_binding(
                root,
                stored_cred_id,
                stored_incarnation,
                expected_revision=stored_revision,
            )
            raise

    def sign(message: bytes) -> bytes:
        # Never turn a persisted device into a reusable login/activation signer.
        require(
            type(message) is bytes
            and any(
                message == domain("sign/" + kind) + wire.y(message[-32:])
                for kind in ("ask", "proof")
            )
        )
        return checked(message)

    def checked(message: bytes) -> bytes:
        _verify_live_binding()
        signature = team_key.check_and_sign(message)
        _verify_live_binding()
        with eligibility._grant_lock(root):
            team_key.check_lifecycle_locked()
        return signature

    try:
        check_current()
    except TransferError:
        _wipe_if_same_binding(
            root,
            stored_cred_id,
            stored_incarnation,
            expected_revision=stored_revision,
        )
        return None

    return Device(
        owner=owner,
        activated=activated_raw,
        login_digest=login_digest,
        pending_id=pending_id,
        public_key=public_key,
        check_current=check_current,
        sign=sign,
        witness=Witness(checked),
    )


# -- Host builders for OAuth login and Team Bridge connector -----------------


def build_transfer_signin(
    config_dir: Path,
    *,
    http_client: httpx.AsyncClient | None = None,
    console_base: str = DEFAULT_CONSOLE_BASE_URL,
    on_publish: Callable[[tuple[Device, ...]], None] | None = None,
) -> TransferSignIn | None:
    """Build a ``TransferSignIn`` backed by ``HttpTransferBackchannel``, or ``None`` if unpinned."""
    pin = transfer_wire.BRIDGE_PIN
    if pin is None or not trust.RELEASE_ROOT_PKS:
        return None
    if not (pin.not_before <= time.time() < pin.valid_until):
        return None
    root = _canonical_root(config_dir)
    backchannel = HttpTransferBackchannel(
        root,
        deployment=pin.deployment,
        api_base=pin.api_base,
        console_base=console_base,
        http_client=http_client,
        on_publish=on_publish,
    )
    return TransferSignIn(root, pin.deployment, backchannel)


def build_transfer_host(
    config_dir: Path,
    owner: OwnerSnapshot,
    designation: str | None,
    *,
    device: Device | None = None,
) -> TransferHost | None:
    """Construct a live ``TransferHost`` for the connector when a verified ``Device`` exists."""
    if not isinstance(owner, OwnerSnapshot) or not designation:
        return None
    if device is None:
        if not has_transfer_state(config_dir):
            return None
        device = load_transfer_device(config_dir, owner)
        if device is None:
            return None
    from local_operator.secrets.session import register_variable_store_session
    from local_operator.variables import VariableStore
    from local_operator.vault_agent.transfer_receiver import TransferHost

    root = _canonical_root(config_dir)
    try:
        variables = VariableStore(env={})
        registration = register_variable_store_session(
            SimpleNamespace(variables=variables),
            session_id=designation,
            base=root,
        )
    except Exception:  # noqa: BLE001
        return None
    if registration is None:
        return None
    return TransferHost(device, registration)


class ManagedTransferHost:
    """Per-loop holder for an auto-built connector ``TransferHost`` with clean teardown."""

    def __init__(
        self,
        config_dir: Path,
        owner: OwnerSnapshot,
        *,
        broker_retry_cooldown_s: float = 15.0,
    ) -> None:
        self._config_dir = _canonical_root(config_dir)
        self._owner = owner
        self._host: TransferHost | None = None
        self._lock = threading.Lock()
        self._broker_retry_cooldown_s = max(0.0, broker_retry_cooldown_s)
        self._broker_retry_key: tuple[str, bytes] | None = None
        self._broker_retry_until: float = 0.0

    def _close_locked(self) -> None:
        if self._host is not None:
            with contextlib.suppress(Exception):
                self._host.registration.close()
            self._host = None
        self._broker_retry_key = None
        self._broker_retry_until = 0.0

    def current(self) -> TransferHost | None:
        with self._lock:
            if not isinstance(self._owner, OwnerSnapshot):
                return None
            if not has_transfer_state(self._config_dir):
                self._close_locked()
                return None
            from local_operator.team_bridge.store import Store, StoreRefused

            try:
                designation = Store(self._config_dir).designated_session_for_readonly(self._owner)
            except (StoreRefused, sqlite3.Error):
                self._close_locked()
                return None
            if not designation:
                self._close_locked()
                return None
            if self._host is not None:
                try:
                    if (
                        self._host.device.owner == self._owner
                        and self._host.registration._session_id == designation
                        and self._host.registration._inbox_snapshot(self._config_dir) is not None
                    ):
                        self._host.device.check_current()
                        return self._host
                except Exception:  # noqa: BLE001
                    pass
                self._close_locked()
            device = load_transfer_device(self._config_dir, self._owner)
            if device is None:
                self._broker_retry_key = None
                self._broker_retry_until = 0.0
                return None
            retry_key = (designation, device.login_digest)
            now = time.monotonic()
            if (
                self._broker_retry_cooldown_s > 0.0
                and self._broker_retry_key == retry_key
                and now < self._broker_retry_until
            ):
                return None
            self._host = build_transfer_host(
                self._config_dir,
                self._owner,
                designation,
                device=device,
            )
            if self._host is None:
                from local_operator.secrets.keys import store_path

                # Only cool down when a secret store exists and ensure_broker/registration
                # failed, avoiding tight broker-spawn retry loops while still retrying
                # immediately if the session designation or device key changes.
                if store_path(self._config_dir).is_file() and self._broker_retry_cooldown_s > 0.0:
                    self._broker_retry_key = retry_key
                    self._broker_retry_until = now + self._broker_retry_cooldown_s
            else:
                self._broker_retry_key = None
                self._broker_retry_until = 0.0
            return self._host

    def close(self) -> None:
        with self._lock:
            self._close_locked()
