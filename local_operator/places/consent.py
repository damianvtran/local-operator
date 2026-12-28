"""Per-device location consent receipts (v2) and Settings mirror bridge.

Storage: ``<config_dir>/consents/location.json`` (mode 0600, atomic replace +
``fcntl.flock`` read-modify-write across daemon/runtime processes).

Privacy invariants:
- NEVER stores latitude, longitude, coordinates, accuracy or timestamps of a
  location fix. Strict key/type validation rejects unknown or coordinate keys.
- ``consent_epoch`` increments on grant, revoke, ``block_all`` and Settings
  ``privacy.location_*`` mirror changes so every process and broker observes
  invalidation promptly via mtime + epoch polling.
- A ``deny`` on the Layer-1 card records ``last_denied_at`` /
  ``last_denied_turn_seq`` (5-minute cooldown + same-user-turn suppression) and
  NEVER writes ``privacy.location_access == "deny"``. Only explicit Settings
  ``block_all`` (or user choosing ``deny`` in Settings) sets hard block.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any, Iterator, TypeGuard

from local_operator.atomic_files import atomic_write_text, set_descriptor_mode
from local_operator.wakes.lock import WakeWriteLock

#: Layer-1 ``person_only`` card body. Statement opening (never a second ``?`` —
#: the card header already asks the question) and ``- `` bullets without model
#: imperatives. Changing these bytes changes ``notice_sha256`` so old receipts
#: re-prompt on the new terms rather than silently inheriting stale consent.
LOCATION_CONSENT_NOTICE_V1 = (
    "Local Operator uses your current location to answer your request "
    "(nearby places or routes from where you are).\n\n"
    "- What is collected: precise latitude and longitude, horizontal accuracy "
    "(meters), and fix timestamp.\n"
    "- How it is used with other data providers: your coordinates (and your search "
    "text) are sent through Radient to Google Maps Platform to find places, "
    "addresses, and routes. Google processes requests under the Google Privacy "
    "Policy (https://policies.google.com/privacy) and Google Maps terms "
    "(https://maps.google.com/help/terms_maps/).\n"
    "- Storage and model privacy: coordinates stay in memory for this session only "
    "and are not saved to chat history or memory; the model receives place IDs and "
    "opaque handles, never your raw GPS coordinates. Nothing is captured before "
    "you tap Allow.\n"
    "- Remembered per device: choosing Allow remembers this device (this Mac, or "
    "this phone install) until you revoke it, so later requests on it skip this "
    "card. System location permission (macOS/iOS/Android) may still apply.\n"
    "- If you choose Deny: only this request is declined. Asking pauses on this "
    "device for up to 5 minutes and within the same turn; a later request can ask "
    'again. Location access "Deny" in Settings turns location off until you '
    "change it.\n"
    "- Optional approximate network area: a separate opt-in setting estimates a "
    "city-level area from this computer's network IP address via Radient's network "
    "geolocation service (not your phone's IP, and on cellular or VPN it may differ "
    "from where you are).\n"
    "- Revoke or change anytime: `lop permissions location revoke` "
    "(`--all` or `--block-all` for wider revokes), desktop Settings > Privacy > "
    "Location privacy, or mobile Settings > Location. Approximate network area is "
    "controlled by `lop permissions location network-approx on|off` or those "
    "Settings toggles."
)

LOCATION_ACCESS_VALUES = ("ask", "allow", "deny")
LOCATION_PRECISION_VALUES = ("coarse", "balanced", "precise")
SCOPE_DEVICE_GPS = "device_gps"
SCOPE_NETWORK_APPROX = "network_approx"
VALID_SCOPES = frozenset({SCOPE_DEVICE_GPS, SCOPE_NETWORK_APPROX})

DEFAULT_LOCATION_ACCESS = "ask"
DEFAULT_LOCATION_PRECISION = "balanced"
DEFAULT_LOCATION_IP_FALLBACK = False

LOCATION_CONSENT_RETRY_COOLDOWN_S = 300.0

_ENTRY_ALLOWED_KEYS = frozenset(
    {
        "notice_sha256",
        "scopes",
        "granted_at",
        "granted_surface",
        "device_label",
        "consent_ref",
        "revoked_at",
        "last_denied_at",
        "last_denied_turn_seq",
        "revocation_instructions",
    }
)

_MIRROR_TLS = threading.local()


def notice_sha256() -> str:
    return hashlib.sha256(LOCATION_CONSENT_NOTICE_V1.encode("utf-8")).hexdigest()


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _num_or_none(val: Any) -> bool:
    return val is None or (isinstance(val, (int, float)) and not isinstance(val, bool))


def _valid_entry(entry: Any) -> TypeGuard[dict[str, Any]]:
    if not isinstance(entry, dict) or set(entry.keys()) - _ENTRY_ALLOWED_KEYS:
        return False
    if not _is_hex64(entry.get("notice_sha256")):
        return False
    scopes = entry.get("scopes")
    if not isinstance(scopes, list) or any(s not in VALID_SCOPES for s in scopes):
        return False
    for k in ("granted_at", "revoked_at", "last_denied_at"):
        if k in entry and not _num_or_none(entry[k]):
            return False
    if "last_denied_turn_seq" in entry:
        ts = entry["last_denied_turn_seq"]
        if ts is not None and (not isinstance(ts, int) or isinstance(ts, bool)):
            return False
    for k in ("granted_surface", "device_label", "revocation_instructions"):
        if k in entry and not isinstance(entry[k], str):
            return False
    if (
        "consent_ref" in entry
        and entry["consent_ref"] is not None
        and not isinstance(entry["consent_ref"], str)
    ):
        return False
    return True


def _set_path_mode(path: Path, mode: int) -> None:
    """Set POSIX permission bits via an fd (never bare ``os.chmod`` on Windows)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        set_descriptor_mode(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def local_host_device_id(config_dir: Path | str | None = None) -> str:
    """Stable 32-hex device id for THIS machine's local desktop/TUI surface."""
    del config_dir  # host identity does not depend on config root
    try:
        node = platform.node() or "localhost"
    except Exception:  # noqa: BLE001
        node = "localhost"
    uid = 0
    if os.name == "posix":
        uid = os.getuid()
    seed = f"lop-location-host:{node}:{uid}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]


def consent_dir(config_dir: Path | str) -> Path:
    return Path(config_dir) / "consents"


def receipt_path(config_dir: Path | str) -> Path:
    return consent_dir(config_dir) / "location.json"


def _lock_path(config_dir: Path | str) -> Path:
    return consent_dir(config_dir) / ".location.lock"


def default_receipts() -> dict[str, Any]:
    return {"version": 2, "consent_epoch": 0, "devices": {}}


def _empty_entry() -> dict[str, Any]:
    return {
        "notice_sha256": notice_sha256(),
        "scopes": [],
        "granted_at": None,
        "granted_surface": "",
        "device_label": "",
        "consent_ref": None,
        "revoked_at": None,
        "last_denied_at": None,
        "last_denied_turn_seq": None,
        "revocation_instructions": (
            "Settings -> Location privacy -> Location access: Deny (mobile Settings > Location), "
            "or `lop permissions location revoke`"
        ),
    }


def _normalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    out = _empty_entry()
    for k, v in entry.items():
        if k in _ENTRY_ALLOWED_KEYS:
            out[k] = v
    out["scopes"] = sorted(set(out["scopes"]))
    return out


def _from_disk_payload(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return default_receipts()
    version = raw.get("version")
    epoch = raw.get("consent_epoch", 0)
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        epoch = 0
    if version == 2:
        devices_raw = raw.get("devices")
        if not isinstance(devices_raw, dict):
            return default_receipts()
        devices: dict[str, dict[str, Any]] = {}
        for dev_id, entry in devices_raw.items():
            if isinstance(dev_id, str) and dev_id and _valid_entry(entry):
                devices[dev_id] = _normalize_entry(entry)
        return {"version": 2, "consent_epoch": epoch, "devices": devices}
    if version == 1:
        # Legacy single-device receipt -> local host device entry (in memory).
        entry = _empty_entry()
        if _is_hex64(raw.get("notice_sha256")):
            entry["notice_sha256"] = raw["notice_sha256"]
        scopes = raw.get("scopes")
        if isinstance(scopes, list):
            entry["scopes"] = sorted({s for s in scopes if s in VALID_SCOPES})
        elif raw.get("granted") is True:
            entry["scopes"] = [SCOPE_DEVICE_GPS]
        if _num_or_none(raw.get("granted_at")):
            entry["granted_at"] = raw.get("granted_at")
        entry["granted_surface"] = str(raw.get("granted_surface") or raw.get("surface") or "tui")
        if raw.get("revoked_at") is not None and _num_or_none(raw.get("revoked_at")):
            entry["revoked_at"] = raw.get("revoked_at")
        devices_v1: dict[str, dict[str, Any]] = {local_host_device_id(): entry}
        return {"version": 2, "consent_epoch": epoch, "devices": devices_v1}
    return default_receipts()


def load_receipts(config_dir: Path | str) -> dict[str, Any]:
    path = receipt_path(config_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_receipts()
    return _from_disk_payload(raw)


@contextlib.contextmanager
def _locked_store(config_dir: Path | str, *, force_bump: bool = False) -> Iterator[dict[str, Any]]:
    cd = Path(config_dir)
    cdir = consent_dir(cd)
    cdir.mkdir(parents=True, exist_ok=True)
    _set_path_mode(cdir, 0o700)
    # Cross-platform flock/msvcrt lock (lazy fcntl inside wakes.lock): serve and
    # daemon import on Windows without ModuleNotFoundError.
    lock = WakeWriteLock(
        cdir,
        timeout_s=15.0,
        name=".location.lock",
        busy_sentence="Location consent store is busy; try again in a moment.",
    )
    with lock:
        store = load_receipts(cd)
        orig_snapshot = json.dumps(store, sort_keys=True)
        yield store
        if force_bump or json.dumps(store, sort_keys=True) != orig_snapshot:
            store["version"] = 2
            store["consent_epoch"] = int(store.get("consent_epoch") or 0) + 1
            _atomic_write_json(receipt_path(cd), store)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text, mode=0o600, fsync=True)


def receipt_signature(config_dir) -> tuple[int, int, int]:
    """``(st_mtime_ns, size, consent_epoch)`` for cross-process polling."""
    try:
        data = json.loads(receipt_path(config_dir).read_text(encoding="utf-8"))
        epoch = int(data.get("consent_epoch", 0)) if isinstance(data, dict) else 0
    except (OSError, ValueError, TypeError):
        return (0, 0, 0)
    try:
        st = receipt_path(config_dir).stat()
        return (int(st.st_mtime_ns), int(st.st_size), epoch)
    except OSError:
        return (0, 0, epoch)


# -- Settings read & mirror ----------------------------------------------------


def _read_location_registry_value(config_dir, key: str, default: Any) -> Any:
    """Read one `privacy.location_*` setting via the canonical registry reader.

    `ConfigManager` has no `.get(key, default)` — the nested `values.privacy.*`
    mapping lives under `Setting.path`, which `settings_io.read_setting` resolves.
    """
    try:
        from local_operator import settings_io
        from local_operator.config import ConfigManager

        setting = settings_io.resolve_key(key)
        if setting is None:
            return default
        return settings_io.read_setting(ConfigManager(Path(config_dir)), setting)
    except Exception:  # noqa: BLE001 — unreadable config falls back to fail-closed default
        return default


def read_location_access_setting(config_dir) -> str:
    val = _read_location_registry_value(
        config_dir, "privacy.location_access", DEFAULT_LOCATION_ACCESS
    )
    return val if val in LOCATION_ACCESS_VALUES else DEFAULT_LOCATION_ACCESS


def set_location_access_setting(config_dir, value: str) -> None:
    """Write ``privacy.location_access`` ('ask' | 'allow' | 'deny') and bump epoch.

    Never grants any device receipt by itself: 'ask' allows future Layer-1
    person_only prompts to ask, 'deny' blocks all location access. Callers lifting
    a hard block pass 'ask', never 'allow'.
    """
    if value not in LOCATION_ACCESS_VALUES:
        raise ValueError(f"location access must be one of {LOCATION_ACCESS_VALUES}")
    _write_setting_value(config_dir, "privacy.location_access", value)
    with _locked_store(config_dir, force_bump=True):
        pass


def read_location_precision_setting(config_dir) -> str:
    val = _read_location_registry_value(
        config_dir, "privacy.location_precision", DEFAULT_LOCATION_PRECISION
    )
    return val if val in LOCATION_PRECISION_VALUES else DEFAULT_LOCATION_PRECISION


def read_location_ip_fallback_setting(config_dir) -> bool:
    val = _read_location_registry_value(
        config_dir, "privacy.location_ip_fallback", DEFAULT_LOCATION_IP_FALLBACK
    )
    return val if isinstance(val, bool) else DEFAULT_LOCATION_IP_FALLBACK


def _mirror_active() -> bool:
    return bool(getattr(_MIRROR_TLS, "active", False))


@contextlib.contextmanager
def _mirror_guard() -> Iterator[None]:
    prev = _mirror_active()
    _MIRROR_TLS.active = True
    try:
        yield
    finally:
        _MIRROR_TLS.active = prev


def _write_setting_value(config_dir, key: str, value: Any) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager

    setting = settings_io.resolve_key(key)
    if setting is None:
        return
    with _mirror_guard():
        settings_io.write_setting(ConfigManager(Path(config_dir)), setting, value)


def network_approx_enabled_from_receipts(store: dict[str, Any]) -> bool:
    return any(
        isinstance(e, dict)
        and e.get("revoked_at") is None
        and SCOPE_NETWORK_APPROX in (e.get("scopes") or [])
        for e in (store.get("devices") or {}).values()
    )


def on_location_setting_written(config_dir, key: str, value: Any) -> None:
    """Called by ``settings_io.write_setting`` AFTER writing ``privacy.location_*``.

    Guarded so mirror writes made BY consent helpers do not re-enter here.
    Never un-revokes device receipts on ``deny -> ask``/``allow``.
    """
    if _mirror_active():
        return
    cd = Path(config_dir)
    if key == "privacy.location_access":
        if value == "deny":
            with _locked_store(cd, force_bump=True) as store:
                now = time.time()
                for entry in store["devices"].values():
                    entry["revoked_at"] = now
                    entry["scopes"] = []
        else:
            with _locked_store(cd, force_bump=True):
                pass
    elif key == "privacy.location_precision":
        with _locked_store(cd, force_bump=True):
            pass
    elif key == "privacy.location_ip_fallback":
        if value is False:
            with _locked_store(cd, force_bump=True) as store:
                for entry in store["devices"].values():
                    if SCOPE_NETWORK_APPROX in entry["scopes"]:
                        entry["scopes"] = [s for s in entry["scopes"] if s != SCOPE_NETWORK_APPROX]


def effective_grant(config_dir, device_id: str, *, scope: str = SCOPE_DEVICE_GPS) -> bool:
    """True iff non-denied setting + live receipt for ``device_id`` with ``scope``."""
    if not isinstance(device_id, str) or not device_id:
        return False
    if scope not in VALID_SCOPES:
        return False
    if read_location_access_setting(config_dir) == "deny":
        return False
    store = load_receipts(config_dir)
    entry = (store.get("devices") or {}).get(device_id)
    if not _valid_entry(entry):
        return False
    if entry.get("revoked_at") is not None:
        return False
    if entry.get("notice_sha256") != notice_sha256():
        return False
    return scope in (entry.get("scopes") or [])


def bump_consent_epoch(config_dir) -> int:
    """Force-increment top-level ``consent_epoch`` and return the new value."""
    with _locked_store(config_dir, force_bump=True) as store:
        return int(store.get("consent_epoch") or 0)


def record_grant(
    config_dir,
    device_id: str,
    *,
    scopes: tuple[str, ...] | list[str] = (SCOPE_DEVICE_GPS,),
    surface: str = "tui",
    device_label: str = "",
    consent_ref: str | None = None,
) -> dict[str, Any]:
    clean_scopes = sorted({s for s in scopes if s in VALID_SCOPES})
    if not clean_scopes:
        clean_scopes = [SCOPE_DEVICE_GPS]
    with _locked_store(config_dir) as store:
        prev_raw = (store["devices"] or {}).get(device_id)
        prev: dict[str, Any] = prev_raw if isinstance(prev_raw, dict) else {}
        entry = _empty_entry()
        if _valid_entry(prev) and prev.get("revoked_at") is None:
            clean_scopes = sorted(set(clean_scopes) | set(prev.get("scopes") or []))
        entry["scopes"] = clean_scopes
        entry["granted_at"] = time.time()
        entry["granted_surface"] = surface
        entry["device_label"] = device_label or (prev or {}).get("device_label") or ""
        entry["consent_ref"] = consent_ref
        entry["revoked_at"] = None
        entry["last_denied_at"] = None
        entry["last_denied_turn_seq"] = None
        store["devices"][device_id] = entry
    return entry


def record_denial(
    config_dir,
    device_id: str,
    *,
    turn_seq: int | None = None,
    surface: str = "",
    device_label: str = "",
) -> dict[str, Any]:
    """Record soft denial cooldown on ONE device (never sets hard ``deny``)."""
    with _locked_store(config_dir) as store:
        prev = store["devices"].get(device_id)
        entry = _normalize_entry(prev) if _valid_entry(prev) else _empty_entry()
        if entry["revoked_at"] is None and not entry["scopes"]:
            # Pending ungranted entry stays ungranted.
            entry["scopes"] = []
        entry["notice_sha256"] = notice_sha256()
        entry["last_denied_at"] = time.time()
        if isinstance(turn_seq, int) and not isinstance(turn_seq, bool):
            entry["last_denied_turn_seq"] = turn_seq
        if surface:
            entry["granted_surface"] = surface
        if device_label:
            entry["device_label"] = device_label
        store["devices"][device_id] = entry
    return entry


def denial_suppression(
    config_dir,
    device_id: str,
    *,
    turn_seq: int | None = None,
    now: float | None = None,
    cooldown_s: float = LOCATION_CONSENT_RETRY_COOLDOWN_S,
) -> tuple[bool, int]:
    """``(suppressed, cooldown_remaining_s)`` for repeat Layer-1 denial.

    Suppressed when (a) same or earlier user turn than ``last_denied_turn_seq``
    OR (b) inside the 5-minute cooldown window. Never opens a card while True.
    """
    store = load_receipts(config_dir)
    entry_raw = (store.get("devices") or {}).get(device_id)
    entry: dict[str, Any] = entry_raw if isinstance(entry_raw, dict) else {}
    if not _valid_entry(entry):
        return (False, 0)
    now_ts = time.time() if now is None else float(now)
    denied_at = entry.get("last_denied_at")
    last_seq = entry.get("last_denied_turn_seq")
    remaining = 0.0
    in_cooldown = False
    if isinstance(denied_at, (int, float)) and not isinstance(denied_at, bool):
        remaining = (float(denied_at) + float(cooldown_s)) - now_ts
        in_cooldown = remaining > 0
    same_turn = (
        isinstance(last_seq, int)
        and not isinstance(last_seq, bool)
        and isinstance(turn_seq, int)
        and not isinstance(turn_seq, bool)
        and turn_seq <= last_seq
    )
    suppressed = bool(in_cooldown or same_turn)
    cooldown_int = int(math.ceil(max(0.0, remaining))) if suppressed else 0
    return (suppressed, cooldown_int)


def _sync_ip_fallback_mirror(config_dir, store: dict[str, Any]) -> None:
    want = network_approx_enabled_from_receipts(store)
    current = read_location_ip_fallback_setting(config_dir)
    if want != current:
        _write_setting_value(config_dir, "privacy.location_ip_fallback", want)


def revoke_device(config_dir, device_id: str) -> dict[str, Any]:
    """Revoke one device: receipts revoked, epoch bumped, setting stays non-deny."""
    with _locked_store(config_dir) as store:
        entry = store["devices"].get(device_id)
        if _valid_entry(entry):
            entry["revoked_at"] = time.time()
            entry["scopes"] = []
            entry["last_denied_at"] = None
            entry["last_denied_turn_seq"] = None
        else:
            entry = _empty_entry()
            entry["revoked_at"] = time.time()
            entry["scopes"] = []
            store["devices"][device_id] = entry
        _sync_ip_fallback_mirror(config_dir, store)
    # Per-device revoke never clobbers another device's explicit global "allow"
    # mirror and never sets hard "deny" (block_all does that).
    return load_receipts(config_dir)


def revoke_all(config_dir, *, block_all: bool = False) -> dict[str, Any]:
    now = time.time()
    with _locked_store(config_dir) as store:
        for entry in store["devices"].values():
            entry["revoked_at"] = now
            entry["scopes"] = []
            if not block_all:
                entry["last_denied_at"] = None
                entry["last_denied_turn_seq"] = None
        _sync_ip_fallback_mirror(config_dir, store)
    if block_all:
        _write_setting_value(config_dir, "privacy.location_access", "deny")
    return load_receipts(config_dir)


def set_device_gps_grant(
    config_dir,
    device_id: str,
    enabled: bool,
    *,
    surface: str = "settings",
    device_label: str = "",
) -> dict[str, Any]:
    """Authenticated Settings/daemon ``device_gps`` toggle bridge."""
    if enabled:
        record_grant(
            config_dir,
            device_id,
            scopes=(SCOPE_DEVICE_GPS,),
            surface=surface,
            device_label=device_label,
            consent_ref="settings-grant",
        )
        # Explicit user Settings route writing a real receipt MAY set "allow".
        _write_setting_value(config_dir, "privacy.location_access", "allow")
    else:
        with _locked_store(config_dir) as store:
            entry = store["devices"].get(device_id)
            if _valid_entry(entry):
                scopes = [s for s in entry["scopes"] if s != SCOPE_DEVICE_GPS]
                entry["scopes"] = scopes
                if not scopes:
                    entry["revoked_at"] = time.time()
            entry["last_denied_at"] = None
            entry["last_denied_turn_seq"] = None
        if read_location_access_setting(config_dir) != "deny":
            _write_setting_value(config_dir, "privacy.location_access", "ask")
    return load_receipts(config_dir)


def set_network_approx_scope(
    config_dir,
    device_id: str,
    enabled: bool,
    *,
    surface: str = "phone",
    device_label: str = "",
) -> dict[str, Any]:
    with _locked_store(config_dir) as store:
        entry = store["devices"].get(device_id)
        entry_ok = _valid_entry(entry)
        if enabled:
            entry = _normalize_entry(entry) if entry_ok else _empty_entry()
            if not entry_ok or entry.get("revoked_at") is not None:
                entry["revoked_at"] = None
                entry["granted_at"] = time.time()
                if not entry["scopes"]:
                    entry["scopes"] = [SCOPE_NETWORK_APPROX]
            if SCOPE_NETWORK_APPROX not in entry["scopes"]:
                entry["scopes"] = sorted(set(entry["scopes"]) | {SCOPE_NETWORK_APPROX})
            entry["notice_sha256"] = notice_sha256()
            entry["granted_surface"] = entry.get("granted_surface") or surface
            if device_label:
                entry["device_label"] = device_label
            store["devices"][device_id] = entry
        elif entry_ok:
            entry["scopes"] = [s for s in entry["scopes"] if s != SCOPE_NETWORK_APPROX]
        _sync_ip_fallback_mirror(config_dir, store)
    return load_receipts(config_dir)


def set_precision(config_dir, value: str) -> None:
    if value not in LOCATION_PRECISION_VALUES:
        raise ValueError(f"precision must be one of {', '.join(LOCATION_PRECISION_VALUES)}")
    _write_setting_value(config_dir, "privacy.location_precision", value)
    with _locked_store(config_dir, force_bump=True):
        pass


def redacted_summary(config_dir, *, this_device_id: str | None = None) -> dict[str, Any]:
    """Redacted receipt summary for HTTP endpoints. NEVER includes coordinates,
    ``notice_sha256`` or internal fields that expose private key material."""
    store = load_receipts(config_dir)
    access = read_location_access_setting(config_dir)
    precision = read_location_precision_setting(config_dir)
    ip_fb = read_location_ip_fallback_setting(config_dir)
    net_on = network_approx_enabled_from_receipts(store)
    devices: list[dict[str, Any]] = []
    for dev_id, entry in sorted((store.get("devices") or {}).items()):
        if not _valid_entry(entry):
            continue
        revoked_at = entry.get("revoked_at")
        devices.append(
            {
                "device_id": dev_id,
                "device_label": (
                    entry.get("device_label")
                    or ("Web browser" if str(dev_id).startswith("web:") else "")
                ),
                "granted_surface": (
                    entry.get("granted_surface")
                    or ("web" if str(dev_id).startswith("web:") else "")
                ),
                "granted_at": entry.get("granted_at"),
                "scopes": list(entry.get("scopes") or []),
                "revoked": revoked_at is not None,
                "revoked_at": revoked_at,
                "last_denied_at": entry.get("last_denied_at"),
            }
        )
    out: dict[str, Any] = {
        "version": 2,
        "consent_epoch": int(store.get("consent_epoch") or 0),
        "privacy_location_access": access,
        "privacy_location_precision": precision,
        "privacy_location_ip_fallback": ip_fb,
        # Tolerant aliases read by UI/daemon/mobile clients (P5 §14.5, P4).
        "location_access_setting": access,
        "location_precision": precision,
        "network_approx_enabled": net_on,
        "network_approx": net_on,
        "devices": devices,
    }
    if this_device_id is not None:
        out["this_device_id"] = this_device_id
    return out


def grant_local_device_tty(
    config_dir: Path | str,
    *,
    surface: str = "cli",
) -> dict[str, Any]:
    """Write local-host ``device_gps`` receipt for an interactive TTY ``YES`` only.

    SECURITY: callers MUST verify an interactive terminal and read an explicit
    operator ``YES`` before calling this. Never call from HTTP/socket handlers or
    non-interactive flags. Lifts global ``deny`` to ``ask`` so this receipt works.
    """
    host_id = local_host_device_id(config_dir)
    entry = record_grant(
        config_dir,
        host_id,
        scopes=(SCOPE_DEVICE_GPS,),
        surface=surface,
        device_label="This Mac",
        consent_ref=f"{surface}-tty-yes",
    )
    if read_location_access_setting(config_dir) == "deny":
        _write_setting_value(config_dir, "privacy.location_access", "ask")
    return entry


def set_local_network_approx_confirmed(
    config_dir: Path | str,
    enabled: bool,
    *,
    surface: str = "cli",
) -> dict[str, Any]:
    """Local-host ``network_approx`` scope toggle (``on`` requires TTY confirm upstream)."""
    store = set_network_approx_scope(
        config_dir,
        local_host_device_id(config_dir),
        bool(enabled),
        surface=surface,
        device_label="This Mac",
    )
    if not enabled:
        # Clear global mirror when no other live receipt holds network_approx.
        if not network_approx_enabled_from_receipts(load_receipts(config_dir)):
            _write_setting_value(config_dir, "privacy.location_ip_fallback", False)
    else:
        _write_setting_value(config_dir, "privacy.location_ip_fallback", True)
    return store


def denial_cooldown_remaining(
    config_dir,
    device_id: str,
    *,
    now: float | None = None,
    turn_seq: int | None = None,
    cooldown_s: float = LOCATION_CONSENT_RETRY_COOLDOWN_S,
) -> tuple[bool, float]:
    sup, cd = denial_suppression(
        config_dir, device_id, turn_seq=turn_seq, now=now, cooldown_s=cooldown_s
    )
    return sup, float(cd)
