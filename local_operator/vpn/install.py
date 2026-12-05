"""User-level service lifecycle for the opt-in VPN keep-alive supervisor.

Mirrors ``local_operator/team_bridge/connector/install.py`` and
``local_operator/tunnels/install.py``:
- macOS: LaunchAgent ``com.local-operator.vpn`` in ``~/Library/LaunchAgents``
  with ``KeepAlive: {SuccessfulExit: False}`` and ``procname.launchd_job``
  (so macOS Background Task Management attributes the unit to Radient Inc.).
- Linux: ``systemd --user`` unit ``local-operator-vpn.service`` with
  ``Restart=on-failure``.
- Single idempotent, never-raising entry point :func:`sync_vpn_service`:
  installs/reloads when ``vpn.enabled`` is ``True`` and ``vpn.profiles`` is
  non-empty (reviving a registered-but-stopped job via ``kickstart``); cleanly
  retires/removes the unit when disabled — WITHOUT ever dropping active human
  VPN connections.
- ``refresh_plist_if_stale`` acquires the reconciliation lock and checks live
  desired state from ``config.yml`` so an upgrade NEVER repairs or reloads a
  disabled VPN unit (M3).
- Ownership and addressability guards (``launchd.shared_label_refusal``,
  ``launchd.is_own_plist``, ``supervisors.systemd_unit_is_addressable``) ensure
  isolated or tmpdir test runs NEVER touch the real user's LaunchAgents or
  systemd user manager.
"""

from __future__ import annotations

import logging
import os
import plistlib
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from local_operator import launchd, procname, supervisors
from local_operator.i18n.keys import wire_vpn as _vpn_keys
from local_operator.i18n.text import tr
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.paths import config_dir as default_config_dir
from local_operator.vpn.settings import VpnSettings, vpn_dir

logger = logging.getLogger(__name__)
_t = tr("wire.vpn")

LABEL = "com.local-operator.vpn"
SYSTEMD_UNIT = "local-operator-vpn.service"
MODULE = "local_operator.vpn.service"

CODE_INSTALLED = "installed"
CODE_CURRENT = "current"
CODE_REGISTERED = "registered"
CODE_REMOVED = "removed"
CODE_ABSENT = "absent"
CODE_NO_SUPERVISOR = "no_supervisor"
CODE_NO_USER_MANAGER = "no_user_manager"
CODE_ISOLATED = "isolated"
CODE_SOURCE_CHECKOUT = "source_checkout"
CODE_NOT_ADDRESSABLE = "not_addressable"
CODE_UNKNOWN = "unknown"
CODE_FAILED = "failed"

STATE_LOADED = "loaded"
STATE_INSTALLED = "installed"
STATE_MISSING = "missing"

_SYNC_LOCK = threading.Lock()
_SYNC_LOCK_TIMEOUT_S = 30.0
_SYNC_FILE_POLL_S = 0.05

_PID_RE = re.compile(r"(?m)^\s*pid\s*=\s*(\d+)\s*$")
_STATE_RUNNING_RE = re.compile(r"(?m)^\s*state\s*=\s*running\s*$", re.IGNORECASE)
_WAKES_REFUSAL_TAIL = "wakes for a store other than the default fire only while a session is open"
_VPN_REFUSAL_TAIL = "run `lop vpn serve` in the foreground for a non-default store"


@dataclass(frozen=True)
class ServiceOutcome:
    """Outcome of :func:`sync_vpn_service` or :func:`remove_vpn_service`."""

    code: str
    detail: str = ""


def log_path(config_dir: Path | None = None) -> Path:
    """``<config_dir>/vpn/service.log``."""
    base = Path(config_dir) if config_dir is not None else default_config_dir()
    return vpn_dir(base) / "service.log"


def plist_path() -> Path:
    """``~/Library/LaunchAgents/com.local-operator.vpn.plist`` under ``Path.home()``."""
    return launchd.plist_path_for(LABEL)


def registration_path() -> Path | None:
    """Platform registration path for the VPN unit, or ``None`` when unsupported."""
    kind = supervisors.supervisor()
    if kind == supervisors.LAUNCHCTL:
        return plist_path()
    if kind == supervisors.SYSTEMCTL:
        return supervisors.systemd_unit_path(SYSTEMD_UNIT)
    return None


def _image() -> str:
    """Stable supervised interpreter (Radient-signed launcher or shim), else ``sys.executable``."""
    return str(procname.supervised_image() or Path(sys.executable))


def render_plist(config_dir: Path | None = None) -> dict[str, object]:
    """Render the macOS LaunchAgent plist dict for ``config_dir`` (pure)."""
    base = Path(config_dir) if config_dir is not None else default_config_dir()
    return {
        "Label": LABEL,
        **procname.launchd_job(
            MODULE,
            "--config-dir",
            str(base),
            label=procname.branded_argv0(procname.LABEL_VPN),
        ),
        "EnvironmentVariables": {CONFIG_DIR_ENV: str(base)},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "StandardOutPath": str(log_path(base)),
        "StandardErrorPath": str(log_path(base)),
    }


def render_systemd(config_dir: Path | None = None) -> str:
    """Render the Linux ``systemd --user`` unit for ``config_dir`` (pure)."""
    base = Path(config_dir) if config_dir is not None else default_config_dir()
    return supervisors.render_systemd_unit(
        description="Local Operator VPN keep-alive supervisor",
        after="network-online.target",
        pre_lines=["Type=simple"],
        exec_start=(
            f"{supervisors.quoted(_image())} -m {MODULE} "
            f"--config-dir {supervisors.quoted(str(base))}"
        ),
        restart="on-failure",
        restart_sec=10,
        post_lines=[
            f"Environment={supervisors.quoted(f'{CONFIG_DIR_ENV}={base}')}",
            "UMask=0077",
        ],
    )


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    """macOS test seam: every ``launchctl`` call in this module passes through here."""
    return subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["launchctl", *args], capture_output=True, text=True, timeout=15
    )


def _systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    """Linux test seam: every ``systemctl --user`` call passes through here."""
    return supervisors.systemctl_user(*args, timeout=30)


def foreground_command(config_dir: Path) -> str:
    root = str(config_dir)
    if " " in root:
        root = f'"{root}"'
    return f"python -m {MODULE} --config-dir {root}"


def _ownership_refusal(config_dir: Path) -> str | None:
    """Refuse isolated/non-default config roots so tests never hijack the shared unit."""
    refusal = launchd.shared_label_refusal(config_dir)
    if refusal is None:
        return None
    if _WAKES_REFUSAL_TAIL in refusal:
        return refusal.replace(_WAKES_REFUSAL_TAIL, _VPN_REFUSAL_TAIL)
    return refusal


def _source_checkout_refusal() -> str | None:
    """Refuse pointing the user's real service unit at an editable worktree venv."""
    if procname.supervised_image() is not None:
        return None
    from local_operator import update

    if update.install_kind() in (update.InstallKind.EDITABLE, update.InstallKind.UNKNOWN):
        return "a source checkout with no stable runtime must not install the user's VPN service"
    return None


def _print_is_running(stdout: str) -> bool:
    """Return True if ``launchctl print`` shows a running job (pid > 0 or state = running)."""
    match = _PID_RE.search(stdout or "")
    if match is not None and int(match.group(1)) > 0:
        return True
    return bool(_STATE_RUNNING_RE.search(stdout or ""))


def _query_launchd_job(path: Path) -> tuple[bool | None, bool]:
    """Return ``(registered, running)`` for ``LABEL``; ``(None, False)`` if not addressable."""
    if not launchd.is_own_plist(path, LABEL):
        return None, False
    result = _launchctl("print", f"{launchd.job_domain()}/{LABEL}")
    if result.returncode != 0:
        return False, False
    return True, _print_is_running(result.stdout or "")


def _registered(path: Path) -> bool | None:
    registered, _running = _query_launchd_job(path)
    return registered


def _systemd_text(result: subprocess.CompletedProcess[str]) -> str:
    return ((result.stderr or "") + (result.stdout or "")).strip()


def _systemd_active() -> tuple[bool | None, str]:
    result = _systemctl("is-active", SYSTEMD_UNIT)
    text = _systemd_text(result)
    if result.returncode == 0:
        return True, ""
    if supervisors.is_bus_failure(text):
        return None, text
    return False, text


@contextmanager
def _sync_exclusive(config_dir: Path) -> Iterator[None]:
    """Serialize service sync across threads and processes for ``config_dir``."""
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    if not _SYNC_LOCK.acquire(timeout=_SYNC_LOCK_TIMEOUT_S):
        raise TimeoutError("vpn service sync is busy")
    fd: int | None = None
    locked = False
    try:
        lock_path = vpn_dir(config_dir) / "service-sync.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, O_BINARY | os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + _SYNC_LOCK_TIMEOUT_S
        while not (locked := _try_lock(fd)):
            if time.monotonic() >= deadline:
                raise TimeoutError("vpn service sync file lock is busy")
            time.sleep(_SYNC_FILE_POLL_S)
        yield
    finally:
        try:
            if fd is not None:
                try:
                    if locked:
                        _unlock(fd)
                finally:
                    os.close(fd)
        finally:
            _SYNC_LOCK.release()


def _install_launchd(config_dir: Path) -> ServiceOutcome:
    path = plist_path()
    wanted = render_plist(config_dir)
    current = launchd.load(path)
    addressable = launchd.is_own_plist(path, LABEL)
    register_only = False
    if current == wanted:
        if not addressable:
            return ServiceOutcome(CODE_NOT_ADDRESSABLE, "plist current; launchd not addressed")
        registered, running = _query_launchd_job(path)
        if registered and running:
            moved = launchd.restart_if_build_moved(
                name="vpn supervisor",
                label=LABEL,
                path=path,
                recovery="lop vpn install",
                run=_launchctl,
            )
            if moved.kind == "restarted":
                return ServiceOutcome(CODE_REGISTERED, moved.summary())
            return ServiceOutcome(CODE_CURRENT)
        if registered and not running:
            # Registered-but-stopped (for example after self-retirement exit 0 under
            # KeepAlive: {SuccessfulExit: False}): kickstart and poll via launchd's
            # bounded PID wait (M3) so delayed PID publication succeeds cleanly.
            kicked = _launchctl("kickstart", "-k", f"{launchd.job_domain()}/{LABEL}")
            if kicked.returncode != 0:
                detail = (kicked.stderr or kicked.stdout or "kickstart failed").strip()[:200]
                return ServiceOutcome(
                    CODE_FAILED,
                    _t(_vpn_keys.error_kickstart_failed(detail=detail)),
                )
            new_pid = launchd._await_new_pid(
                label=LABEL,
                path=path,
                previous=None,
                run=_launchctl,
            )
            if new_pid is None:
                return ServiceOutcome(
                    CODE_FAILED,
                    _t(_vpn_keys.error_kickstart_no_pid()),
                )
            return ServiceOutcome(CODE_REGISTERED, "restarted stopped VPN supervisor")
        register_only = True
    else:
        refusal = _source_checkout_refusal()
        if refusal is not None:
            return ServiceOutcome(CODE_SOURCE_CHECKOUT, refusal)
        path.parent.mkdir(parents=True, exist_ok=True)
        log_path(config_dir).parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(plistlib.dumps(wanted))
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if not addressable:
            return ServiceOutcome(CODE_NOT_ADDRESSABLE, "plist written; launchd not addressed")
    reloaded = launchd.reload_job(label=LABEL, path=path, runner=_launchctl)
    if not reloaded.ok:
        return ServiceOutcome(
            CODE_FAILED, f"launchctl could not load the VPN supervisor: {reloaded.detail}"
        )
    return ServiceOutcome(CODE_REGISTERED if register_only else CODE_INSTALLED)


def _remove_launchd() -> ServiceOutcome:
    path = plist_path()
    if not path.exists():
        return ServiceOutcome(CODE_ABSENT)
    if launchd.is_own_plist(path, LABEL):
        launchd.bootout_job(label=LABEL, path=path, runner=_launchctl)
        if _registered(path):
            return ServiceOutcome(
                CODE_FAILED, "launchd still holds the VPN supervisor; not removed"
            )
    path.unlink(missing_ok=True)
    return ServiceOutcome(CODE_REMOVED)


def _install_systemd(config_dir: Path) -> ServiceOutcome:
    unit = supervisors.systemd_unit_path(SYSTEMD_UNIT)
    wanted = render_systemd(config_dir)
    current = unit.read_text(encoding="utf-8") if unit.exists() else None
    addressable = supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT)
    if current == wanted and addressable:
        active, text = _systemd_active()
        if active is None:
            return ServiceOutcome(CODE_NO_USER_MANAGER, supervisors.translate_systemctl_error(text))
        enabled = _systemctl("is-enabled", SYSTEMD_UNIT)
        if active and enabled.returncode == 0:
            return ServiceOutcome(CODE_CURRENT)
    if current != wanted:
        refusal = _source_checkout_refusal()
        if refusal is not None:
            return ServiceOutcome(CODE_SOURCE_CHECKOUT, refusal)
        unit.parent.mkdir(parents=True, exist_ok=True)
        log_path(config_dir).parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(wanted, encoding="utf-8")
    if not addressable:
        return ServiceOutcome(CODE_NOT_ADDRESSABLE, "unit written; systemd not addressed")
    reloaded = _systemctl("daemon-reload")
    if reloaded.returncode != 0:
        text = _systemd_text(reloaded)
        if supervisors.is_bus_failure(text):
            return ServiceOutcome(CODE_NO_USER_MANAGER, supervisors.translate_systemctl_error(text))
        return ServiceOutcome(CODE_FAILED, f"systemctl daemon-reload failed: {text}")
    enabled = _systemctl("enable", SYSTEMD_UNIT)
    if enabled.returncode != 0:
        text = _systemd_text(enabled)
        if supervisors.is_bus_failure(text):
            return ServiceOutcome(CODE_NO_USER_MANAGER, supervisors.translate_systemctl_error(text))
        return ServiceOutcome(CODE_FAILED, f"systemctl enable failed: {text}")
    started = _systemctl("restart", SYSTEMD_UNIT)
    if started.returncode != 0:
        text = _systemd_text(started)
        if supervisors.is_bus_failure(text):
            return ServiceOutcome(CODE_NO_USER_MANAGER, supervisors.translate_systemctl_error(text))
        return ServiceOutcome(CODE_FAILED, f"systemctl restart failed: {text}")
    return ServiceOutcome(CODE_REGISTERED if current == wanted else CODE_INSTALLED)


def _remove_systemd() -> ServiceOutcome:
    unit = supervisors.systemd_unit_path(SYSTEMD_UNIT)
    if not unit.exists():
        return ServiceOutcome(CODE_ABSENT)
    if supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT):
        stopped = _systemctl("disable", "--now", SYSTEMD_UNIT)
        if stopped.returncode != 0:
            return ServiceOutcome(CODE_FAILED, _systemd_text(stopped))
    unit.unlink(missing_ok=True)
    if supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT):
        _systemctl("daemon-reload")
    return ServiceOutcome(CODE_REMOVED)


def _platform_refusal(config_dir: Path) -> ServiceOutcome | None:
    kind = supervisors.supervisor()
    if kind not in (supervisors.LAUNCHCTL, supervisors.SYSTEMCTL):
        return ServiceOutcome(
            CODE_NO_SUPERVISOR,
            supervisors.no_supervisor_error(foreground_command(Path(config_dir))),
        )
    refusal = _ownership_refusal(Path(config_dir))
    if refusal is not None:
        return ServiceOutcome(CODE_ISOLATED, refusal)
    return None


def _reconcile(config_dir: Path, *, force_off: bool) -> ServiceOutcome:
    try:
        refused = _platform_refusal(config_dir)
        if refused is not None:
            return refused

        wanted = False if force_off else VpnSettings.from_config_dir(config_dir).is_active()
        reg = registration_path()
        # Cheap side-effect-free exit on machines with VPN keep-alive disabled and no unit.
        if not wanted and (reg is None or not reg.exists()) and not vpn_dir(config_dir).exists():
            return ServiceOutcome(CODE_ABSENT)

        with _sync_exclusive(config_dir):
            wanted = False if force_off else VpnSettings.from_config_dir(config_dir).is_active()
            kind = supervisors.supervisor()
            if wanted:
                if kind == supervisors.SYSTEMCTL:
                    return _install_systemd(config_dir)
                return _install_launchd(config_dir)
            if kind == supervisors.SYSTEMCTL:
                return _remove_systemd()
            return _remove_launchd()
    except Exception as exc:  # noqa: BLE001 — never raises into settings/CLI callers
        logger.debug("vpn service sync failed", exc_info=True)
        return ServiceOutcome(CODE_FAILED, str(exc))


def sync_vpn_service(config_dir: Path | str) -> ServiceOutcome:
    """Idempotently reconcile the VPN keep-alive service with ``config.yml``.

    NEVER raises. Installs/reloads when ``vpn.enabled`` is ``True`` and at
    least one profile is configured; cleanly removes the service unit when
    disabled without dropping active human VPN connections.
    """
    return _reconcile(Path(config_dir), force_off=False)


def remove_vpn_service(config_dir: Path | str) -> ServiceOutcome:
    """Stop and unregister the VPN supervisor without changing ``config.yml`` or live tunnels."""
    return _reconcile(Path(config_dir), force_off=True)


def service_state(config_dir: Path | str) -> str:
    """Read-only supervisor state for ``lop vpn status`` / ``lop vpn doctor``."""
    try:
        refused = _platform_refusal(Path(config_dir))
        if refused is not None:
            return refused.code
        kind = supervisors.supervisor()
        if kind == supervisors.SYSTEMCTL:
            unit = supervisors.systemd_unit_path(SYSTEMD_UNIT)
            if not unit.exists():
                return STATE_MISSING
            if not supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT):
                return STATE_INSTALLED
            active, _text = _systemd_active()
            if active is None:
                return CODE_NO_USER_MANAGER
            return STATE_LOADED if active else STATE_INSTALLED
        path = plist_path()
        if not path.exists():
            return STATE_MISSING
        registered, running = _query_launchd_job(path)
        return STATE_LOADED if (registered and running) else STATE_INSTALLED
    except Exception:  # noqa: BLE001 — read-only probe never raises
        return CODE_UNKNOWN


def refresh_plist_if_stale() -> launchd.PlistRefresh:
    """Repair the VPN supervisor LaunchAgent on the ``lop update`` path, or restart if stale.

    Acquires the reconciliation lock and verifies desired state from
    ``config.yml`` (M3): when ``vpn.enabled`` is ``False`` or ``vpn.profiles``
    is empty, NEVER repairs or reloads a stale plist — removes it cleanly and
    returns ``not-installed``. Cheap ``not-installed`` no-op when absent. Never
    raises.
    """
    name = "vpn supervisor"
    try:
        if supervisors.supervisor() != supervisors.LAUNCHCTL:
            return launchd.PlistRefresh(name=name, kind="unsupported")
        path = plist_path()
        if not launchd.is_own_plist(path, LABEL):
            return launchd.PlistRefresh(name=name, kind="not-addressable")
        if not path.exists():
            return launchd.PlistRefresh(name=name, kind="not-installed")
        plist = launchd.load(path)
        base = launchd.config_dir_from_plist(plist)
        if base is None:
            argument = launchd.arg_value(plist, "--config-dir")
            base = Path(argument) if argument else default_config_dir()
        if _ownership_refusal(base) is not None:
            return launchd.PlistRefresh(name=name, kind="not-addressable")

        with _sync_exclusive(base):
            if not path.exists():
                return launchd.PlistRefresh(name=name, kind="not-installed")
            if not VpnSettings.from_config_dir(base).is_active():
                removed = _remove_launchd()
                if removed.code == CODE_FAILED:
                    return launchd.PlistRefresh(name=name, kind="failed", detail=removed.detail)
                return launchd.PlistRefresh(
                    name=name,
                    kind="not-installed",
                    detail="VPN keep-alive is disabled; stale LaunchAgent removed",
                )
            log_path(base).parent.mkdir(parents=True, exist_ok=True)
            outcome = launchd.rewrite_if_stale(name=name, path=path, rendered=render_plist(base))
            if outcome.kind == "current":
                return launchd.restart_if_build_moved(
                    name=name,
                    label=LABEL,
                    path=path,
                    recovery="lop vpn install",
                    run=_launchctl,
                )
            if outcome.kind != "repaired":
                return outcome
            reloaded = launchd.reload_job(label=LABEL, path=path, runner=_launchctl)
            if not reloaded.ok:
                return reloaded.as_refresh_failure(name=name, path=path, recovery="lop vpn install")
            return outcome
    except Exception as exc:  # noqa: BLE001 — a repair must never fail an upgrade
        return launchd.PlistRefresh(name=name, kind="failed", detail=str(exc))
