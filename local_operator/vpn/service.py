"""Supervised VPN keep-alive daemon (``python -m local_operator.vpn.service``).

SELF-RETIRING CONTRACT. On every cycle this daemon reads ``vpn.*`` fresh from
``<config_dir>/config.yml``. When ``vpn.enabled`` becomes ``False`` or
``vpn.profiles`` becomes empty (via ``/settings``, the ``setting`` tool, or
``lop vpn disable``), the daemon exits cleanly with code ``0``. Because the
LaunchAgent sets ``KeepAlive: {SuccessfulExit: False}`` and the systemd unit
sets ``Restart=on-failure``, exit ``0`` retires the daemon without ever
disconnecting live human VPN tunnels.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from local_operator.paths import config_dir as default_config_dir
from local_operator.vpn.coordinator import (
    NATIVE_STALL_CYCLE_PENDING_REASON,
    ProbeReport,
    VpnCoordinator,
    build_coordinator,
    strip_focus_escalation,
    strip_native_stall_cycle_note,
)
from local_operator.vpn.settings import VpnSettings, build_requirements

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_S: float = 30.0
DEFAULT_AUTH_TIMEOUT_S: float = 35.0


def _log_state_key(rep: ProbeReport) -> tuple[str, str, str | None]:
    """Return a stable log-dedup key preserving meaningful deferral transitions.

    Adapter errors carry stable, sanitized diagnoses; disconnected deferrals
    collapse varying numeric fields (like idle seconds) into fixed categories
    so transitions such as ``focus_deferred -> peer_busy`` still log without
    poll-by-poll log spam. A one-off bounded-focus escalation prefix (with its
    varying seconds) is stripped first, so the escalated reconnect logs once
    under the same key as the underlying outcome and categories still match.
    The one-off automatic native-stall cycle note is stripped the same way.
    A held native-stall breaker gets its own key, so the move to "reconnect
    manually" logs even though the verdict and vendor status do not change.
    """
    detail_key: str | None = None
    detail = strip_focus_escalation(strip_native_stall_cycle_note(rep.detail or ""))
    if rep.verdict == "needs_person" and detail == NATIVE_STALL_CYCLE_PENDING_REASON:
        detail_key = "native_stall_cycle_pending"
    elif rep.verdict == "error":
        detail_key = detail
    elif rep.verdict == "disconnected":
        if "unable to read macOS idle time" in detail:
            detail_key = "idle_unknown"
        elif detail.startswith("Deferred reconnect to avoid browser focus theft"):
            detail_key = "focus_deferred"
        elif detail.startswith("Deferred reconnect while another VPN profile"):
            detail_key = "peer_busy"
        elif detail.startswith("Cancelled orphaned WaitingForIdentity"):
            detail_key = "cancelled_orphaned_identity"
        elif detail.startswith("Cancelled WaitingForIdentity left over"):
            # Its own key: it also ends in "; retrying automatically", and under
            # the shared retry_scheduled key a cancel right after a transient
            # connect retry would never reach the log.
            detail_key = "cancelled_asleep_identity"
        elif detail.startswith("Cancelled WaitingForIdentity that nobody"):
            # Its own key for the same reason (the unattended sign-in cancel).
            detail_key = "cancelled_unattended_identity"
        elif "; retrying automatically" in detail:
            detail_key = "retry_scheduled"
    return (rep.verdict, rep.vendor_status, detail_key)


def _start_caffeinate() -> subprocess.Popen[bytes] | None:
    """Start a process-scoped macOS ``caffeinate -i -w <pid>`` assertion, or ``None``."""
    if sys.platform != "darwin":
        return None
    if shutil.which("caffeinate") is None:
        return None
    try:
        return subprocess.Popen(  # noqa: S603 — fixed argv, lifetime-scoped to this PID
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        logger.debug("vpn service: failed to start caffeinate", exc_info=True)
        return None


def _stop_caffeinate(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
    except OSError:
        pass


def run_service(
    config_dir: Path | str,
    *,
    interval_s: float = DEFAULT_POLL_INTERVAL_S,
    auth_timeout_s: float = DEFAULT_AUTH_TIMEOUT_S,
    iterations: int = 0,
    coordinator: VpnCoordinator | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    caffeinate_factory: Callable[[], subprocess.Popen[bytes] | None] = _start_caffeinate,
) -> int:
    """Run the VPN readiness supervisor loop until disabled, stopped, or ``iterations`` met."""
    root = Path(config_dir)
    # One coordinator for the daemon's lifetime: it carries each profile's
    # in-memory focus-deferral episode, which bounds the reconnect deferral
    # across polls (see coordinator._FOCUS_DEFER_CAP_S).
    coord = coordinator if coordinator is not None else build_coordinator(root)
    # Only this loop reuses one coordinator across polls, so only it can time
    # the in-memory native-stall grace: it alone holds a native-stall alert and
    # cycles the connection. Built or injected, the coordinator this loop drives
    # is supervised. One-shot callers keep the default (alert at the trip,
    # never cycle).
    coord.supervised = True

    stop = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    try:
        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
    except ValueError:
        # Running off the main thread (for example inside an in-process test).
        pass

    caff_proc: subprocess.Popen[bytes] | None = None
    loops = 0
    previous_states: dict[str, tuple[str, str, str | None]] = {}
    try:
        while not stop:
            settings = VpnSettings.from_config_dir(root)
            if not settings.is_active():
                logger.info(
                    "vpn service retiring cleanly (enabled=%s profiles=%d)",
                    settings.enabled,
                    len(settings.profile_list()),
                )
                return 0

            # Dynamically reconcile optional macOS idle-sleep prevention with live settings.
            if settings.prevent_idle_sleep:
                if caff_proc is None or caff_proc.poll() is not None:
                    caff_proc = caffeinate_factory()
            elif caff_proc is not None:
                _stop_caffeinate(caff_proc)
                caff_proc = None

            requirements = build_requirements(root, settings)
            # Forget per-profile in-memory timers (focus deferral, stall grace)
            # for profiles removed from vpn.profiles since the last poll.
            coord.retain_profiles(req.name for req in requirements)
            current_states: dict[str, tuple[str, str, str | None]] = {}
            loops += 1
            for req in requirements:
                if stop:
                    break
                # Pass same-provider sibling profiles so the coordinator defers
                # cleanly while another profile holds AWS VPN Client's single
                # connection-establishment slot instead of colliding on port 35001.
                peer_profiles = tuple(
                    other.profile_name
                    for other in requirements
                    if other.provider == req.provider and other.profile_name != req.profile_name
                )
                rep = coord.ensure(
                    req,
                    auth_timeout_s=auth_timeout_s,
                    native_settle_s=0,
                    defer_while_active_s=float(settings.defer_while_active_s),
                    peer_profiles=peer_profiles,
                )
                coord.check_pre_expiry_warning(req, rep)
                state = _log_state_key(rep)
                current_states[req.name] = state
                if previous_states.get(req.name) != state:
                    logger.info(
                        "vpn [%s] %s (%s): %s",
                        rep.verdict,
                        req.name,
                        rep.vendor_status,
                        rep.detail,
                    )
            previous_states = current_states

            if iterations > 0 and loops >= iterations:
                break

            remaining = max(1.0, float(interval_s))
            while remaining > 0 and not stop:
                step = min(1.0, remaining)
                sleep_fn(step)
                remaining -= step
        return 0
    finally:
        _stop_caffeinate(caff_proc)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m local_operator.vpn.service``."""
    parser = argparse.ArgumentParser(
        prog="local-operator-vpn",
        description="Local Operator opt-in VPN keep-alive supervisor daemon",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Configuration directory holding config.yml and vpn/",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_S,
        help="Polling interval in seconds (default: 30)",
    )
    parser.add_argument(
        "--auth-timeout",
        type=float,
        default=DEFAULT_AUTH_TIMEOUT_S,
        help="Maximum seconds to wait for a browser SSO transaction (default: 35)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Stop after N iterations (0 = run until disabled or signalled)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        from local_operator import procname

        procname.brand_this_process()
    except Exception:  # noqa: BLE001 — process naming is cosmetic
        pass

    root = args.config_dir if args.config_dir is not None else default_config_dir()
    return run_service(
        root,
        interval_s=args.interval,
        auth_timeout_s=args.auth_timeout,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    sys.exit(main())
