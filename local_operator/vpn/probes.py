"""Host posture, route, DNS, canary, and incident-notification probes for ``lop vpn``.

All probes are read-only and fail softly (returning ``None``, ``[]``, or
``False``) so missing OS utilities never crash the supervisor loop.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import logging
import math
import re
import socket
import ssl
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

AWS_APP_VERSION_FILE = Path(
    "/Applications/AWS VPN Client/AWS VPN Client.app/Contents/Resources/app_version"
)
ETC_RESOLVER_DIR = Path("/etc/resolver")
_MIN_RECOMMENDED_AWS_VERSION = (6, 3, 3)

_LOCKED_RE = re.compile(
    r'"(?:IOConsoleLocked|CGSSessionScreenIsLocked)"\s*=\s*(?:Yes|1|true)\b',
    flags=re.IGNORECASE,
)
_HID_IDLE_RE = re.compile(r'"HIDIdleTime"\s*=\s*(\d+)')
_NAMESERVER_RE = re.compile(r"nameserver\[\d+\]\s*:\s*(\S+)")
_ETC_NAMESERVER_RE = re.compile(r"^\s*nameserver\s+(\S+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")


def parse_ioreg_screen_locked(ioreg_output: str) -> bool:
    """Parse macOS ``ioreg -n Root -d1`` output for console/screen lock state.

    Verified on macOS 27.2.1: macOS reports ``"IOConsoleLocked" = Yes`` at top
    level and ``"CGSSessionScreenIsLocked"=Yes`` (no spaces around ``=``)
    inside ``IOConsoleUsers``.
    """
    return bool(_LOCKED_RE.search(ioreg_output))


def is_screen_locked() -> bool | None:
    """Return ``True`` if macOS console screen is locked, ``None`` off macOS or on failure."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(  # noqa: S603 — fixed argv
            ["ioreg", "-n", "Root", "-d1"], text=True, timeout=5
        )
    except Exception:  # noqa: BLE001 — probe never raises
        return None
    return parse_ioreg_screen_locked(out)


def _get_coregraphics_idle_seconds() -> float | None:
    """In-process macOS idle probe via CoreGraphics (zero subprocess fork)."""
    if sys.platform != "darwin":
        return None
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        fn = cg.CGEventSourceSecondsSinceLastEventType
        fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        fn.restype = ctypes.c_double
        # kCGEventSourceStateCombinedSessionState (0), kCGAnyInputEventType (~0).
        val = float(fn(0, 0xFFFFFFFF))
    except Exception:  # noqa: BLE001 — probe never raises
        return None
    if math.isfinite(val) and val >= 0.0:
        return round(val, 2)
    return None


def get_hid_idle_seconds() -> float | None:
    """Return macOS keyboard/mouse idle time in seconds via ``ioreg`` with CoreGraphics fallback."""
    if sys.platform != "darwin":
        return None
    try:
        # Limit ioreg to the single IOHIDSystem node (~4 KB vs ~367 KB full subtree)
        # so heavy post-reboot/CPU load does not time out focus-deferral checks.
        out = subprocess.check_output(  # noqa: S603 — fixed argv
            ["ioreg", "-r", "-c", "IOHIDSystem", "-d", "1"], text=True, timeout=5
        )
    except Exception:  # noqa: BLE001 — probe never raises
        return _get_coregraphics_idle_seconds()
    match = _HID_IDLE_RE.search(out)
    if match:
        return round(int(match.group(1)) / 1e9, 2)
    return _get_coregraphics_idle_seconds()


class _Timeval64(ctypes.Structure):
    # ``struct timeval`` as XNU hands it to a 64-bit process: 64-bit seconds,
    # 32-bit microseconds, 16 bytes with padding (macOS 27.2: a
    # ``kern.waketime`` read returned size 16 and the same value as
    # ``sysctl kern.waketime``).
    _fields_ = [("tv_sec", ctypes.c_int64), ("tv_usec", ctypes.c_int32)]


def _read_sysctl_timeval(name: bytes) -> tuple[int, int] | None:
    """Read one ``struct timeval`` sysctl in-process as ``(sec, usec)``, or ``None``."""
    try:
        fn = ctypes.CDLL(None).sysctlbyname
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int
        tv = _Timeval64()
        size = ctypes.c_size_t(ctypes.sizeof(tv))
        if fn(name, ctypes.byref(tv), ctypes.byref(size), None, 0) != 0:
            return None
        if size.value != ctypes.sizeof(tv):
            # A different layout than the one verified above: do not guess.
            return None
        return int(tv.tv_sec), int(tv.tv_usec)
    except Exception:  # noqa: BLE001 — probe never raises
        return None


def get_last_wake_time() -> dt.datetime | None:
    """Return when macOS last woke from sleep (``kern.waketime``), or ``None`` if unknown.

    The coordinator compares this with the start of a sign-in it did not
    begin: a sign-in older than the last wake was suspended by a system sleep,
    so its browser hand-off may never have run (see
    ``VpnCoordinator._unattended_evidence``). The kernel stamps it from
    the same wall clock AWS VPN Client stamps its attempt with, so the two
    compare directly.

    Read in-process (no ``sysctl`` fork): the caller decides between a silent
    retry and a needs-person alert on this value, and a fork that times out on
    a loaded host would turn into that alert. ``None`` off macOS, on any read
    failure, and for a stamp that is not a plausible time; callers treat
    ``None`` as "no evidence".
    """
    if sys.platform != "darwin":
        return None
    raw = _read_sysctl_timeval(b"kern.waketime")
    if raw is None:
        return None
    sec, usec = raw
    # Only a positive, well-formed stamp counts as a wake time.
    if sec <= 0 or not 0 <= usec < 1_000_000:
        return None
    try:
        return dt.datetime.fromtimestamp(sec, dt.timezone.utc) + dt.timedelta(microseconds=usec)
    except (OverflowError, OSError, ValueError):
        return None


def get_aws_client_version(version_file: Path = AWS_APP_VERSION_FILE) -> str | None:
    """Read the installed AWS VPN Client macOS app version, or ``None``."""
    try:
        text = version_file.read_text(encoding="utf-8").strip()
        return text or None
    except OSError:
        return None


def aws_client_upgrade_recommended(version: str | None) -> bool:
    """True when ``version`` is older than the verified 6.3.3 CLI release (e.g. 6.0.3)."""
    if not version:
        return False
    match = _VERSION_RE.match(version.strip())
    if not match:
        return version.strip() == "6.0.3"
    parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return parsed < _MIN_RECOMMENDED_AWS_VERSION


def parse_scutil_primary_resolvers(scutil_output: str) -> list[str]:
    """Extract ``resolver #1`` nameserver IPs from ``scutil --dns`` output."""
    resolvers: list[str] = []
    in_first = False
    for line in scutil_output.splitlines():
        stripped = line.strip()
        if stripped == "resolver #1":
            in_first = True
            continue
        if in_first:
            if stripped.startswith("resolver #") or stripped.startswith("DNS configuration"):
                break
            match = _NAMESERVER_RE.match(stripped)
            if match:
                resolvers.append(match.group(1))
    return resolvers


def get_scutil_primary_resolvers() -> list[str]:
    """Return macOS ``resolver #1`` nameserver IPs from ``scutil --dns``."""
    if sys.platform != "darwin":
        return []
    try:
        out = subprocess.check_output(  # noqa: S603 — fixed argv
            ["scutil", "--dns"], text=True, timeout=3
        )
    except Exception:  # noqa: BLE001 — probe never raises
        return []
    return parse_scutil_primary_resolvers(out)


def get_scoped_etc_resolvers(resolver_dir: Path = ETC_RESOLVER_DIR) -> list[str]:
    """Return deduplicated ``nameserver`` IPs configured in macOS ``/etc/resolver/*``."""
    if not resolver_dir.is_dir():
        return []
    seen: set[str] = set()
    resolvers: list[str] = []
    try:
        entries = sorted(resolver_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        if entry.name.startswith(".") or not entry.is_file():
            continue
        try:
            text = entry.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            clean = line.split("#", 1)[0]
            match = _ETC_NAMESERVER_RE.match(clean)
            if match:
                ip = match.group(1).strip()
                if ip and ip not in seen:
                    seen.add(ip)
                    resolvers.append(ip)
    return resolvers


def get_utun_routes() -> list[tuple[str, str]]:
    """Return ``(destination, interface)`` pairs for active tunnel IPv4 routes."""
    try:
        out = subprocess.check_output(  # noqa: S603 — fixed argv
            ["netstat", "-rn", "-f", "inet"], text=True, timeout=3
        )
    except Exception:  # noqa: BLE001 — probe never raises
        return []
    routes: list[tuple[str, str]] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and (parts[3].startswith("utun") or parts[3].startswith("tun")):
            routes.append((parts[0], parts[3]))
    return routes


def normalize_cidr_for_netstat(cidr: str) -> set[str]:
    """Match BSD ``netstat`` abbreviated CIDR notation (e.g. ``10.20.0.0/16`` -> ``10.20/16``)."""
    candidates = {cidr}
    if "/" in cidr:
        ip, prefix = cidr.split("/", 1)
        octets = ip.split(".")
        while len(octets) > 1 and octets[-1] == "0":
            octets.pop()
            candidates.add(f"{'.'.join(octets)}/{prefix}")
    return candidates


def probe_dns_server(server_ip: str, hostname: str, timeout_s: float = 2.0) -> bool:
    """Directly query a specific VPC DNS server via ``dig``."""
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [
                "dig",
                "+short",
                f"+time={max(1, int(timeout_s))}",
                "+tries=1",
                f"@{server_ip}",
                hostname,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s + 2.0,
            check=False,
        )
        return proc.returncode == 0 and bool((proc.stdout or "").strip())
    except Exception:  # noqa: BLE001 — probe never raises
        return False


def probe_tcp_tls_canary(
    host: str,
    port: int,
    sni: str | None = None,
    timeout_s: float = 3.0,
) -> tuple[bool, str]:
    """Read-only TCP (and optional TLS handshake) canary check."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            if sni:
                ctx = ssl.create_default_context()
                with ctx.wrap_socket(sock, server_hostname=sni) as tls_sock:
                    cipher = tls_sock.cipher()
                    return True, f"tls ok ({cipher[0] if cipher else 'connected'})"
            return True, "tcp ok"
    except Exception as exc:  # noqa: BLE001 — canary reports failure cleanly
        return False, f"canary failed: {exc}"


def send_desktop_notification(
    title: str,
    message: str,
    subtitle: str = "lop vpn",
) -> bool:
    """Fire a single best-effort macOS desktop notification via ``osascript``.

    M6 isolation guard: NEVER invokes ``osascript`` when this process does not
    own the real user's desktop session (for example under a redirected
    ``HOME`` in tests or QA rigs).
    """
    if sys.platform != "darwin":
        return False

    try:
        from local_operator.tui.notify import desktop_belongs_to_this_process

        if not desktop_belongs_to_this_process(report=False):
            return False
    except Exception:  # noqa: BLE001 — fail closed so sandboxes never toast the desktop
        return False

    def _esc(raw: str) -> str:
        flat = " ".join(str(raw or "").split())
        return flat.replace("\\", "\\\\").replace('"', '\\"')

    script = (
        f'display notification "{_esc(message)}" '
        f'with title "{_esc(title)}" subtitle "{_esc(subtitle)}"'
    )
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, escaped AppleScript literals
            ["osascript", "-e", script],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001 — notification is best-effort
        return False


def notify_vpn_incident(
    config_dir: Path | str,
    title: str,
    body: str,
    key: str,
    *,
    priority: str = "high",
    episode: str = "",
    desktop_notification: bool = True,
) -> bool:
    """Deliver a VPN alert to Local Operator's inbox store AND macOS notification fallback.

    Writing to :class:`~local_operator.notifications.store.NotificationStore`
    under ``VPN_SESSION_ID`` lets the desktop app, TUI notifications view, and
    mobile relay surface the alert once without spamming. The breaker episode
    distinguishes a new outage with identical copy from the previous outage.
    Pass ``desktop_notification=False`` for routine reminders that belong in the
    inbox only: the pre-expiry warning is informational (the supervisor
    reconnects on its own), so no OS notification may pop for it. That skips
    the direct ``osascript`` toast and sets ``suppress_banner`` so the
    high-priority inbox row stays out of the banner ladder (the TUI and the
    desktop feed raise any unread ``high`` row via ``undelivered()``).
    Best-effort: notification errors cannot disrupt supervision.
    """
    inbox_ok = False
    try:
        from local_operator.notifications.store import VPN_SESSION_ID, NotificationStore

        store = NotificationStore(Path(config_dir))
        store.notify(
            VPN_SESSION_ID,
            title=title,
            body_md=body,
            priority=priority,
            key=key,
            session_title="VPN keep-alive",
            episode=episode,
            suppress_banner=not desktop_notification,
        )
        inbox_ok = True
    except Exception:  # noqa: BLE001 — best-effort inbox write
        logger.debug("vpn: notification store write failed for key=%s", key, exc_info=True)

    desktop_ok = send_desktop_notification(title, body) if desktop_notification else False
    return inbox_ok or desktop_ok
