"""Authenticated loopback HTTP/1.1 client for the Local Operator Computer host.

Mirrors :mod:`local_operator.ui_browser.backend` with the locked ``proto: 1``
transport guarantees:

* Strictly targets ``http://127.0.0.1:<port>`` (no redirects, no proxy/env
  overrides, no external binds).
* Sends ``X-Local-Operator-Computer-Key`` on every call including ``GET /health``
  and ``X-Local-Operator-Computer-Instance`` on every ``POST`` call, and verifies
  the response ``instance_id`` matches the pinned discovery record.
* Agent calls unconditionally stamp ``invocation_source="agent_tool"`` and NEVER
  carry the private direct-UI control token.
* Rediscovery retries ONCE ONLY on definite pre-delivery failure
  (:class:`ComputerPreDeliveryFailure`). Mutating requests (``/act``, ``/batch``,
  ``/lease``, ``/apps`` focus/launch) are NEVER replayed after a timeout, read
  error, or mid-request disconnect where side effects may already have occurred.
* ``status()`` is strictly read-only and NEVER auto-launches the companion.
  Explicit verified launch of the staged companion bundle
  (``~/.local/share/lop/computer/Local Operator Computer.app`` on macOS) is
  opt-in for authorized operations only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import plistlib
import re
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from local_operator.atomic_files import is_link
from local_operator.computer_use import state as state_store
from local_operator.computer_use.policy import normalize_app_id
from local_operator.computer_use.protocol import (
    HEADER_CONTROL_KEY,
    HEADER_INSTANCE_ID,
    HEADER_SESSION_KEY,
    MAX_LEASE_TTL_S,
    PROTO_VERSION,
    AppsOperation,
    AppsParams,
    CaptureStreamConfig,
    ComputerAction,
    CursorMode,
    CursorScope,
    CursorStateParams,
    DragAction,
    ErrorCode,
    HealthResponse,
    HostStatusResult,
    KeyAction,
    LeaseInfo,
    LeaseMode,
    LeaseUpdateAction,
    MouseDownAction,
    MouseUpAction,
    Observation,
    ObserveFormat,
    ObserveMode,
    ObserveParams,
    PermissionName,
    Receipt,
    RecordScope,
    RecordStartResult,
    RecordStatusResult,
    RecordStopResult,
    Rect,
    RpcSuccessResponse,
    SettleMode,
    Target,
    TripleClickAction,
    WaitAction,
    WaitUntilAction,
    encode_strict_json,
    parse_health_bytes,
    parse_response_bytes,
    NORMALIZED_TARGET_KEYS,
    strip_normalized_targets_payload,
    unsupported_keys_for_platform,
)
from local_operator.computer_use.recording import (
    RECORD_DEFAULT_FPS,
    RECORD_DEFAULT_MAX_BYTES,
    RECORD_DEFAULT_MAX_WIDTH,
    RECORD_DEFAULT_TIMEOUT_S,
    RECORD_STOP_MIN_RPC_TIMEOUT_S,
    SCREEN_RECORDING_VIDEO_CAPABILITY,
    clean_optional_id,
)
from local_operator.computer_use.state import BUNDLE_ID, ComputerHostState, Liveness
from local_operator.paths import CONFIG_DIR_ENV, DEFAULT_CONFIG_DIRNAME
from local_operator.paths import config_dir as default_config_dir

logger = logging.getLogger(__name__)

HEALTH_PROBE_TIMEOUT_S = 1.5
HEALTH_RETRY_TIMEOUT_S = 5.0
HEALTH_RETRY_BACKOFF_S = 0.5
HEALTH_CACHE_TTL_S = 5.0
DEFAULT_CALL_TIMEOUT_S = 30.0
DEFAULT_BATCH_TIMEOUT_S = 60.0
ACTION_TIMEOUT_HEADROOM_S = 15.0
LAUNCH_READY_TIMEOUT_S = 8.0

#: Host capability for actions that omit observation binding: an action without
#: ``observation_id`` and a pointer action without ``frame_id``. Companions that
#: do not advertise it validate observation_id/frame_id as required and reject
#: such payloads with ``invalid_params``, so they are refused client-side.
DIRECT_ACTIONS_CAPABILITY = "direct_actions"
#: Host capability for resolution-independent normalized pointer targets: pointer
#: actions may carry ``u``/``v`` fractions (and drag ``start_u`` …, waypoint ``u``/``v``).
#: Companions without it use strict ``checkAllowedKeys`` allowlists and reject
#: unknown fields, so normalized keys are omitted from the wire for them (their
#: integer coordinates are remapped to host space as before).
NORMALIZED_POINTS_CAPABILITY = "normalized_points"
#: Host capability for the passive user-pointer context (design §4.14):
#: ``status``/``observe`` results carry ``user_pointer`` and ``observe`` accepts
#: ``pointer_history_s`` to return the bounded passive ``pointer_trail``. Older
#: companions ignore or reject those additive fields, so a trail request is
#: refused client-side when the capability is not advertised.
USER_POINTER_CAPABILITY = "user_pointer"
#: Action kinds whose coordinates are frame-relative unless sent frame-less.
_DIRECT_POINTER_ACTION_KINDS: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "hover",
        "mouse_down",
        "mouse_up",
        "drag",
        "scroll",
    }
)


def host_supports_capability(client: Any, capability: str) -> bool:
    """Check cached discovery/client capabilities without extra network RPCs."""
    read_state = getattr(client, "_read_state", None)
    if callable(read_state):
        try:
            host_state = read_state()
        except Exception:  # noqa: BLE001
            host_state = None
        caps = getattr(host_state, "capabilities", None)
        if isinstance(caps, (list, tuple, set, frozenset)) and capability in caps:
            return True
    direct_caps = getattr(client, "capabilities", None)
    if isinstance(direct_caps, (list, tuple, set, frozenset)) and capability in direct_caps:
        return True
    return False


def requests_pointer_history(endpoint: str, params: Mapping[str, Any]) -> bool:
    """True when an ``/observe`` payload carries ``pointer_history_s`` (any value, 0 included).

    The parameter is gated on presence rather than ``> 0``: a caller that names the
    field expects the companion to understand it, so a host without the
    ``user_pointer`` capability must refuse instead of silently ignoring the key.
    """
    if endpoint != "/observe":
        return False
    return params.get("pointer_history_s") is not None


def compute_actions_rpc_timeout_s(
    actions: Sequence[ComputerAction],
    *,
    base_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
) -> float:
    """Scale ``/act`` / ``/batch`` RPC timeout above declared blocking/wait durations.

    Adds :data:`ACTION_TIMEOUT_HEADROOM_S` (15 s) headroom over the sum of
    declared ``DragAction.duration_ms``, ``WaitAction.duration_ms``, and
    ``WaitUntilAction.timeout_ms`` so long drags, waits, and large batches do
    not trip the default 30 s / 60 s HTTP client timeout.
    """
    total_ms = 0
    for act in actions:
        if isinstance(act, DragAction):
            total_ms += max(0, int(act.duration_ms))
        elif isinstance(act, WaitAction):
            total_ms += max(0, int(act.duration_ms))
        elif isinstance(act, WaitUntilAction):
            total_ms += max(0, int(act.timeout_ms))
    return max(float(base_timeout_s), (total_ms / 1000.0) + ACTION_TIMEOUT_HEADROOM_S)


PROBE_CLI_FLAG = "--lo-computer-probe"
PROBE_MARKER = "LOCAL_OPERATOR_COMPUTER_PROBE "

#: Pre-delivery 409 error codes returned when a rotated host rejects a stale
#: pinned instance header before executing the RPC body.
_PRE_DELIVERY_409_CODES: frozenset[str] = frozenset(
    {ErrorCode.INSTANCE_MISMATCH.value, "instance_changed"}
)

#: Endpoints whose delivery may cause desktop side effects and therefore must
#: NEVER be replayed after delivery begins.
_MUTATING_ENDPOINTS: frozenset[str] = frozenset(
    {"/act", "/batch", "/lease", "/record/start", "/record/stop"}
)


class ComputerHostUnreachable(RuntimeError):
    """The native Local Operator Computer host is absent or not answering."""


class ComputerPreDeliveryFailure(ComputerHostUnreachable):
    """Failure definitely occurred before the host accepted the RPC request.

    Safe to trigger at most ONE rediscovery of ``host.json`` and one re-attempt
    against a newly rotated host generation.
    """


class ComputerHostError(RuntimeError):
    """Typed ``ok: false`` error envelope returned by the companion host."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        http_status: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = dict(details or {})
        self.http_status = http_status


@dataclass(frozen=True)
class CompanionProbeResult:
    """Verified metadata returned by ``<companion> --lo-computer-probe``."""

    ok: bool
    path: Path
    proto: int = 0
    platform: str = ""
    arch: str = ""
    bundle_id: str = ""
    version: str = ""
    cdhash: str | None = None
    error: str = ""


#: Environment override pointing at a companion binary/bundle. Mirrors the
#: desktop app's dev-mode knob so a locally built companion can be used before
#: anything is staged.
COMPANION_BIN_ENV = "LOCAL_OPERATOR_COMPUTER_BIN"

#: Packaged Linux desktop installs (deb/rpm) place the app under ``/opt/<product>``.
#: electron-builder's productName is "Local Operator" while package-name installs
#: use the sanitized directory, so every known spelling is searched (a wrong
#: candidate is inert: it does not exist, and any hit is verified by probe).
_LINUX_INSTALL_PREFIXES: tuple[Path, ...] = (
    Path("/opt/Local Operator"),
    Path("/opt/local-operator"),
    Path("/opt/localoperator"),
)


@dataclass(frozen=True)
class CompanionPathCandidate:
    """One location searched for the companion and why it is searched."""

    path: Path
    source: str  # "staged" | "env" | "appimage" | "install"


def _companion_binary_name() -> str:
    """File name of the standalone companion binary shipped outside macOS bundles."""
    return "local-operator-computer.exe" if sys.platform == "win32" else "local-operator-computer"


def default_staged_companion_path(home: Path | None = None) -> Path:
    """Default staged location of the native Local Operator Computer companion."""
    base = (home if home is not None else Path.home()) / ".local" / "share" / "lop" / "computer"
    if sys.platform == "darwin":
        return base / "Local Operator Computer.app"
    return base / _companion_binary_name()


def companion_path_candidates(home: Path | None = None) -> tuple[CompanionPathCandidate, ...]:
    """Ordered locations the companion can live in on this platform.

    The user-local staged path the desktop app installs into is always first and
    is the only candidate on macOS (there the staged artifact is a signed
    ``.app`` bundle and code-signing verification covers ``.app`` targets only).
    Elsewhere the staged path stays primary and is followed by fallbacks for an
    install whose desktop app has not staged anything yet:

    * ``env`` -- ``LOCAL_OPERATOR_COMPUTER_BIN`` (local/dev builds),
    * ``appimage`` -- the Electron AppImage mount (``$APPDIR/resources/computer``),
    * ``install`` -- packaged Linux installs (``/opt/<product>/resources/computer``).

    Candidates are returned whether or not they exist so callers can report
    every location that was searched.
    """
    candidates = [CompanionPathCandidate(default_staged_companion_path(home), "staged")]
    if sys.platform != "darwin":
        # macOS verifies only a staged ``.app`` bundle (codesign + staged-only
        # TCC identity), so an override path is never a macOS candidate: it
        # would launch an unverified binary beside the documented staged path.
        raw_override = os.environ.get(COMPANION_BIN_ENV, "").strip()
        if raw_override:
            try:
                candidates.append(CompanionPathCandidate(Path(raw_override).expanduser(), "env"))
            except RuntimeError:
                pass  # unresolvable ``~`` in the override -- ignore it, never guess
    if sys.platform.startswith("linux"):
        bundled_rel = Path("resources") / "computer" / _companion_binary_name()
        appdir = os.environ.get("APPDIR", "").strip()
        if appdir:
            candidates.append(CompanionPathCandidate(Path(appdir) / bundled_rel, "appimage"))
        candidates.extend(
            CompanionPathCandidate(prefix / bundled_rel, "install")
            for prefix in _LINUX_INSTALL_PREFIXES
        )
    return tuple(dict.fromkeys(candidates))


def discover_companion_path(home: Path | None = None) -> Path:
    """Return the first existing companion candidate, else the staged default path."""
    candidates = companion_path_candidates(home)
    for candidate in candidates:
        try:
            if candidate.path.exists():
                return candidate.path
        except OSError:
            continue
    return candidates[0].path


def companion_executable_for(staged_path: Path) -> Path:
    """Resolve the executable inside a macOS ``.app`` bundle or return binary path.

    Reads ``CFBundleExecutable`` from ``Contents/Info.plist`` when present (so
    SwiftPM/Xcode bundle executables such as ``LocalOperatorComputer`` resolve
    deterministically) and falls back to the known companion binary names.
    """
    if staged_path.suffix == ".app":
        info_plist = staged_path / "Contents" / "Info.plist"
        if info_plist.is_file():
            try:
                with info_plist.open("rb") as fh:
                    plist_data = plistlib.load(fh)
                if isinstance(plist_data, Mapping):
                    exe_name = plist_data.get("CFBundleExecutable")
                    if isinstance(exe_name, str):
                        clean_name = exe_name.strip()
                        if (
                            clean_name
                            and "/" not in clean_name
                            and "\\" not in clean_name
                            and clean_name not in {".", ".."}
                        ):
                            plist_candidate = staged_path / "Contents" / "MacOS" / clean_name
                            if plist_candidate.is_file():
                                return plist_candidate
            except Exception:  # noqa: BLE001
                pass

        candidates = (
            staged_path / "Contents" / "MacOS" / "LocalOperatorComputer",
            staged_path / "Contents" / "MacOS" / "Local Operator Computer",
            staged_path / "Contents" / "MacOS" / "local-operator-computer",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]
    return staged_path


def _companion_not_found_error() -> str:
    """Actionable ``not found`` text naming what was searched and the way out."""
    searched = ", ".join(str(candidate.path) for candidate in companion_path_candidates())
    target_kind = (
        "Local Operator Computer .app bundle"
        if sys.platform == "darwin"
        else f"{_companion_binary_name()} binary"
    )
    return (
        f"staged companion not found (searched: {searched}); launch the Local Operator "
        f"desktop app so it stages the companion, or set {COMPANION_BIN_ENV} to a "
        f"{target_kind}"
    )


def verify_staged_companion(
    staged_path: Path | None = None,
    *,
    timeout_s: float = 5.0,
    verify_codesign: bool = True,
) -> CompanionProbeResult:
    """Verify the staged companion binary via ``--lo-computer-probe`` (no UI/prompts).

    Read-only: never launches the daemon, opens a window, registers a hotkey,
    or triggers an OS permission prompt. Without an explicit ``staged_path``
    the first existing :func:`companion_path_candidates` entry is verified.
    """
    if staged_path is not None:
        target = staged_path
        missing_error = "staged companion not found"
    else:
        target = discover_companion_path()
        missing_error = _companion_not_found_error()
    if not target.exists():
        return CompanionProbeResult(ok=False, path=target, error=missing_error)
    if is_link(target):
        return CompanionProbeResult(
            ok=False, path=target, error="staged companion must not be a symlink"
        )
    executable = companion_executable_for(target)
    if not executable.is_file() or is_link(executable):
        return CompanionProbeResult(
            ok=False, path=target, error=f"companion executable missing: {executable}"
        )

    cdhash: str | None = None
    if verify_codesign and sys.platform == "darwin" and target.suffix == ".app":
        try:
            cs = subprocess.run(
                ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if cs.returncode != 0:
                return CompanionProbeResult(
                    ok=False,
                    path=target,
                    error=f"codesign verification failed: {(cs.stderr or cs.stdout).strip()[:200]}",
                )
            info = subprocess.run(
                ["/usr/bin/codesign", "-dvv", str(target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            for line in (info.stderr or "").splitlines():
                if line.startswith("CDHash="):
                    cdhash = line.split("=", 1)[1].strip()
                    break
        except (OSError, subprocess.SubprocessError) as exc:
            return CompanionProbeResult(
                ok=False, path=target, error=f"codesign check failed: {exc}"
            )

    try:
        proc = subprocess.run(
            [str(executable), PROBE_CLI_FLAG],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CompanionProbeResult(ok=False, path=target, error=f"probe failed: {exc}")

    if proc.returncode != 0:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"probe exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}",
        )

    probe_json: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith(PROBE_MARKER):
            try:
                parsed = json.loads(line[len(PROBE_MARKER) :])
                if isinstance(parsed, dict):
                    probe_json = parsed
                    break
            except json.JSONDecodeError:
                pass
    if probe_json is None:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error="probe output missing LOCAL_OPERATOR_COMPUTER_PROBE JSON marker",
        )
    if probe_json.get("ok") is not True or probe_json.get("proto") != PROTO_VERSION:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"probe contract mismatch: {probe_json!r}",
        )
    if probe_json.get("bundle_id") != BUNDLE_ID:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"unexpected bundle_id: {probe_json.get('bundle_id')!r}",
        )
    return CompanionProbeResult(
        ok=True,
        path=target,
        proto=int(probe_json["proto"]),
        platform=str(probe_json.get("platform", "")),
        arch=str(probe_json.get("arch", "")),
        bundle_id=str(probe_json.get("bundle_id", "")),
        version=str(probe_json.get("version", "")),
        cdhash=cdhash,
    )


def _unredirected_user_config_dir() -> Path | None:
    """Return the real login user's unredirected ``~/.local-operator`` root, or ``None``.

    Uses ``pwd.getpwuid(os.getuid()).pw_dir`` on POSIX so isolated tests or QA
    runs redirecting ``HOME`` or ``LOCAL_OPERATOR_CONFIG_DIR`` fail closed
    rather than letting macOS LaunchServices drop caller environment variables.
    """
    if os.name != "posix":
        return None
    try:
        import pwd

        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
    except (ImportError, KeyError, OSError):
        return None
    if not pw_dir:
        return None
    try:
        return (Path(pw_dir) / DEFAULT_CONFIG_DIRNAME).expanduser().resolve()
    except (OSError, RuntimeError):
        return None


def should_launch_via_macos_open(app_path: Path, root: Path | None = None) -> bool:
    """Return ``True`` when launching via ``/usr/bin/open`` preserves TCC and isolation.

    macOS attributes Accessibility, Input Monitoring, and Screen Recording TCC
    grants to the ``.app`` bundle identity only when launched through
    LaunchServices (``/usr/bin/open``). Direct ``subprocess.Popen`` of the
    mach-o executable causes macOS to attribute TCC to the parent Python or
    terminal process instead.

    Because ``/usr/bin/open`` drops caller environment variables on app
    activation, LaunchServices is safe only when the effective config root and
    ``HOME`` both resolve to the real login user's unredirected
    ``~/.local-operator`` directory. Live ``lop`` sessions export
    ``LOCAL_OPERATOR_CONFIG_DIR=~/.local-operator`` and pass
    ``root=~/.local-operator``; both resolve to the unredirected default and
    qualify, whereas any redirected test/QA run falls back to direct execution.
    """
    if sys.platform != "darwin" or app_path.suffix != ".app":
        return False
    real_default = _unredirected_user_config_dir()
    if real_default is None:
        return False
    try:
        effective_root = (root if root is not None else default_config_dir()).expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    if effective_root != real_default:
        return False
    env_home = os.environ.get("HOME", "").strip()
    if env_home:
        try:
            home_default = (Path(env_home) / DEFAULT_CONFIG_DIRNAME).expanduser().resolve()
        except (OSError, RuntimeError):
            return False
        if home_default != real_default:
            return False
    return True


def _unredirected_default_config_dir() -> Path:
    """Return the real login user's unredirected ``~/.local-operator`` root.

    Uses ``pwd.getpwuid(os.getuid()).pw_dir`` on POSIX so isolated tests that
    redirect ``HOME`` and/or ``LOCAL_OPERATOR_CONFIG_DIR`` never mistake their
    temporary root for the operator's live default companion daemon.
    """
    if os.name == "posix":
        try:
            import pwd

            return (Path(pwd.getpwuid(os.getuid()).pw_dir) / DEFAULT_CONFIG_DIRNAME).resolve()
        except (ImportError, KeyError, OSError):
            pass
    return (Path.home() / DEFAULT_CONFIG_DIRNAME).resolve()


#: Companion executable basenames across platforms: the macOS ``.app`` bundle
#: binary (``LocalOperatorComputer``), the Linux standalone binary and the
#: Windows one (``local-operator-computer.exe``).
_COMPANION_EXE_NAMES: tuple[str, ...] = (
    "LocalOperatorComputer",
    "local-operator-computer",
    "local-operator-computer.exe",
)
_COMPANION_BUNDLE_REL_PREFIX = "Local Operator Computer.app/"
#: Prefixes that make ``<prefix>/<exe>`` a real ``argv[0]`` rather than a path
#: passed as an argument to some other binary (``grep``, ``sh -c``, ``python``).
_COMPANION_PATH_PREFIXES: tuple[str, ...] = ("/", "./", "../", "~/", _COMPANION_BUNDLE_REL_PREFIX)
_DARWIN_ENV_KEY_RE = re.compile(r"(?:^| )([A-Za-z_][A-Za-z0-9_%.-]*)=")
_REAL_SUBPROCESS_POPEN = subprocess.Popen
_REAL_SUBPROCESS_RUN = subprocess.run


def _run_ps_command(args: Sequence[str]) -> str | None:
    """Run a read-only ``ps`` command without colliding with ``subprocess.Popen`` patches."""
    try:
        if subprocess.run is not _REAL_SUBPROCESS_RUN:
            proc = subprocess.run(
                list(args),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            return proc.stdout if proc.returncode == 0 else None
        with _REAL_SUBPROCESS_POPEN(
            list(args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as proc:
            try:
                stdout, _ = proc.communicate(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return None
            return stdout if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _list_posix_processes() -> str | None:
    """Return stdout from ``ps -ww -axo pid=,command=`` without colliding with Popen patches."""
    return _run_ps_command(["ps", "-ww", "-axo", "pid=,command="])


def _extract_companion_args(command: str) -> str | None:
    """Return trailing args if ``command`` invokes the companion binary, else ``None``.

    Recognises every platform's companion executable (see
    :data:`_COMPANION_EXE_NAMES`) and handles paths containing spaces such as
    macOS ``/Users/.../Local Operator Computer.app/Contents/MacOS/LocalOperatorComputer``
    or Linux ``/opt/Local Operator/resources/computer/local-operator-computer``,
    while rejecting wrapper/search commands (``grep``, ``sh -c``, ``python``)
    and unrelated executables sharing a prefix (``LocalOperatorComputerHelper``,
    ``local-operator-computer.bak``).
    """
    cmd = command.strip()
    if not cmd:
        return None

    first_tok = cmd.split(None, 1)[0]
    if Path(first_tok).name in _COMPANION_EXE_NAMES:
        return cmd[len(first_tok) :].strip()

    # argv[0] contains a space, so the first whitespace token is not the whole
    # path: look for ``/<exe>`` followed by whitespace or end of command.
    for exe_name in _COMPANION_EXE_NAMES:
        suffix = f"/{exe_name}"
        idx = cmd.find(suffix)
        while idx != -1:
            prefix = cmd[:idx]
            after = cmd[idx + len(suffix) :]
            if not after or after[0].isspace():
                # Verify argv[0] is actually a path to the executable rather than
                # a path passed as an argument to another binary.
                if prefix.startswith(_COMPANION_PATH_PREFIXES) and not (
                    " -" in prefix or " /" in prefix or "'" in prefix or '"' in prefix
                ):
                    return after.strip()
            idx = cmd.find(suffix, idx + 1)
    return None


def _extract_config_dir_arg(args_str: str) -> tuple[bool, Path | None]:
    """Extract an explicit ``--config-dir`` flag from ``ps`` argument text.

    Returns ``(has_flag, path_or_none)``. A malformed/dangling ``--config-dir``
    returns ``(True, None)`` so callers fail closed instead of falling back to
    the default root.
    """
    match = re.search(r"(?:^|\s)--config-dir(?:=|\s+)(.*)$", args_str)
    if match is None:
        if re.search(r"(?:^|\s)--config-dir(?:\s|$)", args_str):
            return True, None
        return False, None
    tail = match.group(1).strip()
    if not tail or tail.startswith("-"):
        return True, None
    if tail[0] in ("'", '"'):
        quote = tail[0]
        end_q = tail.find(quote, 1)
        raw_val = tail[1:end_q] if end_q != -1 else tail[1:]
    else:
        next_opt = re.search(r"\s+--?[A-Za-z]", tail)
        raw_val = tail[: next_opt.start()] if next_opt is not None else tail
    raw_val = raw_val.strip()
    if not raw_val:
        return True, None
    return True, Path(raw_val)


def _parse_darwin_ps_env(ps_e_output: str, command: str) -> dict[str, str] | None:
    """Extract ``KEY=VAL`` env pairs from macOS ``ps -ww -E -p <pid> -o command=``.

    Fails closed (returns ``None``) if the process command prefix no longer
    matches (PID reuse race) or if macOS omitted environment entries (e.g.
    permission/SIP restriction).
    """
    full = ps_e_output.strip()
    cmd = command.strip()
    if not full or not cmd or not full.startswith(cmd):
        return None
    remainder = full[len(cmd) :]
    if not remainder or not remainder[0].isspace():
        return None
    env_tail = remainder.lstrip()
    if not env_tail:
        return None
    matches = list(_DARWIN_ENV_KEY_RE.finditer(env_tail))
    if not matches:
        return None
    env: dict[str, str] = {}
    for idx, match in enumerate(matches):
        key = match.group(1)
        val_start = match.end()
        val_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(env_tail)
        env[key] = env_tail[val_start:val_end]
    return env


def _parse_proc_environ(raw: bytes) -> dict[str, str] | None:
    """Parse NUL-delimited ``/proc/<pid>/environ`` bytes into a mapping."""
    if not raw:
        return None
    env: dict[str, str] = {}
    for entry in raw.split(b"\x00"):
        if not entry or b"=" not in entry:
            continue
        key_b, val_b = entry.split(b"=", 1)
        key = os.fsdecode(key_b)
        val = os.fsdecode(val_b)
        if key:
            env[key] = val
    return env if env else None


def _read_process_env(pid: int, command: str) -> Mapping[str, str] | None:
    """Inspect a candidate companion PID's environment, failing closed on error."""
    if sys.platform == "darwin":
        ps_e = _run_ps_command(["ps", "-ww", "-E", "-p", str(pid), "-o", "command="])
        if not ps_e:
            return None
        return _parse_darwin_ps_env(ps_e, command)
    if sys.platform.startswith("linux"):
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return None
        return _parse_proc_environ(raw)
    return None


def _expand_path_with_home(raw_path: str, home: str) -> Path | None:
    """Expand ``~`` against the candidate process's own ``HOME`` rather than caller's."""
    if raw_path == "~" or raw_path.startswith("~/"):
        if not home or home.startswith("~"):
            return None
        rel = raw_path[2:] if raw_path.startswith("~/") else ""
        return Path(home) / rel if rel else Path(home)
    try:
        return Path(raw_path).expanduser()
    except RuntimeError:
        return None


def _resolve_config_root_from_env(env: Mapping[str, str]) -> Path | None:
    """Resolve a process's effective config root from its environment, or ``None``.

    Matches :func:`local_operator.paths.config_dir` precedence:
    1. Non-empty ``LOCAL_OPERATOR_CONFIG_DIR``
    2. Non-empty ``HOME`` joined with ``.local-operator``
    3. Otherwise ``None`` (fail closed — never guess the caller's default root).
    """
    raw_cfg = env.get(CONFIG_DIR_ENV, "").strip()
    raw_home = env.get("HOME", "").strip()
    if raw_cfg:
        expanded = _expand_path_with_home(raw_cfg, raw_home)
        if expanded is None:
            return None
        try:
            return expanded.resolve()
        except OSError:
            return None
    if raw_home:
        expanded_home = _expand_path_with_home(raw_home, raw_home)
        if expanded_home is None:
            return None
        try:
            return (expanded_home / DEFAULT_CONFIG_DIRNAME).resolve()
        except OSError:
            return None
    return None


def is_companion_process(pid: int) -> bool:
    """Return ``True`` iff ``pid`` is a live Local Operator Computer daemon process.

    Matches every platform's companion executable name (macOS
    ``LocalOperatorComputer``, Linux ``local-operator-computer``, Windows
    ``local-operator-computer.exe``). Verifies the process command via
    ``ps -ww -p <pid> -o command=`` on POSIX and fails closed (``False``) on
    non-POSIX platforms, ``pid == os.getpid()``, transient
    ``--lo-computer-probe`` processes, unrelated binaries, or ``ps`` failures so
    a stale or recycled ``host.json`` PID is never signaled.
    """
    try:
        target_pid = int(pid)
    except (TypeError, ValueError):
        return False
    if target_pid <= 0 or target_pid == os.getpid():
        return False
    if sys.platform == "win32" or os.name != "posix":
        return False
    ps_stdout = _run_ps_command(["ps", "-ww", "-p", str(target_pid), "-o", "command="])
    if not ps_stdout:
        return False
    lines = [line.strip() for line in ps_stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    args_str = _extract_companion_args(lines[0])
    if args_str is None:
        return False
    if re.search(r"(?:^|\s)--lo-computer-probe(?:\s|$)", args_str):
        return False
    return True


def _parse_companion_pids(
    ps_output: str,
    *,
    target_root: Path,
    self_pid: int,
    read_env: Callable[[int, str], Mapping[str, str] | None] | None = None,
) -> list[int]:
    """Parse ``ps -ww -axo pid=,command=`` output into companion PIDs scoped to ``target_root``."""
    resolved_target = target_root.expanduser().resolve()
    env_reader = read_env if read_env is not None else _read_process_env
    matched: list[int] = []
    seen: set[int] = set()
    for raw_line in ps_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid <= 0 or pid == self_pid or pid in seen:
            continue
        command = parts[1]
        args_str = _extract_companion_args(command)
        if args_str is None:
            continue
        # Never treat transient --lo-computer-probe checks as daemon orphans.
        if re.search(r"(?:^|\s)--lo-computer-probe(?:\s|$)", args_str):
            continue
        has_flag, explicit_dir = _extract_config_dir_arg(args_str)
        if has_flag:
            if explicit_dir is None:
                continue
            try:
                if explicit_dir.expanduser().resolve() != resolved_target:
                    continue
            except OSError:
                continue
        else:
            # Redirected daemons are launched as `[exe, "--daemon"]` with config
            # root in env (`LOCAL_OPERATOR_CONFIG_DIR` or `HOME`), so inspect
            # ONLY candidate companion PIDs' env and fail closed if unreadable.
            proc_env = env_reader(pid, command)
            if proc_env is None:
                continue
            effective_root = _resolve_config_root_from_env(proc_env)
            if effective_root is None or effective_root != resolved_target:
                continue
        seen.add(pid)
        matched.append(pid)
    return matched


def find_companion_pids_for_root(root: Path | None = None) -> list[int]:
    """Return running companion PIDs scoped strictly to ``root``.

    Recognises every platform's companion executable name. Inspects POSIX
    processes via ``ps -ww -axo pid=,command=`` (never ``pkill``).
    Processes carrying an explicit ``--config-dir`` match ONLY when that path
    resolves to ``target_root``; processes without ``--config-dir`` have their
    process environment inspected (``ps -ww -E`` on macOS, ``/proc/<pid>/environ``
    on Linux) to resolve ``LOCAL_OPERATOR_CONFIG_DIR`` or ``HOME/.local-operator``
    and fail closed when environment inspection fails or is ambiguous.
    """
    if sys.platform == "win32" or os.name != "posix":
        return []
    ps_stdout = _list_posix_processes()
    if not ps_stdout:
        return []
    target_root = (root if root is not None else default_config_dir()).expanduser().resolve()
    return _parse_companion_pids(
        ps_stdout,
        target_root=target_root,
        self_pid=os.getpid(),
    )


def stop_companion_pids(
    pids: Sequence[int],
    *,
    timeout_s: float = 5.0,
) -> tuple[list[int], list[int]]:
    """Gracefully ``SIGTERM`` companion PIDs and poll up to ``timeout_s``.

    Returns ``(stopped_pids, still_alive_pids)``. Never signals ``os.getpid()``.
    """
    self_pid = os.getpid()
    unique_pids: list[int] = []
    seen: set[int] = set()
    for raw_pid in pids:
        pid = int(raw_pid)
        if pid <= 0 or pid == self_pid or pid in seen:
            continue
        seen.add(pid)
        if state_store.pid_alive(pid):
            unique_pids.append(pid)

    if not unique_pids:
        return [], []

    signaled: list[int] = []
    unsignaled_alive: list[int] = []
    for pid in unique_pids:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
        except ProcessLookupError:
            continue
        except OSError:
            if state_store.pid_alive(pid):
                unsignaled_alive.append(pid)

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    pending = list(signaled)
    while pending:
        pending = [pid for pid in pending if state_store.pid_alive(pid)]
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(0.1)

    still_alive_set = set(unsignaled_alive) | {pid for pid in pending if state_store.pid_alive(pid)}
    stopped = [pid for pid in signaled if pid not in still_alive_set]
    still_alive = [pid for pid in unique_pids if pid in still_alive_set]
    return stopped, still_alive


def _record_identity(record: ComputerHostState) -> tuple[int, int, str, str]:
    return (record.pid, record.port, record.instance_id, record.session_key)


#: Mutating ``/apps`` operations that change desktop focus or window state.
_WINDOW_MUTATING_APPS_OPS: frozenset[str] = frozenset(
    {"focus", "launch", "move", "resize", "minimize", "zoom", "close"}
)


def _is_mutating(endpoint: str, params: Mapping[str, Any]) -> bool:
    if endpoint in _MUTATING_ENDPOINTS:
        return True
    if endpoint == "/apps" and params.get("operation") in _WINDOW_MUTATING_APPS_OPS:
        return True
    return False


def _shows_cursor(endpoint: str, params: Mapping[str, Any]) -> bool:
    return endpoint in ("/act", "/batch", "/observe") or (
        endpoint == "/apps" and params.get("operation") in _WINDOW_MUTATING_APPS_OPS
    )


def _cursor_intent_header(
    endpoint: str, params: Mapping[str, Any], intent: str | None
) -> str | None:
    # Proto 1 rejects extra JSON fields. Older companions ignore this optional
    # display-only header. Never attach it to health, setup, leases or polling.
    if not _shows_cursor(endpoint, params):
        return None
    # Reject rather than truncate: a fragment can misstate the action. Python
    # counts Unicode code points; isprintable excludes surrogates, controls and
    # bidi overrides, so 80 scalars encode to at most 320 UTF-8 bytes.
    if (
        not isinstance(intent, str)
        or len(intent) > 80
        or not intent.isprintable()
        or not intent.strip()
    ):
        return None
    return base64.b64encode(intent.encode("utf-8")).decode("ascii")


def _unbound_direct_action_kinds(endpoint: str, params: Mapping[str, Any]) -> list[str]:
    """Action kinds in an ``/act`` or ``/batch`` payload that need ``direct_actions``.

    An action is frame-less when it omits ``observation_id``, or is a pointer
    action that omits ``frame_id``. Only those need the capability; actions
    bound to an observation/frame work on every proto 1 companion.
    """
    if endpoint == "/act":
        raw_actions: Sequence[Any] = (params.get("action"),)
    elif endpoint == "/batch":
        actions = params.get("actions")
        raw_actions = actions if isinstance(actions, (list, tuple)) else ()
    else:
        return []
    unbound: list[str] = []
    for raw in raw_actions:
        if not isinstance(raw, Mapping):
            continue
        kind = str(raw.get("kind") or "")
        observation_id = raw.get("observation_id")
        frame_id = raw.get("frame_id")
        has_observation = isinstance(observation_id, str) and bool(observation_id.strip())
        has_frame = isinstance(frame_id, str) and bool(frame_id.strip())
        if not has_observation or (kind in _DIRECT_POINTER_ACTION_KINDS and not has_frame):
            unbound.append(kind or "unknown")
    return unbound


def _has_normalized_target_keys(payload: Mapping[str, Any]) -> bool:
    """True when one serialized action payload carries any normalized ``(u, v)`` key."""
    if any(key in payload for key in NORMALIZED_TARGET_KEYS):
        return True
    waypoints = payload.get("waypoints")
    return isinstance(waypoints, list) and any(
        isinstance(wp, Mapping) and ("u" in wp or "v" in wp) for wp in waypoints
    )


def _strip_normalized_request_params(
    endpoint: str, params: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Drop normalized target keys from an ``/act`` or ``/batch`` request payload.

    Applied at the live capability boundary in :meth:`ComputerHostClient.call` so a
    companion that does not advertise ``normalized_points`` never receives unknown
    action keys (its strict ``checkAllowedKeys`` would reject the whole request).
    """
    if endpoint == "/act":
        action = params.get("action")
        if not isinstance(action, Mapping) or not _has_normalized_target_keys(action):
            return params
        return {**params, "action": strip_normalized_targets_payload(action)}
    if endpoint == "/batch":
        actions = params.get("actions")
        if not isinstance(actions, (list, tuple)):
            return params
        changed = False
        cleaned_actions: list[Any] = []
        for item in actions:
            if isinstance(item, Mapping) and _has_normalized_target_keys(item):
                cleaned_actions.append(strip_normalized_targets_payload(item))
                changed = True
            else:
                cleaned_actions.append(item)
        if not changed:
            return params
        return {**params, "actions": cleaned_actions}
    return params


def _serialize_action_for_host(
    action: ComputerAction, *, capabilities: Any | None = None
) -> dict[str, Any]:
    """Serialize a ``ComputerAction`` for ``/act`` and ``/batch`` wire delivery.

    The Swift macOS companion validates every incoming action with strict
    ``checkAllowedKeys`` allowlists and rejects unknown fields with
    ``400 invalid_params``. Omitting default ``KeyAction.simultaneous=True``
    and ``DragAction.cancel=False`` preserves wire compatibility with strict
    hosts while keeping explicit non-default overrides intact. When the host's
    advertised ``capabilities`` are given and omit ``normalized_points``, the
    additive ``u``/``v`` target keys are dropped so legacy companions never see
    them (the untouched integer coordinates stay authoritative).
    """
    payload = action.model_dump(mode="json", exclude_none=True)
    if isinstance(action, KeyAction) and payload.get("simultaneous") is True:
        payload.pop("simultaneous", None)
    if isinstance(action, DragAction) and payload.get("cancel") is False:
        payload.pop("cancel", None)
    if isinstance(action, (TripleClickAction, MouseDownAction, MouseUpAction)) and not payload.get(
        "modifiers"
    ):
        payload.pop("modifiers", None)
    if capabilities is not None and NORMALIZED_POINTS_CAPABILITY not in capabilities:
        payload = strip_normalized_targets_payload(payload)
    return payload


class ComputerHostClient:
    """Authenticated ``proto: 1`` loopback HTTP/1.1 client for agent tool calls."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        staged_path: Path | None = None,
        verify_codesign: bool = True,
        health_cache_ttl_s: float = HEALTH_CACHE_TTL_S,
    ) -> None:
        self._root = root
        self._staged_path = staged_path
        self._verify_codesign = verify_codesign
        self._health_cache_ttl_s = max(0.0, float(health_cache_ttl_s))
        # Persistent keep-alive HTTP/1.1 client pool pinned to one
        # (pid, port, instance_id, session_key) identity and event loop.
        self._http_client: httpx.AsyncClient | None = None
        self._http_client_loop: asyncio.AbstractEventLoop | None = None
        self._http_client_identity: tuple[int, int, str, str] | None = None
        # TTL cache for verified GET /health AND ComputerHostState on the
        # pinned host identity — eliminates per-RPC sync host.json disk reads
        # while invalidating immediately on connect/401/409/timeout/TTL expiry.
        self._verified_health_identity: tuple[int, int, str, str] | None = None
        self._verified_health_until: float = 0.0
        self._cached_live_state: ComputerHostState | None = None
        self._cached_state_stat: tuple[int, int, int, int] | None = None

    async def __aenter__(self) -> "ComputerHostClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        del exc_info
        await self.aclose()

    @property
    def root(self) -> Path | None:
        return self._root

    def _read_state(self) -> ComputerHostState | None:
        return state_store.read(self._root)

    def _base_url(self, current: ComputerHostState) -> str:
        # Hardcoded loopback host: discovery records carry only an integer port.
        return f"http://127.0.0.1:{current.port}"

    def _health_headers(self, current: ComputerHostState) -> dict[str, str]:
        return {HEADER_SESSION_KEY: current.session_key}

    def _post_headers(self, current: ComputerHostState) -> dict[str, str]:
        return {
            HEADER_SESSION_KEY: current.session_key,
            HEADER_INSTANCE_ID: current.instance_id,
            "Content-Type": "application/json",
        }

    def _invalidate_health_cache(self) -> None:
        self._verified_health_identity = None
        self._verified_health_until = 0.0
        self._cached_live_state = None
        self._cached_state_stat = None

    def _is_health_cached(self, current: ComputerHostState) -> bool:
        if self._health_cache_ttl_s <= 0.0:
            return False
        return (
            self._verified_health_identity == _record_identity(current)
            and time.monotonic() < self._verified_health_until
        )

    def _mark_health_verified(self, current: ComputerHostState) -> None:
        if self._health_cache_ttl_s <= 0.0:
            return
        self._verified_health_identity = _record_identity(current)
        self._verified_health_until = time.monotonic() + self._health_cache_ttl_s
        self._cached_live_state = current
        try:
            st = os.stat(state_store.state_path(self._root))
            self._cached_state_stat = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            self._cached_state_stat = None

    async def _reset_pooled_client(self) -> None:
        client = self._http_client
        loop = self._http_client_loop
        self._http_client = None
        self._http_client_loop = None
        self._http_client_identity = None
        if client is not None and not client.is_closed:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is None or loop is None or loop is running:
                try:
                    await client.aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def aclose(self) -> None:
        """Close the pooled loopback HTTP/1.1 client and clear cached health."""
        self._invalidate_health_cache()
        await self._reset_pooled_client()

    async def _get_pooled_client(self, current: ComputerHostState) -> httpx.AsyncClient:
        """Return a persistent HTTP/1.1 keep-alive client pinned to ``current`` and this loop."""
        loop = asyncio.get_running_loop()
        ident = _record_identity(current)
        existing = self._http_client
        if (
            existing is not None
            and not existing.is_closed
            and self._http_client_loop is loop
            and self._http_client_identity == ident
        ):
            return existing
        await self._reset_pooled_client()
        new_client = httpx.AsyncClient(
            base_url=self._base_url(current),
            timeout=httpx.Timeout(DEFAULT_CALL_TIMEOUT_S),
            limits=httpx.Limits(
                max_keepalive_connections=4,
                max_connections=8,
                keepalive_expiry=30.0,
            ),
            follow_redirects=False,
            trust_env=False,
        )
        self._http_client = new_client
        self._http_client_loop = loop
        self._http_client_identity = ident
        return new_client

    async def probe_health(
        self,
        current: ComputerHostState,
        *,
        deadline: float | None = None,
    ) -> HealthResponse:
        """Bounded ``GET /health`` probe with at most one retry on timeout."""
        loop = asyncio.get_running_loop()
        budgets = (HEALTH_PROBE_TIMEOUT_S, HEALTH_RETRY_TIMEOUT_S)
        last_exc: Exception | None = None
        for attempt, budget in enumerate(budgets):
            if attempt > 0:
                # Abandon retry early if host.json rotated to a new instance.
                latest = self._read_state()
                if latest is not None and _record_identity(latest) != _record_identity(current):
                    self._invalidate_health_cache()
                    await self._reset_pooled_client()
                    raise ComputerPreDeliveryFailure("host.json rotated during health retry")
                sleep_s = HEALTH_RETRY_BACKOFF_S
                if deadline is not None:
                    sleep_s = min(sleep_s, max(0.0, deadline - loop.time()))
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

            req_timeout = budget
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    self._invalidate_health_cache()
                    raise ComputerPreDeliveryFailure(
                        "computer host deadline exhausted before health probe"
                    )
                req_timeout = min(req_timeout, remaining)

            try:
                client = await self._get_pooled_client(current)
                resp = await client.get(
                    "/health",
                    headers=self._health_headers(current),
                    timeout=httpx.Timeout(req_timeout),
                )
            except httpx.TimeoutException as exc:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                last_exc = exc
                continue
            except httpx.ConnectError as exc:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer is not answering on 127.0.0.1:{current.port}"
                ) from exc
            except httpx.HTTPError as exc:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer health probe failed: {exc}"
                ) from exc

            if resp.status_code == 401:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerPreDeliveryFailure(
                    "Local Operator Computer rejected the state-file session key"
                )
            if resp.status_code != 200:
                self._invalidate_health_cache()
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer /health returned HTTP {resp.status_code}"
                )
            try:
                health = parse_health_bytes(resp.content)
            except Exception as exc:  # noqa: BLE001
                self._invalidate_health_cache()
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer /health returned invalid JSON: {exc}"
                ) from exc

            if health.instance_id != current.instance_id:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerPreDeliveryFailure(
                    "Local Operator Computer instance_id mismatch (host restarted or port recycled)"
                )
            if not health.ok or not health.ready:
                self._invalidate_health_cache()
                raise ComputerPreDeliveryFailure("Local Operator Computer reported not ready")
            self._mark_health_verified(current)
            return health

        self._invalidate_health_cache()
        raise ComputerPreDeliveryFailure(f"Local Operator Computer /health timed out: {last_exc}")

    async def launch_verified_companion(
        self,
        *,
        timeout_s: float = LAUNCH_READY_TIMEOUT_S,
        extra_args: Sequence[str] = ("--daemon",),
    ) -> ComputerHostState:
        """Explicitly verify and launch the staged companion binary, awaiting readiness."""
        probe = await asyncio.to_thread(
            verify_staged_companion,
            self._staged_path,
            verify_codesign=self._verify_codesign,
        )
        if not probe.ok:
            raise ComputerHostUnreachable(f"Cannot launch Local Operator Computer: {probe.error}")

        live, current = state_store.liveness(self._root)
        matching_pids = await asyncio.to_thread(find_companion_pids_for_root, self._root)
        version_drifted = bool(
            current is not None
            and probe.version
            and current.app_version
            and current.app_version != probe.version
        )
        stop_timeout = min(5.0, max(0.1, float(timeout_s)))

        if live is Liveness.FRESH and current is not None and not version_drifted:
            orphan_pids = [pid for pid in matching_pids if pid != current.pid]
            if orphan_pids:
                await asyncio.to_thread(stop_companion_pids, orphan_pids, timeout_s=stop_timeout)
            try:
                probe_deadline = asyncio.get_running_loop().time() + min(timeout_s, 3.0)
                await self.probe_health(current, deadline=probe_deadline)
                return current
            except ComputerHostUnreachable:
                # Fresh record failed live /health; stop it and launch cleanly below.
                pass

        stale_pids: list[int] = []
        # Verify record.pid actually belongs to a LocalOperatorComputer binary
        # before signaling so a stale or recycled host.json PID never kills an
        # unrelated process.
        if (
            current is not None
            and state_store.pid_alive(current.pid)
            and await asyncio.to_thread(is_companion_process, current.pid)
        ):
            stale_pids.append(current.pid)
        for pid in matching_pids:
            if pid not in stale_pids:
                stale_pids.append(pid)

        replaced_pid: int | None = (
            current.pid if (current is not None and current.pid in stale_pids) else None
        )
        replaced_instance_id: str | None = current.instance_id if current is not None else None

        if stale_pids:
            _, still_alive = await asyncio.to_thread(
                stop_companion_pids, stale_pids, timeout_s=stop_timeout
            )
            if still_alive:
                logger.warning(
                    "stale LocalOperatorComputer pid(s) %s did not exit before relaunch",
                    still_alive,
                )
        if current is not None or state_store.state_path(self._root).exists():
            state_store.remove(self._root)
        self._invalidate_health_cache()
        await self._reset_pooled_client()

        executable = companion_executable_for(probe.path)
        env = dict(os.environ)
        if self._root is not None:
            env["LOCAL_OPERATOR_CONFIG_DIR"] = str(self._root)

        # Use `/usr/bin/open -g -n -a` on macOS for the real unredirected user
        # root so LaunchServices attributes TCC permissions to the `.app` bundle
        # (`-n` avoids silent no-ops when a lingering registration exists). Any
        # redirected `root`, `LOCAL_OPERATOR_CONFIG_DIR`, or `HOME` spawns the
        # binary directly so LaunchServices never drops isolated env vars.
        if should_launch_via_macos_open(probe.path, self._root):
            cmd = ["/usr/bin/open", "-g", "-n", "-a", str(probe.path), "--args", *extra_args]
        else:
            cmd = [str(executable), *extra_args]

        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            raise ComputerHostUnreachable(
                f"Failed to launch Local Operator Computer: {exc}"
            ) from exc

        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            live, candidate = state_store.liveness(self._root)
            if live is Liveness.FRESH and candidate is not None:
                if replaced_pid is not None and candidate.pid == replaced_pid:
                    await asyncio.sleep(0.15)
                    continue
                if (
                    replaced_instance_id is not None
                    and candidate.instance_id == replaced_instance_id
                ):
                    await asyncio.sleep(0.15)
                    continue
                if (
                    probe.version
                    and candidate.app_version
                    and candidate.app_version != probe.version
                ):
                    await asyncio.sleep(0.15)
                    continue
                try:
                    await self.probe_health(candidate, deadline=deadline)
                    return candidate
                except ComputerHostUnreachable:
                    pass
            await asyncio.sleep(0.15)
        raise ComputerHostUnreachable(
            f"Local Operator Computer did not become ready within {timeout_s:.1f}s"
        )

    async def _discover_live_state(
        self,
        *,
        auto_start: bool,
        deadline: float,
    ) -> ComputerHostState:
        # Fast path: reuse verified ComputerHostState within the 5s health TTL
        # with zero sync host.json opens/reads per RPC (invalidated on any
        # connect/401/409/timeout/instance error or TTL expiry).
        cached = self._cached_live_state
        if (
            cached is not None
            and self._health_cache_ttl_s > 0.0
            and time.monotonic() < self._verified_health_until
            and self._verified_health_identity == _record_identity(cached)
        ):
            stat_valid = False
            if self._cached_state_stat is not None:
                try:
                    st = os.stat(state_store.state_path(self._root))
                    stat_valid = (
                        st.st_dev,
                        st.st_ino,
                        st.st_mtime_ns,
                        st.st_size,
                    ) == self._cached_state_stat
                except OSError:
                    stat_valid = False
            else:
                # In-memory test doubles may not write host.json; invalidate if
                # a real host.json now exists on disk.
                stat_valid = not state_store.state_path(self._root).exists()
            if stat_valid and cached.proto == PROTO_VERSION:
                return cached
            self._invalidate_health_cache()
        live, current = state_store.liveness(self._root)
        if current is None or live is Liveness.ABSENT:
            self._invalidate_health_cache()
            if auto_start:
                remaining = max(1.0, deadline - asyncio.get_running_loop().time())
                return await self.launch_verified_companion(
                    timeout_s=min(LAUNCH_READY_TIMEOUT_S, remaining)
                )
            raise ComputerHostUnreachable(
                "Local Operator Computer is not running (no live host.json). "
                "Start it with 'lop computer start' or open the desktop app."
            )
        if current.proto != PROTO_VERSION:
            raise ComputerHostError(
                ErrorCode.PROTO_MISMATCH.value,
                f"Local Operator Computer protocol mismatch: host proto={current.proto}, "
                f"expected proto={PROTO_VERSION}. Update Local Operator Computer.",
                retryable=False,
                http_status=426,
            )
        return current

    def _live_capabilities(self) -> frozenset[str] | None:
        """Advertised capabilities of the live/cached host (``None`` when unknown)."""
        host = self._cached_live_state or self._read_state()
        caps = getattr(host, "capabilities", None)
        if isinstance(caps, (list, tuple, set, frozenset)):
            return frozenset(caps)
        return None

    def _validate_actions_for_host(
        self,
        actions: Sequence[ComputerAction],
    ) -> None:
        """Fail fast on macOS unsupported keys (f21-f24) or missing live capabilities."""
        host = self._cached_live_state or self._read_state()
        platform = host.platform if host is not None else sys.platform
        caps = set(host.capabilities) if (host is not None and host.capabilities) else None
        for action in actions:
            if isinstance(action, KeyAction):
                bad_keys = unsupported_keys_for_platform(action, platform)
                if bad_keys:
                    raise ComputerHostError(
                        ErrorCode.UNSUPPORTED_KEY.value,
                        f"Unsupported key(s) on {platform}: {', '.join(bad_keys)}",
                        retryable=False,
                        details={"keys": list(bad_keys), "platform": platform},
                        http_status=400,
                    )
                if action.phase != "press" and caps is not None and "key_phases" not in caps:
                    raise ComputerHostError(
                        ErrorCode.CAPABILITY_UNSUPPORTED.value,
                        "Host does not advertise 'key_phases' capability for KeyAction.phase.",
                        retryable=False,
                        details={"capability": "key_phases", "phase": action.phase},
                        http_status=400,
                    )
            elif isinstance(action, DragAction):
                if action.waypoints and caps is not None and "drag_waypoints" not in caps:
                    raise ComputerHostError(
                        ErrorCode.CAPABILITY_UNSUPPORTED.value,
                        "Host does not advertise 'drag_waypoints' capability for "
                        "DragAction.waypoints.",
                        retryable=False,
                        details={"capability": "drag_waypoints"},
                        http_status=400,
                    )

    async def call(
        self,
        endpoint: str,
        params: Mapping[str, Any],
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        auto_start: bool = False,
        cursor_intent: str | None = None,
        cursor_scope: CursorScope = "app",
        pinned_instance: str | None = None,
    ) -> dict[str, Any]:
        """Execute one authenticated ``POST`` RPC call as ``invocation_source="agent_tool"``.

        Guarantees:
        - ``invocation_source`` is unconditionally ``"agent_tool"`` (never ``direct_ui``).
        - Rediscovers and retries ONCE ONLY when a definite pre-delivery failure
          occurs (health probe failure or ``ConnectError`` before dispatch).
        - NEVER replays mutating requests after dispatch begins.
        """
        if not endpoint.startswith("/"):
            raise ValueError(f"endpoint must start with '/': {endpoint!r}")
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")

        mutating = _is_mutating(endpoint, params)
        cursor_header = _cursor_intent_header(endpoint, params, cursor_intent)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1.0, float(timeout_s))
        rediscovered = False

        while True:
            current = await self._discover_live_state(auto_start=auto_start, deadline=deadline)
            if pinned_instance is not None and current.instance_id != pinned_instance:
                # A replacement host has not passed the background capability check.
                raise ComputerHostError(
                    ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    "Computer host changed during preflight.",
                )
            if NORMALIZED_POINTS_CAPABILITY not in (current.capabilities or ()):
                # The companion validates every action key with strict allowlists;
                # send it only what it understands (legacy integer coordinates).
                params = _strip_normalized_request_params(endpoint, params)
            unbound_direct = _unbound_direct_action_kinds(endpoint, params)
            if unbound_direct and DIRECT_ACTIONS_CAPABILITY not in (current.capabilities or ()):
                # Older companions (e.g. 0.80.14) require observation_id on every
                # action and frame_id on pointer actions; refuse before sending a
                # payload the host would reject with invalid_params, and tell the
                # agent how to proceed.
                raise ComputerHostError(
                    ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    "Local Operator Computer does not advertise the 'direct_actions' "
                    "capability, so it cannot run actions without observation binding "
                    f"({', '.join(sorted(set(unbound_direct)))}). Call "
                    "computer(op='observe', app_id=...) first and pass the returned "
                    "observation_id (plus frame_id for pointer actions), or update "
                    "Local Operator Computer to a build with 'direct_actions'.",
                    retryable=False,
                    details={
                        "capability": DIRECT_ACTIONS_CAPABILITY,
                        "actions": sorted(set(unbound_direct)),
                        "next_step": "observe_first_or_update_companion",
                        "app_version": current.app_version,
                    },
                    http_status=400,
                )
            if requests_pointer_history(endpoint, params) and USER_POINTER_CAPABILITY not in (
                current.capabilities or ()
            ):
                # The companion only understands and returns the passive pointer
                # context when it advertises 'user_pointer'. Older companions drop
                # unknown params silently, so the request would succeed with no
                # trail; refuse loudly instead and tell the caller to omit the field.
                raise ComputerHostError(
                    ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    "Local Operator Computer does not advertise the 'user_pointer' "
                    "capability, so observe cannot return a pointer_trail "
                    "(pointer_history_s). Omit pointer_history_s or update Local "
                    "Operator Computer to a build with 'user_pointer'.",
                    retryable=False,
                    details={
                        "capability": USER_POINTER_CAPABILITY,
                        "next_step": "omit_pointer_history_s_or_update_companion",
                        "app_version": current.app_version,
                    },
                    http_status=400,
                )
            if not self._is_health_cached(current):
                try:
                    await self.probe_health(current, deadline=deadline)
                except ComputerPreDeliveryFailure:
                    if not rediscovered:
                        latest = self._read_state()
                        if latest is not None and _record_identity(latest) != _record_identity(
                            current
                        ):
                            rediscovered = True
                            continue
                        if auto_start:
                            rediscovered = True
                            remaining = max(1.0, deadline - loop.time())
                            await self.launch_verified_companion(
                                timeout_s=min(LAUNCH_READY_TIMEOUT_S, remaining)
                            )
                            continue
                    raise

            request_id = uuid.uuid4().hex
            # Unconditionally stamp agent_tool — never trust caller overrides.
            envelope = {
                "proto": PROTO_VERSION,
                "request_id": request_id,
                "invocation_source": "agent_tool",
                "session_id": session_id,
                "turn_id": turn_id,
                "worker_id": worker_id,
                "lease_id": lease_id,
                "params": dict(params),
            }
            body = encode_strict_json(envelope)
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ComputerHostError(
                    ErrorCode.TIMEOUT.value,
                    f"computer RPC '{endpoint}' deadline exhausted before send",
                    retryable=not mutating,
                    http_status=504,
                )

            try:
                client = await self._get_pooled_client(current)
                # Per request, never on the pooled client shared by workers.
                headers = self._post_headers(current)
                if cursor_header is not None:
                    headers["X-Lop-Cursor-Intent"] = cursor_header
                # Presentation only. Even a desktop lease request never carries a label.
                if cursor_scope == "desktop" and (
                    _shows_cursor(endpoint, params)
                    or (
                        endpoint == "/lease"
                        and params.get("operation") == "acquire"
                        and params.get("mode") in ("input", "stream")
                    )
                ):
                    headers["X-Lop-Cursor-Scope"] = "desktop"
                resp = await client.post(
                    endpoint,
                    content=body,
                    headers=headers,
                    timeout=httpx.Timeout(remaining),
                )
            except httpx.ConnectError as exc:
                # ConnectError is a definite pre-delivery failure (no bytes reached host).
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                if not rediscovered:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer refused connection on 127.0.0.1:{current.port}"
                ) from exc
            except httpx.TimeoutException as exc:
                # NEVER replay after a request was dispatched: mutating side effects
                # may already have occurred on the desktop.
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerHostError(
                    ErrorCode.TIMEOUT.value,
                    f"Local Operator Computer accepted '{endpoint}' but did not answer "
                    f"within {timeout_s:.1f}s (not replayed).",
                    retryable=not mutating,
                    http_status=504,
                ) from exc
            except httpx.HTTPError as exc:
                # Mid-request disconnect/read error: NEVER replay mutating calls.
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerHostUnreachable(
                    f"Local Operator Computer connection failed during '{endpoint}': {exc}"
                ) from exc

            if resp.status_code == 401:
                # 401 is rejected by pre-dispatch auth middleware before any side effects.
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                if not rediscovered:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue
                raise ComputerHostError(
                    ErrorCode.UNAUTHORIZED.value,
                    "Local Operator Computer rejected the state-file authentication key.",
                    retryable=False,
                    http_status=401,
                )

            try:
                parsed = parse_response_bytes(resp.content)
            except Exception as exc:  # noqa: BLE001
                raise ComputerHostError(
                    ErrorCode.INTERNAL_ERROR.value,
                    "Local Operator Computer returned invalid response "
                    f"(HTTP {resp.status_code}): {exc}",
                    retryable=False,
                    http_status=resp.status_code,
                ) from exc

            # Pre-delivery 409 instance_mismatch / instance_changed from a rotated host:
            # invalidate cached health + pool and rediscover host.json once.
            if resp.status_code == 409 and (
                parsed.instance_id != current.instance_id
                or (
                    not isinstance(parsed, RpcSuccessResponse)
                    and parsed.error.code in _PRE_DELIVERY_409_CODES
                )
            ):
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                if not rediscovered:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue

            if parsed.instance_id != current.instance_id:
                self._invalidate_health_cache()
                await self._reset_pooled_client()
                raise ComputerHostError(
                    ErrorCode.INSTANCE_MISMATCH.value,
                    "Local Operator Computer response instance_id did not match pinned host.",
                    retryable=False,
                    http_status=409,
                )
            if parsed.request_id != request_id:
                raise ComputerHostError(
                    ErrorCode.INTERNAL_ERROR.value,
                    "Local Operator Computer response request_id did not match request.",
                    retryable=False,
                    http_status=502,
                )

            if isinstance(parsed, RpcSuccessResponse):
                return dict(parsed.result)
            raise ComputerHostError(
                parsed.error.code,
                parsed.error.message,
                retryable=parsed.error.retryable,
                details=dict(parsed.error.details),
                http_status=resp.status_code,
            )

    async def status(
        self,
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> HostStatusResult:
        """Strictly read-only status query: NEVER auto-starts the companion."""
        raw = await self.call(
            "/status",
            {},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=timeout_s,
            auto_start=False,
        )
        return HostStatusResult.model_validate(raw)

    async def apps(
        self,
        *,
        operation: AppsOperation | str,
        session_id: str,
        cursor_intent: str | None = None,
        cursor_scope: CursorScope = "app",
        target: Target | None = None,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = True,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> dict[str, Any]:
        validated = AppsParams(
            operation=operation,  # type: ignore[arg-type]
            target=target,
            x=x,
            y=y,
            width=width,
            height=height,
        )
        params: dict[str, Any] = validated.model_dump(mode="json", exclude_none=True)
        return await self.call(
            "/apps",
            params,
            cursor_intent=cursor_intent,
            cursor_scope=cursor_scope,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )

    async def observe(
        self,
        *,
        target: Target | None = None,
        mode: ObserveMode,
        session_id: str,
        cursor_intent: str | None = None,
        cursor_scope: CursorScope = "app",
        base_observation_id: str | None = None,
        max_depth: int | None = None,
        line_budget: int | None = None,
        scale: float | None = None,
        display_id: str | None = None,
        crop: Rect | Mapping[str, Any] | None = None,
        format: ObserveFormat | None = None,
        jpeg_quality: float | None = None,
        max_edge: int | None = None,
        count: int | None = None,
        max_frames: int | None = None,
        after_seq: int | None = None,
        window_ms: int | None = None,
        wait_ms: int | None = None,
        include_ocr: bool | None = None,
        pointer_history_s: float | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = True,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> Observation:
        crop_obj = crop if (crop is None or isinstance(crop, Rect)) else Rect.model_validate(crop)
        # Native Swift ObserveParams decodes ``max_frames`` while older hosts
        # read ``count``; mirror cleanly so burst caps take effect.
        effective_max_frames = (
            int(max_frames)
            if max_frames is not None
            else (int(count) if count is not None else None)
        )
        validated = ObserveParams(
            target=target,
            mode=mode,
            base_observation_id=base_observation_id,
            max_depth=max_depth,
            line_budget=line_budget,
            scale=scale,
            display_id=display_id,
            crop=crop_obj,
            format=format,
            jpeg_quality=float(jpeg_quality) if jpeg_quality is not None else None,
            max_edge=int(max_edge) if max_edge is not None else None,
            count=int(count) if count is not None else None,
            max_frames=effective_max_frames,
            after_seq=int(after_seq) if after_seq is not None else None,
            window_ms=int(window_ms) if window_ms is not None else None,
            wait_ms=int(wait_ms) if wait_ms is not None else None,
            include_ocr=bool(include_ocr) if include_ocr is not None else None,
            pointer_history_s=(float(pointer_history_s) if pointer_history_s is not None else None),
        )
        params: dict[str, Any] = validated.model_dump(mode="json", exclude_none=True)
        raw = await self.call(
            "/observe",
            params,
            cursor_intent=cursor_intent,
            cursor_scope=cursor_scope,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )
        return Observation.model_validate(raw)

    async def act(
        self,
        *,
        action: ComputerAction,
        session_id: str,
        target: Target | None = None,
        settle: SettleMode = "change",
        return_diff: bool = False,
        return_screenshot: bool = False,
        cursor_intent: str | None = None,
        cursor_scope: CursorScope = "app",
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = True,
        timeout_s: float | None = None,
    ) -> Receipt:
        self._validate_actions_for_host([action])
        effective_timeout_s = (
            compute_actions_rpc_timeout_s([action], base_timeout_s=DEFAULT_CALL_TIMEOUT_S)
            if timeout_s is None
            else timeout_s
        )
        params: dict[str, Any] = {
            "action": _serialize_action_for_host(action, capabilities=self._live_capabilities()),
            "settle": settle,
        }
        if target is not None:
            params["target"] = target.model_dump(mode="json", exclude_none=True)
        if return_diff:
            params["return_diff"] = True
        if return_screenshot:
            params["return_screenshot"] = True
        raw = await self.call(
            "/act",
            params,
            cursor_intent=cursor_intent,
            cursor_scope=cursor_scope,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=effective_timeout_s,
        )
        return Receipt.model_validate(raw)

    async def batch(
        self,
        *,
        actions: Sequence[ComputerAction],
        session_id: str,
        target: Target | None = None,
        settle: SettleMode = "change",
        return_diff: bool = False,
        return_screenshot: bool = False,
        cursor_intent: str | None = None,
        cursor_scope: CursorScope = "app",
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = True,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        self._validate_actions_for_host(actions)
        effective_timeout_s = (
            compute_actions_rpc_timeout_s(actions, base_timeout_s=DEFAULT_BATCH_TIMEOUT_S)
            if timeout_s is None
            else timeout_s
        )
        params: dict[str, Any] = {
            "actions": [
                _serialize_action_for_host(a, capabilities=self._live_capabilities())
                for a in actions
            ],
            "settle": settle,
        }
        if target is not None:
            params["target"] = target.model_dump(mode="json", exclude_none=True)
        if return_diff:
            params["return_diff"] = True
        if return_screenshot:
            params["return_screenshot"] = True
        return await self.call(
            "/batch",
            params,
            cursor_intent=cursor_intent,
            cursor_scope=cursor_scope,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=effective_timeout_s,
        )

    async def lease_acquire(
        self,
        *,
        mode: LeaseMode,
        target: Target,
        cursor_scope: CursorScope = "app",
        session_id: str,
        ttl_s: int | None = None,
        capture_stream: CaptureStreamConfig | Mapping[str, Any] | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        auto_start: bool = True,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        if mode not in ("input", "stream", "background"):
            raise ValueError("Invalid lease mode.")
        if ttl_s is not None and (ttl_s < 5 or ttl_s > MAX_LEASE_TTL_S):
            raise ValueError(f"ttl_s must be between 5 and {MAX_LEASE_TTL_S}")
        if capture_stream is not None and mode == "background":
            raise ValueError("capture_stream is not supported on mode='background' leases.")
        params: dict[str, Any] = {
            "operation": "acquire",
            "mode": mode,
            "target": target.model_dump(mode="json", exclude_none=True),
        }
        if ttl_s is not None:
            params["ttl_s"] = int(ttl_s)
        if capture_stream is not None:
            cfg = (
                capture_stream
                if isinstance(capture_stream, CaptureStreamConfig)
                else CaptureStreamConfig.model_validate(capture_stream)
            )
            params["capture_stream"] = cfg.model_dump(mode="json", exclude_none=True)
        instance = None
        if mode == "background":
            if not (target.window_id or "").strip():
                raise ValueError("Background control needs an explicit window_id; list apps first.")
            # Never let an older helper interpret an unfamiliar mode as input. Check
            # the live host (not cached discovery capabilities) and pin both requests.
            host = self._read_state()
            if host is None:
                raise ComputerHostUnreachable("Local Operator Computer is not running.")
            instance = host.instance_id
            status = await self.call(
                "/status",
                {},
                session_id=session_id,
                turn_id=turn_id,
                worker_id=worker_id,
                timeout_s=timeout_s,
                pinned_instance=instance,
            )
            capabilities = status.get("capabilities")
            if (
                status.get("platform") not in ("darwin", "win32")
                or not isinstance(capabilities, list)
                or "background_ax" not in capabilities
            ):
                raise ComputerHostError(
                    ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    "This host does not support background_ax; do not retry as input.",
                )
        result = await self.call(
            "/lease",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            cursor_scope=cursor_scope,
            auto_start=auto_start and mode != "background",
            timeout_s=timeout_s,
            pinned_instance=instance,
        )
        if mode == "background":
            try:
                lease = LeaseInfo.model_validate(result.get("lease"))
            except ValueError:
                lease = None
            if (
                lease is None
                or lease.mode != mode
                or lease.target is None
                or normalize_app_id(lease.target.app_id) != normalize_app_id(target.app_id)
                or lease.target.window_id != target.window_id
                or lease.lease_id != result.get("lease_id")
                or not lease.lease_id.strip()
                or lease.session_id != session_id
                or lease.worker_id != worker_id
                or lease.interrupted
            ):
                # Never adopt a downgraded or unbound lease. Only release by
                # explicit id, never the implicit current holder of the desktop.
                lease_id = result.get("lease_id")
                if isinstance(lease_id, str) and lease_id.strip():
                    try:
                        await self.call(
                            "/lease",
                            {"operation": "release"},
                            lease_id=lease_id,
                            session_id=session_id,
                            turn_id=turn_id,
                            worker_id=worker_id,
                            pinned_instance=instance,
                            timeout_s=timeout_s,
                        )
                    except (ComputerHostError, ComputerHostUnreachable):
                        logger.debug("Failed to release unverified computer lease", exc_info=True)
                raise ComputerHostError(
                    ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    "Host did not confirm the requested background lease and target.",
                )
        return result

    async def lease_update(
        self,
        *,
        lease_id: str,
        action: LeaseUpdateAction,
        session_id: str,
        ttl_s: int | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Renew an active lease or pause/resume its HFR capture stream (300s hard cap)."""
        if action not in ("renew", "pause_stream", "resume_stream"):
            raise ValueError(f"Unsupported lease_update action: {action!r}")
        if ttl_s is not None and (ttl_s < 5 or ttl_s > MAX_LEASE_TTL_S):
            raise ValueError(f"ttl_s must be between 5 and {MAX_LEASE_TTL_S}")
        params: dict[str, Any] = {
            "operation": "update",
            "action": action,
        }
        if ttl_s is not None:
            params["ttl_s"] = int(ttl_s)
        return await self.call(
            "/lease",
            params,
            lease_id=lease_id,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=timeout_s,
        )

    async def lease_renew(
        self,
        *,
        lease_id: str,
        session_id: str,
        ttl_s: int | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        if ttl_s is not None and (isinstance(ttl_s, bool) or ttl_s < 5 or ttl_s > MAX_LEASE_TTL_S):
            raise ValueError(f"ttl_s must be between 5 and {MAX_LEASE_TTL_S}")
        params: dict[str, Any] = {"operation": "renew"}
        if ttl_s is not None:
            params["ttl_s"] = int(ttl_s)
        return await self.call(
            "/lease",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=False,
            timeout_s=timeout_s,
        )

    async def lease_release(
        self,
        *,
        lease_id: str | None,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        return await self.call(
            "/lease",
            {"operation": "release"},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=False,
            timeout_s=timeout_s,
        )

    async def permissions_guide(
        self,
        *,
        permission: PermissionName,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Query permission state/instructions; ``open`` is ALWAYS False for agents."""
        return await self.call(
            "/permissions/guide",
            {"permission": permission, "open": False},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=False,
            timeout_s=timeout_s,
        )

    async def set_cursor_state(
        self,
        *,
        mode: CursorMode,
        session_id: str,
        x: float | None = None,
        y: float | None = None,
        display_id: str | None = None,
        label: str | None = None,
        ttl_ms: int | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Update companion cursor feedback state (``POST /cursor/state``).

        Backwards-compatible with older ``proto: 1`` companions that do not
        implement ``/cursor/state``: returns ``{"supported": False}`` on HTTP
        404/405 or ``capability_unsupported`` instead of failing the caller.
        """
        validated = CursorStateParams(
            mode=mode,
            x=x,
            y=y,
            display_id=display_id,
            label=label,
            ttl_ms=ttl_ms,
        )
        try:
            result = await self.call(
                "/cursor/state",
                validated.model_dump(mode="json", exclude_none=True),
                session_id=session_id,
                turn_id=turn_id,
                worker_id=worker_id,
                lease_id=lease_id,
                auto_start=False,
                timeout_s=timeout_s,
            )
        except ComputerHostError as exc:
            if exc.http_status in (404, 405) or exc.code == ErrorCode.CAPABILITY_UNSUPPORTED.value:
                return {"supported": False}
            raise
        if "supported" not in result:
            return {"supported": True, **result}
        return result

    async def require_screen_recording_capability(
        self,
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
        auto_start: bool = True,
    ) -> str:
        """Verify live ``/status`` advertises ``screen_recording_video`` on one instance."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1.0, float(min(timeout_s, 10.0)))
        host = await self._discover_live_state(auto_start=auto_start, deadline=deadline)
        instance = host.instance_id
        status = await self.call(
            "/status",
            {},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=min(timeout_s, 10.0),
            auto_start=auto_start,
            pinned_instance=instance,
        )
        capabilities = status.get("capabilities")
        if (
            not isinstance(capabilities, (list, tuple))
            or SCREEN_RECORDING_VIDEO_CAPABILITY not in capabilities
        ):
            raise ComputerHostError(
                ErrorCode.CAPABILITY_UNSUPPORTED.value,
                "This host does not support computer screen recording "
                "(`screen_recording_video`); update Local Operator desktop app "
                "(currently macOS only).",
            )
        return instance

    async def record_start(
        self,
        *,
        path: str,
        scope: RecordScope,
        session_id: str,
        app_id: str | None = None,
        window_id: str | None = None,
        fps: int = RECORD_DEFAULT_FPS,
        max_width: int = RECORD_DEFAULT_MAX_WIDTH,
        show_cursor: bool = True,
        timeout_s: int = RECORD_DEFAULT_TIMEOUT_S,
        max_bytes: int = RECORD_DEFAULT_MAX_BYTES,
        record_events: bool = True,
        turn_id: str | None = None,
        worker_id: str | None = None,
        rpc_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        pinned_instance: str | None = None,
    ) -> RecordStartResult:
        """Start an H.264 MP4 screen recording (``POST /record/start``)."""
        instance = pinned_instance
        if instance is None:
            instance = await self.require_screen_recording_capability(
                session_id=session_id,
                turn_id=turn_id,
                worker_id=worker_id,
                timeout_s=rpc_timeout_s,
            )
        params: dict[str, Any] = {
            "path": path,
            "scope": scope,
            "app_id": app_id,
            "window_id": window_id,
            "fps": fps,
            "max_width": max_width,
            "show_cursor": show_cursor,
            "timeout_s": timeout_s,
            "max_bytes": max_bytes,
            "record_events": record_events,
        }
        raw = await self.call(
            "/record/start",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=True,
            timeout_s=rpc_timeout_s,
            pinned_instance=instance,
        )
        return RecordStartResult.model_validate(raw)

    async def record_stop(
        self,
        *,
        session_id: str,
        recording_id: str | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = RECORD_STOP_MIN_RPC_TIMEOUT_S,
    ) -> RecordStopResult:
        """Stop an active recording or collect an auto-stopped receipt (``POST /record/stop``)."""
        clean_id = clean_optional_id("recording_id", recording_id)
        effective_timeout = max(timeout_s, RECORD_STOP_MIN_RPC_TIMEOUT_S)
        instance = await self.require_screen_recording_capability(
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=effective_timeout,
        )
        raw = await self.call(
            "/record/stop",
            {"recording_id": clean_id},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=True,
            timeout_s=effective_timeout,
            pinned_instance=instance,
        )
        return RecordStopResult.model_validate(raw)

    async def record_status(
        self,
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> RecordStatusResult:
        """Query live screen recording status (``POST /record/status``).

        Read-only: never launches the companion.
        """
        instance = await self.require_screen_recording_capability(
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=timeout_s,
            auto_start=False,
        )
        raw = await self.call(
            "/record/status",
            {},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=False,
            timeout_s=timeout_s,
            pinned_instance=instance,
        )
        return RecordStatusResult.model_validate(raw)

    async def open_permissions_guide_direct(
        self,
        *,
        permission: PermissionName,
        session_id: str,
        control_key: str | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Authenticated Desktop UI call to open the native Drag-to-Settings panel.

        ONLY for authenticated Desktop UI server routes (never invoked from
        ``agent_tool``). Stamps ``invocation_source="direct_ui"`` and sends
        ``HEADER_CONTROL_KEY`` when ``control_key`` is available so the
        companion can open System Settings + the docked drag panel.
        """
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1.0, float(timeout_s))
        current = await self._discover_live_state(auto_start=False, deadline=deadline)
        if not self._is_health_cached(current):
            await self.probe_health(current, deadline=deadline)

        request_id = uuid.uuid4().hex
        envelope = {
            "proto": PROTO_VERSION,
            "request_id": request_id,
            "invocation_source": "direct_ui",
            "session_id": session_id,
            "turn_id": None,
            "worker_id": None,
            "lease_id": None,
            "params": {"permission": permission, "open": True},
        }
        headers = self._post_headers(current)
        if control_key:
            headers[HEADER_CONTROL_KEY] = control_key
        body = encode_strict_json(envelope)
        remaining = max(0.5, deadline - loop.time())

        try:
            client = await self._get_pooled_client(current)
            resp = await client.post(
                "/permissions/guide",
                content=body,
                headers=headers,
                timeout=httpx.Timeout(remaining),
            )
        except httpx.TimeoutException as exc:
            raise ComputerHostError(
                ErrorCode.TIMEOUT.value,
                "Local Operator Computer timed out on '/permissions/guide' "
                f"after {timeout_s:.1f}s.",
                retryable=False,
                http_status=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise ComputerHostUnreachable(
                f"Local Operator Computer connection failed during '/permissions/guide': {exc}"
            ) from exc

        try:
            parsed = parse_response_bytes(resp.content)
        except Exception as exc:  # noqa: BLE001
            raise ComputerHostError(
                ErrorCode.INTERNAL_ERROR.value,
                "Local Operator Computer returned invalid response "
                f"(HTTP {resp.status_code}): {exc}",
                retryable=False,
                http_status=resp.status_code,
            ) from exc

        if parsed.instance_id != current.instance_id:
            raise ComputerHostError(
                ErrorCode.INSTANCE_MISMATCH.value,
                "Local Operator Computer response instance_id did not match pinned host.",
                retryable=False,
                http_status=409,
            )
        if parsed.request_id != request_id:
            raise ComputerHostError(
                ErrorCode.INTERNAL_ERROR.value,
                "Local Operator Computer response request_id did not match request.",
                retryable=False,
                http_status=502,
            )
        if isinstance(parsed, RpcSuccessResponse):
            return dict(parsed.result)
        raise ComputerHostError(
            parsed.error.code,
            parsed.error.message,
            retryable=parsed.error.retryable,
            details=dict(parsed.error.details),
            http_status=resp.status_code,
        )


async def release_session_lease_best_effort(
    session_id: str,
    *,
    root: Path | None = None,
    lease_id: str | None = None,
) -> bool:
    """Release any active companion lease held by ``session_id`` without raising."""
    if not session_id or not state_store.available(root):
        return False
    client = ComputerHostClient(root)
    try:
        await client.lease_release(
            lease_id=lease_id,
            session_id=session_id,
            timeout_s=3.0,
        )
        return True
    except Exception:  # noqa: BLE001 - teardown cleanup never masks caller error
        logger.debug("best-effort computer lease release skipped/failed", exc_info=True)
        return False
    finally:
        await client.aclose()


__all__ = [
    "DEFAULT_CALL_TIMEOUT_S",
    "HEALTH_CACHE_TTL_S",
    "HEALTH_PROBE_TIMEOUT_S",
    "HEALTH_RETRY_BACKOFF_S",
    "HEALTH_RETRY_TIMEOUT_S",
    "LAUNCH_READY_TIMEOUT_S",
    "PROBE_CLI_FLAG",
    "PROBE_MARKER",
    "NORMALIZED_POINTS_CAPABILITY",
    "USER_POINTER_CAPABILITY",
    "COMPANION_BIN_ENV",
    "CompanionPathCandidate",
    "CompanionProbeResult",
    "ComputerHostClient",
    "ComputerHostError",
    "ComputerHostUnreachable",
    "ComputerPreDeliveryFailure",
    "companion_executable_for",
    "companion_path_candidates",
    "default_staged_companion_path",
    "discover_companion_path",
    "find_companion_pids_for_root",
    "host_supports_capability",
    "is_companion_process",
    "release_session_lease_best_effort",
    "requests_pointer_history",
    "should_launch_via_macos_open",
    "stop_companion_pids",
    "verify_staged_companion",
]
