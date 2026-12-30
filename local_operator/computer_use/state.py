"""Atomic discovery state for the Local Operator Computer native host.

Mirrors :mod:`local_operator.ui_browser.state` in its own ``run/computer-use``
namespace: ``0600`` ``host.json`` under a ``0700`` directory, written atomically
via temp file + ``os.replace``, and read strictly without creating directories
or touching sockets.

Why a separate namespace from ``run/ui-browser`` and ``run/browser``:
``Local Operator Computer`` (``com.local-operator.computer``) is a standalone
native process with its own lifecycle, heartbeat, TCC grants, and loopback port.
Isolating its record prevents browser cleanup sweeps from disturbing an active
computer-use companion and lets TUI/exec sessions discover it without Electron.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from local_operator.browser_bridge import state as _bridge_state
from local_operator.browser_bridge.state import HeartbeatState

RUN_DIRNAME = "run/computer-use"
STATE_FILENAME = "host.json"

#: Shared heartbeat cadence (15 s publish, 45 s stale) matching the locked
#: proto: 1 contract and the browser bridge / UI host records.
HEARTBEAT_INTERVAL_S = _bridge_state.HEARTBEAT_INTERVAL_S
HEARTBEAT_TIMEOUT_S = _bridge_state.HEARTBEAT_TIMEOUT_S

HOST = "computer"
PROTO_VERSION = 1
BUNDLE_ID = "com.local-operator.computer"

#: Capabilities defined by the locked proto: 1 contract.
KNOWN_CAPABILITIES: frozenset[str] = frozenset(
    {
        "ax",
        "ax_diff",
        "window_screenshot",
        "input",
        "batch",
        "lease",
        "permissions_guide",
        "hud",
        "voice",
        "key_phases",
        "drag_waypoints",
        # Pointer actions may carry resolution-independent normalized (u, v)
        # targets alongside their integer coordinates (Swift companion v0.84.6+).
        "normalized_points",
        "stream_frames",
        "visual_wait",
        "jpeg_observe",
        "vision_ocr",
        # Companion accepts actions without observation_id and pointer actions
        # without frame_id (direct screen-coordinate actions).
        "direct_actions",
        # Companion reports the user's physical pointer (`user_pointer` on
        # status/observe) and its bounded passive trail (`observe.pointer_history_s`
        # -> `pointer_trail`); design §4.14.
        "user_pointer",
    }
)

Liveness = _bridge_state.Liveness
pid_alive = _bridge_state.pid_alive


class ComputerHostState(HeartbeatState):
    """Published discovery record for the native Computer-Use companion host.

    Extends :class:`HeartbeatState` so ``started_at`` and ``heartbeat_at`` use
    the single shared heartbeat mechanism. ``extra="ignore"`` preserves forward
    compatibility when a newer companion publishes additive diagnostic fields.
    """

    model_config = ConfigDict(extra="ignore")

    host: str = HOST
    proto: int = PROTO_VERSION
    instance_id: str = Field(min_length=1, max_length=128)
    pid: int = Field(ge=1)
    port: int = Field(ge=1, le=65535)
    session_key: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    platform: Literal["darwin", "win32", "linux"] = "darwin"
    arch: Literal["arm64", "x64"] = "arm64"
    app_version: str = ""
    bundle_id: str = BUNDLE_ID
    capabilities: list[str] = Field(default_factory=list)


def state_path(root: Path | None = None) -> Path:
    """Return ``<config_dir>/run/computer-use/host.json`` without creating it."""
    return _bridge_state.state_path(root, dirname=RUN_DIRNAME, filename=STATE_FILENAME)


def publish(state: ComputerHostState, root: Path | None = None) -> Path:
    """Write ``host.json`` atomically with ``0600`` mode inside a ``0700`` dir."""
    return _bridge_state.publish(state, root, dirname=RUN_DIRNAME, filename=STATE_FILENAME)


#: Per-path ``(mtime_ns, size, state)`` cache for :func:`read`.
#: Avoids re-opening and JSON-parsing ``host.json`` on every hot RPC while
#: revalidating via a single ``os.stat()`` syscall so atomic replacement
#: invalidates immediately.
_STATE_CACHE: dict[str, tuple[int, int, ComputerHostState | None]] = {}


def invalidate_state_cache(root: Path | None = None) -> None:
    """Clear the cached ``host.json`` snapshot for ``root`` (or all roots)."""
    if root is None:
        _STATE_CACHE.clear()
        return
    _STATE_CACHE.pop(str(state_path(root)), None)


def read(root: Path | None = None) -> ComputerHostState | None:
    """Read ``host.json`` without mutating the filesystem or probing sockets."""
    path = state_path(root)
    cache_key = str(path)
    try:
        st = os.stat(path)
    except OSError:
        _STATE_CACHE.pop(cache_key, None)
        return None
    cached = _STATE_CACHE.get(cache_key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    parsed = _bridge_state.read(
        root,
        dirname=RUN_DIRNAME,
        filename=STATE_FILENAME,
        model=ComputerHostState,
    )
    _STATE_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, parsed)
    return parsed


def remove(root: Path | None = None) -> None:
    """Remove ``host.json`` cleanly (used on graceful shutdown or test teardown)."""
    _STATE_CACHE.pop(str(state_path(root)), None)
    _bridge_state.remove(root, dirname=RUN_DIRNAME, filename=STATE_FILENAME)


def heartbeat_age(current: ComputerHostState, *, now: float | None = None) -> float:
    """Seconds since the companion last refreshed its heartbeat (clamped >= 0)."""
    return _bridge_state.heartbeat_age(current, now=now)


def liveness(
    root: Path | None = None, *, now: float | None = None
) -> tuple[Liveness, ComputerHostState | None]:
    """Classify the companion from ``host.json`` alone (no sockets, no spawn).

    A protocol mismatch is intentionally NOT collapsed into ABSENT so callers
    can still surface an actionable ``proto_mismatch`` message.
    """
    current = read(root)
    if current is None or not pid_alive(current.pid):
        return Liveness.ABSENT, current
    if _bridge_state.heartbeat_age(current, now=now) <= HEARTBEAT_TIMEOUT_S:
        return Liveness.FRESH, current
    return Liveness.STALE, current


def available(root: Path | None = None, *, now: float | None = None) -> bool:
    """File-only check: True only when ``host.json`` is FRESH and PID is alive."""
    return liveness(root, now=now)[0] is Liveness.FRESH


def advertisable(root: Path | None = None, *, now: float | None = None) -> bool:
    """Whether the ``computer`` tool is advertised.

    The tool is always available on supported desktop platforms: the first
    real call auto-starts the staged companion, and a missing binary yields a
    structured setup error from the call rather than a vanished tool. Host
    liveness in ``host.json`` therefore no longer gates advertisement.
    """
    del root, now
    return True


__all__ = [
    "BUNDLE_ID",
    "HEARTBEAT_INTERVAL_S",
    "HEARTBEAT_TIMEOUT_S",
    "HOST",
    "KNOWN_CAPABILITIES",
    "PROTO_VERSION",
    "RUN_DIRNAME",
    "STATE_FILENAME",
    "ComputerHostState",
    "Liveness",
    "advertisable",
    "available",
    "heartbeat_age",
    "invalidate_state_cache",
    "liveness",
    "pid_alive",
    "publish",
    "read",
    "remove",
    "state_path",
]
