"""Path safety, validation, and formatting for ``computer`` screen recording.

Implements the client-side validation and formatting half of the
``screen_recording_video`` contract shared with the macOS ``LocalOperatorComputer``
helper:

* :func:`resolve_recording_path` composes a private default output path under
  ``<config_dir>/computer-recordings/`` or validates an explicit ``.mp4``
  destination (rejecting ``..`` traversals, symlinks, existing files, missing
  or unwritable parents, credential paths, and foreign paths inside Local
  Operator's config directory while still allowing the calling session's own
  scratchpad via :func:`local_operator.browser_files.own_scratchpad_root`).
* :func:`validate_record_start_args` checks numeric bounds, even width, scope
  defaults, and identifier hygiene before hitting the companion host.
* :func:`format_record_start_result`, :func:`format_record_stop_result`, and
  :func:`format_record_status_result` render concise human-readable receipts.
"""

from __future__ import annotations

import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

from local_operator import browser_files
from local_operator.atomic_files import is_link as _is_link
from local_operator.computer_use.protocol import (
    RecordScope,
    RecordStartResult,
    RecordStatusResult,
    RecordStopResult,
    has_forbidden_app_id_chars,
)
from local_operator.paths import config_dir as default_config_dir
from local_operator.scratchpad import SCRATCHPAD_DIRNAME
from local_operator.session.retention import SESSIONS_DIRNAME

RECORD_DEFAULT_FPS = 30
RECORD_MIN_FPS = 5
RECORD_MAX_FPS = 60

RECORD_DEFAULT_MAX_WIDTH = 1920
RECORD_MIN_WIDTH = 480
RECORD_MAX_WIDTH = 3840

RECORD_DEFAULT_TIMEOUT_S = 300
RECORD_MIN_TIMEOUT_S = 1
RECORD_MAX_TIMEOUT_S = 600

RECORD_DEFAULT_MAX_BYTES = 192 * 1024 * 1024
RECORD_MIN_BYTES = 1 * 1024 * 1024
RECORD_MAX_BYTES = 256 * 1024 * 1024

SCREEN_RECORDING_VIDEO_CAPABILITY = "screen_recording_video"
COMPUTER_RECORDINGS_DIRNAME = "computer-recordings"
RECORD_STOP_MIN_RPC_TIMEOUT_S = 30.0

#: Top-level macOS OS symlinks (``/tmp -> private/tmp``, ``/var -> private/var``,
#: ``/etc -> private/etc``) that appear in ordinary paths on Darwin and are not
#: user-created symlink indirections.
_DARWIN_SYSTEM_ROOT_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)

_MAX_AUTO_NAME_ATTEMPTS = 32


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _reject_symlink_ancestors(parent: Path) -> None:
    """Refuse symlinks on ``parent`` or any non-OS-root ancestor directory."""
    # Walk from parent up to root so any user-created symlink anywhere in the
    # directory chain (not just the final component) fails closed.
    for ancestor in (parent, *parent.parents):
        if ancestor == ancestor.parent:
            break
        try:
            is_link = _is_link(ancestor)
        except OSError as exc:
            raise ValueError(
                f"Recording parent directory could not be inspected ({ancestor}): "
                f"{exc.strerror or exc}"
            ) from exc
        if is_link:
            if sys.platform == "darwin" and ancestor in _DARWIN_SYSTEM_ROOT_SYMLINKS:
                continue
            raise ValueError(
                f"Recording parent directory contains a symlink ({ancestor}); "
                "recordings are never written through symlinks."
            )


def _check_config_dir_policy(
    resolved: Path,
    *,
    config_dir: Path,
    session_id: str | None,
) -> None:
    """Enforce the browser_files config-dir gate (allow own scratchpad only)."""
    try:
        resolved_cfg = config_dir.expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Config directory {config_dir} could not be resolved: {exc}") from exc

    # Validate session_id directly against browser_files._SESSION_ID_RE so only
    # a single safe path component unlocks the active config_dir's scratchpad,
    # without coupling active-config resolution to default_config_dir().
    cfg_own_pad = (
        resolved_cfg / SESSIONS_DIRNAME / session_id / SCRATCHPAD_DIRNAME
        if (
            isinstance(session_id, str)
            and browser_files._SESSION_ID_RE.fullmatch(session_id) is not None
        )
        else None
    )

    roots_to_check: list[tuple[Path, Path | None]] = [(resolved_cfg, cfg_own_pad)]
    try:
        global_cfg = default_config_dir().resolve()
    except (OSError, RuntimeError):
        global_cfg = None
    if global_cfg is not None and global_cfg != resolved_cfg:
        # When config_dir is redirected, never allow writes into the host's
        # foreign global config directory or its scratchpads.
        roots_to_check.append((global_cfg, None))

    for cfg_root, allowed_pad in roots_to_check:
        if browser_files.is_inside_config(resolved, cfg_root):
            # Case-exact unresolved pad comparison matches browser_files: a
            # case-folded or symlinked pad never gains access.
            if allowed_pad is None or not browser_files.is_within(resolved, allowed_pad):
                raise ValueError(
                    "refused: recording path is inside Local Operator's config directory "
                    "(only this session's own scratchpad or an external path is allowed)."
                )


def validate_default_recording_dir(config_dir: Path) -> Path:
    """Validate ``<config_dir>/computer-recordings`` preconditions without creating it."""
    try:
        base_cfg = config_dir.expanduser()
    except RuntimeError as exc:
        raise ValueError(f"Config directory {config_dir} could not expand '~': {exc}") from exc
    if not base_cfg.is_absolute():
        base_cfg = Path.cwd() / base_cfg

    # Reject symlinks anywhere along the config_dir ancestor chain before any mkdir.
    _reject_symlink_ancestors(base_cfg)

    try:
        if base_cfg.exists() and not base_cfg.is_dir():
            raise ValueError(f"Config directory path {base_cfg} exists and is not a directory.")
        rec_dir = base_cfg / COMPUTER_RECORDINGS_DIRNAME
        if _is_link(rec_dir):
            raise ValueError(
                f"Recordings directory {rec_dir} is a symlink; "
                "refusing to write recordings through it."
            )
        if rec_dir.exists() and not rec_dir.is_dir():
            raise ValueError(f"Recordings directory path {rec_dir} exists and is not a directory.")
    except OSError as exc:
        raise ValueError(
            f"Recordings directory under {base_cfg} could not be inspected: {exc.strerror or exc}"
        ) from exc
    return rec_dir


def _generate_default_recording_path(config_dir: Path) -> Path:
    """Create ``<config_dir>/computer-recordings`` (0700) and pick a unique .mp4."""
    rec_dir = validate_default_recording_dir(config_dir)
    try:
        rec_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if _is_link(rec_dir) or not rec_dir.is_dir():
            raise ValueError(
                f"Recordings directory {rec_dir} is not a real directory; "
                "refusing to write recordings."
            )
        os.chmod(rec_dir, 0o700)
        resolved_dir = rec_dir.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"Could not prepare recordings directory {rec_dir}: {exc.strerror or exc}"
        ) from exc

    for _ in range(_MAX_AUTO_NAME_ATTEMPTS):
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        name = f"computer-{stamp}-{secrets.token_hex(3)}.mp4"
        candidate = resolved_dir / name
        sidecar = candidate.with_suffix(".events.jsonl")
        try:
            free = (
                not candidate.exists()
                and not _is_link(candidate)
                and not sidecar.exists()
                and not _is_link(sidecar)
            )
        except OSError as exc:
            raise ValueError(
                f"Could not inspect candidate recording path {candidate}: {exc.strerror or exc}"
            ) from exc
        if free:
            return candidate
    raise ValueError("Could not allocate a unique recording filename under computer-recordings.")


def resolve_recording_path(
    raw_path: str | None,
    *,
    cwd: Path,
    config_dir: Path,
    session_id: str | None,
    check_sidecar: bool = True,
) -> Path:
    """Resolve and validate the destination ``.mp4`` path for ``record_start``.

    When ``raw_path`` is ``None`` or blank, allocates a fresh timestamped file
    under ``<config_dir>/computer-recordings/`` with ``0o700`` directory mode.
    When ``raw_path`` is supplied, resolves relative paths against ``cwd`` and
    enforces ``.mp4`` suffix, no ``..`` traversal, no symlinks on target or
    parent chain, existing writable parent, no overwrite, credential deny-list,
    and Local Operator config-directory exclusion (except this session's own
    scratchpad).
    """
    if raw_path is None or not raw_path.strip():
        return _generate_default_recording_path(config_dir)

    cleaned = raw_path.strip()
    if _has_control_chars(cleaned):
        raise ValueError("Recording path must not contain NUL or control characters.")
    if "://" in cleaned:
        raise ValueError("Recording path must be a local filesystem path, not a URL scheme.")

    try:
        expanded = Path(cleaned).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"Recording path could not expand '~': {exc}") from exc

    # Reject explicit '..' traversal components before resolving so symlink +
    # '..' escapes can never silently redirect the write destination.
    if ".." in expanded.parts:
        raise ValueError("Recording path must not contain '..' path segments.")

    if expanded.is_absolute():
        candidate = expanded
    else:
        resolved_cwd = cwd.expanduser().resolve()
        candidate = resolved_cwd / expanded

    if candidate.suffix.lower() != ".mp4":
        raise ValueError(f"Recording path must end with .mp4 (got {candidate.name!r}).")
    if not candidate.stem or candidate.stem in (".", "..") or candidate.name.lower() == ".mp4":
        raise ValueError("Recording path must include a valid filename stem before .mp4.")

    # Check the unresolved leaf first so dangling symlinks are caught before
    # resolve() / exists() can follow them.
    if _is_link(candidate):
        raise ValueError(
            f"Recording target {candidate} is a symlink; recordings are never written through one."
        )

    _reject_symlink_ancestors(candidate.parent)

    parent = candidate.parent
    try:
        if not parent.exists() or not parent.is_dir():
            raise ValueError(f"Recording parent directory does not exist: {parent}")
        resolved_parent = parent.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"Recording parent directory could not be resolved ({parent}): {exc.strerror or exc}"
        ) from exc

    if not os.access(resolved_parent, os.W_OK):
        raise ValueError(f"Recording parent directory is not writable: {resolved_parent}")

    resolved = resolved_parent / candidate.name

    # Re-check leaf on the resolved parent (defends against case/alias collisions).
    if _is_link(resolved):
        raise ValueError(
            f"Recording target {resolved} is a symlink; recordings are never written through one."
        )
    if resolved.exists():
        raise ValueError(f"Recording target already exists (refusing to overwrite): {resolved}")

    if check_sidecar:
        sidecar = resolved.with_suffix(".events.jsonl")
        if _is_link(sidecar):
            raise ValueError(
                f"Recording events sidecar {sidecar} is a symlink; refusing to write through one."
            )
        if sidecar.exists():
            raise ValueError(
                f"Recording events sidecar already exists (refusing to overwrite): {sidecar}"
            )

    cred_reason = browser_files._credential_refusal(candidate) or browser_files._credential_refusal(
        resolved
    )
    if cred_reason:
        raise ValueError(cred_reason)

    _check_config_dir_policy(resolved, config_dir=config_dir, session_id=session_id)
    return resolved


def _require_int_in_range(
    name: str,
    value: Any,
    *,
    minimum: int,
    maximum: int,
    even: bool = False,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer (got {value!r}).")
    if value < minimum or value > maximum:
        raise ValueError(f"'{name}' must be between {minimum} and {maximum} (got {value}).")
    if even and value % 2 != 0:
        raise ValueError(f"'{name}' must be an even integer (got {value}).")
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean (got {value!r}).")
    return value


def clean_optional_id(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string.")
    if has_forbidden_app_id_chars(value):
        raise ValueError(
            f"'{name}' must not contain control characters, NUL bytes, or invisible format chars."
        )
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"'{name}' must be non-empty when provided.")
    if len(stripped) > 256:
        raise ValueError(f"'{name}' exceeds maximum length of 256 characters.")
    return stripped


_clean_optional_id = clean_optional_id


def validate_record_start_options(
    *,
    scope: str | None = None,
    app_id: str | None = None,
    window_id: str | None = None,
    fps: int | None = None,
    max_width: int | None = None,
    show_cursor: bool | None = None,
    timeout_s: int | None = None,
    max_bytes: int | None = None,
    record_events: bool | None = None,
) -> dict[str, Any]:
    """Validate non-path ``POST /record/start`` request parameters before disk I/O."""
    clean_app_id = _clean_optional_id("app_id", app_id)
    clean_window_id = _clean_optional_id("window_id", window_id)

    resolved_scope: RecordScope
    if scope is None:
        resolved_scope = (
            "window" if (clean_app_id is not None or clean_window_id is not None) else "display"
        )
    elif scope in ("window", "display"):
        resolved_scope = scope  # type: ignore[assignment]
    else:
        raise ValueError(f"'scope' must be 'window' or 'display' (got {scope!r}).")

    if resolved_scope == "window" and clean_app_id is None and clean_window_id is None:
        raise ValueError("scope='window' requires app_id or window_id.")
    if resolved_scope == "display" and (clean_app_id is not None or clean_window_id is not None):
        raise ValueError(
            "scope='display' cannot be combined with app_id or window_id; "
            "omit scope or pass scope='window' to target one app/window."
        )

    resolved_fps = _require_int_in_range(
        "fps",
        RECORD_DEFAULT_FPS if fps is None else fps,
        minimum=RECORD_MIN_FPS,
        maximum=RECORD_MAX_FPS,
    )
    resolved_max_width = _require_int_in_range(
        "max_width",
        RECORD_DEFAULT_MAX_WIDTH if max_width is None else max_width,
        minimum=RECORD_MIN_WIDTH,
        maximum=RECORD_MAX_WIDTH,
        even=True,
    )
    resolved_show_cursor = _require_bool(
        "show_cursor", True if show_cursor is None else show_cursor
    )
    resolved_timeout_s = _require_int_in_range(
        "timeout_s",
        RECORD_DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s,
        minimum=RECORD_MIN_TIMEOUT_S,
        maximum=RECORD_MAX_TIMEOUT_S,
    )
    resolved_max_bytes = _require_int_in_range(
        "max_bytes",
        RECORD_DEFAULT_MAX_BYTES if max_bytes is None else max_bytes,
        minimum=RECORD_MIN_BYTES,
        maximum=RECORD_MAX_BYTES,
    )
    resolved_record_events = _require_bool(
        "record_events", True if record_events is None else record_events
    )

    return {
        "scope": resolved_scope,
        "app_id": clean_app_id,
        "window_id": clean_window_id,
        "fps": resolved_fps,
        "max_width": resolved_max_width,
        "show_cursor": resolved_show_cursor,
        "timeout_s": resolved_timeout_s,
        "max_bytes": resolved_max_bytes,
        "record_events": resolved_record_events,
    }


def validate_record_start_args(
    *,
    path: Path | str,
    scope: str | None = None,
    app_id: str | None = None,
    window_id: str | None = None,
    fps: int | None = None,
    max_width: int | None = None,
    show_cursor: bool | None = None,
    timeout_s: int | None = None,
    max_bytes: int | None = None,
    record_events: bool | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``POST /record/start`` request parameters."""
    path_obj = Path(path)
    if not path_obj.is_absolute():
        raise ValueError(f"Recording path must be absolute (got {str(path)!r}).")
    if path_obj.suffix.lower() != ".mp4":
        raise ValueError(f"Recording path must end with .mp4 (got {path_obj.name!r}).")
    if not path_obj.stem or path_obj.stem in (".", "..") or path_obj.name.lower() == ".mp4":
        raise ValueError("Recording path must include a valid filename stem before .mp4.")
    if ".." in path_obj.parts:
        raise ValueError("Recording path must not contain '..' segments.")

    options = validate_record_start_options(
        scope=scope,
        app_id=app_id,
        window_id=window_id,
        fps=fps,
        max_width=max_width,
        show_cursor=show_cursor,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        record_events=record_events,
    )
    return {"path": str(path_obj), **options}


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def format_record_start_result(result: RecordStartResult) -> str:
    """Format a concise summary for ``computer(op='record_start')``."""
    target_bits: list[str] = [result.scope]
    if result.app_id:
        target_bits.append(f"app={result.app_id}")
    if result.window_id:
        target_bits.append(f"window={result.window_id}")
    target_desc = " ".join(target_bits)
    max_mib = result.max_bytes / (1024 * 1024)
    lines = [
        f"Started computer recording {result.recording_id} ({target_desc}): "
        f"{result.width}x{result.height} @ {result.fps} fps "
        f"(cursor={'on' if result.show_cursor else 'off'}, "
        f"timeout={result.timeout_s}s, cap={max_mib:.0f} MiB).",
        f"Video: {result.path}",
    ]
    if result.events_path:
        lines.append(f"Events: {result.events_path}")
    lines.append("Call op='record_stop' when finished to finalize the MP4.")
    return "\n".join(lines)


def format_record_stop_result(result: RecordStopResult) -> str:
    """Format a concise summary for ``computer(op='record_stop')``."""
    header = (
        f"Stopped computer recording {result.recording_id} "
        f"(status={result.status}): {result.duration_s:.2f}s, "
        f"{result.frame_count} frames ({result.measured_fps:.1f} fps), "
        f"{result.width}x{result.height} {result.codec}, {_format_size(result.bytes)}"
    )
    if result.dropped_secure_frames > 0:
        header += f", dropped_secure_frames={result.dropped_secure_frames}"
    if result.event_count > 0:
        header += f", events={result.event_count}"
    lines = [f"{header}.", f"Video: {result.path}"]
    if result.events_path:
        lines.append(f"Events: {result.events_path}")
    return "\n".join(lines)


def format_record_status_result(result: RecordStatusResult) -> str:
    """Format a concise summary for ``computer(op='record_status')``."""
    if result.active:
        dims = (
            f" {result.width}x{result.height}"
            if result.width is not None and result.height is not None
            else ""
        )
        fps_str = f" @ {result.fps} fps" if result.fps is not None else ""
        lines = [
            f"Computer recording active ({result.recording_id}): "
            f"{result.elapsed_s:.1f}s elapsed, {result.frame_count} frames, "
            f"{_format_size(result.bytes)}{dims}{fps_str}."
        ]
        if result.path:
            lines.append(f"Video: {result.path}")
        if result.events_path:
            lines.append(f"Events: {result.events_path}")
        return "\n".join(lines)

    if result.last_stopped is not None:
        last = result.last_stopped
        if last.status == "stopped":
            return (
                f"No active computer recording. Last stopped recording: "
                f"{last.recording_id} (status={last.status}, {last.duration_s:.2f}s, "
                f"{_format_size(last.bytes)}) -> {last.path}"
            )
        return (
            f"No active computer recording. Last recording ended ({last.status}): "
            f"{last.recording_id} ({last.duration_s:.2f}s, {_format_size(last.bytes)}) -> "
            f"{last.path} (op='record_stop' can retrieve an unconsumed auto-stop receipt)."
        )
    return "No active computer recording."


__all__ = [
    "COMPUTER_RECORDINGS_DIRNAME",
    "RECORD_DEFAULT_FPS",
    "RECORD_DEFAULT_MAX_BYTES",
    "RECORD_DEFAULT_MAX_WIDTH",
    "RECORD_DEFAULT_TIMEOUT_S",
    "RECORD_MAX_BYTES",
    "RECORD_MAX_FPS",
    "RECORD_MAX_TIMEOUT_S",
    "RECORD_MAX_WIDTH",
    "RECORD_MIN_BYTES",
    "RECORD_MIN_FPS",
    "RECORD_MIN_TIMEOUT_S",
    "RECORD_MIN_WIDTH",
    "RECORD_STOP_MIN_RPC_TIMEOUT_S",
    "SCREEN_RECORDING_VIDEO_CAPABILITY",
    "clean_optional_id",
    "format_record_start_result",
    "format_record_status_result",
    "format_record_stop_result",
    "resolve_recording_path",
    "validate_default_recording_dir",
    "validate_record_start_args",
    "validate_record_start_options",
]
