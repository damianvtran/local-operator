"""Strict ``proto: 1`` wire protocol models for Local Operator Computer.

Unifies the live desktop companion RPC contract with the benchmark action
vocabulary in :mod:`local_operator.evaluation.protocol`:

* Reuses the canonical action types (``ClickAction``, ``DoubleClickAction``,
  ``DragAction``, ``ScrollAction``, ``TypeAction``, ``KeyAction``,
  ``PasteTextAction``, ``WaitAction``) and adds semantic ``AxAction`` and
  event-driven ``WaitUntilAction``.
* Enforces the exact ``FrameGeometry`` endpoint mapping rule shared with
  ``evaluation/protocol.py`` (clamping endpoints ``0 -> 0`` and
  ``mv - 1 -> nat - 1``, scaling interior pixels with ``(c * nat) // mv``, and
  rejecting out-of-bounds coordinates).
* Enforces strict JSON decoding: 16 MiB cap, duplicate-key rejection, finite
  numbers only, and ``extra="forbid"`` on top-level envelopes.
* Live actions do not require a prior observation: ``observation_id`` (and
  pointer ``frame_id``) are optional on click/double_click/scroll/drag/type/key
  and friends. Without a ``frame_id`` pointer coordinates are top-left display
  points (non-negative integers); with one they stay frame-relative pixels.
  ``ax_action``/``wait_until`` still require ``observation_id``.
* Normalizes canonical key names to lowercase (``meta``, ``ctrl``, ``alt``,
  ``shift``, ``enter``, ``esc``, ``tab``, ``space``, ``backspace``, ``delete``,
  arrows, ``f1``–``f24``, single printable ASCII) while rejecting ambiguous
  ``cmd`` / ``command`` spellings.
"""

from __future__ import annotations

import enum
import json
import math
import re
import time
import unicodedata
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self, TypeAlias, get_args

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from local_operator.evaluation import protocol as eval_protocol
from local_operator.evaluation.protocol import (
    MAX_COORDINATE,
    MAX_ENVELOPE_BYTES,
    MAX_SCROLL_DELTA,
    MAX_TEXT_LENGTH,
    Coordinate,
    Identifier,
    MouseButton,
)

#: Live desktop drag duration is unbounded above (``duration_ms >= 0``),
#: bounded naturally by active leases and user/turn cancellation rather than an
#: artificial wall. Kept separate from ``evaluation.protocol.MAX_DRAG_MS`` (5 s)
#: so sealed OSWorld benchmark adapters stay unchanged.
MAX_DRAG_MS: int | None = None
#: Live desktop batch ceiling (DoS safety without blocking long multi-step runs).
MAX_BATCH_SIZE = 1024
#: Live desktop wait ceiling reference (``WaitAction`` / ``WaitUntilAction``
#: accept any ``>= 0`` ms, bounded naturally by lease/cancellation/RPC timeout).
MAX_WAIT_MS = 3_600_000
#: Upper bound for ``observe.pointer_history_s``: the companion's passive pointer-trail
#: ring buffer spans at most 30 s (design §4.14).
MAX_POINTER_HISTORY_S = 30.0

PROTO_VERSION = 1

HEADER_SESSION_KEY = "X-Local-Operator-Computer-Key"
HEADER_INSTANCE_ID = "X-Local-Operator-Computer-Instance"
HEADER_CONTROL_KEY = "X-Local-Operator-Computer-Control-Key"

InvocationSource: TypeAlias = Literal["agent_tool", "direct_ui"]
PermissionState: TypeAlias = Literal[
    "granted",
    "denied",
    "not_determined",
    "restricted",
    "unsupported",
    "unknown",
]
PermissionName: TypeAlias = Literal[
    "accessibility",
    "screen_recording",
    "microphone",
    "input",
    "device_control",
]
#: Canonical permission kinds in display order, derived from ``PermissionName``
#: so a new kind is declared once and every status formatter picks it up.
PERMISSION_NAMES: tuple[PermissionName, ...] = get_args(PermissionName)
_PERMISSION_STATES: frozenset[str] = frozenset(get_args(PermissionState))
SettleMode: TypeAlias = Literal["none", "change", "idle"]
ObserveMode: TypeAlias = Literal[
    "ax", "ax_diff", "window_screenshot", "screenshot", "stream_frames", "ocr"
]
ObserveFormat: TypeAlias = Literal["png", "jpeg"]
KeyPhase: TypeAlias = Literal["press", "down", "up"]
ModifierKey: TypeAlias = Literal["ctrl", "alt", "shift", "meta"]
AppsOperation: TypeAlias = Literal[
    "list",
    "focus",
    "launch",
    "move",
    "resize",
    "minimize",
    "zoom",
    "close",
]
LeaseUpdateAction: TypeAlias = Literal["renew", "pause_stream", "resume_stream"]
AxOp: TypeAlias = Literal["press", "set_value", "focus", "show_menu", "raise"]
WaitUntilKind: TypeAlias = Literal[
    "ax_change", "window_title", "element_present", "visual_change", "motion_stop"
]
LeaseMode: TypeAlias = Literal["input", "stream", "background"]
RecordScope: TypeAlias = Literal["window", "display"]
RecordingStatus: TypeAlias = Literal[
    "stopped",
    "timed_out",
    "max_bytes",
    "secure_input_stopped",
    "stream_error",
]

#: Function keys ``f21``–``f24`` have no CGKeyCode on macOS (darwin) hosts.
MACOS_UNSUPPORTED_KEYS: frozenset[str] = frozenset({"f21", "f22", "f23", "f24"})
#: Generous OOM/DoS parsing bound for curved/freehand drag paths.
MAX_DRAG_WAYPOINTS = 4096
MAX_LEASE_TTL_S = 300
CursorScope: TypeAlias = Literal["app", "desktop"]
CursorMode: TypeAlias = Literal[
    "hidden",
    "pointer",
    "hover",
    "click",
    "double_click",
    "typing",
    "drag_open",
    "drag_closed",
    "scroll",
    "thinking",
]
DirectEventKind: TypeAlias = Literal[
    "prompt_submitted",
    "steer_submitted",
    "stop_requested",
    "emergency_stop",
    "voice_onset",
    "voice_utterance",
    "voice_barge_in",
    "voice_toggle",
    "hud_shown",
    "hud_hidden",
    "permission_changed",
    "user_interrupted",
    "shortcut_triggered",
]

#: Strict AX element reference: ``e1``, ``e2``, ... (no ``@`` prefix).
REF_PATTERN = r"^e[1-9][0-9]*$"
_REF_RE = re.compile(REF_PATTERN)
ElementRef: TypeAlias = Annotated[str, Field(pattern=REF_PATTERN)]

_MODIFIER_KEYS_LOWER: frozenset[str] = frozenset({"ctrl", "alt", "shift", "meta"})
_REJECTED_CMD_KEYS: frozenset[str] = frozenset({"cmd", "command"})


class ErrorCode(str, enum.Enum):
    """Machine-readable error codes returned by the ``proto: 1`` companion host."""

    SOURCE_FORBIDDEN = "source_forbidden"
    UNAUTHORIZED = "unauthorized"
    INSTANCE_MISMATCH = "instance_mismatch"
    PROTO_MISMATCH = "proto_mismatch"
    INVALID_REQUEST = "invalid_request"
    PERMISSION_DENIED = "permission_denied"
    POLICY_DENIED = "policy_denied"
    HARD_DENIED_SURFACE = "hard_denied_surface"
    SECURE_INPUT_ACTIVE = "secure_input_active"
    DESKTOP_BUSY = "desktop_busy"
    LEASE_REQUIRED = "lease_required"
    LEASE_EXPIRED = "lease_expired"
    USER_INTERRUPTED = "user_interrupted"
    STALE_OBSERVATION = "stale_observation"
    INVALID_REF = "invalid_ref"
    OUT_OF_BOUNDS = "out_of_bounds"
    ACTION_FAILED = "action_failed"
    BATCH_FAILED = "batch_failed"
    APP_NOT_FOUND = "app_not_found"
    WINDOW_NOT_FOUND = "window_not_found"
    WINDOW_OFF_SPACE = "window_off_space"
    RECORDING_ACTIVE = "recording_active"
    RECORDING_NOT_FOUND = "recording_not_found"
    CAPABILITY_UNSUPPORTED = "capability_unsupported"
    UNSUPPORTED_KEY = "unsupported_key"
    TIMEOUT = "timeout"
    HOST_UNAVAILABLE = "host_unavailable"
    INTERNAL_ERROR = "internal_error"


def _ensure_finite(value: Any, *, path: str = "payload") -> None:
    """Recursively reject NaN / Inf floats in decoded structures."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite number")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _ensure_finite(item, path=f"{path}[{idx}]")


def decode_strict_json(payload: bytes | str) -> Any:
    """Decode a ``proto: 1`` JSON payload with strict cap, key, and number checks.

    Rejects payloads over 16 MiB, invalid UTF-8, duplicate object keys at any
    depth, and non-finite JSON constants (``NaN``, ``Infinity``, ``-Infinity``).
    """
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if len(raw) > MAX_ENVELOPE_BYTES:
        raise ValueError(f"envelope exceeds {MAX_ENVELOPE_BYTES} bytes")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("envelope is not valid UTF-8") from exc

    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON object key: {key!r}")
            out[key] = value
        return out

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant not allowed: {token}")

    decoded = json.loads(
        raw,
        object_pairs_hook=_reject_duplicates,
        parse_constant=_reject_constant,
    )
    _ensure_finite(decoded)
    return decoded


def encode_strict_json(value: Any) -> bytes:
    """Encode a ``proto: 1`` JSON payload, forbidding NaN/Infinity."""
    raw = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(raw) > MAX_ENVELOPE_BYTES:
        raise ValueError(f"encoded envelope exceeds {MAX_ENVELOPE_BYTES} bytes")
    return raw


def canonical_computer_key(key: str) -> str:
    """Validate and normalize one key name to the ``proto: 1`` vocabulary.

    Delegates vocabulary membership to :func:`local_operator.evaluation.protocol.canonical_key`
    so both subsystems share one authoritative key set, rejects ``cmd`` /
    ``command`` explicitly (callers must spell ``meta``), and emits lowercase
    named keys (``meta``, ``ctrl``, ``alt``, ``shift``, ``enter``, ``esc``,
    ``tab``, ``space``, ``backspace``, ``delete``, arrows, ``f1``–``f24``)
    plus single printable ASCII characters.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")
    if key.strip().lower() in _REJECTED_CMD_KEYS:
        raise ValueError(
            f"key {key!r} is rejected; use canonical 'meta' instead of 'cmd'/'command'"
        )
    resolved = eval_protocol.canonical_key(key)
    if resolved is None:
        raise ValueError(f"unknown key: {key!r}")
    return resolved.lower() if len(resolved) > 1 else resolved


def map_model_visible_axis(coord: int, mv: int, nat: int, *, axis: str = "coord") -> int:
    """Map one axis coordinate from ``model_visible`` space (``0..mv-1``) to ``native``.

    Exact locked rule matching ``evaluation/protocol.py``:
      * Rejects non-integers, booleans, and out-of-bounds values (``< 0`` or ``>= mv``).
      * ``coord == 0`` -> ``0``
      * ``coord == mv - 1`` -> ``nat - 1``
      * otherwise -> ``(coord * nat) // mv``

    Golden check for ``800x500 -> 1600x1000``:
      ``(0,0)->(0,0)``, ``(400,250)->(800,500)``, ``(798,498)->(1596,996)``,
      ``(799,499)->(1599,999)``.
    """
    if isinstance(coord, bool) or not isinstance(coord, int):
        raise ValueError(f"{axis} must be an integer, got {type(coord).__name__}")
    if isinstance(mv, bool) or not isinstance(mv, int) or mv < 1:
        raise ValueError(f"model_visible size must be a positive integer, got {mv!r}")
    if isinstance(nat, bool) or not isinstance(nat, int) or nat < 1:
        raise ValueError(f"native size must be a positive integer, got {nat!r}")
    if coord < 0 or coord >= mv:
        raise ValueError(f"{axis}={coord} is out of bounds for model_visible range 0..{mv - 1}")
    if coord == 0:
        return 0
    if coord == mv - 1:
        return nat - 1
    return (coord * nat) // mv


class _WireModel(BaseModel):
    """Strict immutable base for ``proto: 1`` wire models."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _reject_non_finite_floats(cls, value: Any) -> Any:
        if isinstance(value, dict):
            _ensure_finite(value)
        return value


class Rect(_WireModel):
    """Top-left logical desktop rectangle (AppKit Y-flip normalized once by host)."""

    x: float
    y: float
    width: float = Field(ge=0.0)
    height: float = Field(ge=0.0)


class Display(_WireModel):
    display_id: str = Field(min_length=1, max_length=128)
    bounds: Rect
    native_width: int = Field(ge=1)
    native_height: int = Field(ge=1)
    scale_x: float = Field(gt=0.0)
    scale_y: float = Field(gt=0.0)


def has_forbidden_app_id_chars(app_id: str) -> bool:
    """Return True if ``app_id`` contains control, NUL, or invisible format chars."""
    return any(
        ord(ch) < 0x20
        or 0x7F <= ord(ch) <= 0x9F
        or unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        for ch in app_id
    )


class Target(_WireModel):
    app_id: str = Field(min_length=1, max_length=256)
    window_id: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator("app_id")
    @classmethod
    def _validate_target_app_id(cls, value: str) -> str:
        if has_forbidden_app_id_chars(value):
            raise ValueError(
                "app_id must not contain control characters, NUL bytes, "
                "or invisible format characters"
            )
        if not value.strip():
            raise ValueError("app_id must be non-empty")
        return value


class Window(_WireModel):
    window_id: str = Field(min_length=1, max_length=256)
    title: str = ""
    bounds: Rect | None = None
    focused: bool = False
    minimized: bool = False
    onscreen: bool = True
    is_main: bool | None = None
    has_ax_window: bool | None = None
    layer: int | None = None


class App(_WireModel):
    app_id: str = Field(min_length=1, max_length=256)
    name: str
    pid: int | None = Field(default=None, ge=1)
    frontmost: bool = False
    windows: tuple[Window, ...] = ()


class Permissions(_WireModel):
    accessibility: PermissionState = "unknown"
    screen_recording: PermissionState = "unknown"
    microphone: PermissionState = "unknown"
    input: PermissionState = "unknown"
    device_control: PermissionState = "unknown"

    @field_validator("*", mode="before")
    @classmethod
    def _tolerate_unknown_state(cls, value: Any) -> Any:
        """Collapse states this harness does not know yet to ``unknown``.

        ``/status`` is decoded with strict wire models, and the desktop app and
        ``lop`` ship independently: an unrecognized permission state reported by
        a newer companion must degrade to ``unknown`` instead of failing the
        whole status probe (and every tool call that needs it).
        """
        if isinstance(value, str) and value not in _PERMISSION_STATES:
            return "unknown"
        return value


def format_permissions(perms: Permissions | Mapping[str, str]) -> str:
    """Render permission states as ``name=state`` pairs in canonical order.

    Accepts a decoded :class:`Permissions` model or a raw ``/status`` mapping
    (which may come from a companion newer than this harness).
    """
    states: Mapping[str, str] = perms.model_dump() if isinstance(perms, Permissions) else perms
    names = list(PERMISSION_NAMES) + sorted(key for key in states if key not in PERMISSION_NAMES)
    return ", ".join(f"{name}={states.get(name, 'unknown')}" for name in names)


class LeaseInfo(_WireModel):
    lease_id: str = Field(min_length=1, max_length=256)
    mode: LeaseMode
    session_id: str = Field(min_length=1, max_length=256)
    turn_id: str | None = None
    worker_id: str | None = None
    target: Target | None = None
    acquired_at: float
    expires_at: float
    ttl_s: int | None = Field(default=None, ge=1)
    interrupted: bool = False


class Node(_WireModel):
    ref: ElementRef
    parent: ElementRef | None = None
    index: int = Field(default=0, ge=0)
    role: str = Field(min_length=1, max_length=128)
    name: str | None = None
    value: str | None = None
    enabled: bool = True
    focused: bool = False
    bounds: Rect | None = None
    actions: tuple[str, ...] = ()
    redacted: bool = False


class Tree(_WireModel):
    kind: Literal["full", "diff"]
    base_observation_id: str | None = None
    nodes: tuple[Node, ...] = ()
    removed: tuple[ElementRef, ...] = ()
    truncated: bool = False

    @model_validator(mode="after")
    def _validate_diff_base(self) -> Self:
        if self.kind == "full" and self.base_observation_id is not None:
            raise ValueError("full tree must have base_observation_id=None")
        if self.kind == "diff" and not self.base_observation_id:
            raise ValueError("diff tree must carry base_observation_id")
        return self


def apply_tree_diff(base: Tree, diff: Tree) -> Tree:
    """Apply an incremental AX diff onto ``base``: remove first, then upsert."""
    if diff.kind == "full":
        return diff
    by_ref: dict[str, Node] = {node.ref: node for node in base.nodes}
    for ref in diff.removed:
        by_ref.pop(ref, None)
    for node in diff.nodes:
        by_ref[node.ref] = node
    # Preserve deterministic tree ordering: base order for surviving nodes,
    # appended order for newly inserted nodes.
    ordered: list[Node] = []
    seen: set[str] = set()
    for node in base.nodes:
        if node.ref in by_ref and node.ref not in seen:
            ordered.append(by_ref[node.ref])
            seen.add(node.ref)
    for node in diff.nodes:
        if node.ref in by_ref and node.ref not in seen:
            ordered.append(by_ref[node.ref])
            seen.add(node.ref)
    return Tree(
        kind="full",
        base_observation_id=None,
        nodes=tuple(ordered),
        removed=(),
        truncated=diff.truncated,
    )


class CoordinateSpace(_WireModel):
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    origin: Literal["top_left"] = "top_left"
    unit: Literal["pixel"] = "pixel"


class FrameGeometry(_WireModel):
    native: CoordinateSpace
    model_visible: CoordinateSpace
    # Optional logical desktop capture bounds emitted by native companion hosts
    # (e.g. macOS ScreenCaptureKit window/display bounds) alongside legacy
    # display origin and crop sub-rectangle fields. Defaults preserve 100%
    # backwards compatibility with existing proto: 1 payloads that omit them.
    capture_bounds: Rect | None = None
    origin_x: float = 0.0
    origin_y: float = 0.0
    crop_rect: Rect | None = None

    def map_point(self, x: int, y: int) -> tuple[int, int]:
        """Map ``(x, y)`` from ``model_visible`` pixel space to ``native`` space."""
        return (
            map_model_visible_axis(x, self.model_visible.width, self.native.width, axis="x"),
            map_model_visible_axis(y, self.model_visible.height, self.native.height, axis="y"),
        )


#: Normalized unit fraction of the captured span: finite float in ``[0, 1]``.
UnitFraction = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


def _coerce_unit_fraction(value: Any, field: str) -> Any:
    """Validate one optional normalized fraction like the Swift companion's ``unitFraction``.

    JSON integers 0/1 are accepted as fractions (pydantic converts them); booleans,
    strings, non-finite numbers and values outside ``[0, 1]`` are rejected. ``None``
    passes through (field absent or JSON null).
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number in [0, 1], got {type(value).__name__}")
    frac = float(value)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"{field} must be a finite number in [0, 1], got {value!r}")
    return frac


def _check_fraction_pair(model: Any, u_field: str, v_field: str) -> Any:
    """Both or neither: a lone ``u``/``v`` fraction is ambiguous and rejected."""
    if (getattr(model, u_field) is None) != (getattr(model, v_field) is None):
        raise ValueError(f"action requires both {u_field!r} and {v_field!r}")
    return model


class Point(_WireModel):
    """2D coordinate in ``model_visible`` pixel space (used by drag waypoints/receipts)."""

    x: Coordinate
    y: Coordinate
    # Optional resolution-independent fraction of the captured span (``normalized_points``
    # capability). Both or neither; absent keeps the legacy integer path unchanged.
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "waypoint fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")


class DragPathReceipt(_WireModel):
    """Structured telemetry for a completed or cancelled drag path."""

    start: Point
    end: Point
    waypoint_count: int = Field(default=0, ge=0, le=MAX_DRAG_WAYPOINTS)
    steps_executed: int = Field(default=0, ge=0)
    released: bool = True


class StreamTelemetry(_WireModel):
    """Drop and cadence telemetry for ``mode='stream_frames'`` observations."""

    target_fps: int | None = Field(default=None, ge=1, le=60)
    actual_fps: float | None = Field(default=None, ge=0.0)
    delivered_fps: float | None = Field(default=None, ge=0.0)
    dropped_frames: int = Field(default=0, ge=0)
    ring_capacity: int | None = Field(default=None, ge=1)
    latest_seq: int | None = Field(default=None, ge=0)
    dropped_ring_overwrite: int | None = Field(default=None, ge=0)
    dropped_secure_input: int | None = Field(default=None, ge=0)
    capture_to_encode_ms: float | None = Field(default=None, ge=0.0)
    ring_bytes: int | None = Field(default=None, ge=0)
    paused: bool = False


class CaptureStreamConfig(_WireModel):
    """Optional HFR watch-and-act capture ring attached to an ``input`` lease."""

    enabled: bool = True
    target_fps: int = Field(default=15, ge=1, le=30)
    max_edge: int = Field(default=1024, ge=320, le=1600)
    format: ObserveFormat = "jpeg"
    jpeg_quality: float = Field(default=0.78, ge=0.1, le=1.0)
    ring_capacity: int = Field(default=24, ge=4, le=60)
    crop: Rect | None = None
    display_id: str | None = Field(default=None, min_length=1, max_length=128)


class AppsParams(_WireModel):
    """Validated parameters for ``POST /apps`` including window management ops."""

    operation: AppsOperation = "list"
    target: Target | None = None
    x: int | None = None
    y: int | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)

    @field_validator("x", "y", "width", "height", mode="before")
    @classmethod
    def _reject_bool_window_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("window geometry coordinate/dimension must be an integer, not a bool")
        return value

    @model_validator(mode="after")
    def _validate_window_op_requirements(self) -> Self:
        if self.operation != "list" and self.target is None:
            raise ValueError(f"apps operation={self.operation!r} requires target")
        if self.operation == "move" and (self.x is None or self.y is None):
            raise ValueError("apps operation='move' requires x and y")
        if self.operation == "resize" and (self.width is None or self.height is None):
            raise ValueError("apps operation='resize' requires positive width and height")
        return self


class ObserveParams(_WireModel):
    """Validated parameters for ``POST /observe`` including display/crop/JPEG/HFR bursts."""

    target: Target | None = None
    mode: ObserveMode = "ax"
    base_observation_id: str | None = None
    max_depth: int | None = Field(default=None, ge=1, le=64)
    line_budget: int | None = Field(default=None, ge=1, le=16_000)
    scale: float | None = Field(default=None, gt=0.0, le=1.0)
    display_id: str | None = Field(default=None, min_length=1, max_length=128)
    crop: Rect | None = None
    format: ObserveFormat | None = None
    jpeg_quality: float | None = Field(default=None, ge=0.1, le=1.0)
    max_edge: int | None = Field(default=None, ge=64, le=4096)
    count: int | None = Field(default=None, ge=1, le=8)
    max_frames: int | None = Field(default=None, ge=1, le=8)
    after_seq: int | None = Field(default=None, ge=0)
    window_ms: int | None = Field(default=None, ge=1, le=30_000)
    wait_ms: int | None = Field(default=None, ge=0, le=30_000)
    include_ocr: bool | None = None
    #: Additive request for the bounded passive ``pointer_trail`` (seconds of history,
    #: 0..``MAX_POINTER_HISTORY_S``); requires the host's ``user_pointer`` capability.
    pointer_history_s: float | None = Field(default=None, ge=0.0, le=MAX_POINTER_HISTORY_S)

    @model_validator(mode="after")
    def _validate_target_required_for_mode(self) -> Self:
        if self.target is None:
            display_scoped_allowed = self.mode == "screenshot" or (
                self.mode == "ocr" and bool((self.display_id or "").strip())
            )
            if not display_scoped_allowed:
                raise ValueError(
                    f"target is required for observe mode={self.mode!r}; "
                    "only mode='screenshot' (or mode='ocr' with display_id) allows target=None"
                )
        return self


class LeaseParams(_WireModel):
    """Validated parameters for ``POST /lease`` ``operation='acquire'``."""

    mode: LeaseMode
    target: Target
    ttl_s: int | None = Field(default=None, ge=5, le=MAX_LEASE_TTL_S)
    capture_stream: CaptureStreamConfig | None = None

    @model_validator(mode="after")
    def _validate_capture_stream_mode(self) -> Self:
        if self.capture_stream is not None and self.mode == "background":
            raise ValueError("capture_stream is not supported on mode='background' leases")
        return self


class LeaseUpdateParams(_WireModel):
    """Validated parameters for ``op='lease_update'`` (renew / pause / resume stream)."""

    lease_id: Identifier
    action: LeaseUpdateAction
    ttl_s: int | None = Field(default=None, ge=5, le=MAX_LEASE_TTL_S)


class Frame(_WireModel):
    frame_id: Identifier
    mime_type: str = "image/png"
    data_b64: str | None = None
    artifact_path: str | None = None
    sha256: str | None = None
    geometry: FrameGeometry
    seq: int | None = Field(default=None, ge=0)
    pts_ns: int | None = Field(default=None, ge=0)


class StreamFrameItem(_WireModel):
    """Sequenced stream frame item emitted by native hosts in ``Observation.frames``."""

    seq: int = Field(ge=0)
    pts_ns: int = Field(ge=0)
    captured_at: float
    frame: Frame


class OcrBlock(_WireModel):
    """On-device Vision OCR text block with top-left coordinates.

    ``bounds`` lives in ``frame.geometry.model_visible`` pixel space,
    ``normalized_bounds`` is top-left ``[0..1]`` normalized, and optional
    ``desktop_bounds`` is in top-left logical desktop space.
    """

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounds: Rect
    normalized_bounds: Rect
    desktop_bounds: Rect | None = None


class UserPointerElement(_WireModel):
    """Accessibility element under the user's physical pointer (hit-test at snapshot time)."""

    app_id: str = Field(min_length=1, max_length=256)
    role: str | None = None
    name: str | None = None


class UserPointer(_WireModel):
    """The user's physical pointer at snapshot time: display points, display id, element.

    Positions are top-left display points, consistent with action coordinates.
    """

    x: float
    y: float
    display_id: str | None = Field(default=None, min_length=1, max_length=128)
    element: UserPointerElement | None = None


class PointerTrailWaypoint(_WireModel):
    """One pointer-trail sample or click marker; ``t_ms`` is the age before snapshot time."""

    x: float
    y: float
    t_ms: int = Field(ge=0)


class PointerTrailDwell(_WireModel):
    """A dwell anchor: the pointer rested at ``(x, y)`` from ``start_ms`` to ``end_ms`` ago."""

    x: float
    y: float
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    duration_ms: int = Field(ge=0)


class PointerTrail(_WireModel):
    """Bounded passive pointer trail returned by ``observe.pointer_history_s``.

    ``points``/``clicks`` run oldest -> newest; ``t_ms`` is the age in milliseconds
    before the snapshot instant (0 = at snapshot, larger = older). ``bbox`` bounds
    ``points`` in display points (``None`` when empty); ``dwells`` is omitted when empty.
    """

    span_s: float = Field(ge=0.0)
    points: tuple[PointerTrailWaypoint, ...] = ()
    clicks: tuple[PointerTrailWaypoint, ...] = ()
    bbox: Rect | None = None
    dwells: tuple[PointerTrailDwell, ...] = ()


def unwrap_stream_frame(item: Frame | StreamFrameItem) -> Frame:
    """Return the underlying :class:`Frame` for either raw or wrapped stream items."""
    return item.frame if isinstance(item, StreamFrameItem) else item


class Observation(_WireModel):
    observation_id: Identifier
    target: Target | None = None
    captured_at: float = Field(default_factory=time.time)
    mode: ObserveMode
    tree: Tree | None = None
    frame: Frame | None = None
    frames: tuple[Frame | StreamFrameItem, ...] | None = None
    stream_telemetry: StreamTelemetry | None = None
    ocr_blocks: tuple[OcrBlock, ...] | None = None
    ocr_latency_ms: float | None = Field(default=None, ge=0.0)
    window_title: str | None = None
    secure_input: bool = False
    # Additive pointer context (design §4.14): omitted by older companions.
    user_pointer: UserPointer | None = None
    pointer_trail: PointerTrail | None = None


class Receipt(_WireModel):
    action_kind: str
    observation_id: Identifier
    ok: bool = True
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    settled: bool = False
    new_observation_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    drag_path_receipt: DragPathReceipt | None = None
    post_observation: Observation | None = None
    screenshot: Frame | None = None
    frame_id: str | None = None
    screenshot_unchanged: bool = False


#: Descriptive alias for :class:`Receipt` used by callers inspecting ``/act`` results.
ActionReceipt = Receipt


class BatchResult(_WireModel):
    receipts: tuple[Receipt, ...] = ()
    completed: int = Field(ge=0)
    failed_index: int | None = Field(default=None, ge=0)
    remaining: int = Field(ge=0)
    post_observation: Observation | None = None
    observation_id: str | None = None
    screenshot: Frame | None = None
    frame_id: str | None = None
    screenshot_unchanged: bool = False


# ---------------------------------------------------------------------------
# Action union (reusing evaluation.protocol actions + AxAction + WaitUntilAction)
# ---------------------------------------------------------------------------


def _normalize_modifiers(modifiers: Any) -> tuple[str, ...]:
    if modifiers is None:
        return ()
    if isinstance(modifiers, list):
        raw = tuple(modifiers)
    elif isinstance(modifiers, tuple):
        raw = modifiers
    else:
        raise ValueError("modifiers must be a list of modifier key names")
    out: list[str] = []
    for key in raw:
        norm = canonical_computer_key(key)
        if norm not in _MODIFIER_KEYS_LOWER:
            raise ValueError(
                f"not a modifier: {key!r}; allowed modifiers are ctrl, alt, shift, meta"
            )
        out.append(norm)
    if len(out) != len(set(out)):
        raise ValueError("modifiers cannot contain duplicate keys")
    return tuple(out)


def _normalize_keys(keys: Any) -> tuple[str, ...]:
    if isinstance(keys, list):
        raw = tuple(keys)
    elif isinstance(keys, tuple):
        raw = keys
    else:
        raise ValueError("keys must be a list of key names")
    if not raw or len(raw) > 8:
        raise ValueError("keys must contain between 1 and 8 key names")
    normalized = [canonical_computer_key(k) for k in raw]
    # Reuse evaluation.protocol's chord-as-typed-text & duplicate guards.
    upper_for_check = [k.upper() if len(k) > 1 else k for k in normalized]
    typed = eval_protocol._chord_as_typed_text(raw, upper_for_check)
    if typed is not None:
        raise ValueError(
            "keys in one action are pressed together as one chord, not typed in order; "
            f'to type this text send {{"kind": "type", "text": {json.dumps(typed)}}}'
        )
    if len(normalized) != len(set(normalized)):
        raise ValueError("a key chord cannot contain duplicate keys")
    return tuple(normalized)


# ``observation_id``/``frame_id`` are optional on live actions (see module
# docstring), while the evaluation-protocol bases type them as required. Each
# optional redeclaration below deliberately narrows an inherited field.
class ClickAction(eval_protocol.ClickAction):
    """Pointer click reusing :class:`evaluation.protocol.ClickAction` with lowercase modifiers.

    ``observation_id``/``frame_id`` are optional: without them click coordinates
    are top-left display points, so actions no longer require a prior observation.
    """

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    frame_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    # Optional normalized target carried alongside x/y (``normalized_points`` capability).
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @model_validator(mode="before")
    @classmethod
    def _allow_empty_modifiers_in_wire(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("modifiers") in ([], ()):
            value = {**value}
            value.pop("modifiers", None)
        return value

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> tuple[str, ...]:
        return _normalize_modifiers(value)

    @field_validator("modifiers")
    @classmethod
    def _known_unique_modifiers(cls, modifiers: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_modifiers(modifiers)


class DoubleClickAction(eval_protocol.DoubleClickAction):
    """Double-click reusing :class:`evaluation.protocol.DoubleClickAction`."""

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    frame_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @model_validator(mode="before")
    @classmethod
    def _allow_empty_modifiers_in_wire(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("modifiers") in ([], ()):
            value = {**value}
            value.pop("modifiers", None)
        return value

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> tuple[str, ...]:
        return _normalize_modifiers(value)

    @field_validator("modifiers")
    @classmethod
    def _known_unique_modifiers(cls, modifiers: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_modifiers(modifiers)


class DragAction(eval_protocol.DragAction):
    """Atomic press-drag-release reusing :class:`evaluation.protocol.DragAction`.

    Live-only additive extensions (never modifies ``evaluation/protocol.py``):
    ``waypoints`` (max 32 intermediate coordinates, behind ``drag_waypoints``
    host capability) and ``cancel`` (abort mid-drag cleanly).
    """

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    frame_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    waypoints: list[Point] | None = Field(default=None, max_length=MAX_DRAG_WAYPOINTS)
    cancel: bool = False
    duration_ms: int = Field(default=500, ge=0)
    # Optional normalized endpoints (``normalized_points`` capability): both or neither
    # per endpoint; waypoint fractions live on each ``Point``.
    start_u: UnitFraction | None = None
    start_v: UnitFraction | None = None
    end_u: UnitFraction | None = None
    end_v: UnitFraction | None = None

    @field_validator("start_u", "start_v", "end_u", "end_v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pairs(self) -> Self:
        _check_fraction_pair(self, "start_u", "start_v")
        return _check_fraction_pair(self, "end_u", "end_v")

    @field_validator("waypoints", mode="before")
    @classmethod
    def _coerce_waypoints(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, tuple):
            return list(value)
        return value

    @model_validator(mode="before")
    @classmethod
    def _allow_empty_modifiers_in_wire(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("modifiers") in ([], ()):
            value = {**value}
            value.pop("modifiers", None)
        return value

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> tuple[str, ...]:
        return _normalize_modifiers(value)

    @field_validator("modifiers")
    @classmethod
    def _known_unique_modifiers(cls, modifiers: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_modifiers(modifiers)


class ScrollAction(eval_protocol.ScrollAction):
    """Scroll wheel action reusing :class:`evaluation.protocol.ScrollAction`."""

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    frame_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @model_validator(mode="before")
    @classmethod
    def _allow_empty_modifiers_in_wire(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("modifiers") in ([], ()):
            value = {**value}
            value.pop("modifiers", None)
        return value

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> tuple[str, ...]:
        return _normalize_modifiers(value)

    @field_validator("modifiers")
    @classmethod
    def _known_unique_modifiers(cls, modifiers: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_modifiers(modifiers)


class TypeAction(eval_protocol.TypeAction):
    """Unicode text typing reusing :class:`evaluation.protocol.TypeAction`."""

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]


class KeyAction(eval_protocol.KeyAction):
    """Key chord action reusing :class:`evaluation.protocol.KeyAction` with lowercase names.

    Live-only additive extensions (never modifies ``evaluation/protocol.py``):
    ``phase`` (``press`` | ``down`` | ``up``, behind ``key_phases`` capability)
    and ``simultaneous`` (chord vs ordered modifier-key press).
    """

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    phase: KeyPhase = "press"
    simultaneous: bool = True

    @field_validator("keys", mode="before")
    @classmethod
    def _validate_computer_keys(cls, value: Any) -> tuple[str, ...]:
        return _normalize_keys(value)

    @field_validator("keys")
    @classmethod
    def _known_unique_keys(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_keys(keys)


def unsupported_keys_for_platform(action: KeyAction, platform: str | None) -> tuple[str, ...]:
    """Return any keys in ``action`` unsupported on ``platform`` (e.g. f21-f24 on darwin)."""
    if (platform or "").strip().lower() == "darwin":
        return tuple(k for k in action.keys if k in MACOS_UNSUPPORTED_KEYS)
    return ()


class PasteTextAction(eval_protocol.PasteTextAction):
    """Explicit clipboard paste reusing :class:`evaluation.protocol.PasteTextAction`."""

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("keys", mode="before")
    @classmethod
    def _validate_computer_keys(cls, value: Any) -> tuple[str, ...]:
        return _normalize_keys(value)

    @field_validator("keys")
    @classmethod
    def _known_unique_keys(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_keys(keys)


class WaitAction(eval_protocol.WaitAction):
    """Sleep (``>= 0`` ms, bounded naturally by lease/cancellation) extending ``WaitAction``."""

    observation_id: Identifier | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    duration_ms: int = Field(ge=0)


class AxAction(_WireModel):
    """Semantic accessibility action executed directly without pointer synthesis."""

    kind: Literal["ax_action"] = "ax_action"
    observation_id: Identifier
    ref: ElementRef
    ax_op: AxOp
    value: str | None = Field(default=None, max_length=MAX_TEXT_LENGTH)

    @model_validator(mode="after")
    def _set_value_requires_value(self) -> Self:
        if self.ax_op == "set_value" and self.value is None:
            raise ValueError("ax_action with ax_op='set_value' requires 'value'")
        return self


class WaitUntilAction(_WireModel):
    """Event-driven wait via native accessibility, window, or visual observers."""

    kind: Literal["wait_until"] = "wait_until"
    observation_id: Identifier
    until: WaitUntilKind
    match: str | None = Field(default=None, max_length=1024)
    region: Rect | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_ms: int = Field(default=5_000, ge=0)

    @field_validator("timeout_ms", mode="before")
    @classmethod
    def _reject_bool_timeout_ms(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("timeout_ms must be a non-negative integer, not bool")
        return value


def _validate_strict_coord(value: Any) -> Any:
    """Reject booleans and non-integer floats on live pointer coordinates."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"coordinate must be an integer, got {type(value).__name__}")
    return value


class HoverAction(_WireModel):
    """Move the pointer over ``(x, y)`` without clicking (reveals tooltips/handles)."""

    kind: Literal["hover"] = "hover"
    observation_id: Identifier | None = None
    frame_id: Identifier | None = None
    x: Coordinate
    y: Coordinate
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("x", "y", mode="before")
    @classmethod
    def _strict_int_coords(cls, value: Any) -> Any:
        return _validate_strict_coord(value)

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")


class TripleClickAction(_WireModel):
    """Triple-click pointer action (e.g. select line/paragraph or timeline clip)."""

    kind: Literal["triple_click"] = "triple_click"
    observation_id: Identifier | None = None
    frame_id: Identifier | None = None
    x: Coordinate
    y: Coordinate
    button: MouseButton = "left"
    modifiers: list[ModifierKey] = Field(default_factory=list, max_length=4)
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("x", "y", mode="before")
    @classmethod
    def _strict_int_coords(cls, value: Any) -> Any:
        return _validate_strict_coord(value)

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> list[str]:
        return list(_normalize_modifiers(value))


class MouseDownAction(_WireModel):
    """Press and hold a mouse button at ``(x, y)`` until a matching ``mouse_up``."""

    kind: Literal["mouse_down"] = "mouse_down"
    observation_id: Identifier | None = None
    frame_id: Identifier | None = None
    x: Coordinate
    y: Coordinate
    button: MouseButton = "left"
    modifiers: list[ModifierKey] = Field(default_factory=list, max_length=4)
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("x", "y", mode="before")
    @classmethod
    def _strict_int_coords(cls, value: Any) -> Any:
        return _validate_strict_coord(value)

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> list[str]:
        return list(_normalize_modifiers(value))


class MouseUpAction(_WireModel):
    """Release a mouse button at ``(x, y)`` after a ``mouse_down``."""

    kind: Literal["mouse_up"] = "mouse_up"
    observation_id: Identifier | None = None
    frame_id: Identifier | None = None
    x: Coordinate
    y: Coordinate
    button: MouseButton = "left"
    modifiers: list[ModifierKey] = Field(default_factory=list, max_length=4)
    u: UnitFraction | None = None
    v: UnitFraction | None = None

    @field_validator("x", "y", mode="before")
    @classmethod
    def _strict_int_coords(cls, value: Any) -> Any:
        return _validate_strict_coord(value)

    @field_validator("u", "v", mode="before")
    @classmethod
    def _coerce_normalized_fraction(cls, value: Any) -> Any:
        return _coerce_unit_fraction(value, "normalized fraction")

    @model_validator(mode="after")
    def _require_normalized_pair(self) -> Self:
        return _check_fraction_pair(self, "u", "v")

    @field_validator("modifiers", mode="before")
    @classmethod
    def _validate_computer_modifiers(cls, value: Any) -> list[str]:
        return list(_normalize_modifiers(value))


ComputerAction: TypeAlias = Annotated[
    ClickAction
    | DoubleClickAction
    | TripleClickAction
    | HoverAction
    | MouseDownAction
    | MouseUpAction
    | DragAction
    | ScrollAction
    | TypeAction
    | KeyAction
    | PasteTextAction
    | WaitAction
    | AxAction
    | WaitUntilAction,
    Field(discriminator="kind"),
]

ACTION_ADAPTER: TypeAdapter[ComputerAction] = TypeAdapter(ComputerAction)


class ActParams(_WireModel):
    """Validated parameters for ``POST /act``."""

    action: ComputerAction
    target: Target | None = None
    settle: SettleMode = "change"
    return_diff: bool = False
    return_screenshot: bool = False


class BatchParams(_WireModel):
    """Validated parameters for ``POST /batch``."""

    actions: tuple[ComputerAction, ...] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    target: Target | None = None
    settle: SettleMode = "change"
    return_diff: bool = False
    return_screenshot: bool = False


def validate_action(data: Any) -> ComputerAction:
    """Parse and strictly validate a single ``proto: 1`` action dictionary."""
    if isinstance(data, BaseModel):
        return ACTION_ADAPTER.validate_python(data.model_dump(mode="python"))
    return ACTION_ADAPTER.validate_python(data)


_POINTER_XY_ACTIONS = (
    ClickAction,
    DoubleClickAction,
    TripleClickAction,
    HoverAction,
    MouseDownAction,
    MouseUpAction,
    ScrollAction,
)

#: Payload keys carrying normalized ``(u, v)`` targets on a wire action.
NORMALIZED_TARGET_KEYS: tuple[str, ...] = ("u", "v", "start_u", "start_v", "end_u", "end_v")


def _validated_fraction(value: Any, field: str) -> float | None:
    """Range/pair validation for a possibly ``model_construct``-built fraction."""
    return _coerce_unit_fraction(value, field)


def action_has_normalized_targets(action: ComputerAction) -> bool:
    """True when a pointer action carries any normalized ``(u, v)`` target."""
    if isinstance(action, DragAction):
        if (
            action.start_u is not None
            or action.start_v is not None
            or action.end_u is not None
            or action.end_v is not None
        ):
            return True
        return any(wp.u is not None or wp.v is not None for wp in (action.waypoints or ()))
    if isinstance(action, _POINTER_XY_ACTIONS):
        return getattr(action, "u", None) is not None or getattr(action, "v", None) is not None
    return False


def validate_normalized_targets(action: ComputerAction) -> None:
    """Reject incomplete or out-of-range normalized targets (``model_copy`` bypass path)."""
    pairs: list[tuple[str, Any, Any]] = []
    if isinstance(action, DragAction):
        pairs.append(("drag", action.start_u, action.start_v))
        pairs.append(("drag", action.end_u, action.end_v))
        for idx, wp in enumerate(action.waypoints or ()):
            pairs.append((f"waypoints[{idx}]", wp.u, wp.v))
    elif isinstance(action, _POINTER_XY_ACTIONS):
        pairs.append((str(getattr(action, "kind", "pointer")), action.u, action.v))
    for scope, u, v in pairs:
        u_ok = _validated_fraction(u, f"{scope}.u")
        v_ok = _validated_fraction(v, f"{scope}.v")
        if (u_ok is None) != (v_ok is None):
            raise ValueError(f"{scope} requires both 'u' and 'v' normalized fractions")


def clear_normalized_targets(action: ComputerAction) -> ComputerAction:
    """Return ``action`` with every normalized target removed (legacy integer fallback)."""
    if isinstance(action, DragAction):
        updates: dict[str, Any] = {
            "start_u": None,
            "start_v": None,
            "end_u": None,
            "end_v": None,
        }
        if action.waypoints is not None:
            updates["waypoints"] = [Point(x=wp.x, y=wp.y) for wp in action.waypoints]
        return action.model_copy(update=updates)
    if isinstance(action, _POINTER_XY_ACTIONS):
        return action.model_copy(update={"u": None, "v": None})
    return action


def strip_normalized_targets_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Drop normalized ``(u, v)`` keys from one serialized action (legacy host wire)."""
    out = {key: value for key, value in payload.items() if key not in NORMALIZED_TARGET_KEYS}
    waypoints = out.get("waypoints")
    if isinstance(waypoints, list):
        out["waypoints"] = [
            {k: v for k, v in wp.items() if k not in ("u", "v")} if isinstance(wp, Mapping) else wp
            for wp in waypoints
        ]
    return out


def remap_action_for_host_space(
    action: ComputerAction,
    *,
    model_size: tuple[int, int],
    host_size: tuple[int, int],
) -> ComputerAction:
    """Remap pointer coordinates from model-shown space back to host frame space.

    When Core downscales a companion screenshot before showing it to the model
    (e.g. ``1280x827`` -> ``1024x662``), the companion still projects pointer
    coordinates using its original ``host_size``. Remapping pointer axes via
    :func:`map_model_visible_axis` right before RPC dispatch keeps the model's
    view, OCR/grounding outputs, and validation strictly in ``model_size`` while
    sending exact host-space coordinates to the companion.

    Non-pointer actions and identity mappings (``model_size == host_size``) are
    returned unchanged. Normalized ``(u, v)`` targets and the coordinate pairs
    that carry them stay untouched: a fraction of the captured span does not
    move when the shown frame is resampled, so it is never re-quantised here.
    A mixed drag keeps its fractional components and remaps only the
    integer-only ones (e.g. fraction endpoints with an integer-only waypoint).
    """
    if not isinstance(action, (*_POINTER_XY_ACTIONS, DragAction)):
        return action
    if not isinstance(action, DragAction) and action_has_normalized_targets(action):
        return action
    mv_w, mv_h = model_size
    host_w, host_h = host_size
    if (
        isinstance(mv_w, bool)
        or not isinstance(mv_w, int)
        or mv_w < 1
        or isinstance(mv_h, bool)
        or not isinstance(mv_h, int)
        or mv_h < 1
    ):
        raise ValueError(f"model_size must be positive integers, got {model_size!r}")
    if (
        isinstance(host_w, bool)
        or not isinstance(host_w, int)
        or host_w < 1
        or isinstance(host_h, bool)
        or not isinstance(host_h, int)
        or host_h < 1
    ):
        raise ValueError(f"host_size must be positive integers, got {host_size!r}")
    if (mv_w, mv_h) == (host_w, host_h):
        return action
    if isinstance(action, DragAction):
        updates: dict[str, Any] = {}
        if action.start_u is None and action.start_v is None:
            updates["start_x"] = map_model_visible_axis(
                action.start_x, mv_w, host_w, axis="start_x"
            )
            updates["start_y"] = map_model_visible_axis(
                action.start_y, mv_h, host_h, axis="start_y"
            )
        if action.end_u is None and action.end_v is None:
            updates["end_x"] = map_model_visible_axis(action.end_x, mv_w, host_w, axis="end_x")
            updates["end_y"] = map_model_visible_axis(action.end_y, mv_h, host_h, axis="end_y")
        if action.waypoints is not None:
            remapped_waypoints: list[Point] = []
            waypoints_changed = False
            for idx, wp in enumerate(action.waypoints):
                if wp.u is not None or wp.v is not None:
                    # Fractional waypoint: host-space independent target.
                    remapped_waypoints.append(wp)
                    continue
                waypoints_changed = True
                remapped_waypoints.append(
                    Point(
                        x=map_model_visible_axis(wp.x, mv_w, host_w, axis=f"waypoints[{idx}].x"),
                        y=map_model_visible_axis(wp.y, mv_h, host_h, axis=f"waypoints[{idx}].y"),
                    )
                )
            if waypoints_changed:
                updates["waypoints"] = remapped_waypoints
        if not updates:
            return action
        return action.model_copy(update=updates)
    if action_has_normalized_targets(action):
        return action
    return action.model_copy(
        update={
            "x": map_model_visible_axis(action.x, mv_w, host_w, axis="x"),
            "y": map_model_visible_axis(action.y, mv_h, host_h, axis="y"),
        }
    )


def validate_action_for_observation(
    action: ComputerAction, observation: Observation | None
) -> None:
    """Reject stale observations, unknown frames, or out-of-bounds pointer coords.

    Observation binding is optional: an action with no ``observation_id`` is not
    bound to ``observation`` at all, and a pointer action with no ``frame_id``
    uses top-left display coordinates (validated non-negative/finite at parse
    time) rather than frame-relative pixels.
    """
    if observation is None:
        return
    if action.observation_id is not None and action.observation_id != observation.observation_id:
        raise ValueError(
            f"action observation_id {action.observation_id!r} does not match "
            f"current observation {observation.observation_id!r}"
        )
    if isinstance(
        action,
        (
            ClickAction,
            DoubleClickAction,
            TripleClickAction,
            HoverAction,
            MouseDownAction,
            MouseUpAction,
            DragAction,
            ScrollAction,
        ),
    ):
        validate_normalized_targets(action)
        if action.frame_id is None:
            return
        candidate_frames = ([observation.frame] if observation.frame is not None else []) + [
            unwrap_stream_frame(item) for item in (observation.frames or ())
        ]
        frame = next((f for f in candidate_frames if f.frame_id == action.frame_id), None)
        if frame is None:
            raise ValueError(
                f"pointer action references frame_id {action.frame_id!r} not present in observation"
            )
        if isinstance(action, DragAction):
            frame.geometry.map_point(action.start_x, action.start_y)
            frame.geometry.map_point(action.end_x, action.end_y)
            if action.waypoints:
                for wp in action.waypoints:
                    frame.geometry.map_point(wp.x, wp.y)
        else:
            frame.geometry.map_point(action.x, action.y)
    elif isinstance(action, AxAction) and observation.tree is not None:
        if observation.tree.kind == "full":
            refs = {node.ref for node in observation.tree.nodes}
            if refs and action.ref not in refs:
                raise ValueError(f"ax_action ref {action.ref!r} not found in observation tree")
        elif action.ref in set(observation.tree.removed):
            raise ValueError(f"ax_action ref {action.ref!r} was removed in observation diff")


# ---------------------------------------------------------------------------
# Wire envelopes
# ---------------------------------------------------------------------------


class RpcRequest(_WireModel):
    proto: Literal[1] = PROTO_VERSION
    request_id: Identifier
    invocation_source: InvocationSource
    session_id: Identifier
    turn_id: str | None = None
    worker_id: str | None = None
    lease_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class RpcError(_WireModel):
    code: str = Field(min_length=1, max_length=128)
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class RpcSuccessResponse(_WireModel):
    proto: Literal[1] = PROTO_VERSION
    instance_id: Identifier
    request_id: Identifier
    ok: Literal[True] = True
    result: dict[str, Any] = Field(default_factory=dict)


class RpcErrorResponse(_WireModel):
    proto: Literal[1] = PROTO_VERSION
    instance_id: Identifier
    request_id: Identifier
    ok: Literal[False] = False
    error: RpcError


RpcResponse: TypeAlias = Annotated[
    RpcSuccessResponse | RpcErrorResponse,
    Field(discriminator="ok"),
]
_RESPONSE_ADAPTER: TypeAdapter[RpcResponse] = TypeAdapter(RpcResponse)


class HealthResponse(_WireModel):
    proto: Literal[1] = PROTO_VERSION
    ok: bool
    host: Literal["computer"] = "computer"
    instance_id: Identifier
    ready: bool


class HostStatusResult(_WireModel):
    platform: str
    arch: str
    app_version: str = ""
    capabilities: tuple[str, ...] = ()
    permissions: Permissions
    frontmost_app_id: str | None = None
    displays: tuple[Display, ...] = ()
    active_lease: LeaseInfo | None = None
    listening: bool = False
    capture_tier: Literal[0, 1, 2] = 0
    # Optional companion-reported security/focus signals so DesktopContextCache
    # can enforce Secure Input and focus-epoch freshness on the fast status()
    # path without waiting for the slower apps(list) RPC.
    secure_input: bool = False
    focus_epoch: int | None = None
    # Additive pointer context (design §4.14): omitted by older companions.
    user_pointer: UserPointer | None = None


class RecordStartResult(_WireModel):
    """Response payload for ``POST /record/start``."""

    recording_id: Identifier
    path: str = Field(min_length=1)
    events_path: str | None = None
    scope: RecordScope
    app_id: str | None = None
    window_id: str | None = None
    width: int = Field(ge=2)
    height: int = Field(ge=2)
    fps: int = Field(ge=1)
    show_cursor: bool
    timeout_s: int = Field(ge=1)
    max_bytes: int = Field(ge=1)
    started_at: float
    capture_bounds: Rect
    backing_scale: float = Field(gt=0.0)

    @field_validator("width", "height")
    @classmethod
    def _validate_even_dimensions(cls, value: int) -> int:
        if value % 2 != 0:
            raise ValueError(f"encoded video dimension must be an even integer, got {value}")
        return value


class RecordStopResult(_WireModel):
    """Response payload for ``POST /record/stop`` (and ``last_stopped`` receipt)."""

    recording_id: Identifier
    path: str = Field(min_length=1)
    events_path: str | None = None
    status: RecordingStatus
    duration_s: float = Field(ge=0.0)
    frame_count: int = Field(ge=0)
    measured_fps: float = Field(ge=0.0)
    bytes: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    codec: Literal["h264"] = "h264"
    dropped_secure_frames: int = Field(default=0, ge=0)
    event_count: int = Field(default=0, ge=0)
    capture_bounds: Rect
    backing_scale: float = Field(gt=0.0)


class RecordStatusResult(_WireModel):
    """Response payload for ``POST /record/status``."""

    active: bool
    recording_id: str | None = None
    path: str | None = None
    events_path: str | None = None
    elapsed_s: float = Field(default=0.0, ge=0.0)
    frame_count: int = Field(default=0, ge=0)
    bytes: int = Field(default=0, ge=0)
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    fps: int | None = Field(default=None, ge=1)
    last_stopped: RecordStopResult | None = None


class CursorStateParams(_WireModel):
    """Backwards-compatible ``proto: 1`` parameters for ``POST /cursor/state``."""

    mode: CursorMode
    x: float | None = None
    y: float | None = None
    display_id: str | None = Field(default=None, min_length=1, max_length=128)
    label: str | None = Field(default=None, max_length=256)
    ttl_ms: int | None = Field(default=None, ge=0, le=60_000)


class DirectEventsParams(_WireModel):
    """Parameters for ``POST /direct/events`` passive-listener delivery.

    ``wait_ms`` defaults to ``0`` (immediate return) for 100% backwards
    compatibility with polling callers while enabling instant (<1 ms) long-poll
    delivery up to 30 s.
    """

    after_seq: int = Field(default=0, ge=0)
    limit: int = Field(default=64, ge=1, le=500)
    wait_ms: int = Field(default=0, ge=0, le=30_000)


class VoiceLatencyMetrics(_WireModel):
    """Optional voice pipeline latency breakdown carried on :class:`DirectEvent`."""

    onset_detect_ms: float | None = Field(default=None, ge=0.0)
    eos_detect_ms: float | None = Field(default=None, ge=0.0)
    trim_saved_ms: float | None = Field(default=None, ge=0.0)
    queue_wait_ms: float | None = Field(default=None, ge=0.0)
    audio_duration_ms: float | None = Field(default=None, ge=0.0)


class DirectEvent(_WireModel):
    """One passive-listener event emitted by the companion's direct event stream."""

    event_id: str | None = Field(default=None, min_length=1, max_length=128)
    seq: int = Field(default=0, ge=0)
    kind: DirectEventKind
    timestamp: float = Field(default_factory=time.time)
    session_id: str | None = None
    text: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    voice_metrics: VoiceLatencyMetrics | None = Field(
        default=None,
        validation_alias=AliasChoices("voice_metrics", "voice_latency_metrics"),
    )


def parse_request_bytes(payload: bytes | str) -> RpcRequest:
    """Decode and strictly validate an inbound ``proto: 1`` POST request."""
    decoded = decode_strict_json(payload)
    if not isinstance(decoded, dict):
        raise ValueError("request envelope must be a JSON object")
    return RpcRequest.model_validate(decoded)


def parse_response_bytes(payload: bytes | str) -> RpcResponse:
    """Decode and strictly validate an inbound ``proto: 1`` POST response."""
    decoded = decode_strict_json(payload)
    if not isinstance(decoded, dict):
        raise ValueError("response envelope must be a JSON object")
    return _RESPONSE_ADAPTER.validate_python(decoded)


def parse_health_bytes(payload: bytes | str) -> HealthResponse:
    """Decode and strictly validate a bare ``GET /health`` response."""
    decoded = decode_strict_json(payload)
    if not isinstance(decoded, dict):
        raise ValueError("health response must be a JSON object")
    return HealthResponse.model_validate(decoded)


__all__ = [
    "ACTION_ADAPTER",
    "HEADER_CONTROL_KEY",
    "HEADER_INSTANCE_ID",
    "HEADER_SESSION_KEY",
    "MAX_BATCH_SIZE",
    "MAX_COORDINATE",
    "MAX_DRAG_MS",
    "MAX_DRAG_WAYPOINTS",
    "MAX_ENVELOPE_BYTES",
    "MAX_LEASE_TTL_S",
    "MACOS_UNSUPPORTED_KEYS",
    "MAX_POINTER_HISTORY_S",
    "MAX_SCROLL_DELTA",
    "MAX_TEXT_LENGTH",
    "MAX_WAIT_MS",
    "NORMALIZED_TARGET_KEYS",
    "PERMISSION_NAMES",
    "PROTO_VERSION",
    "REF_PATTERN",
    "ActParams",
    "ActionReceipt",
    "App",
    "AppsOperation",
    "AppsParams",
    "AxAction",
    "AxOp",
    "BatchParams",
    "BatchResult",
    "CaptureStreamConfig",
    "ClickAction",
    "ComputerAction",
    "Coordinate",
    "CoordinateSpace",
    "CursorMode",
    "CursorScope",
    "CursorStateParams",
    "DirectEvent",
    "DirectEventKind",
    "DirectEventsParams",
    "Display",
    "DoubleClickAction",
    "DragAction",
    "DragPathReceipt",
    "ElementRef",
    "ErrorCode",
    "Frame",
    "FrameGeometry",
    "HealthResponse",
    "HostStatusResult",
    "HoverAction",
    "Identifier",
    "InvocationSource",
    "KeyAction",
    "KeyPhase",
    "LeaseInfo",
    "LeaseMode",
    "LeaseParams",
    "LeaseUpdateAction",
    "LeaseUpdateParams",
    "ModifierKey",
    "MouseButton",
    "MouseDownAction",
    "MouseUpAction",
    "Node",
    "ObserveFormat",
    "ObserveParams",
    "OcrBlock",
    "Point",
    "StreamFrameItem",
    "StreamTelemetry",
    "unsupported_keys_for_platform",
    "unwrap_stream_frame",
    "Observation",
    "ObserveMode",
    "PasteTextAction",
    "PermissionName",
    "PermissionState",
    "Permissions",
    "PointerTrail",
    "PointerTrailDwell",
    "PointerTrailWaypoint",
    "Receipt",
    "RecordScope",
    "RecordStartResult",
    "RecordStatusResult",
    "RecordStopResult",
    "RecordingStatus",
    "Rect",
    "RpcError",
    "RpcErrorResponse",
    "RpcRequest",
    "RpcResponse",
    "RpcSuccessResponse",
    "ScrollAction",
    "SettleMode",
    "Target",
    "Tree",
    "TripleClickAction",
    "TypeAction",
    "UnitFraction",
    "UserPointer",
    "UserPointerElement",
    "VoiceLatencyMetrics",
    "WaitAction",
    "WaitUntilAction",
    "WaitUntilKind",
    "Window",
    "apply_tree_diff",
    "canonical_computer_key",
    "clear_normalized_targets",
    "decode_strict_json",
    "encode_strict_json",
    "format_permissions",
    "has_forbidden_app_id_chars",
    "map_model_visible_axis",
    "parse_health_bytes",
    "parse_request_bytes",
    "parse_response_bytes",
    "action_has_normalized_targets",
    "remap_action_for_host_space",
    "strip_normalized_targets_payload",
    "validate_action",
    "validate_action_for_observation",
    "validate_normalized_targets",
]
