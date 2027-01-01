"""First-class ``computer`` builtin tool with per-action Guardrails & policy.

Provides one op-based tool surface covering:

* Direct host inspection & automation: ``status``, ``apps``, ``observe``,
  ``act``, ``batch``, ``lease_acquire``, ``lease_release``,
  ``permissions_guide``.
* Fast steerable background worker orchestration: ``worker_start``,
  ``worker_status``, ``worker_steer``, ``worker_stop``.

Security & UX invariants enforced at every call:

1. **No direct companion controls:** Every RPC sent by this tool uses
   :class:`ComputerHostClient`, which unconditionally stamps
   ``invocation_source="agent_tool"`` and never carries the private control key
   (``permissions_guide`` always passes ``open=False``).
2. **Per-action Guardrails & Policy on ``batch``:** NEVER dispatches an
   unchecked batch. Every concrete action inside ``batch`` is individually
   schema-validated, checked against cached (merged) observation geometry /
   refs, checked against :class:`ComputerPolicyStore` (companion self-protection +
   user block list + narrowed ``app_ids`` + anti-spoofing target identity match
   + ``secure_input``), verified through
   :func:`local_operator.guardrails.check.check_tool_call`, and (when an
   explicit ``request_approval`` gate is installed on the context) authorized
   via :func:`local_operator.harness.approval.ask_approval` before hitting the
   host. Coalesces only same-target, same-observation runs and returns truthful
   partial receipts on mid-batch failure.
3. **Bounded ``ImageContent`` for Tier 1 screenshots:** Decodes base64 frame
   bytes off-loop through :func:`local_operator.media.sniff_image` and
   :func:`local_operator.imaging.bound_image_for_model`, returning bounded
   :class:`ImageContent` blocks without ever dumping base64 into tool text or
   JSONL trajectories.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from local_operator.atomic_files import is_link
from local_operator.computer_use.backend import (
    DEFAULT_BATCH_TIMEOUT_S,
    DEFAULT_CALL_TIMEOUT_S,
    NORMALIZED_POINTS_CAPABILITY,
    USER_POINTER_CAPABILITY,
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    compute_actions_rpc_timeout_s,
    host_supports_capability,
)
from local_operator.computer_use.navigation import (
    Destination,
    DirectControl,
    NavigationTurn,
    command_destination,
    destination_ax_target,
    destination_click,
    edit_payload,
    picker_field,
    picker_may_open,
    picker_ocr_row,
    picker_row,
    selection_tail,
)
from local_operator.computer_use.ocr_grounding import (
    format_ocr_blocks,
    match_ocr_target,
    rescale_ocr_blocks,
)
from local_operator.computer_use.pointer_context import (
    MAX_TRAIL_SUMMARY_POINTS,
    format_pointer_trail_summary,
    format_user_pointer,
)
from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyDecision,
    PolicyError,
    is_hard_denied_node,
    normalize_app_id,
)
from local_operator.computer_use.protocol import (
    MAX_BATCH_SIZE,
    MAX_POINTER_HISTORY_S,
    AppsOperation,
    AxAction,
    CaptureStreamConfig,
    ClickAction,
    ComputerAction,
    CoordinateSpace,
    CursorScope,
    DoubleClickAction,
    DragAction,
    ErrorCode,
    Frame,
    FrameGeometry,
    HoverAction,
    LeaseInfo,
    LeaseMode,
    LeaseUpdateAction,
    MouseDownAction,
    MouseUpAction,
    Node,
    Observation,
    ObserveFormat,
    ObserveMode,
    OcrBlock,
    PermissionName,
    RecordScope,
    Rect,
    ScrollAction,
    StreamFrameItem,
    Target,
    Tree,
    TripleClickAction,
    WaitAction,
    action_has_normalized_targets,
    apply_tree_diff,
    clear_normalized_targets,
    format_permissions,
    has_forbidden_app_id_chars,
    remap_action_for_host_space,
    unwrap_stream_frame,
    validate_action,
    validate_action_for_observation,
)
from local_operator.computer_use.recording import (
    COMPUTER_RECORDINGS_DIRNAME,
    RECORD_MAX_BYTES,
    RECORD_MAX_FPS,
    RECORD_MAX_TIMEOUT_S,
    RECORD_MAX_WIDTH,
    RECORD_MIN_BYTES,
    RECORD_MIN_FPS,
    RECORD_MIN_TIMEOUT_S,
    RECORD_MIN_WIDTH,
    clean_optional_id,
    format_record_start_result,
    format_record_status_result,
    format_record_stop_result,
    resolve_recording_path,
    validate_default_recording_dir,
    validate_record_start_args,
    validate_record_start_options,
)
from local_operator.computer_use.system1 import (
    COMMAND_MAX_ZOOMS_PER_COMMAND,
    COMMAND_MAX_ZOOMS_PER_STEP,
    COMMAND_ZOOM_KIND,
    COMMAND_ZOOM_MIN_CROP_PT,
    CommandStepDecision,
    VisualGroundingResult,
)
from local_operator.computer_use.targeting import (
    TargetingError,
    format_ax_directory,
    frame_has_logical_span,
    frame_logical_span,
    resolve_click_target,
)
from local_operator.computer_use.worker import (
    DEFAULT_WORKER_MAX_STEPS,
    MAX_WORKER_MAX_STEPS,
    CachedFrame,
    ComputerLease,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
    ExecutiveAuthorizationError,
    StaleEscalationError,
    find_live_worker,
    find_live_worker_by_job,
)
from local_operator.harness.intent import current_wire_intent
from local_operator.harness.types import (
    AgentTool,
    Content,
    ImageContent,
    TextContent,
    ToolContext,
    ToolResult,
)

logger = logging.getLogger(__name__)

ComputerOp = Literal[
    "status",
    "apps",
    "observe",
    "ground",
    "act",
    "batch",
    "command",
    "lease_acquire",
    "lease_update",
    "lease_release",
    "permissions_guide",
    "record_start",
    "record_stop",
    "record_status",
    "worker_start",
    "worker_status",
    "worker_steer",
    "worker_stop",
    "ask_executive",
]

READ_ONLY_OPS: frozenset[str] = frozenset(
    {
        "status",
        "observe",
        "ground",
        "permissions_guide",
        "record_status",
        "worker_status",
        "ask_executive",
    }
)

#: Mutating ``apps`` operations that change desktop focus or window state.
_WINDOW_MUTATING_APPS_OPS: frozenset[str] = frozenset(
    {"focus", "launch", "move", "resize", "minimize", "zoom", "close"}
)

#: Default TTL (seconds) for auto-acquired / auto-switched direct foreground
#: ``input`` leases when ``params.ttl_s`` is omitted. Swift's 30s default
#: expires during ordinary LLM turns or browser loads; 120s stays well inside
#: Swift's [5, 300] bounds while physical user input still revokes immediately
#: and ``cleanup_turn()`` still releases at turn end.
DEFAULT_AUTO_DIRECT_INPUT_TTL_S = 120

#: Sliding renewal window (seconds) for active direct foreground ``input``
#: leases. Reusing an existing matching direct lease renews once remaining
#: monotonic lifetime falls to ``min(window, ttl_s / 3)`` so short bursts incur
#: zero extra RPCs while long multi-app runs never silently hit TTL expiry.
DIRECT_LEASE_SLIDING_RENEW_WINDOW_S: float = 45.0

#: Accepted ``observe`` modes — the same enum :class:`ComputerParams` publishes
#: in its schema, so validation and the tool description cannot drift apart.
OBSERVE_MODES: frozenset[str] = frozenset(get_args(ObserveMode))


class ComputerParams(BaseModel):
    """Flat, op-discriminated parameters for the ``computer`` tool."""

    model_config = ConfigDict(extra="forbid")

    op: ComputerOp = Field(description="Operation to perform.")
    # Target / apps fields
    operation: AppsOperation | None = Field(
        default=None,
        description="App/window sub-op (apps).",
    )
    app_id: str | None = Field(
        default=None,
        description="Target app bundle/process id.",
    )
    window_id: str | None = Field(default=None, description="Window id within app_id.")
    x: int | None = Field(default=None, description="Window x (apps move).")
    y: int | None = Field(default=None, description="Window y (apps move).")
    width: int | None = Field(default=None, gt=0, description="Width px (apps resize).")
    height: int | None = Field(default=None, gt=0, description="Height px (apps resize).")
    # Observe / lease fields
    mode: ObserveMode | LeaseMode | None = Field(
        default=None,
        description="Observe mode (legacy lease alias).",
    )
    base_observation_id: str | None = Field(
        default=None, description="Base observation_id for ax_diff."
    )
    max_depth: int | None = Field(default=None, ge=1, le=64, description="AX traversal depth.")
    line_budget: int | None = Field(default=None, ge=1, le=16_000, description="AX line budget.")
    scale: float | None = Field(default=None, gt=0.0, le=1.0, description="Screenshot scale.")
    display_id: str | None = Field(
        default=None, min_length=1, max_length=128, description="Target display id (observe)."
    )
    crop: dict[str, Any] | None = Field(
        default=None, description="{x,y,width,height} crop rect (observe)."
    )
    format: ObserveFormat | None = Field(default=None, description="observe frame format.")
    jpeg_quality: float | None = Field(
        default=None, ge=0.1, le=1.0, description="JPEG quality (0.1..1.0)."
    )
    max_edge: int | None = Field(
        default=None, ge=64, le=4096, description="Max frame edge px (observe)."
    )
    count: int | None = Field(default=None, ge=1, le=8, description="Burst count (stream_frames).")
    window_ms: int | None = Field(
        default=None, ge=1, le=30_000, description="Burst window ms (stream_frames)."
    )
    wait_ms: int | None = Field(
        default=None, ge=0, le=30_000, description="Long-poll wait ms (stream_frames)."
    )
    include_ocr: bool | None = Field(default=None, description="Add Vision OCR boxes (observe).")
    pointer_history_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_POINTER_HISTORY_S,
        description=("Pointer trail seconds (observe, 0-30; needs user_pointer)."),
    )
    lease_mode: LeaseMode | None = Field(
        default=None,
        description="Lease/worker mode.",
    )
    capture_stream: dict[str, Any] | None = Field(
        default=None,
        description="HFR capture_stream config for input lease_acquire.",
    )
    lease_action: LeaseUpdateAction | None = Field(
        default=None,
        description="lease_update action.",
    )
    cursor_scope: CursorScope | None = Field(
        default=None,
        description="Cursor scope; 'desktop' crosses apps, 'app' narrows.",
        json_schema_extra={"default": "desktop"},
    )
    lease_id: str | None = Field(default=None, description="Active desktop lease id.")
    ttl_s: int | None = Field(default=None, ge=5, le=300, description="Lease TTL seconds.")
    # Act / batch fields
    action: dict[str, Any] | None = Field(default=None, description="Action object (act).")
    actions: list[dict[str, Any]] | None = Field(
        default=None, description="Ordered actions (batch, same observation_id)."
    )
    settle: Literal["none", "change", "idle"] = Field(
        default="change", description="Post-action settle."
    )
    return_diff: bool = Field(
        default=False,
        description="Post-action AX diff.",
    )
    return_screenshot: bool = Field(
        default=False,
        description="Inline post-action screenshot.",
    )
    # Permissions guide
    permission: PermissionName | None = Field(
        default=None, description="Permission name (permissions_guide)."
    )
    # Worker orchestration & narrowing scope fields
    goal: str | None = Field(default=None, description="Task goal (worker_start).")
    app_ids: list[str] | None = Field(
        default=None,
        description="Narrowing-only app_id scope.",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_WORKER_MAX_STEPS,
        description="Step cap (worker_start; command default 8, max 12).",
    )
    worker_id: str | None = Field(default=None, description="Target worker id.")
    from_step: int | None = Field(default=None, ge=0, description="Trajectory start step.")
    to_step: int | None = Field(default=None, ge=0, description="Trajectory end step.")
    tail: int | None = Field(default=None, ge=1, le=500, description="Last N trajectory events.")
    after_seq: int | None = Field(default=None, ge=0, description="Events with seq > after_seq.")
    wait_s: float | None = Field(
        default=None,
        ge=0.0,
        le=30.0,
        description="Wait up to N s for state/step change (worker_status).",
    )
    command: str | None = Field(
        default=None,
        description=("Natural-language command (command) or steer verb (worker_steer)."),
    )
    instruction: str | None = Field(default=None, description="Instruction (worker_steer).")
    escalation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Escalation id (worker_steer).",
    )
    executive_session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Executive session id (worker_start).",
    )
    question: str | None = Field(
        default=None,
        max_length=2000,
        description="Question for Executive (ask_executive).",
    )
    context_summary: str | None = Field(
        default=None,
        max_length=1200,
        description="Screen/task context (ask_executive).",
    )
    # System 1 visual grounding fields (op='ground')
    target_description: str | None = Field(default=None, description="Target description (ground).")
    observation_id: str | None = Field(default=None, description="Cached observation_id (ground).")
    auto_observe: bool = Field(
        default=True,
        description="Auto-capture if uncached (ground).",
    )
    min_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Min confidence (ground, default 0.75).",
    )
    vet_action: str | None = Field(default=None, description="Action summary to vet (ground).")
    # Screen recording fields (op='record_start' / 'record_stop')
    path: str | None = Field(
        default=None,
        description="Output .mp4 path (record_start).",
    )
    scope: RecordScope | None = Field(
        default=None,
        description="Capture scope (record_start).",
    )
    fps: int | None = Field(
        default=None,
        ge=RECORD_MIN_FPS,
        le=RECORD_MAX_FPS,
        description="FPS 5-60, default 30 (record_start).",
    )
    max_width: int | None = Field(
        default=None,
        ge=RECORD_MIN_WIDTH,
        le=RECORD_MAX_WIDTH,
        description="Max width 480-3840, default 1920 (record_start).",
    )
    show_cursor: bool | None = Field(
        default=None,
        description="Include OS cursor, default true (record_start).",
    )
    timeout_s: int | None = Field(
        default=None,
        ge=RECORD_MIN_TIMEOUT_S,
        le=RECORD_MAX_TIMEOUT_S,
        description="Auto-stop s 1-600, default 300 (record_start).",
    )
    max_bytes: int | None = Field(
        default=None,
        ge=RECORD_MIN_BYTES,
        le=RECORD_MAX_BYTES,
        description="Max bytes, default 192 MiB (record_start).",
    )
    record_events: bool | None = Field(
        default=None,
        description="Write events log, default true (record_start).",
    )
    recording_id: str | None = Field(
        default=None,
        description="Active recording id (record_stop).",
    )

    @field_validator(
        "fps",
        "max_width",
        "timeout_s",
        "max_bytes",
        "x",
        "y",
        "width",
        "height",
        "wait_s",
        mode="before",
    )
    @classmethod
    def _reject_bool_recording_ints(cls, value: Any) -> Any:
        # Pydantic v2 coerces bool to int/float (True -> 1 / 1.0) on non-strict
        # numeric fields; reject booleans before coercion so wait_s=True or
        # timeout_s=True never silently becomes 1.
        if isinstance(value, bool):
            raise ValueError("must be numeric, not a boolean")
        return value


def _computer_tier_for(args: Mapping[str, Any]) -> Literal["read", "write", "exec"]:
    op = str(args.get("op") or "").strip()
    if op in READ_ONLY_OPS:
        return "read"
    if op == "apps" and (args.get("operation") or "list") == "list":
        return "read"
    if op in ("record_start", "record_stop"):
        return "write"
    return "exec"


def _computer_resource_keys(args: Mapping[str, Any], cwd: str = "") -> tuple[str, ...]:
    del cwd
    if _computer_tier_for(args) == "read":
        return ()
    return ("computer:desktop",)


def _describe_computer_approval(args: Mapping[str, Any], cwd: str = "") -> str:
    del cwd
    op = str(args.get("op") or "unknown")
    app_id = args.get("app_id")
    if op == "batch" and isinstance(args.get("actions"), list):
        kinds = [str(a.get("kind", "?")) for a in args["actions"][:5] if isinstance(a, Mapping)]
        suffix = ", ..." if len(args["actions"]) > 5 else ""
        return f"computer batch ({len(args['actions'])} actions: {', '.join(kinds)}{suffix})"
    if op == "act" and isinstance(args.get("action"), Mapping):
        kind = args["action"].get("kind", "?")
        return f"computer act ({kind})" + (f" on {app_id}" if app_id else "")
    if op == "command":
        command = str(args.get("command") or "")[:80]
        return f"computer command: {command}" + (f" on {app_id}" if app_id else "")
    if op == "worker_start":
        goal = str(args.get("goal") or "")[:80]
        return f"computer worker_start: {goal}"
    if op == "record_start":
        target = str(args.get("app_id") or args.get("scope") or "display")
        dest = str(args.get("path") or "").strip()
        return f"computer record_start ({target})" + (f" -> {dest}" if dest else "")
    return f"computer {op}" + (f" ({app_id})" if app_id else "")


_SPARSE_AX_CONTAINER_ROLES: frozenset[str] = frozenset(
    {
        "axapplication",
        "axwindow",
        "axgroup",
        "axscrollarea",
        "axsplitgroup",
        "axunknown",
        "axpane",
        "axsheet",
        "axcanvas",
        "application",
        "window",
        "group",
        "pane",
    }
)
_SPARSE_AX_ACTIONABLE_OPS: frozenset[str] = frozenset(
    {
        "press",
        "axpress",
        "set_value",
        "confirm",
        "axconfirm",
        "pick",
        "axpick",
        "show_menu",
        "axshowmenu",
        "increment",
        "axincrement",
        "decrement",
        "axdecrement",
    }
)


def is_sparse_ax_tree(tree: Tree | None) -> bool:
    """Return True when an AX tree is too sparse to drive UI without visual grounding.

    GPU/custom-rendered apps (CapCut, games, canvases) often expose only the
    bare root window (<=1 container node) or 2-3 container nodes with zero
    actionable child controls. Compact native trees that already expose an
    explicit actionable non-container control (e.g. ``AXButton`` with ``press``
    or ``AXPress``) stay pure Tier-0 AX without extra Screen Recording overhead.
    """
    if tree is None or len(tree.nodes) == 0:
        return True
    if len(tree.nodes) > 3:
        return False
    for node in tree.nodes:
        role = (node.role or "").strip().lower()
        if role not in _SPARSE_AX_CONTAINER_ROLES and any(
            (op or "").strip().lower() in _SPARSE_AX_ACTIONABLE_OPS for op in (node.actions or ())
        ):
            return False
    return True


def format_ax_tree(tree: Tree, *, max_lines: int = 120) -> str:
    """Format an AX tree/diff into a compact, token-efficient summary.

    Masks hard-denied password/secure nodes even if ``node.redacted`` is False,
    and guards cyclic ``parent`` references with a ``visited`` set.
    """
    budget = max(1, int(max_lines))
    lines: list[str] = []
    if tree.kind == "diff":
        header = f"Tree diff (base={tree.base_observation_id or 'none'})"
        if tree.removed:
            lines.append(f"{header}; removed: {', '.join(tree.removed)}")
        else:
            lines.append(header)
    else:
        lines.append("Tree full")

    children_by_parent: dict[str | None, list[Node]] = {}
    node_ids = {n.ref for n in tree.nodes}
    for node in tree.nodes:
        parent_key = node.parent if node.parent in node_ids else None
        children_by_parent.setdefault(parent_key, []).append(node)
    for bucket in children_by_parent.values():
        bucket.sort(key=lambda n: n.index)

    emitted = 0
    visited: set[str] = set()

    def _emit_node(node: Node, depth: int) -> None:
        nonlocal emitted
        indent = "  " * min(depth, 10)
        parts: list[str] = [f"{indent}{node.ref} [{node.role}]"]
        if node.redacted or is_hard_denied_node(node):
            parts.append("[REDACTED]")
        else:
            if node.name:
                parts.append(json.dumps(node.name, ensure_ascii=False))
            if node.value is not None and node.value != "":
                val = node.value if len(node.value) <= 80 else node.value[:77] + "..."
                parts.append(f"value={json.dumps(val, ensure_ascii=False)}")
        if node.focused:
            parts.append("focused")
        if not node.enabled:
            parts.append("disabled")
        if node.bounds is not None:
            b = node.bounds
            parts.append(f"({b.x:g},{b.y:g} {b.width:g}x{b.height:g})")
        if node.actions:
            parts.append(f"actions=[{','.join(node.actions)}]")
        lines.append(" ".join(parts))
        emitted += 1

    def _visit(parent_ref: str | None, depth: int) -> None:
        for node in children_by_parent.get(parent_ref, ()):
            if emitted >= budget:
                return
            if node.ref in visited:
                continue
            visited.add(node.ref)
            _emit_node(node, depth)
            _visit(node.ref, depth + 1)

    _visit(None, 0)
    # Emit any nodes unreachable from root due to cyclic parent references.
    if emitted < budget and len(visited) < len(tree.nodes):
        for node in tree.nodes:
            if emitted >= budget:
                break
            if node.ref in visited:
                continue
            visited.add(node.ref)
            _emit_node(node, 0)
            _visit(node.ref, 1)

    if tree.truncated or emitted < len(tree.nodes):
        lines.append(f"... ({len(tree.nodes) - emitted} more nodes; truncated={tree.truncated})")
    return "\n".join(lines)


def _model_max_edge() -> int:
    """Return the long-edge ceiling (px) Core applies to frames shown to the model."""
    from local_operator.imaging import (
        IMAGE_INGEST_MAX_EDGE,
        IMAGE_MAX_EDGE,
        IMAGE_SCREEN_MAX_EDGE,
    )

    return min(IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE, IMAGE_MAX_EDGE)


def _remap_action_for_dispatch(
    controller: ComputerUseWorkerController,
    action: ComputerAction,
    parsed_obs: Observation | None,
) -> ComputerAction:
    """Remap a validated pointer action from model-shown space to companion host space.

    Keeps validation, OCR/grounding, and the model's view strictly in the
    downscaled ``model_visible`` space while ensuring the companion receives
    coordinates matching its own cached ``frame.geometry.model_visible``.
    """
    if not isinstance(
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
        return action
    if action_has_normalized_targets(action):
        client = getattr(controller, "client", None)
        if not host_supports_capability(client, NORMALIZED_POINTS_CAPABILITY):
            # Legacy host: its strict wire has no u/v, so degrade to the legacy
            # integer path (remapped below; the backend also strips the keys).
            cleared = clear_normalized_targets(action)
            if not isinstance(
                cleared,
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
                return action
            action = cleared
        # Capable host: fractions stay un-quantised. A mixed drag still has its
        # integer-only components remapped by ``remap_action_for_host_space``.
    if action.observation_id is None or action.frame_id is None:
        # Frame-less live action: no cached frame to remap from (the host-size
        # lookup treats missing ids as unknown anyway).
        return action
    host_size = controller.get_host_model_visible(action.observation_id, action.frame_id)
    if host_size is None:
        return action

    model_size: tuple[int, int] | None = None
    if parsed_obs is not None:
        candidate_frames = ([parsed_obs.frame] if parsed_obs.frame is not None else []) + [
            unwrap_stream_frame(item) for item in (parsed_obs.frames or ())
        ]
        matched = next((f for f in candidate_frames if f.frame_id == action.frame_id), None)
        if matched is not None:
            model_size = (
                matched.geometry.model_visible.width,
                matched.geometry.model_visible.height,
            )
    if model_size is None:
        cached_frame = controller.get_cached_frame(action.observation_id)
        if cached_frame is not None and cached_frame.frame_id == action.frame_id:
            model_size = (
                cached_frame.geometry.model_visible.width,
                cached_frame.geometry.model_visible.height,
            )
    if model_size is None:
        return action
    return remap_action_for_host_space(action, model_size=model_size, host_size=host_size)


def _decode_frame_raw_bytes(frame: Frame) -> bytes | None:
    """Decode raw base64 frame bytes off-loop for caching or grounding."""
    if not frame.data_b64:
        return None
    try:
        raw = base64.b64decode(frame.data_b64.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None
    return raw or None


def _decode_frame_to_image_content(
    frame: Frame,
    *,
    worker_record: ComputerUseWorkerRecord | None = None,
    observation_id: str = "",
    raw_bytes: bytes | None = None,
) -> tuple[ImageContent | None, str | None, FrameGeometry | None, str | None]:
    """Decode base64 screenshot frame into bounded ImageContent off the event loop.

    Returns ``(image_content, caption, synced_geometry, artifact_ref)``:
    - Verifies actual decoded image dimensions via ``sniff_image`` against
      ``frame.geometry.model_visible`` and syncs ``FrameGeometry.model_visible``
      truthfully whenever resize/host scaling changed dimensions.
    - Saves visual artifacts with truthful ``(raw, info.mime_type, info.width, info.height)``
      and returns the saved artifact path/ref for trajectory event attachment.
    """
    if raw_bytes is None:
        if not frame.data_b64:
            return None, None, None, None
        try:
            raw = base64.b64decode(frame.data_b64.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            return None, "[screenshot error: invalid base64 frame data]", None, None
        if not raw:
            return None, "[screenshot error: empty frame data]", None, None
    else:
        raw = raw_bytes

    from local_operator.imaging import (
        IMAGE_INGEST_MAX_EDGE,
        IMAGE_MAX_EDGE,
        IMAGE_SCREEN_MAX_EDGE,
        bound_image_for_model,
    )
    from local_operator.media import sniff_image

    info = sniff_image(raw)
    if (
        info is None
        or (info.width is not None and info.width <= 0)
        or (info.height is not None and info.height <= 0)
    ):
        return None, f"[screenshot error: unrecognized image bytes ({len(raw)} bytes)]", None, None

    max_edge = min(IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE, IMAGE_MAX_EDGE)
    # Hot path: when native /observe already returned a JPEG/PNG within max_edge,
    # bound_image_for_model skips PIL resize/re-encode cleanly.
    try:
        payload, wire_mime, summary = bound_image_for_model(raw, info, max_edge=max_edge)
    except ValueError as exc:
        return None, f"[screenshot error: cannot decode frame ({exc})]", None, None

    out_info = sniff_image(payload)
    out_w = out_info.width if out_info is not None else None
    out_h = out_info.height if out_info is not None else None
    if out_info is None or out_w is None or out_h is None or out_w <= 0 or out_h <= 0:
        # Formats like HEIF omit dimensions from container headers (sniff_image
        # returns width=None, height=None). Fall back to Pillow decode before
        # refusing so we never raise TypeError comparing None <= 0.
        try:
            import io

            from local_operator.imaging import pillow_image_module

            pil_image = pillow_image_module()
            if pil_image is not None:
                with pil_image.open(io.BytesIO(payload)) as decoded:
                    out_w, out_h = decoded.size
        except Exception:  # noqa: BLE001
            out_w, out_h = None, None
    if out_w is None or out_h is None or out_w <= 0 or out_h <= 0:
        return None, "[screenshot error: resized frame has invalid image dimensions]", None, None

    synced_geometry = frame.geometry
    if out_w != frame.geometry.model_visible.width or out_h != frame.geometry.model_visible.height:
        synced_geometry = frame.geometry.model_copy(
            update={
                "model_visible": CoordinateSpace(width=out_w, height=out_h),
            }
        )
    caption_bounds = ""
    bounds = synced_geometry.capture_bounds
    if bounds is not None:
        # Logical desktop capture span: normalized (u, v) fractions and AX bounds
        # are both expressed against it, so the model can reason about them.
        caption_bounds = (
            f" capture_bounds={bounds.x:g},{bounds.y:g} {bounds.width:g}x{bounds.height:g}"
        )

    source_sha256 = hashlib.sha256(raw).hexdigest()
    artifact_ref: str | None = None
    if worker_record is not None:
        try:
            saved = worker_record.trajectory.save_screenshot_artifact(
                frame_id=frame.frame_id,
                observation_id=observation_id or "obs",
                raw_bytes=raw,
                mime_type=info.mime_type,
                width=info.width if info.width is not None else out_w,
                height=info.height if info.height is not None else out_h,
            )
            if saved is not None:
                artifact_ref = str(
                    getattr(saved, "artifact_path", None)
                    or getattr(saved, "path", None)
                    or (saved.get("artifact_path") if isinstance(saved, Mapping) else saved)
                )
        except Exception:  # noqa: BLE001
            logger.debug("failed to save screenshot artifact", exc_info=True)

    return (
        ImageContent(
            data=base64.b64encode(payload).decode("ascii"),
            mime_type=wire_mime,
            source_sha256=source_sha256,
        ),
        (
            f"[screenshot frame_id={frame.frame_id} "
            f"model_visible={synced_geometry.model_visible.width}"
            f"x{synced_geometry.model_visible.height} "
            f"native={synced_geometry.native.width}x{synced_geometry.native.height}"
            f"{caption_bounds} ({summary})]"
        ),
        synced_geometry,
        artifact_ref,
    )


def _strip_frame_b64(payload: dict[str, Any]) -> dict[str, Any]:
    """Never return raw base64 screenshot strings in tool text or details."""
    cleaned = dict(payload)
    for key in ("frame", "screenshot"):
        frame = cleaned.get(key)
        if isinstance(frame, Mapping) and "data_b64" in frame:
            fcopy = dict(frame)
            fcopy.pop("data_b64", None)
            cleaned[key] = fcopy
    post_obs = cleaned.get("post_observation")
    if isinstance(post_obs, Mapping):
        cleaned["post_observation"] = _strip_frame_b64(dict(post_obs))
    frames = cleaned.get("frames")
    if isinstance(frames, list):
        cleaned_frames: list[Any] = []
        for item in frames:
            if isinstance(item, Mapping):
                if "data_b64" in item:
                    icopy = dict(item)
                    icopy.pop("data_b64", None)
                    cleaned_frames.append(icopy)
                elif isinstance(item.get("frame"), Mapping) and "data_b64" in item["frame"]:
                    icopy = dict(item)
                    fcopy = dict(item["frame"])
                    fcopy.pop("data_b64", None)
                    icopy["frame"] = fcopy
                    cleaned_frames.append(icopy)
                else:
                    cleaned_frames.append(item)
            else:
                cleaned_frames.append(item)
        cleaned["frames"] = cleaned_frames
    return cleaned


def _resolve_config_dir(context: ToolContext | None) -> Path | None:
    if context is not None and context.memory_config_dir:
        return Path(context.memory_config_dir)
    return None


def _effective_allowed_app_ids(
    closure_allowed: Sequence[str] | None,
    param_allowed: Sequence[str] | None,
) -> list[str] | None:
    """Strictly intersect closure and per-call ``app_ids`` (narrowing only, never expanding)."""
    if closure_allowed is None and param_allowed is None:
        return None
    if closure_allowed is not None and param_allowed is not None:
        base = {
            normalize_app_id(item)
            for item in closure_allowed
            if not has_forbidden_app_id_chars(item) and item.strip()
        }
        narrow = {
            normalize_app_id(item)
            for item in param_allowed
            if not has_forbidden_app_id_chars(item) and item.strip()
        }
        return sorted(base & narrow)
    chosen = closure_allowed if closure_allowed is not None else param_allowed
    assert chosen is not None
    return sorted(
        {
            normalize_app_id(item)
            for item in chosen
            if not has_forbidden_app_id_chars(item) and item.strip()
        }
    )


def _cache_merged_observation(
    controller: ComputerUseWorkerController,
    observation: Observation,
    *,
    fallback_base_id: str | None = None,
) -> Observation:
    """Merge ``ax_diff`` trees and preserve existing same-ID metadata before caching.

    Preserves surviving element refs AND unchanged ``AXSecureTextField`` /
    ``redacted=True`` nodes across incremental diff observations as well as
    companion ``return_diff=True`` + ``return_screenshot=True`` combinations
    that cache a screenshot payload under the same ``observation_id``.
    """
    merged = observation
    existing_obs: Observation | None = None
    existing_raw = controller.get_cached_observation(observation.observation_id)
    if existing_raw is not None:
        try:
            existing_obs = Observation.model_validate(existing_raw)
        except ValidationError:
            existing_obs = None

    if observation.tree is not None and observation.tree.kind == "diff":
        base_id = observation.tree.base_observation_id or fallback_base_id
        base_raw = controller.get_cached_observation(base_id) if base_id else None
        base_obs: Observation | None = None
        if base_raw is not None:
            try:
                base_obs = Observation.model_validate(base_raw)
            except ValidationError:
                base_obs = None
        if base_obs is not None and base_obs.tree is not None:
            merged_tree = apply_tree_diff(base_obs.tree, observation.tree)
            updates: dict[str, Any] = {"tree": merged_tree}
            if observation.target is None and base_obs.target is not None:
                updates["target"] = base_obs.target
            merged = observation.model_copy(update=updates)
        elif (
            existing_obs is not None
            and existing_obs.tree is not None
            and existing_obs.tree.kind == "full"
        ):
            merged = observation.model_copy(update={"tree": existing_obs.tree})

    if existing_obs is not None:
        preserve: dict[str, Any] = {}
        if merged.tree is None and existing_obs.tree is not None:
            preserve["tree"] = existing_obs.tree
        if merged.target is None and existing_obs.target is not None:
            preserve["target"] = existing_obs.target
        if merged.frame is None and existing_obs.frame is not None:
            preserve["frame"] = existing_obs.frame
        if not merged.frames and existing_obs.frames:
            preserve["frames"] = existing_obs.frames
        if merged.ocr_blocks is None and existing_obs.ocr_blocks is not None:
            preserve["ocr_blocks"] = existing_obs.ocr_blocks
            if merged.ocr_latency_ms is None and existing_obs.ocr_latency_ms is not None:
                preserve["ocr_latency_ms"] = existing_obs.ocr_latency_ms
        if not merged.window_title and existing_obs.window_title:
            preserve["window_title"] = existing_obs.window_title
        if existing_obs.secure_input and not merged.secure_input:
            preserve["secure_input"] = True
        if preserve:
            merged = merged.model_copy(update=preserve)

    merged_clean = _strip_frame_b64(merged.model_dump(mode="json"))
    controller.remember_observation(merged_clean)
    return merged


_CURRENT_CALL_ID: ContextVar[str] = ContextVar("computer_tool_call_id", default="")


def _ok_result(
    content: list[Content],
    *,
    details: dict[str, Any] | None = None,
    is_error: bool = False,
) -> ToolResult:
    return ToolResult(
        tool_call_id=_CURRENT_CALL_ID.get(),
        tool_name="computer",
        content=content,
        details=details,
        is_error=is_error,
    )


def _build_permission_handoff(
    *,
    reason: Literal["os_permission_missing"],
    missing_permissions: Sequence[str] = (),
    app_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Build the structured OS-permission -> Drag-to-Settings handoff contract."""
    return {
        "kind": "computer_permission_required",
        "reason": reason,
        "missing_permissions": list(missing_permissions),
        "app_id": app_id,
        "session_id": session_id,
        "guide_route": "/v1/desktop/computer/permissions/guide",
        "approve_and_guide_route": "/v1/desktop/computer/permissions/approve-and-guide",
        "wizard_command": "lop permissions wizard",
        "can_resume_after_grant": True,
    }


def _extract_missing_permissions(
    exc_details: Mapping[str, Any],
    params: ComputerParams,
) -> list[str]:
    raw_list = exc_details.get("missing_permissions")
    if isinstance(raw_list, (list, tuple)):
        cleaned = [str(item).strip() for item in raw_list if str(item).strip()]
        if cleaned:
            return cleaned
    single = exc_details.get("permission")
    if isinstance(single, str) and single.strip():
        return [single.strip()]
    if params.op == "observe" and (
        params.mode in ("window_screenshot", "screenshot", "ocr")
        or (params.mode is None and params.scope == "display" and params.app_id is None)
    ):
        return ["screen_recording"]
    if params.op in ("ground", "record_start", "record_stop", "record_status", "command"):
        return ["screen_recording"]
    return ["accessibility"]


def _policy_denied_result(
    decision: PolicyDecision,
    *,
    session_id: str,
) -> ToolResult:
    """Emit a structured policy refusal (never emits ``permission_handoff``)."""
    del session_id
    return _error_result(
        decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
        decision.reason,
        details={
            "app_id": decision.app_id,
            "blocked_by_user": decision.blocked_by_user,
        },
        permission_handoff=None,
    )


def _error_result(
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    permission_handoff: dict[str, Any] | None = None,
) -> ToolResult:
    payload: dict[str, Any] = {"ok": False, "code": code, "message": message}
    if details:
        payload["details"] = details
    if permission_handoff is not None:
        payload["permission_handoff"] = permission_handoff
    return ToolResult(
        tool_call_id=_CURRENT_CALL_ID.get(),
        tool_name="computer",
        content=[TextContent(text=f"computer error ({code}): {message}")],
        details=payload,
        is_error=True,
    )


async def _guardrail_check_single_action(
    *,
    action_dict: dict[str, Any],
    target_app_id: str | None,
    context: ToolContext | None,
    action_index: int | None = None,
) -> str | None:
    """Run the harness guardrail + approval seam on ONE concrete computer action.

    Returns a refusal text string if blocked/denied, or ``None`` if allowed.
    """
    from local_operator.guardrails import check as guard_check

    synthetic_args: dict[str, Any] = {
        "op": "act",
        "action": action_dict,
    }
    if target_app_id:
        synthetic_args["app_id"] = target_app_id

    # Preserve omitted cwd cleanly (never invent an eager os.getcwd() default).
    cwd = (context.cwd or "") if context is not None else ""
    session_id = (context.session_id if context is not None else "") or ""
    scratchpad = context.scratchpad_dir if context is not None else None
    call_ctx = guard_check.CallContext(
        cwd=cwd,
        env={},
        scratchpad=scratchpad,
        session_id=session_id,
        user_request="",
        intent=(
            f"computer batch action[{action_index}] {action_dict.get('kind', '')}"
            if action_index is not None
            else f"computer act {action_dict.get('kind', '')}"
        ),
    )

    try:
        settings = guard_check.read_settings()
        outcome = await guard_check.check_tool_call(
            "computer",
            synthetic_args,
            call_ctx,
            judge=None,
            settings=settings,
            system1=getattr(context, "guard_system1", None) if context is not None else None,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on guardrail error
        logger.error("computer per-action guardrail check raised", exc_info=True)
        return (
            f"{guard_check.BLOCK_MARKER} (error): safety check failed for action "
            f"{action_index if action_index is not None else 0} ({exc}). Nothing was run."
        )
    if outcome is not None and outcome.blocked:
        return outcome.text

    # Also invoke the session's per-action approval hook for batch sub-actions
    # through harness.approval.ask_approval so 2-arg and 3-arg (job_id) gates
    # and Team Bridge taint flags behave identically to loop-gated tools.
    if action_index is not None and context is not None and context.request_approval is not None:
        from local_operator.harness.approval import (
            ApprovalUnavailableError,
            ask_approval,
        )
        from local_operator.harness.bridge_egress import context_is_latched

        desc = _describe_computer_approval(synthetic_args, cwd)
        try:
            approved = await ask_approval(
                context.request_approval,
                "computer",
                desc,
                getattr(context, "job_id", None),
                bridge_latched=context_is_latched(context),
            )
        except ApprovalUnavailableError as exc:
            return f"Approval unavailable for batch action[{action_index}]: {exc}"
        except Exception as exc:  # noqa: BLE001 - fail closed
            return f"Approval check failed for batch action[{action_index}]: {exc}"
        if not approved:
            return f"Denied by approval gate at batch action[{action_index}]: {desc}"

    return None


def _evaluate_target_policy(
    policy: ComputerPolicyStore,
    *,
    session_id: str,
    allowed_app_ids: Sequence[str] | None,
    app_id: str,
    window_title: str | None = None,
    is_secure_input: bool = False,
    node: Node | None = None,
) -> ToolResult | None:
    """The single policy evaluation point shared by observe, act, and batch.

    Callers evaluate exactly once per operation with the best live inputs they
    have (host response values for ``observe``; cached observation title and
    Secure Input for ``act``/``batch``), so a target that passes cannot fail
    later for a drifting reason.
    """
    decision = policy.check_target(
        app_id,
        session_id=session_id,
        allowed_app_ids=allowed_app_ids,
        window_title=window_title,
        is_secure_input=is_secure_input,
        node=node,
    )
    if not decision.allowed:
        return _policy_denied_result(decision, session_id=session_id)
    return None


def _check_policy_for_action(
    policy: ComputerPolicyStore,
    *,
    session_id: str,
    target_app_id: str | None,
    target_window_id: str | None = None,
    allowed_app_ids: Sequence[str] | None,
    action: ComputerAction,
    cached_obs: Mapping[str, Any] | None,
) -> tuple[Target | None, ToolResult | None]:
    """Validate target app + anti-spoofing identity + secure_input + AX node."""
    obs_app_id: str | None = None
    obs_window_id: str | None = None
    window_title: str | None = None
    is_secure_input = False
    target_node: Node | None = None

    if cached_obs is not None:
        obs_target = cached_obs.get("target")
        if isinstance(obs_target, Mapping):
            maybe_app = obs_target.get("app_id")
            if isinstance(maybe_app, str) and maybe_app.strip():
                obs_app_id = maybe_app
            maybe_win = obs_target.get("window_id")
            if isinstance(maybe_win, str) and maybe_win.strip():
                obs_window_id = maybe_win.strip()
        maybe_title = cached_obs.get("window_title")
        if isinstance(maybe_title, str):
            window_title = maybe_title
        is_secure_input = bool(cached_obs.get("secure_input", False))
        if isinstance(action, AxAction):
            raw_tree = cached_obs.get("tree")
            if isinstance(raw_tree, Mapping):
                for raw_node in raw_tree.get("nodes") or ():
                    if isinstance(raw_node, Mapping) and raw_node.get("ref") == action.ref:
                        try:
                            target_node = Node.model_validate(raw_node)
                        except ValidationError:
                            target_node = None
                        break

    if target_app_id is not None and has_forbidden_app_id_chars(target_app_id):
        return None, _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "app_id must not contain control characters, NUL bytes, "
            "or invisible format characters.",
        )

    # A target that differs from the cached observation is a stale observation,
    # not spoofing: multi-app desktop sessions observe one app and act on the
    # next. Refuse clearly so the caller observes the new target (the lease
    # auto-switches on the next call).
    if (
        target_app_id is not None
        and target_app_id.strip()
        and obs_app_id is not None
        and normalize_app_id(target_app_id) != normalize_app_id(obs_app_id)
    ):
        return None, _error_result(
            ErrorCode.STALE_OBSERVATION.value,
            f"stale observation: observation targets {obs_app_id!r} but this call targets "
            f"{target_app_id!r}; observe the new app or act without observation_id.",
            details={"app_id": target_app_id, "observation_app_id": obs_app_id},
        )

    resolved_app = (
        target_app_id if isinstance(target_app_id, str) and target_app_id.strip() else None
    ) or obs_app_id
    if not resolved_app:
        return None, _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "target app_id is required (pass app_id or observe the target app first).",
        )

    if target_window_id and obs_window_id and target_window_id != obs_window_id:
        return None, _error_result(
            ErrorCode.POLICY_DENIED.value, "Window does not match the cached observation."
        )
    resolved_window = (
        target_window_id.strip()
        if isinstance(target_window_id, str) and target_window_id.strip()
        else None
    ) or obs_window_id
    resolved_target = Target(app_id=resolved_app, window_id=resolved_window)

    policy_err = _evaluate_target_policy(
        policy,
        session_id=session_id,
        allowed_app_ids=allowed_app_ids,
        app_id=resolved_app,
        window_title=window_title,
        is_secure_input=is_secure_input,
        node=target_node,
    )
    if policy_err is not None:
        return None, policy_err
    return resolved_target, None


@dataclass
class _OpContext:
    """Resolved per-invocation execution context passed to op helpers."""

    params: ComputerParams
    active_ctx: ToolContext | None
    controller: ComputerUseWorkerController
    client: ComputerHostClient
    policy: ComputerPolicyStore
    session_id: str
    turn_id: str | None
    worker_id: str | None
    worker_record: ComputerUseWorkerRecord | None
    lease: ComputerLease | None
    effective_allowed_apps: list[str] | None
    record_event: Callable[..., None]
    navigation: NavigationTurn | None = None
    navigation_title: str | None = None
    parent_allowed_app_ids: tuple[str, ...] | None = None

    @property
    def effective_lease_id(self) -> str | None:
        return self.lease.lease_id if self.lease else self.params.lease_id

    @property
    def background(self) -> bool:
        return self.params.lease_mode == "background"

    @property
    def cursor_scope(self) -> CursorScope:
        worker = self.worker_record
        if self.background or (worker and worker.cursor_scope == "app"):
            return "app"
        inherited = (
            self.lease.cursor_scope if self.lease else worker.cursor_scope if worker else "desktop"
        )
        return self.params.cursor_scope or inherited

    def _is_desktop_worker_foreground(self) -> bool:
        """True when invoked inside an active unpinned foreground desktop input worker.

        Explicitly target-pinned workers (``worker.target is not None``) keep strict
        target isolation; unpinned ``cursor_scope="desktop"`` input workers (including
        workers widened by a direct human user steer) may read and auto-switch across
        allowed apps within ``effective_allowed_apps``.
        """
        worker = self.worker_record
        return (
            worker is not None
            and worker.target is None
            and not self.background
            and worker.required_mode == "input"
            and worker.cursor_scope == "desktop"
            and self.cursor_scope == "desktop"
            and worker.state in ("starting", "running")
            and self.params.lease_id is None
            and self.params.lease_mode not in ("background", "stream")
        )

    def _is_desktop_multiswitch_candidate(self) -> bool:
        """True when a foreground ``cursor_scope="desktop"`` input lease may switch target.

        Enforces all isolation invariants: never applies to background or stream
        leases, ``app``-scoped leases/workers, interrupted/paused/terminal states,
        or explicit ``lease_id`` calls. Narrowed ``worker.app_ids`` and
        ``ComputerPolicyStore`` denials remain strictly enforced.
        """
        params = self.params
        lease = self.lease
        if self.worker_record is None:
            if self.controller.direct_interrupted:
                return False
        elif not self._is_desktop_worker_foreground():
            return False
        if params.lease_id is not None:
            return False
        if lease is None or lease.mode != "input":
            return False
        if self.background or params.lease_mode in ("background", "stream"):
            return False
        if lease.cursor_scope != "desktop" or self.cursor_scope != "desktop":
            return False
        is_foreground_op = params.op in ("act", "batch", "command") or (
            params.op == "apps" and (params.operation or "list") in _WINDOW_MUTATING_APPS_OPS
        )
        if not is_foreground_op:
            return False
        lease_app = normalize_app_id(lease.target.app_id)
        req_app = (
            normalize_app_id(params.app_id)
            if isinstance(params.app_id, str) and params.app_id.strip()
            else None
        )
        if req_app is not None and req_app != lease_app:
            return True
        if (
            lease.target.window_id is not None
            and isinstance(params.window_id, str)
            and params.window_id.strip()
            and params.window_id.strip() != lease.target.window_id
        ):
            return True
        return False

    def _is_desktop_cross_target_read(self) -> bool:
        """True when read-only ``observe``/``ground`` may inspect any allowed target.

        Applies to direct foreground sessions AND foreground ``cursor_scope="desktop"``
        input workers holding a ``cursor_scope="desktop"`` ``input`` lease without
        an explicit ``lease_id``. Preserves strict narrowing for ``background``/``stream``
        leases, ``app``-scoped leases/workers, ``worker.app_ids``, explicit ``app_ids``,
        tool ``allowed_app_ids``, and ``ComputerPolicyStore`` denials.
        """
        params = self.params
        lease = self.lease
        if self.worker_record is None:
            if self.controller.direct_interrupted:
                return False
        elif not self._is_desktop_worker_foreground():
            return False
        if params.lease_id is not None:
            return False
        if lease is None or lease.mode != "input":
            return False
        if self.background or params.lease_mode in ("background", "stream"):
            return False
        if lease.cursor_scope != "desktop" or self.cursor_scope != "desktop":
            return False
        return params.op in ("observe", "ground")

    def clear_bound_lease(self) -> None:
        # An in-flight read can outlive a release and reacquisition. Only retire
        # its original binding (same lease_id, even after in-place TTL renewal),
        # never a sibling's replacement or the worker assignment.
        if self.worker_record is not None:
            if _same_lease(self.worker_record.lease, self.lease):
                if self.lease is not None:
                    self.controller.stop_cursor_heartbeat(self.lease.lease_id)
                self.worker_record.lease = None
        elif _same_lease(self.controller.direct_lease, self.lease):
            if self.lease is not None:
                self.controller.stop_cursor_heartbeat(self.lease.lease_id)
            self.controller.direct_lease = None

    def handle_lease_error(self, code: str) -> None:
        if code in _EXPIRED_LEASE_CODES:
            # Only an RPC carrying the bound ID can establish its expiry.
            if self.params.op in (
                "apps",
                "observe",
                "ground",
                "act",
                "batch",
                "command",
                "lease_update",
                "lease_release",
            ):
                self.clear_bound_lease()
        elif code == ErrorCode.USER_INTERRUPTED.value:
            # Physical input is a stop signal, not permission to reacquire.
            if self.lease is not None:
                self.controller.stop_cursor_heartbeat(self.lease.lease_id)
            if self.worker_record is not None:
                self.worker_record.state = "interrupted"
                self.worker_record.last_error = code
                self.worker_record.lease = None
                self.worker_record.notify_status_change()
            else:
                self.controller.direct_lease = None
                self.controller.direct_interrupted = True
                self.controller.pending_direct_cursor_scope = None

    def bind_lease(self) -> ToolResult | None:
        """Resolve omitted fields without allowing an action to redefine its authority."""
        params, worker, lease = self.params, self.worker_record, self.lease
        if params.mode is not None and params.op not in ("lease_acquire", "observe"):
            return _error_result(ErrorCode.INVALID_REQUEST.value, "Use lease_mode for leases.")
        if (
            not worker
            and self.controller.direct_interrupted
            and params.op in ("lease_acquire", "apps", "act", "batch", "command", "worker_start")
        ):
            return _error_result(ErrorCode.USER_INTERRUPTED.value, "Stop until fresh instruction.")
        if params.op == "worker_start":
            # A new worker has its own assignment, never the parent's active lease.
            return None
        if params.op in ("record_start", "record_stop", "record_status"):
            # Screen recording runs independently of desktop input/stream/background
            # leases so it works cleanly alongside watch-and-act automation without
            # injecting lease app/window bindings or disturbing active leases.
            return None
        if worker:
            self.effective_allowed_apps = _effective_allowed_app_ids(
                worker.app_ids, self.effective_allowed_apps
            )
            if worker.state == "interrupted":
                return _error_result(ErrorCode.USER_INTERRUPTED.value, "Worker interrupted.")
            if worker.state == "paused" or worker.is_terminal():
                return _error_result(ErrorCode.POLICY_DENIED.value, "Worker is not active.")
        if (
            params.lease_id is not None
            and (worker or lease)
            and (lease is None or params.lease_id != lease.lease_id)
        ):
            return _error_result(ErrorCode.POLICY_DENIED.value, "Cannot substitute a lease id.")
        if worker and params.op == "lease_release" and not lease:
            return _error_result(ErrorCode.LEASE_REQUIRED.value, "No worker lease to release.")
        can_switch_preacquired_desktop = False
        if params.op == "lease_acquire":
            # Preserve the legacy mode alias, but never accept conflicting modes.
            if params.mode is not None:
                if params.mode not in ("input", "stream", "background") or (
                    params.lease_mode and params.lease_mode != params.mode
                ):
                    return _error_result(ErrorCode.INVALID_REQUEST.value, "Invalid lease mode.")
                params.lease_mode = params.mode  # type: ignore[assignment]
            requested_mode = (
                params.lease_mode or (worker.required_mode if worker else None) or "input"
            )
            can_reuse_preacquired = (
                worker is not None
                and lease is not None
                and lease.preacquired
                and lease.mode == "input"
                and requested_mode == "input"
                and params.lease_id is None
                and params.capture_stream is None
                and isinstance(params.app_id, str)
                and bool(params.app_id.strip())
                and normalize_app_id(params.app_id) == normalize_app_id(lease.target.app_id)
                and (params.window_id is None or lease.target.window_id == params.window_id)
            )
            can_switch_preacquired_desktop = (
                self._is_desktop_worker_foreground()
                and lease is not None
                and lease.preacquired
                and lease.mode == "input"
                and lease.cursor_scope == "desktop"
                and requested_mode == "input"
                and params.capture_stream is None
            )
            if (
                (lease or params.lease_id is not None)
                and not can_reuse_preacquired
                and not can_switch_preacquired_desktop
            ):
                return _error_result(
                    ErrorCode.DESKTOP_BUSY.value, "Release the active lease first."
                )
        required = lease.mode if lease else worker.required_mode if worker else None
        if required and params.lease_mode and params.lease_mode != required:
            return _error_result(ErrorCode.POLICY_DENIED.value, "Cannot change lease mode.")
        params.lease_mode = required or params.lease_mode
        if params.lease_mode == "stream" or (lease is not None and lease.mode == "stream"):
            # mode='stream' is strictly read-only for both active leases and
            # unleased workers pinned to required_mode='stream'.
            if params.op in ("act", "batch", "command"):
                return _error_result(
                    ErrorCode.POLICY_DENIED.value,
                    "mode='stream' is strictly read-only; acquire mode='input' to act.",
                )
            if params.op == "apps" and params.operation in _WINDOW_MUTATING_APPS_OPS:
                return _error_result(
                    ErrorCode.POLICY_DENIED.value,
                    "mode='stream' is strictly read-only; no focus, launch, or window changes.",
                )
        if self.background:
            if params.op == "apps" and params.operation in _WINDOW_MUTATING_APPS_OPS:
                return _error_result(
                    ErrorCode.POLICY_DENIED.value,
                    "No background focus, launch, or window changes.",
                )
            if params.op == "observe" and (
                params.mode == "screenshot" or params.scope == "display"
            ):
                return _error_result(ErrorCode.POLICY_DENIED.value, "Use AX or window_screenshot.")
            if params.op in ("act", "batch", "command") and not lease:
                return _error_result(
                    ErrorCode.LEASE_REQUIRED.value, "Acquire a background lease first."
                )
            if params.op == "lease_acquire" and not (params.window_id or "").strip():
                return _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    "Background requires window_id; list apps first.",
                )
        # A parent-specified window also applies before acquisition and after a pause.
        # Foreground input leases with cursor_scope="desktop" (both direct and
        # desktop-scope workers) may seamlessly switch apps/windows once the new
        # target passes policy & guardrails, and foreground apps(list) / desktop
        # display screenshots must not hide running apps or block full-display
        # capture under the active lease's single target, while preserving
        # explicit app_ids, tool allowed_app_ids, worker.app_ids, background,
        # and app-scoped narrowing.
        multiswitch = self._is_desktop_multiswitch_candidate()
        is_desktop_cross_target_read = self._is_desktop_cross_target_read()
        is_desktop_worker_fg = self._is_desktop_worker_foreground()
        is_direct_foreground_list = (
            (worker is None or is_desktop_worker_fg)
            and not self.background
            and params.op == "apps"
            and (params.operation or "list") == "list"
        )
        display_observe_mode = (
            params.mode == "screenshot"
            or (params.mode is None and params.scope == "display")
            or (params.mode == "ocr" and bool((params.display_id or "").strip()))
        )
        is_desktop_display_observe = (
            (worker is None or (is_desktop_worker_fg and self.effective_allowed_apps is None))
            and not self.background
            and lease is not None
            and lease.mode == "input"
            and lease.cursor_scope == "desktop"
            and self.cursor_scope == "desktop"
            and params.op == "observe"
            and params.app_id is None
            and params.window_id is None
            and display_observe_mode
        )
        target = lease.target if lease else worker.target if worker else None
        if is_desktop_cross_target_read:
            # Bare ground(target_description="...") without app_id or pinned
            # observation_id still targets the current leased window, while
            # explicit cross-app/cross-window observe & ground stay unblocked.
            if (
                params.op == "ground"
                and params.app_id is None
                and params.observation_id is None
                and target is not None
            ):
                params.app_id = target.app_id
                if params.window_id is None and target.window_id is not None:
                    params.window_id = target.window_id
        elif (
            not multiswitch
            and not is_direct_foreground_list
            and not is_desktop_display_observe
            and not can_switch_preacquired_desktop
        ):
            if target and (lease or (worker and worker.app_ids and len(worker.app_ids) == 1)):
                self.effective_allowed_apps = _effective_allowed_app_ids(
                    self.effective_allowed_apps, [target.app_id]
                )
                if params.op in ("act", "batch", "ground", "command") and params.app_id is None:
                    params.app_id = target.app_id
            if (
                target
                and target.window_id
                and (
                    params.app_id is None
                    or normalize_app_id(params.app_id) == normalize_app_id(target.app_id)
                )
            ):
                if params.window_id is not None and params.window_id != target.window_id:
                    return _error_result(
                        ErrorCode.POLICY_DENIED.value, "Window is outside the lease scope."
                    )
                if not (params.op == "observe" and params.app_id is None):
                    params.window_id = target.window_id
        if (
            self.background
            and params.op in ("observe", "ground")
            and not (params.window_id or "").strip()
        ):
            return _error_result(ErrorCode.INVALID_REQUEST.value, "Specify a background window_id.")
        return None


_EXPIRED_LEASE_CODES: frozenset[str] = frozenset({ErrorCode.LEASE_EXPIRED.value, "lease_invalid"})
_RpcT = TypeVar("_RpcT")


def _same_lease(a: ComputerLease | None, b: ComputerLease | None) -> bool:
    """Return True when ``a`` and ``b`` refer to the same host lease."""
    return a is not None and b is not None and (a is b or a.lease_id == b.lease_id)


def _extract_lease_ttl_s(
    result: Mapping[str, Any] | None,
    *,
    fallback_ttl_s: int | None = None,
) -> int | None:
    """Extract a positive integer TTL from a ``/lease`` response or fallback."""
    candidates: list[Any] = []
    if isinstance(result, Mapping):
        lease_obj = result.get("lease")
        if isinstance(lease_obj, Mapping):
            candidates.append(lease_obj.get("ttl_s"))
        candidates.append(result.get("ttl_s"))
    candidates.append(fallback_ttl_s)
    for raw in candidates:
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
            return raw
    return None


def _is_compatible_replacement_direct_lease(
    oc: _OpContext,
    candidate: ComputerLease | None,
    *,
    expired: ComputerLease,
    target: Target,
) -> bool:
    """Return True when ``candidate`` is a sibling's compatible fresh direct ``input`` lease."""
    if candidate is None or candidate.lease_id == expired.lease_id:
        return False
    if candidate.mode != "input":
        return False
    expected_scope: CursorScope = oc.params.cursor_scope or expired.cursor_scope
    if candidate.cursor_scope != expected_scope:
        return False
    if normalize_app_id(candidate.target.app_id) != normalize_app_id(target.app_id):
        return False
    if candidate.target.window_id is not None and target.window_id != candidate.target.window_id:
        return False
    return True


def _is_auto_direct_input_eligible(oc: _OpContext) -> bool:
    """Return True when a call may auto-acquire or re-acquire a direct foreground ``input`` lease.

    Never touches worker leases, interrupted sessions, ``background``/``stream``
    leases, or calls carrying an explicit ``lease_id``.
    """
    params = oc.params
    return not (
        oc.worker_record is not None
        or oc.controller.direct_interrupted
        or oc.background
        or params.lease_mode in ("background", "stream")
        or params.lease_id is not None
    )


async def _ensure_direct_input_lease(oc: _OpContext, target: Target) -> ToolResult | None:
    """Auto-acquire, renew, or switch a direct foreground ``input`` lease after policy passes.

    Never touches worker leases, ``background``/``stream`` leases, interrupted
    sessions, or calls carrying an explicit ``lease_id``.
    """
    params = oc.params
    if not _is_auto_direct_input_eligible(oc):
        return None

    auto_ttl_s = params.ttl_s if params.ttl_s is not None else DEFAULT_AUTO_DIRECT_INPUT_TTL_S
    lease = oc.lease

    if lease is not None:
        if lease.mode != "input":
            return None
        target_differs = normalize_app_id(target.app_id) != normalize_app_id(
            lease.target.app_id
        ) or (
            lease.target.window_id is not None
            and target.window_id is not None
            and target.window_id != lease.target.window_id
        )
        if not target_differs:
            # Sliding TTL renewal for active matching direct foreground leases
            # (both app-scoped and desktop-scoped): renew only once >= 2/3 of
            # TTL has elapsed (or <= 45s remains), keeping short bursts free of
            # extra RPCs while preventing silent expiry during multi-minute runs.
            if lease.expires_at_mono is not None and hasattr(oc.client, "lease_renew"):
                effective_ttl = lease.ttl_s if lease.ttl_s is not None else auto_ttl_s
                renew_threshold = min(
                    DIRECT_LEASE_SLIDING_RENEW_WINDOW_S, float(effective_ttl) / 3.0
                )
                if (lease.expires_at_mono - time.monotonic()) <= renew_threshold:
                    try:
                        await oc.client.lease_renew(
                            lease_id=lease.lease_id,
                            ttl_s=auto_ttl_s,
                            session_id=oc.session_id,
                            turn_id=oc.turn_id,
                            worker_id=None,
                        )
                    except ComputerHostError as exc:
                        if exc.code not in _EXPIRED_LEASE_CODES:
                            raise
                        current = oc.controller.direct_lease
                        if _is_compatible_replacement_direct_lease(
                            oc, current, expired=lease, target=target
                        ):
                            oc.lease = current
                            return None
                        if _same_lease(current, lease):
                            prev_scope = lease.cursor_scope
                            oc.clear_bound_lease()
                            oc.controller.pending_direct_cursor_scope = (
                                params.cursor_scope or prev_scope
                            )
                        elif current is None:
                            if oc.controller.pending_direct_cursor_scope is None:
                                oc.controller.pending_direct_cursor_scope = (
                                    params.cursor_scope or lease.cursor_scope
                                )
                        else:
                            # Sibling holds an incompatible replacement lease; preserve it.
                            raise
                        oc.lease = None
                        lease = None
                    else:
                        renewed = replace(
                            lease,
                            ttl_s=auto_ttl_s,
                            expires_at_mono=time.monotonic() + float(auto_ttl_s),
                        )
                        oc.lease = renewed
                        if _same_lease(oc.controller.direct_lease, lease):
                            oc.controller.direct_lease = renewed
                        return None
            if lease is not None:
                return None

    if lease is None:
        scope: CursorScope = (
            params.cursor_scope or oc.controller.pending_direct_cursor_scope or oc.cursor_scope
        )
        result = await oc.client.lease_acquire(
            mode="input",
            cursor_scope=scope,
            target=target,
            ttl_s=auto_ttl_s,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=None,
        )
        lease_id = result.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id.strip():
            return _error_result(ErrorCode.LEASE_REQUIRED.value, "Host did not return a lease id.")
        new_lease = ComputerLease(
            lease_id,
            "input",
            target,
            scope,
            oc.turn_id,
            ttl_s=auto_ttl_s,
            expires_at_mono=time.monotonic() + float(auto_ttl_s),
        )
        oc.lease = new_lease
        oc.controller.direct_lease = new_lease
        oc.controller.pending_direct_cursor_scope = None
        oc.controller.ensure_cursor_heartbeat(new_lease, worker_record=None)
        oc.record_event(
            "lease_acquired",
            target_app=target.app_id,
            summary=f"Auto-acquired input lease {lease_id}",
            data={"lease_id": lease_id, "mode": "input", "auto": True},
        )
        return None

    if lease.cursor_scope != "desktop" or oc.cursor_scope != "desktop":
        return None

    # Release the previous desktop-scoped input lease before acquiring the new
    # target so the companion never sees overlapping exclusive leases.
    old_lease_id = lease.lease_id
    old_target = lease.target
    old_turn_id = lease.turn_id
    try:
        await oc.client.lease_release(
            lease_id=old_lease_id,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=None,
        )
    except ComputerHostError as exc:
        if exc.code not in (*_EXPIRED_LEASE_CODES, ErrorCode.LEASE_REQUIRED.value):
            raise
    oc.clear_bound_lease()
    oc.lease = None

    async def _recover_desktop_scope(*, attempt_reacquire: bool) -> None:
        """Restore the previous desktop lease or preserve desktop scope on failed switch."""
        if attempt_reacquire:
            try:
                rollback = await oc.client.lease_acquire(
                    mode="input",
                    cursor_scope="desktop",
                    target=old_target,
                    ttl_s=auto_ttl_s,
                    session_id=oc.session_id,
                    turn_id=oc.turn_id,
                    worker_id=None,
                )
                restored_id = rollback.get("lease_id")
                if isinstance(restored_id, str) and restored_id.strip():
                    restored = ComputerLease(
                        restored_id,
                        "input",
                        old_target,
                        "desktop",
                        old_turn_id,
                        ttl_s=auto_ttl_s,
                        expires_at_mono=time.monotonic() + float(auto_ttl_s),
                    )
                    oc.lease = restored
                    oc.controller.direct_lease = restored
                    oc.controller.pending_direct_cursor_scope = None
                    return
            except (ComputerHostError, ComputerHostUnreachable):
                logger.debug("desktop lease switch rollback re-acquire failed", exc_info=True)
        oc.controller.pending_direct_cursor_scope = "desktop"

    try:
        result = await oc.client.lease_acquire(
            mode="input",
            cursor_scope="desktop",
            target=target,
            ttl_s=auto_ttl_s,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=None,
        )
    except ComputerHostError as exc:
        if exc.code == ErrorCode.USER_INTERRUPTED.value:
            oc.controller.pending_direct_cursor_scope = None
        else:
            await _recover_desktop_scope(attempt_reacquire=True)
        raise
    except ComputerHostUnreachable:
        await _recover_desktop_scope(attempt_reacquire=False)
        raise

    lease_id = result.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id.strip():
        await _recover_desktop_scope(attempt_reacquire=True)
        return _error_result(ErrorCode.LEASE_REQUIRED.value, "Host did not return a lease id.")
    switched = ComputerLease(
        lease_id,
        "input",
        target,
        "desktop",
        oc.turn_id,
        ttl_s=auto_ttl_s,
        expires_at_mono=time.monotonic() + float(auto_ttl_s),
    )
    oc.lease = switched
    oc.controller.direct_lease = switched
    oc.controller.pending_direct_cursor_scope = None
    oc.controller.ensure_cursor_heartbeat(switched, worker_record=None)
    oc.record_event(
        "lease_acquired",
        target_app=target.app_id,
        summary=f"Auto-switched desktop input lease to {target.app_id} ({lease_id})",
        data={
            "lease_id": lease_id,
            "previous_lease_id": old_lease_id,
            "mode": "input",
            "auto_switched": True,
        },
    )
    return None


# A reflex is one scoped foreground effect, not an interactive direct session.
# The host-only fence is checked again after the acquire round trip. It cannot
# be supplied by the model or inherited by concurrent System 2 tool calls.
REFLEX_FENCE: ContextVar[Callable[[ComputerUseWorkerController], bool] | None] = ContextVar(
    "computer_reflex_fence", default=None
)


async def _call_with_reflex_lease(
    oc: _OpContext,
    target: Target,
    rpc_fn: Callable[[], Awaitable[_RpcT]],
    current: Callable[[ComputerUseWorkerController], bool],
) -> tuple[_RpcT | None, ToolResult | None]:
    def available() -> bool:
        return (
            current(oc.controller)
            and _is_auto_direct_input_eligible(oc)
            and oc.controller.direct_lease is None
            and oc.cursor_scope == "desktop"
            and oc.controller.session_id == oc.session_id
            and bool(oc.turn_id)
        )

    if oc.lease is not None or not available():
        return None, _error_result(ErrorCode.POLICY_DENIED.value, "Reflex unavailable.")
    # Don't orphan a granted lease when a steer cancels an in-flight acquire.
    # Only the acquisition is shielded: cancellation can never start an action.
    acquire = asyncio.create_task(
        oc.client.lease_acquire(
            mode="input",
            target=target,
            cursor_scope=oc.cursor_scope,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=None,
        )
    )
    cancelled = False
    try:
        result = await asyncio.shield(acquire)
    except asyncio.CancelledError:
        cancelled = True
        result = await acquire
    lease = LeaseInfo.model_validate(result.get("lease"))
    owned = (
        lease.lease_id == result.get("lease_id")
        and bool(lease.lease_id.strip())
        and lease.session_id == oc.session_id
        and lease.turn_id == oc.turn_id
        and lease.worker_id is None
    )
    if not owned:
        return None, _error_result(ErrorCode.LEASE_REQUIRED.value, "Unbound input lease.")
    try:
        if cancelled:
            raise asyncio.CancelledError
        if lease.interrupted:
            return None, _error_result(ErrorCode.USER_INTERRUPTED.value, "Interrupted.")
        if lease.mode != "input" or lease.target != target or not available():
            return None, _error_result(ErrorCode.POLICY_DENIED.value, "Stale or mismatched lease.")
        # Approval and lease acquisition both yield. Never trust the earlier
        # snapshot for the surface about to lose focus, nor a now-revoked grant.
        from local_operator.computer_use.dual_process import DESKTOP_STATUS_CAP_S

        status = await oc.client.status(
            session_id=oc.session_id, turn_id=oc.turn_id, timeout_s=DESKTOP_STATUS_CAP_S
        )
        live = status.active_lease
        if live is None or (
            live.lease_id != lease.lease_id
            or live.session_id != lease.session_id
            or live.turn_id != lease.turn_id
            or live.worker_id is not None
            or live.mode != "input"
            or live.target != target
        ):
            return None, _error_result(ErrorCode.LEASE_REQUIRED.value, "Input lease changed.")
        if live.interrupted:
            return None, _error_result(ErrorCode.USER_INTERRUPTED.value, "Interrupted.")
        if not live.expires_at > time.time():
            return None, _error_result(ErrorCode.LEASE_EXPIRED.value, "Input lease expired.")
        if (
            "secure_input" not in status.model_fields_set
            or not status.frontmost_app_id
            or status.permissions.accessibility != "granted"
            or status.permissions.input != "granted"
            or (
                oc.navigation
                and oc.navigation.target
                and normalize_app_id(status.frontmost_app_id) != normalize_app_id(target.app_id)
            )
            or not available()
        ):
            return None, _error_result(ErrorCode.PERMISSION_DENIED.value, "Input unavailable.")
        foreground = oc.policy.check_target(
            status.frontmost_app_id, session_id=oc.session_id, is_secure_input=status.secure_input
        )
        if not foreground.allowed:
            return None, _policy_denied_result(foreground, session_id=oc.session_id)
        policy = oc.policy.check_target(
            target, session_id=oc.session_id, allowed_app_ids=oc.effective_allowed_apps
        )
        if not policy.allowed:
            return None, _policy_denied_result(policy, session_id=oc.session_id)
        # Keep this capability invocation-local: never publish it to a sibling
        # or let an automatic direct-lease retry repeat an uncertain launch.
        oc.lease = ComputerLease(lease.lease_id, "input", target, oc.cursor_scope, oc.turn_id)
        return await rpc_fn(), None
    finally:
        # Physical input may already have revoked the lease. Don't let a
        # secondary cleanup error mask user_interrupted or invite a replay.
        async def release() -> None:
            try:
                await oc.client.lease_release(
                    lease_id=lease.lease_id, session_id=oc.session_id, turn_id=oc.turn_id
                )
            except (ComputerHostError, ComputerHostUnreachable):
                logger.warning("Computer reflex lease release not confirmed")

        cleanup = asyncio.create_task(release())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise


async def _maybe_auto_switch_worker_desktop_lease(
    oc: _OpContext,
    target: Target,
) -> ToolResult | None:
    """Auto-switch a foreground ``cursor_scope="desktop"`` worker's input lease to ``target``.

    Mirrors direct desktop lease switching while holding ``worker._lease_lock``
    and keeping ``window_id=None`` so a desktop-scope worker never gets trapped
    on its t=0 pre-acquired app or pinned to a single window.
    """
    worker = oc.worker_record
    lease = oc.lease
    if (
        worker is None
        or lease is None
        or not oc._is_desktop_worker_foreground()
        or lease.mode != "input"
        or lease.cursor_scope != "desktop"
    ):
        return None
    target_differs = normalize_app_id(target.app_id) != normalize_app_id(lease.target.app_id) or (
        lease.target.window_id is not None
        and target.window_id is not None
        and target.window_id != lease.target.window_id
    )
    if not target_differs:
        return None

    auto_ttl_s = oc.params.ttl_s if oc.params.ttl_s is not None else DEFAULT_AUTO_DIRECT_INPUT_TTL_S
    switch_target = Target(app_id=target.app_id, window_id=None)
    async with worker._lease_lock:
        if worker.state not in ("starting", "running") or not _same_lease(worker.lease, lease):
            return _error_result(ErrorCode.POLICY_DENIED.value, "Worker lease changed.")
        old_lease_id = lease.lease_id
        old_target = lease.target
        old_turn_id = lease.turn_id
        try:
            await oc.client.lease_release(
                lease_id=old_lease_id,
                session_id=oc.session_id,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
            )
        except ComputerHostError as exc:
            if exc.code not in (*_EXPIRED_LEASE_CODES, ErrorCode.LEASE_REQUIRED.value):
                raise
        oc.clear_bound_lease()
        oc.lease = None

        async def _rollback_worker_lease() -> None:
            if worker.state not in ("starting", "running"):
                return
            try:
                rollback = await oc.client.lease_acquire(
                    mode="input",
                    cursor_scope="desktop",
                    target=old_target,
                    ttl_s=auto_ttl_s,
                    session_id=oc.session_id,
                    turn_id=oc.turn_id,
                    worker_id=oc.worker_id,
                )
                restored_id = rollback.get("lease_id")
                if isinstance(restored_id, str) and restored_id.strip():
                    restored = ComputerLease(
                        restored_id,
                        "input",
                        old_target,
                        "desktop",
                        old_turn_id,
                        ttl_s=auto_ttl_s,
                        expires_at_mono=time.monotonic() + float(auto_ttl_s),
                    )
                    oc.lease = restored
                    worker.lease = restored
                    oc.controller.ensure_cursor_heartbeat(restored, worker_record=worker)
            except (ComputerHostError, ComputerHostUnreachable):
                logger.debug("worker desktop lease rollback re-acquire failed", exc_info=True)

        try:
            result = await oc.client.lease_acquire(
                mode="input",
                cursor_scope="desktop",
                target=switch_target,
                ttl_s=auto_ttl_s,
                session_id=oc.session_id,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
            )
        except ComputerHostError as exc:
            if exc.code != ErrorCode.USER_INTERRUPTED.value:
                await _rollback_worker_lease()
            raise
        except ComputerHostUnreachable:
            raise

        lease_id = result.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id.strip():
            await _rollback_worker_lease()
            return _error_result(ErrorCode.LEASE_REQUIRED.value, "Host did not return a lease id.")
        switched = ComputerLease(
            lease_id,
            "input",
            switch_target,
            "desktop",
            oc.turn_id,
            ttl_s=auto_ttl_s,
            expires_at_mono=time.monotonic() + float(auto_ttl_s),
        )
        oc.lease = switched
        worker.lease = switched
        oc.controller.ensure_cursor_heartbeat(switched, worker_record=worker)
        oc.record_event(
            "lease_acquired",
            target_app=switch_target.app_id,
            summary=f"Auto-switched worker desktop lease to {switch_target.app_id} ({lease_id})",
            data={
                "lease_id": lease_id,
                "previous_lease_id": old_lease_id,
                "mode": "input",
                "auto_switched": True,
            },
        )
    return None


async def _focused_window_identity(
    oc: _OpContext, target: Target, title: str | None
) -> tuple[int, str] | None:
    """Correlate an app-only AX capture with the host's physical window roster."""
    if not title:
        return None
    try:
        roster = await oc.client.apps(
            operation="list",
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            cursor_scope=oc.cursor_scope,
            auto_start=False,
            timeout_s=COMMAND_PLAN_TIMEOUT_S,
        )
    except (ComputerHostError, ComputerHostUnreachable):
        return None
    focused = roster.get("focused_window_id")
    front = [
        a for a in roster.get("apps") or () if isinstance(a, Mapping) and a.get("frontmost") is True
    ]
    if len(front) != 1 or not isinstance(focused, str) or not focused.strip():
        return None
    app = front[0]
    pid = app.get("pid")
    if (
        type(pid) is not int
        or pid <= 0
        or normalize_app_id(str(app.get("app_id"))) != normalize_app_id(target.app_id)
    ):
        return None
    # The app-only AX root has no CG ID. A second matching title (or a
    # contradictory focus flag) leaves no unique physical correspondence.
    candidates = [
        w
        for w in app.get("windows") or ()
        if isinstance(w, Mapping)
        and (w.get("focused") or w.get("title") == title or w.get("window_id") == focused)
    ]
    if len(candidates) != 1:
        return None
    window = candidates[0]
    if (
        window.get("focused") is not True
        or window.get("window_id") != focused
        or window.get("title") != title
        or window.get("minimized")
        or not window.get("onscreen", True)
    ):
        return None
    return pid, focused


async def _navigation_in_foreground(
    oc: _OpContext, target: Target, *, post_title: str | None = None
) -> bool:
    """A valid lease does not imply that physical input left focus alone."""
    status = await oc.client.status(
        session_id=oc.session_id, turn_id=oc.turn_id, worker_id=oc.worker_id
    )
    if (
        status.secure_input
        or not status.frontmost_app_id
        or (normalize_app_id(status.frontmost_app_id) != normalize_app_id(target.app_id))
    ):
        return False
    anchor = oc.navigation.focused_window if oc.navigation else None
    return anchor is None or anchor == await _focused_window_identity(
        oc, target, post_title or oc.navigation_title
    )


async def _call_with_direct_input_lease_retry(
    oc: _OpContext,
    target: Target,
    rpc_fn: Callable[[], Awaitable[_RpcT]],
) -> tuple[_RpcT | None, ToolResult | None]:
    """Ensure a direct foreground ``input`` lease and transparently re-acquire ONCE on expiry.

    Bare lease errors precede input. Never retry an error carrying evidence
    of a partially executed batch. If a parallel sibling call already
    replaced the expired lease with a compatible fresh direct ``input`` lease
    targeting the same app/window and ``cursor_scope``, adopts that replacement
    without issuing a redundant ``lease_acquire`` or clobbering it. Never
    retries on ``user_interrupted``, ``desktop_busy``, ``stale_observation``,
    ``policy_denied``, ``permission_denied``, worker leases,
    ``background``/``stream`` leases, interrupted sessions, or calls carrying an
    explicit ``lease_id``.
    """

    async def dispatch() -> tuple[_RpcT | None, ToolResult | None]:
        # A steer may land during policy checks, capture, or lease acquisition.
        if oc.navigation is not None:
            if (
                oc.navigation.target
                and oc.params.op in {"act", "batch"}
                and not await _navigation_in_foreground(oc, target)
            ):
                return None, _error_result(
                    ErrorCode.STALE_OBSERVATION.value, "The foreground input target changed."
                )
            if refusal := _command_interrupt_refusal(oc):
                return None, refusal
        return await rpc_fn(), None

    if current := REFLEX_FENCE.get():
        return await _call_with_reflex_lease(oc, target, rpc_fn, current)
    if oc.worker_record is not None:
        if switch_err := await _maybe_auto_switch_worker_desktop_lease(oc, target):
            return None, switch_err
    elif lease_err := await _ensure_direct_input_lease(oc, target):
        return None, lease_err
    try:
        return await dispatch()
    except ComputerHostError as exc:
        if not (
            exc.code in _EXPIRED_LEASE_CODES
            # Only a bare pre-admission lease rejection is replay-safe.
            # Batch progress, even a failure at index zero, is not one.
            and not exc.details
            and _is_auto_direct_input_eligible(oc)
            and oc.lease is not None
            and oc.lease.mode == "input"
        ):
            raise
        current = oc.controller.direct_lease
        if _is_compatible_replacement_direct_lease(oc, current, expired=oc.lease, target=target):
            oc.lease = current
            return await dispatch()
        if not (current is None or _same_lease(current, oc.lease)):
            raise
        prev_scope = oc.lease.cursor_scope
        if _same_lease(current, oc.lease):
            oc.clear_bound_lease()
        oc.lease = None
        # Preserve cursor_scope across silent TTL expiry (e.g. "desktop" stays
        # "desktop" on the next turn without forcing the caller to repeat it).
        oc.controller.pending_direct_cursor_scope = oc.params.cursor_scope or prev_scope
        if lease_err := await _ensure_direct_input_lease(oc, target):
            return None, lease_err
        return await dispatch()


def _observe_lease_id_for_target(oc: _OpContext, target: Target | None) -> str | None:
    """Compute the ``lease_id`` to attach to a read-only ``/observe`` RPC.

    Display-scoped reads and cross-target reads under a foreground
    ``cursor_scope="desktop"`` ``input`` lease (direct or desktop worker) omit
    ``lease_id`` so native Swift ``/observe`` does not return
    ``409 stale_observation`` for another app or window and concurrent
    ``apps(focus)`` switches cannot race.
    """
    params = oc.params
    is_desktop_fg = oc.worker_record is None or oc._is_desktop_worker_foreground()
    if target is None and is_desktop_fg and not oc.background:
        return params.lease_id
    lease = oc.lease
    if (
        is_desktop_fg
        and not oc.background
        and params.lease_id is None
        and lease is not None
        and lease.mode == "input"
        and lease.cursor_scope == "desktop"
        and oc.cursor_scope == "desktop"
    ):
        target_differs = (
            target is None
            or normalize_app_id(target.app_id) != normalize_app_id(lease.target.app_id)
            or (lease.target.window_id is not None and target.window_id != lease.target.window_id)
        )
        if target_differs:
            return None
    return oc.effective_lease_id


async def _observe_with_expired_direct_lease_fallback(
    oc: _OpContext,
    *,
    initial_lease_id: str | None,
    rpc_fn: Callable[[str | None], Awaitable[Observation]],
) -> Observation:
    """Run read-only ``/observe`` with ONE unleased retry on expired direct input lease.

    Read-only ``observe`` and ``ground`` auto-observe do not require an input
    lease. If a direct foreground ``input`` lease expired silently on the
    companion, clear that exact stale binding only when it is still active
    (never clobbering a fresh replacement lease acquired by a concurrent sibling
    ``act``/``batch`` call), preserve its ``cursor_scope`` when clearing, and
    retry ``/observe`` once with ``lease_id=None`` (never re-acquiring a lease).

    Never retries on ``user_interrupted``, ``desktop_busy``, ``policy_denied``,
    ``permission_denied``, ``stale_observation``, ``background``/``stream``
    leases, worker leases, interrupted sessions, or explicit ``params.lease_id``.
    """
    try:
        return await rpc_fn(initial_lease_id)
    except ComputerHostError as exc:
        if not (
            exc.code in _EXPIRED_LEASE_CODES
            and oc.worker_record is None
            and not oc.background
            and not oc.controller.direct_interrupted
            and oc.params.lease_id is None
            and oc.lease is not None
            and oc.lease.mode == "input"
            and initial_lease_id is not None
            and initial_lease_id == oc.lease.lease_id
        ):
            raise
        if _same_lease(oc.controller.direct_lease, oc.lease):
            prev_scope = oc.lease.cursor_scope
            oc.clear_bound_lease()
            oc.controller.pending_direct_cursor_scope = oc.params.cursor_scope or prev_scope
        oc.lease = None
        return await rpc_fn(None)


_ACTION_SCHEMA_HINTS: dict[str, str] = {
    "ax_action": (
        'ax_action expects: {"kind":"ax_action","observation_id":"...","ref":"e1",'
        '"ax_op":"press"|"set_value"|"focus"|"show_menu"|"raise","value":"..."(for set_value)}'
    ),
    "click": (
        'click expects: {"kind":"click","x":int,"y":int,"button":"left"|"right"|"middle"(opt)}; '
        "x/y are top-left screen points unless frame_id/observation_id are supplied"
    ),
    "double_click": 'double_click expects: {"kind":"double_click","x":int,"y":int}',
    "triple_click": (
        'triple_click expects: {"kind":"triple_click","x":int,"y":int,'
        '"button":"left"|"right"|"middle"(opt)}'
    ),
    "hover": 'hover expects: {"kind":"hover","x":int,"y":int}',
    "mouse_down": (
        'mouse_down expects: {"kind":"mouse_down","x":int,"y":int,'
        '"button":"left"|"right"|"middle"(opt)}'
    ),
    "mouse_up": (
        'mouse_up expects: {"kind":"mouse_up","x":int,"y":int,'
        '"button":"left"|"right"|"middle"(opt)}'
    ),
    "drag": (
        'drag expects: {"kind":"drag","start_x":int,"start_y":int,"end_x":int,"end_y":int}; '
        "screen points unless frame_id/observation_id are supplied"
    ),
    "scroll": ('scroll expects: {"kind":"scroll","x":int,"y":int,"delta_x":int,"delta_y":int}'),
    "type": 'type expects: {"kind":"type","text":"..."} (observation_id optional)',
    "key": (
        'key expects: {"kind":"key","keys":["meta","k"]} '
        '(use "meta" on macOS, never "cmd"/"command"; observation_id optional)'
    ),
    "paste_text": ('paste_text expects: {"kind":"paste_text","text":"...","keys":["meta","v"]}'),
    "wait": 'wait expects: {"kind":"wait","duration_ms":int}',
    "wait_until": (
        'wait_until expects: {"kind":"wait_until","observation_id":"...",'
        '"until":"ax_change"|"window_title"|"element_present"|"visual_change"|"motion_stop",'
        '"match":"..."(opt),"timeout_ms":int(opt)}'
    ),
}

_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "escape": "esc",
}

_POINTER_ACTION_KINDS: frozenset[str] = frozenset(
    {"click", "double_click", "triple_click", "hover", "mouse_down", "mouse_up", "drag", "scroll"}
)
_AUTO_OBS_ID_KINDS: frozenset[str] = frozenset({"type", "key", "paste_text", "wait", "wait_until"})


def _extract_obs_frame_ids(raw_obs: Mapping[str, Any]) -> list[str]:
    """Return all frame_ids carried by a cached observation dict."""
    found: list[str] = []
    frame = raw_obs.get("frame")
    if isinstance(frame, Mapping):
        fid = frame.get("frame_id")
        if isinstance(fid, str) and fid.strip():
            found.append(fid.strip())
    frames = raw_obs.get("frames")
    if isinstance(frames, (list, tuple)):
        for item in frames:
            if not isinstance(item, Mapping):
                continue
            inner_candidate = item.get("frame")
            inner: Mapping[str, Any] = (
                inner_candidate if isinstance(inner_candidate, Mapping) else item
            )
            fid = inner.get("frame_id")
            if isinstance(fid, str) and fid.strip() and fid.strip() not in found:
                found.append(fid.strip())
    return found


def _obs_matches_target(
    raw_obs: Mapping[str, Any],
    *,
    app_id: str | None,
    window_id: str | None = None,
) -> bool:
    target = raw_obs.get("target")
    obs_app = target.get("app_id") if isinstance(target, Mapping) else None
    obs_win = target.get("window_id") if isinstance(target, Mapping) else None
    if app_id:
        if not isinstance(obs_app, str) or normalize_app_id(obs_app) != normalize_app_id(app_id):
            return False
    if window_id:
        if not isinstance(obs_win, str) or obs_win != window_id:
            return False
    return True


def _find_latest_cached_obs_id(
    oc: _OpContext,
    *,
    app_id: str | None,
    window_id: str | None = None,
    frame_id: str | None = None,
    require_unique: bool = False,
) -> str | None:
    """Find the most recent cached observation_id matching target and optional frame_id."""
    recent = getattr(oc.controller, "_recent_observations", None)
    if not isinstance(recent, Mapping):
        return None
    matches: list[str] = []
    for obs_id, raw_obs in reversed(list(recent.items())):
        if not isinstance(obs_id, str) or not isinstance(raw_obs, Mapping):
            continue
        if not _obs_matches_target(raw_obs, app_id=app_id, window_id=window_id):
            continue
        if frame_id is not None and frame_id not in _extract_obs_frame_ids(raw_obs):
            continue
        if not require_unique:
            return obs_id
        matches.append(obs_id)
        if len(matches) > 1:
            return None
    return matches[0] if len(matches) == 1 else None


def _split_key_chord_string(raw: str) -> list[str]:
    """Split a chord string like ``'meta+k'`` or ``'enter'`` into key tokens.

    Preserves empty tokens for malformed leading/trailing/repeated separators
    (e.g. ``'a+'``, ``'+a'``, ``'ctrl++a'``, ``'++'``) so strict ``KeyAction``
    validation rejects them cleanly, while still supporting ``'+'`` alone and
    trailing-plus chords like ``'ctrl++'`` or ``'meta+shift++'``.
    """
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped == "+":
        return ["+"]
    if stripped.endswith("++"):
        prefix_raw = stripped[:-2]
        if not prefix_raw:
            return ["", "+"]
        return [*(tok.strip() for tok in prefix_raw.split("+")), "+"]
    if "+" in stripped:
        return [tok.strip() for tok in stripped.split("+")]
    return [stripped]


def _normalize_single_key_alias(key: Any) -> Any:
    if isinstance(key, str):
        mapped = _KEY_ALIASES.get(key.strip().lower())
        if mapped is not None:
            return mapped
    return key


def _round_finite_float_coord(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return int(round(value))
    return value


def _normalize_action_input(raw_action: Any, oc: _OpContext) -> Any:
    """Apply forgiving, unambiguous normalization before strict ``proto: 1`` validation.

    Preserves all protocol safety checks (booleans, non-finite floats, and
    ``cmd``/``command`` remain rejected by ``validate_action``).
    """
    if not isinstance(raw_action, Mapping):
        return raw_action
    data = dict(raw_action)
    kind = str(data.get("kind") or "").strip()

    if kind == "key":
        if "keys" not in data and "key" in data:
            data["keys"] = data.pop("key")
        keys_val = data.get("keys")
        if isinstance(keys_val, str):
            data["keys"] = [
                _normalize_single_key_alias(k) for k in _split_key_chord_string(keys_val)
            ]
        elif isinstance(keys_val, (list, tuple)):
            data["keys"] = [_normalize_single_key_alias(k) for k in keys_val]

    if kind in _POINTER_ACTION_KINDS:
        coord_fields = ("start_x", "start_y", "end_x", "end_y") if kind == "drag" else ("x", "y")
        for field_name in coord_fields:
            if field_name in data:
                data[field_name] = _round_finite_float_coord(data[field_name])
        if kind == "drag" and isinstance(data.get("waypoints"), list):
            normalized_wps: list[Any] = []
            for wp in data["waypoints"]:
                if isinstance(wp, Mapping):
                    wp_copy = dict(wp)
                    if "x" in wp_copy:
                        wp_copy["x"] = _round_finite_float_coord(wp_copy["x"])
                    if "y" in wp_copy:
                        wp_copy["y"] = _round_finite_float_coord(wp_copy["y"])
                    normalized_wps.append(wp_copy)
                else:
                    normalized_wps.append(wp)
            data["waypoints"] = normalized_wps

    target_app = (
        oc.params.app_id
        or (oc.lease.target.app_id if oc.lease is not None else None)
        or (
            oc.worker_record.target.app_id
            if (oc.worker_record is not None and oc.worker_record.target is not None)
            else None
        )
    )
    # Only inherit a lease/worker window_id when targeting the SAME app so
    # desktop multi-app switches never leak the old app's window_id.
    target_win = oc.params.window_id
    if target_win is None and target_app is not None:
        norm_target_app = normalize_app_id(target_app)
        if oc.lease is not None and normalize_app_id(oc.lease.target.app_id) == norm_target_app:
            target_win = oc.lease.target.window_id
        elif (
            oc.worker_record is not None
            and oc.worker_record.target is not None
            and normalize_app_id(oc.worker_record.target.app_id) == norm_target_app
        ):
            target_win = oc.worker_record.target.window_id

    obs_id_val = data.get("observation_id")
    missing_obs = not isinstance(obs_id_val, str) or not obs_id_val.strip()
    if missing_obs:
        if kind in _AUTO_OBS_ID_KINDS:
            # Never auto-fill from an arbitrary global "latest observation of
            # any app" when neither app_id nor an active lease narrows target.
            if target_app is not None:
                inferred_obs = _find_latest_cached_obs_id(
                    oc, app_id=target_app, window_id=target_win
                )
                if inferred_obs is not None:
                    data["observation_id"] = inferred_obs
        elif kind in _POINTER_ACTION_KINDS:
            frame_id_val = data.get("frame_id")
            if isinstance(frame_id_val, str) and frame_id_val.strip():
                inferred_obs = _find_latest_cached_obs_id(
                    oc,
                    app_id=target_app,
                    window_id=target_win,
                    frame_id=frame_id_val.strip(),
                    require_unique=(target_app is None),
                )
                if inferred_obs is not None:
                    data["observation_id"] = inferred_obs

    # Auto-fill omitted frame_id on pointer actions when observation_id resolves
    # unambiguously to a single cached frame matching the target.
    if kind in _POINTER_ACTION_KINDS:
        resolved_obs_id = data.get("observation_id")
        frame_id_val = data.get("frame_id")
        missing_frame = not isinstance(frame_id_val, str) or not frame_id_val.strip()
        if missing_frame and isinstance(resolved_obs_id, str) and resolved_obs_id.strip():
            cached = oc.controller.get_cached_observation(resolved_obs_id.strip())
            if isinstance(cached, Mapping) and (
                target_app is None
                or _obs_matches_target(cached, app_id=target_app, window_id=target_win)
            ):
                fids = _extract_obs_frame_ids(cached)
                if len(fids) == 1:
                    data["frame_id"] = fids[0]

    return data


def _format_action_validation_error(raw_action: Any, exc: ValidationError) -> str:
    kind = str(raw_action.get("kind") or "").strip() if isinstance(raw_action, Mapping) else ""
    hint = _ACTION_SCHEMA_HINTS.get(kind)
    if hint:
        return f"{exc}\nHint: {hint}"
    valid = ", ".join(sorted(_ACTION_SCHEMA_HINTS))
    return f"{exc}\nHint: action 'kind' must be one of: {valid}"


def _format_host_error_message(
    code: str,
    message: str,
    details: Mapping[str, Any],
) -> str:
    """Enrich actionable host errors with structured diagnostics & next steps."""
    if code == ErrorCode.STALE_OBSERVATION.value:
        diag_keys = (
            "reason",
            "target_pid",
            "frontmost_pid",
            "target_window_id",
            "occluder_owner",
            "occluder_pid",
            "occluder_window_id",
            "occluder_layer",
            "occluder_alpha",
        )
        diag_parts = [
            f"{k}={details[k]!r}" for k in diag_keys if k in details and details[k] is not None
        ]
        diag_str = f" [diagnostics: {', '.join(diag_parts)}]" if diag_parts else ""
        if details.get("occluder_owner") or details.get("occluder_window_id"):
            occ = details.get("occluder_owner") or f"window {details.get('occluder_window_id')}"
            hint = (
                f" Hint: target window is occluded by {occ}; call "
                "computer(op='apps', operation='focus', app_id=...) and re-observe before retrying."
            )
        elif (
            details.get("frontmost_pid") is not None
            and details.get("target_pid") is not None
            and details.get("frontmost_pid") != details.get("target_pid")
        ):
            hint = (
                " Hint: target app is not frontmost; call "
                "computer(op='apps', operation='focus', app_id=...) then re-observe."
            )
        else:
            hint = (
                " Hint: call computer(op='observe', app_id=...) to obtain a fresh "
                "observation_id/frame_id before retrying."
            )
        return f"{message}{diag_str}{hint}"

    if code == ErrorCode.WINDOW_OFF_SPACE.value:
        diag_keys = ("app_id", "window_id", "sc_error_code", "reason")
        diag_parts = [
            f"{k}={details[k]!r}" for k in diag_keys if k in details and details[k] is not None
        ]
        diag_str = f" [diagnostics: {', '.join(diag_parts)}]" if diag_parts else ""
        hint = (
            " Hint: window is on another Space or off-screen; call "
            "computer(op='apps', operation='focus', app_id=...) to bring it into view, "
            "or use record_start(scope='display') for display-wide capture."
        )
        return f"{message}{diag_str}{hint}"

    return message


def _cursor_intent(
    oc: _OpContext,
    target: Target | None,
    actions: Sequence[ComputerAction] = (),
    cached_obs: Mapping[str, Any] | None = None,
) -> str | None:
    # The dispatcher scopes and redacts the public `i` per call, including
    # nested eval and worker calls. Never fall back to a goal, guard intent or
    # action field. Payloads can only veto a label, never supply one.
    intent = current_wire_intent()
    if not intent:
        return None

    # Match browser's comparison of case, spacing, format characters and
    # compatibility forms. One echoed value withholds the whole batch label.
    from local_operator.tools.builtin import _VISIBLE_ESCAPE_RE, _echo_keys

    if _VISIBLE_ESCAPE_RE.search(intent):
        # The transcript sanitizer prints bidi/format characters as escapes;
        # prefer the host's generic label to showing those on the desktop.
        return None
    titles = oc.controller.get_cached_window_titles(
        app_id=target.app_id if target is not None else None
    )
    # Keep the explicitly bound observation protected even if it left the
    # bounded cache while the action was awaiting its guardrail check.
    if cached_obs and isinstance(title := cached_obs.get("window_title"), str):
        titles.add(title)
    private: list[str | None] = list(titles)
    for action in actions:
        if action.kind == "type" or action.kind == "paste_text":
            private.append(action.text)
        elif action.kind == "ax_action":
            private.append(action.value)
        elif action.kind == "wait_until":
            private.append(action.match)
        elif action.kind == "key" and not {"meta", "ctrl"}.intersection(action.keys):
            # Single printable keystrokes can enter text. Command shortcuts
            # cannot: the S in Cmd+S shouldn't suppress "Saving changes".
            private.extend(key for key in action.keys if len(key) == 1)
    spoken = _echo_keys(intent)
    for value in private:
        if isinstance(value, str) and any(
            key in line for key in _echo_keys(value) for line in spoken
        ):
            return None
    return intent


async def _op_status(oc: _OpContext) -> ToolResult:
    status = await oc.client.status(
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    # Read-only credential-presence metadata for System 1 visual grounding
    # (never performs network calls and never includes keys/tokens).
    system1_info = await oc.controller.system1_adapter.route_status()
    perms = status.permissions
    # Passive user-pointer context (design §4.14): position in display points,
    # display id, and the element under the pointer. Older companions omit it.
    if status.user_pointer is not None:
        pointer_note = f"user_pointer: {format_user_pointer(status.user_pointer)}"
    elif USER_POINTER_CAPABILITY in status.capabilities:
        pointer_note = "user_pointer: unavailable"
    else:
        pointer_note = ""
    summary = (
        f"Computer host ready ({status.platform}/{status.arch} v{status.app_version}); "
        f"permissions: {format_permissions(perms)}; "
        f"frontmost={status.frontmost_app_id or 'none'}; "
        f"capture_tier={status.capture_tier}; "
        f"background_ax={'background_ax' in status.capabilities}; "
        f"active_lease={status.active_lease.lease_id if status.active_lease else 'none'}; "
    )
    if pointer_note:
        summary += f"{pointer_note}; "
    summary += f"system1={system1_info['preferred_system1_route'] or 'unavailable'}"
    details = status.model_dump(mode="json")
    details["system1_available"] = system1_info["system1_available"]
    details["preferred_system1_route"] = system1_info["preferred_system1_route"]
    details["system1"] = system1_info
    return _ok_result(
        content=[TextContent(text=summary)],
        details=details,
    )


async def _op_apps(oc: _OpContext) -> ToolResult:
    params = oc.params
    operation = params.operation or "list"
    target: Target | None = None
    if operation in _WINDOW_MUTATING_APPS_OPS:
        if params.lease_mode == "stream" or (oc.lease is not None and oc.lease.mode == "stream"):
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                "mode='stream' is strictly read-only; no focus, launch, or window changes.",
            )
        if not params.app_id:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"op='apps' operation={operation!r} requires app_id.",
            )
        if operation == "move" and (params.x is None or params.y is None):
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "op='apps' operation='move' requires integer x and y.",
            )
        if operation == "resize" and (params.width is None or params.height is None):
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "op='apps' operation='resize' requires positive width and height.",
            )
        target = Target(app_id=params.app_id, window_id=params.window_id)
        decision = oc.policy.check_target(
            target,
            session_id=oc.session_id,
            allowed_app_ids=oc.effective_allowed_apps,
        )
        if not decision.allowed:
            return _policy_denied_result(decision, session_id=oc.session_id)
        target_for_rpc = target
        cursor_intent = _cursor_intent(oc, target_for_rpc)
        result, lease_err = await _call_with_direct_input_lease_retry(
            oc,
            target_for_rpc,
            lambda: oc.client.apps(
                operation=operation,
                cursor_intent=cursor_intent,
                target=target_for_rpc,
                x=params.x,
                y=params.y,
                width=params.width,
                height=params.height,
                session_id=oc.session_id,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
                lease_id=oc.effective_lease_id,
                cursor_scope=oc.cursor_scope,
            ),
        )
        if lease_err is not None:
            return lease_err
        assert result is not None
        if oc.lease is not None and oc.lease.mode == "input":
            oc.controller.note_cursor_activity(oc.lease.lease_id)
    else:
        # Read-only app discovery still validates ComputerPolicyStore fail-closed
        # so corrupt/symlinked policy files fail before hitting the host, and
        # omits an auto-acquired direct foreground lease_id so expired leases
        # never break app listing.
        try:
            oc.policy.list_blocked_apps()
        except PolicyError as exc:
            return _error_result(exc.code.value, exc.message)
        is_desktop_list_owner = oc.worker_record is None or oc._is_desktop_worker_foreground()
        list_lease_id = (
            params.lease_id
            if (is_desktop_list_owner and not oc.background)
            else oc.effective_lease_id
        )
        result = await oc.client.apps(
            operation=operation,
            cursor_intent=None,
            target=None,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=list_lease_id,
            cursor_scope=oc.cursor_scope,
        )
    apps = result.get("apps") or []
    if operation == "list":
        filtered_apps: list[Any] = []
        visible_window_ids: set[str] = set()
        for app in apps:
            if not isinstance(app, Mapping):
                continue
            app_id_val = app.get("app_id")
            if not isinstance(app_id_val, str) or not app_id_val.strip():
                continue
            decision = oc.policy.check_target(
                app_id_val,
                session_id=oc.session_id,
                allowed_app_ids=oc.effective_allowed_apps,
            )
            if decision.allowed:
                filtered_apps.append(app)
                for win in app.get("windows") or ():
                    if isinstance(win, Mapping):
                        wid = win.get("window_id")
                        if wid is not None and str(wid).strip():
                            visible_window_ids.add(str(wid).strip())
        apps = filtered_apps
        result = {**result, "apps": apps}
        # Never leak a foreign/unallowed app's focused_window_id into narrowed
        # or policy-filtered app listings (which would cause window_not_found).
        focused_win = result.get("focused_window_id")
        if focused_win is not None and str(focused_win).strip() not in visible_window_ids:
            result["focused_window_id"] = None
    elif oc.effective_allowed_apps is not None:
        apps = [
            app
            for app in apps
            if isinstance(app, Mapping)
            and isinstance(app.get("app_id"), str)
            and normalize_app_id(app["app_id"]) in oc.effective_allowed_apps
        ]
        result = {**result, "apps": apps}
    lines = [
        f"Apps ({operation}): {len(apps)} found"
        + (
            f", focused_window={result['focused_window_id']}"
            if result.get("focused_window_id")
            else ""
        )
    ]
    for app in apps[:40]:
        if isinstance(app, Mapping):
            front = " [frontmost]" if (app.get("frontmost") or app.get("active")) else ""
            pid = app.get("pid")
            pid_tag = f" pid={pid}" if isinstance(pid, int) and not isinstance(pid, bool) else ""
            windows = [w for w in (app.get("windows") or ()) if isinstance(w, Mapping)]
            lines.append(
                f"- {app.get('app_id')} ({app.get('name', '')}){pid_tag}{front} "
                f"windows={len(windows)}"
            )
            for win in windows[:12]:
                wid = win.get("window_id") or "?"
                tags: list[str] = []
                if win.get("focused"):
                    tags.append("[focused]")
                if win.get("is_main"):
                    tags.append("[main]")
                if win.get("onscreen") is False:
                    tags.append("[off-space]")
                if win.get("minimized"):
                    tags.append("[minimized]")
                tag_str = (" " + " ".join(tags)) if tags else ""
                bounds = win.get("bounds")
                bounds_str = ""
                if isinstance(bounds, Mapping):
                    try:
                        bx = int(round(float(bounds["x"])))
                        by = int(round(float(bounds["y"])))
                        bw = int(round(float(bounds["width"])))
                        bh = int(round(float(bounds["height"])))
                        bounds_str = f" ({bx},{by} {bw}x{bh})"
                    except (KeyError, TypeError, ValueError):
                        bounds_str = ""
                raw_title = win.get("title")
                title_str = ""
                if isinstance(raw_title, str) and raw_title.strip():
                    safe_title = " ".join(raw_title.split())[:120].replace('"', '\\"')
                    title_str = f' "{safe_title}"'
                lines.append(f"  - window_id={wid}{tag_str}{bounds_str}{title_str}")
            if len(windows) > 12:
                lines.append(f"  - ... (+{len(windows) - 12} more windows)")
    oc.record_event(
        f"apps_{operation}",
        step_delta=1 if operation != "list" else 0,
        target_app=params.app_id,
        summary=lines[0],
        data={"operation": operation, "app_id": params.app_id},
    )
    return _ok_result(content=[TextContent(text="\n".join(lines))], details=result)


def _check_returned_observation_policy(
    oc: _OpContext,
    observation: Observation,
    *,
    requested_app_id: str | None,
) -> ToolResult | None:
    """The single policy check point for ``observe``.

    The host response carries the live ``target``, ``window_title`` and
    ``secure_input`` that policy depends on, so it is evaluated exactly once
    here. There is no separate pre-RPC policy decision that a live value could
    later contradict.
    """
    has_visual = (
        observation.frame is not None or bool(observation.frames) or bool(observation.ocr_blocks)
    )
    secure_visual = bool(observation.secure_input and has_visual)
    if requested_app_id is None:
        # Display-scoped capture: enforce fail-closed policy on any returned
        # target app, corrupt policy files, and scope. Window titles are never
        # a policy input; OS consent/security surfaces are refused by the
        # native companion.
        if oc.effective_allowed_apps is not None:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                "a narrowed app_ids scope requires an explicit allowed app_id "
                "for display-scoped observe.",
            )
        if observation.target is not None:
            return _evaluate_target_policy(
                oc.policy,
                session_id=oc.session_id,
                allowed_app_ids=oc.effective_allowed_apps,
                app_id=observation.target.app_id,
                window_title=observation.window_title,
                is_secure_input=secure_visual,
            )
        if secure_visual:
            return _error_result(
                ErrorCode.SECURE_INPUT_ACTIVE.value,
                "Secure Input is active; visual frame or OCR text refused to protect sensitive "
                "input.",
            )
        try:
            oc.policy.list_blocked_apps()
        except PolicyError as exc:
            return _error_result(exc.code.value, exc.message)
        return None
    returned_app = observation.target.app_id if observation.target is not None else requested_app_id
    policy_err = _evaluate_target_policy(
        oc.policy,
        session_id=oc.session_id,
        allowed_app_ids=oc.effective_allowed_apps,
        app_id=returned_app,
        window_title=observation.window_title,
        is_secure_input=secure_visual,
    )
    if policy_err is not None:
        return policy_err
    if normalize_app_id(returned_app) != normalize_app_id(requested_app_id) or (
        oc.params.window_id
        and (observation.target is None or observation.target.window_id != oc.params.window_id)
    ):
        return _error_result(ErrorCode.POLICY_DENIED.value, "Host returned a different target.")
    return None


async def _op_observe(oc: _OpContext) -> ToolResult:
    params = oc.params
    obs_mode = params.mode or (
        "screenshot" if params.scope == "display" and params.app_id is None else "ax"
    )
    if obs_mode not in OBSERVE_MODES:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            f"unsupported observe mode: {obs_mode!r}",
        )
    if params.window_id is not None and not (params.app_id or "").strip():
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "window_id requires app_id.",
        )
    display_scoped_allowed = obs_mode == "screenshot" or (
        obs_mode == "ocr" and bool((params.display_id or "").strip())
    )
    requested_app_id: str | None = None
    target: Target | None = None
    if params.app_id is None:
        if not display_scoped_allowed:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "op='observe' requires app_id.",
            )
        # Display-scoped visual capture mirrors record_start(scope="display"):
        # read ComputerPolicyStore fail-closed before any host RPC, and refuse
        # display-wide capture whenever scope is narrowed by app_ids, worker,
        # background, or an app-scoped lease.
        try:
            oc.policy.list_blocked_apps()
        except PolicyError as exc:
            return _error_result(exc.code.value, exc.message)
        if oc.effective_allowed_apps is not None:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                "a narrowed app_ids scope requires an explicit allowed app_id "
                "for display-scoped observe.",
            )
    else:
        if not params.app_id.strip():
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "op='observe' requires app_id.",
            )
        requested_app_id = params.app_id
        target = Target(app_id=requested_app_id, window_id=params.window_id)
        if oc.effective_allowed_apps is not None and normalize_app_id(requested_app_id) not in {
            normalize_app_id(item) for item in oc.effective_allowed_apps
        }:
            # Deterministic narrowing scope (never depends on live window
            # state): refuse a target outside the call/worker/lease scope before
            # any host RPC. The single policy evaluation still runs once on the
            # live host response right after the RPC.
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                f"target application {requested_app_id!r} is outside the narrowed app_ids "
                "scope for this call/worker.",
            )
    crop_rect: Rect | None = None
    if params.crop is not None:
        try:
            crop_rect = Rect.model_validate(params.crop)
        except ValidationError as exc:
            return _error_result(ErrorCode.INVALID_REQUEST.value, f"invalid crop rect: {exc}")

    # Stage-0(b): pass max_edge & format='jpeg' on visual screenshot captures so
    # native /observe scales/encodes directly and Python skips PIL resize/re-encode.
    # Cap caller-supplied max_edge to model_max_edge so Core never requests frames
    # larger than the image bound it shows to the model.
    effective_max_edge = params.max_edge
    effective_format = params.format
    if obs_mode in ("window_screenshot", "screenshot"):
        model_max_edge = _model_max_edge()
        if effective_max_edge is not None:
            effective_max_edge = min(effective_max_edge, model_max_edge)
        elif params.scale is None:
            # The companion gives max_edge precedence over scale, so forcing the
            # default edge cap here would silently ignore an explicit scale.
            # Without scale the model edge cap still bounds the frame; the
            # client-side bound in _decode_frame_to_image_content enforces
            # model_max_edge for the explicit-scale path too (never upscaling).
            effective_max_edge = model_max_edge
        if effective_format is None:
            effective_format = "jpeg"

    base_id = params.base_observation_id
    base_obs = oc.controller.get_cached_observation(base_id) if base_id else None
    observe_lease_id = _observe_lease_id_for_target(oc, target)
    if oc.lease is not None and oc.lease.mode == "input":
        # Non-blocking cursor keepalive if the lease has been idle during LLM planning.
        oc.controller.send_cursor_heartbeat_nowait(
            lease=oc.lease,
            mode="thinking",
            worker_record=oc.worker_record,
            turn_id=oc.turn_id,
            force=False,
        )
    observation: Observation = await _observe_with_expired_direct_lease_fallback(
        oc,
        initial_lease_id=observe_lease_id,
        rpc_fn=lambda lid: oc.client.observe(
            target=target,
            cursor_intent=_cursor_intent(oc, target, cached_obs=base_obs),
            mode=obs_mode,  # type: ignore[arg-type]
            session_id=oc.session_id,
            base_observation_id=params.base_observation_id,
            max_depth=params.max_depth,
            line_budget=params.line_budget,
            scale=params.scale,
            display_id=params.display_id,
            crop=crop_rect,
            format=effective_format,
            jpeg_quality=params.jpeg_quality,
            max_edge=effective_max_edge,
            count=params.count,
            after_seq=params.after_seq,
            window_ms=params.window_ms,
            wait_ms=params.wait_ms,
            include_ocr=params.include_ocr,
            pointer_history_s=params.pointer_history_s,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=lid,
            cursor_scope=oc.cursor_scope,
        ),
    )
    # Re-check returned observation target, window_title, and Secure Input before
    # caching or emitting any content.
    post_err = _check_returned_observation_policy(
        oc, observation, requested_app_id=requested_app_id
    )
    if post_err is not None:
        return post_err
    if oc.lease is not None and oc.lease.mode == "input":
        oc.controller.ensure_cursor_heartbeat(oc.lease, worker_record=oc.worker_record)

    # Auto-attach one best-effort window screenshot when a foreground `mode="ax"`
    # observation returns a sparse/empty tree (common on GPU/custom-rendered apps
    # like CapCut, games, and canvases) so the caller gets visual grounding in
    # the same turn without burning an extra round-trip.
    auto_screenshot_attached = False
    if (
        obs_mode == "ax"
        and not oc.background
        and target is not None
        and observation.frame is None
        and not observation.frames
        and not observation.secure_input
        and is_sparse_ax_tree(observation.tree)
    ):
        from local_operator.imaging import (
            IMAGE_INGEST_MAX_EDGE,
            IMAGE_MAX_EDGE,
            IMAGE_SCREEN_MAX_EDGE,
        )

        shot_max_edge = min(1280, IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE, IMAGE_MAX_EDGE)
        shot_target = observation.target or target
        shot_lease_id = _observe_lease_id_for_target(oc, shot_target)
        try:
            shot_obs = await _observe_with_expired_direct_lease_fallback(
                oc,
                initial_lease_id=shot_lease_id,
                rpc_fn=lambda lid: oc.client.observe(
                    target=shot_target,
                    cursor_intent=_cursor_intent(oc, shot_target, cached_obs=base_obs),
                    mode="window_screenshot",
                    session_id=oc.session_id,
                    format="jpeg",
                    jpeg_quality=params.jpeg_quality,
                    max_edge=shot_max_edge,
                    include_ocr=params.include_ocr,
                    turn_id=oc.turn_id,
                    worker_id=oc.worker_id,
                    lease_id=lid,
                    cursor_scope=oc.cursor_scope,
                ),
            )
        except ComputerHostError as exc:
            if exc.code in (
                ErrorCode.USER_INTERRUPTED.value,
                ErrorCode.LEASE_EXPIRED.value,
            ):
                raise
            logger.debug(
                "sparse-AX auto window_screenshot skipped (%s): %s",
                exc.code,
                exc.message,
            )
        except (ComputerHostUnreachable, Exception):  # noqa: BLE001 - best-effort visual upgrade
            logger.debug("sparse-AX auto window_screenshot skipped", exc_info=True)
        else:
            shot_post_err = _check_returned_observation_policy(
                oc, shot_obs, requested_app_id=requested_app_id
            )
            if shot_post_err is None and (shot_obs.frame is not None or shot_obs.frames):
                # Cache the original AX observation_id too if distinct, then adopt
                # shot_obs's observation_id on the merged observation so follow-up
                # pointer actions validate against the live screenshot frame_id.
                if shot_obs.observation_id != observation.observation_id:
                    _cache_merged_observation(
                        oc.controller,
                        observation,
                        fallback_base_id=params.base_observation_id,
                    )
                merged_updates: dict[str, Any] = {
                    "observation_id": shot_obs.observation_id,
                    "frame": shot_obs.frame,
                    "frames": shot_obs.frames,
                }
                if shot_obs.target is not None:
                    merged_updates["target"] = shot_obs.target
                if shot_obs.window_title and not observation.window_title:
                    merged_updates["window_title"] = shot_obs.window_title
                if shot_obs.ocr_blocks is not None and observation.ocr_blocks is None:
                    merged_updates["ocr_blocks"] = shot_obs.ocr_blocks
                    merged_updates["ocr_latency_ms"] = shot_obs.ocr_latency_ms
                observation = observation.model_copy(update=merged_updates)
                auto_screenshot_attached = True

    obs_app_id = observation.target.app_id if observation.target is not None else requested_app_id
    obs_window_id = (
        observation.target.window_id if observation.target is not None else params.window_id
    )
    blocks: list[Content] = []
    if obs_app_id is not None:
        scope_label = f"app={obs_app_id}" + (f" window={obs_window_id}" if obs_window_id else "")
    else:
        scope_label = f"display={params.display_id or 'primary'}"
    text_lines = [
        f"Observation {observation.observation_id} ({scope_label} mode={observation.mode})"
    ]
    # Passive user-pointer context (design §4.14): the pointer position/element
    # captured with this observation, and (when pointer_history_s was requested)
    # a compact trail summary. Raw trail numbers stay in the structured details.
    if observation.user_pointer is not None:
        text_lines.append(f"[user_pointer: {format_user_pointer(observation.user_pointer)}]")
    if observation.pointer_trail is not None:
        text_lines.append(
            format_pointer_trail_summary(
                observation.pointer_trail,
                max_points=MAX_TRAIL_SUMMARY_POINTS,
            )
        )
    if auto_screenshot_attached:
        node_cnt = len(observation.tree.nodes) if observation.tree else 0
        text_lines.append(
            f"[sparse AX ({node_cnt} nodes); auto-attached window screenshot for visual grounding]"
        )
    if observation.stream_telemetry is not None:
        tel = observation.stream_telemetry
        fps_val = tel.delivered_fps if tel.delivered_fps is not None else tel.actual_fps
        dropped_val = (
            tel.dropped_frames + (tel.dropped_ring_overwrite or 0) + (tel.dropped_secure_input or 0)
        )
        text_lines.append(
            f"[stream target_fps={tel.target_fps} actual_fps={fps_val} "
            f"dropped={dropped_val} paused={tel.paused}]"
        )
    if observation.tree is not None:
        text_lines.append(format_ax_tree(observation.tree, max_lines=params.line_budget or 120))

    artifact_refs: list[str] = []
    image_blocks: list[ImageContent] = []
    orig_primary_geo: FrameGeometry | None = None
    synced_primary_geo: FrameGeometry | None = None

    # Prefer ``observation.frames`` before ``observation.frame`` because native
    # Swift ``handleObserve(.streamFrames)`` populates BOTH ``frames`` (full
    # burst) and ``frame`` (alias of the last burst frame).
    if observation.frames:
        synced_frames: list[Frame | StreamFrameItem] = []
        synced_by_id: dict[str, Frame] = {}
        orig_by_id: dict[str, FrameGeometry] = {}
        for item in observation.frames:
            is_wrapped = isinstance(item, StreamFrameItem)
            sframe = item.frame if is_wrapped else item
            seq_val = item.seq if is_wrapped else sframe.seq
            pts_val = item.pts_ns if is_wrapped else sframe.pts_ns
            host_mv = (
                sframe.geometry.model_visible.width,
                sframe.geometry.model_visible.height,
            )
            raw_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, sframe)
            img_block, caption, synced_geo, artifact_ref = await asyncio.to_thread(
                _decode_frame_to_image_content,
                sframe,
                worker_record=oc.worker_record,
                observation_id=observation.observation_id,
                raw_bytes=raw_bytes,
            )
            eff_frame = (
                sframe.model_copy(update={"geometry": synced_geo})
                if synced_geo is not None and synced_geo != sframe.geometry
                else sframe
            )
            oc.controller.remember_host_model_visible(
                observation.observation_id,
                eff_frame.frame_id,
                host_mv,
            )
            orig_by_id[sframe.frame_id] = sframe.geometry
            synced_by_id[eff_frame.frame_id] = eff_frame
            synced_frames.append(
                item.model_copy(update={"frame": eff_frame}) if is_wrapped else eff_frame
            )
            if raw_bytes:
                oc.controller.remember_frame(
                    observation_id=observation.observation_id,
                    frame_id=eff_frame.frame_id,
                    image_bytes=raw_bytes,
                    mime_type=eff_frame.mime_type or "image/jpeg",
                    geometry=eff_frame.geometry,
                    host_model_visible=host_mv,
                    app_id=obs_app_id,
                    window_id=obs_window_id,
                )
                oc.controller.record_emitted_frame_digest(
                    _screenshot_dedup_scope_key(
                        oc,
                        Target(app_id=obs_app_id, window_id=obs_window_id) if obs_app_id else None,
                    ),
                    image_bytes=raw_bytes,
                    observation_id=observation.observation_id,
                    frame_id=eff_frame.frame_id,
                    model_visible=(
                        eff_frame.geometry.model_visible.width,
                        eff_frame.geometry.model_visible.height,
                    ),
                )
            if artifact_ref:
                artifact_refs.append(artifact_ref)
            seq_tag = f" seq={seq_val} pts_ns={pts_val}" if seq_val is not None else ""
            if caption:
                text_lines.append(f"{caption}{seq_tag}")
            elif eff_frame.data_b64 is None:
                mv = eff_frame.geometry.model_visible
                nat = eff_frame.geometry.native
                text_lines.append(
                    f"[frame frame_id={eff_frame.frame_id} "
                    f"model_visible={mv.width}x{mv.height} "
                    f"native={nat.width}x{nat.height}]{seq_tag}"
                )
            if img_block is not None:
                image_blocks.append(img_block)
        last_synced = unwrap_stream_frame(synced_frames[-1])
        obs_updates: dict[str, Any] = {"frames": tuple(synced_frames)}
        if observation.frame is not None:
            matched_frame = synced_by_id.get(observation.frame.frame_id, last_synced)
            orig_primary_geo = observation.frame.geometry
            synced_primary_geo = matched_frame.geometry
            obs_updates["frame"] = matched_frame
        else:
            orig_primary_geo = orig_by_id.get(last_synced.frame_id, last_synced.geometry)
            synced_primary_geo = last_synced.geometry
        observation = observation.model_copy(update=obs_updates)
    elif observation.frame is not None:
        obs_frame = observation.frame
        orig_primary_geo = obs_frame.geometry
        host_mv = (
            orig_primary_geo.model_visible.width,
            orig_primary_geo.model_visible.height,
        )
        raw_frame_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, obs_frame)
        img_block, caption, synced_geo, artifact_ref = await asyncio.to_thread(
            _decode_frame_to_image_content,
            obs_frame,
            worker_record=oc.worker_record,
            observation_id=observation.observation_id,
            raw_bytes=raw_frame_bytes,
        )
        if synced_geo is not None and synced_geo != obs_frame.geometry:
            obs_frame = obs_frame.model_copy(update={"geometry": synced_geo})
            observation = observation.model_copy(update={"frame": obs_frame})
        oc.controller.remember_host_model_visible(
            observation.observation_id,
            obs_frame.frame_id,
            host_mv,
        )
        synced_primary_geo = obs_frame.geometry
        if raw_frame_bytes:
            oc.controller.remember_frame(
                observation_id=observation.observation_id,
                frame_id=obs_frame.frame_id,
                image_bytes=raw_frame_bytes,
                mime_type=obs_frame.mime_type or "image/png",
                geometry=obs_frame.geometry,
                host_model_visible=host_mv,
                app_id=obs_app_id,
                window_id=obs_window_id,
            )
            oc.controller.record_emitted_frame_digest(
                _screenshot_dedup_scope_key(
                    oc,
                    Target(app_id=obs_app_id, window_id=obs_window_id) if obs_app_id else None,
                ),
                image_bytes=raw_frame_bytes,
                observation_id=observation.observation_id,
                frame_id=obs_frame.frame_id,
                model_visible=(
                    obs_frame.geometry.model_visible.width,
                    obs_frame.geometry.model_visible.height,
                ),
            )
        if artifact_ref:
            artifact_refs.append(artifact_ref)
        if caption:
            text_lines.append(caption)
        elif obs_frame.data_b64 is None:
            mv = obs_frame.geometry.model_visible
            nat = obs_frame.geometry.native
            text_lines.append(
                f"[frame frame_id={obs_frame.frame_id} "
                f"model_visible={mv.width}x{mv.height} native={nat.width}x{nat.height}]"
            )
        if img_block is not None:
            image_blocks.append(img_block)

    # Keep OCR pixel bounds synchronized with the decoded/downscaled
    # ``model_visible`` space before formatting, caching, or returning details.
    if (
        observation.ocr_blocks
        and synced_primary_geo is not None
        and orig_primary_geo is not None
        and synced_primary_geo.model_visible != orig_primary_geo.model_visible
    ):
        rescaled_blocks = rescale_ocr_blocks(
            observation.ocr_blocks,
            target_geometry=synced_primary_geo,
            source_geometry=orig_primary_geo,
        )
        observation = observation.model_copy(update={"ocr_blocks": rescaled_blocks})

    if observation.ocr_blocks is not None:
        text_lines.append(
            format_ocr_blocks(
                observation.ocr_blocks,
                latency_ms=observation.ocr_latency_ms,
            )
        )

    # Cache the merged full tree AFTER FrameGeometry resize synchronization so
    # subsequent pointer actions validate against the truthful model_visible size.
    _cache_merged_observation(
        oc.controller,
        observation,
        fallback_base_id=params.base_observation_id,
    )
    obs_clean = _strip_frame_b64(observation.model_dump(mode="json"))

    blocks.append(TextContent(text="\n".join(text_lines)))
    blocks.extend(image_blocks)

    event_data: dict[str, Any] = {
        "observation_id": observation.observation_id,
        "mode": observation.mode,
        "node_count": len(observation.tree.nodes) if observation.tree else 0,
        "has_frame": observation.frame is not None or bool(observation.frames),
        "ocr_block_count": len(observation.ocr_blocks or ()),
    }
    if artifact_refs:
        event_data["artifact_ref"] = artifact_refs[0]
        if len(artifact_refs) > 1:
            event_data["artifact_refs"] = artifact_refs
    oc.record_event(
        "observe",
        step_delta=1,
        target_app=obs_app_id,
        summary=text_lines[0],
        data=event_data,
    )
    return _ok_result(content=blocks, details=obs_clean)


async def _resolve_post_diff(
    oc: _OpContext,
    *,
    inline_obs: Observation | None,
    rpc_target: Target,
    base_observation_id: str | None,
    cursor_intent: str | None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Resolve the optional AX diff separately from the confirmed mutation."""
    post_obs = inline_obs
    if post_obs is None:
        try:
            # A parallel read may have learned a title during the action. Recheck
            # the same call's narration, never reviving a vetoed action label.
            post_obs = await oc.client.observe(
                target=rpc_target,
                cursor_intent=_cursor_intent(oc, rpc_target) if cursor_intent else None,
                mode="ax_diff",
                session_id=oc.session_id,
                base_observation_id=base_observation_id,
                max_depth=oc.params.max_depth,
                line_budget=oc.params.line_budget,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
                lease_id=oc.effective_lease_id,
                cursor_scope=oc.cursor_scope,
            )
        except Exception as exc:  # noqa: BLE001 - diff is optional, lease signals aren't
            if isinstance(exc, ComputerHostError) and exc.code in (
                ErrorCode.USER_INTERRUPTED.value,
                ErrorCode.LEASE_EXPIRED.value,
            ):
                oc.handle_lease_error(exc.code)
                return None, None, exc.code
            logger.debug("post-action ax_diff observe skipped/failed", exc_info=True)
            return None, None, None

    if (
        _check_returned_observation_policy(oc, post_obs, requested_app_id=rpc_target.app_id)
        is not None
    ):
        return None, None, None

    _cache_merged_observation(oc.controller, post_obs, fallback_base_id=base_observation_id)
    post_clean = _strip_frame_b64(post_obs.model_dump(mode="json"))
    lines = [f"Post-action observation {post_obs.observation_id} (mode={post_obs.mode})"]
    if post_obs.tree is not None:
        lines.append(format_ax_tree(post_obs.tree, max_lines=oc.params.line_budget or 120))
    return "\n".join(lines), post_clean, None


def _screenshot_dedup_scope_key(oc: _OpContext, target: Target | None) -> str:
    """Scope key for per-lease/target unchanged-frame screenshot deduplication."""
    norm_app = normalize_app_id(target.app_id) if target is not None else "display"
    win = (target.window_id or "") if target is not None else ""
    lease_id = oc.effective_lease_id
    if lease_id:
        return f"lease:{lease_id}:{norm_app}:{win}"
    return f"target:{norm_app}:{win}"


def _long_step_duration_ms(actions: Sequence[ComputerAction]) -> int:
    """Return the longest declared blocking duration (ms) across ``actions``.

    Only ``DragAction`` and ``WaitAction`` carry guaranteed blocking durations;
    ``WaitUntilAction.timeout_ms`` is merely an upper bound (often resolving in
    milliseconds) and must not trigger unsolicited cursor RPCs.
    """
    longest = 0
    for act in actions:
        if isinstance(act, DragAction):
            longest = max(longest, int(act.duration_ms))
        elif isinstance(act, WaitAction):
            longest = max(longest, int(act.duration_ms))
    return longest


async def _resolve_post_screenshot(
    oc: _OpContext,
    *,
    inline_obs: Observation | None,
    inline_frame: Frame | None,
    inline_obs_id: str | None,
    inline_frame_id: str | None = None,
    companion_unchanged: bool = False,
    rpc_target: Target,
    cursor_intent: str | None,
    base_observation_id: str | None = None,
) -> tuple[
    str | None,
    ImageContent | None,
    dict[str, Any] | None,
    str | None,
    str | None,
    bool,
    str | None,
]:
    """Resolve optional post-action screenshot inline for 1-turn-per-step visual loops.

    Returns ``(caption, image_block, obs_clean, obs_id, frame_id, unchanged, post_error)``.
    Reuses any screenshot frame returned directly by ``/act`` or ``/batch``,
    deduplicates unchanged frames (both companion-reported ``screenshot_unchanged``
    and client-side SHA-256 pixel digest match within the same lease/target) to
    avoid redundant vision tokens, preserves cached AX trees / OCR / metadata on
    shared ``observation_id``s, and falls back seamlessly to one
    ``window_screenshot`` capture on older companions or when no prior cached
    frame exists.
    """
    scope_key = _screenshot_dedup_scope_key(oc, rpc_target)

    def _load_existing_obs(obs_id: str) -> Observation | None:
        raw = oc.controller.get_cached_observation(obs_id)
        if raw is None:
            return None
        try:
            return Observation.model_validate(raw)
        except ValidationError:
            return None

    def _build_obs_preserving_metadata(
        obs_id: str,
        frame_obj: Frame,
    ) -> Observation:
        same_inline = (
            inline_obs if (inline_obs is not None and inline_obs.observation_id == obs_id) else None
        )
        existing = _load_existing_obs(obs_id)
        base_meta = same_inline or existing
        if base_meta is None:
            return Observation(
                observation_id=obs_id,
                target=rpc_target,
                mode="window_screenshot",
                frame=frame_obj,
                window_title=inline_obs.window_title if inline_obs is not None else None,
                secure_input=inline_obs.secure_input if inline_obs is not None else False,
            )
        meta_updates: dict[str, Any] = {
            "observation_id": obs_id,
            "frame": frame_obj,
            "target": base_meta.target or rpc_target,
            "window_title": (
                (same_inline.window_title if same_inline is not None else None)
                or (existing.window_title if existing is not None else None)
                or (inline_obs.window_title if inline_obs is not None else None)
            ),
            "secure_input": bool(
                (same_inline.secure_input if same_inline is not None else False)
                or (existing.secure_input if existing is not None else False)
                or (inline_obs.secure_input if inline_obs is not None else False)
            ),
        }
        if (
            (base_meta.tree is None or base_meta.tree.kind == "diff")
            and existing is not None
            and existing.tree is not None
            and existing.tree.kind == "full"
        ):
            meta_updates["tree"] = existing.tree
        elif base_meta.tree is None and existing is not None and existing.tree is not None:
            meta_updates["tree"] = existing.tree
        if (
            base_meta.ocr_blocks is None
            and existing is not None
            and existing.ocr_blocks is not None
        ):
            meta_updates["ocr_blocks"] = existing.ocr_blocks
            if base_meta.ocr_latency_ms is None and existing.ocr_latency_ms is not None:
                meta_updates["ocr_latency_ms"] = existing.ocr_latency_ms
        return base_meta.model_copy(update=meta_updates)

    shot_obs: Observation | None = None
    if inline_obs is not None and inline_obs.frame is not None:
        shot_obs = _build_obs_preserving_metadata(inline_obs.observation_id, inline_obs.frame)
    elif inline_frame is not None:
        obs_id = (
            (inline_obs_id or "").strip()
            or (inline_obs.observation_id if inline_obs is not None else "")
            or f"obs_shot_{inline_frame.frame_id}"
        )
        shot_obs = _build_obs_preserving_metadata(obs_id, inline_frame)

    prior = oc.controller.get_last_emitted_frame(scope_key)
    prior_obs_id, prior_frame_id = prior if prior is not None else (None, None)
    prior_cached_frame: CachedFrame | None = (
        oc.controller.get_cached_frame(prior_obs_id) if prior_obs_id else None
    )
    if prior_cached_frame is None and prior is None:
        prior_cached_frame = oc.controller.get_latest_cached_frame(
            app_id=rpc_target.app_id,
            window_id=rpc_target.window_id,
        )

    # Fast path: companion explicitly signaled pixels did not change and omitted bytes.
    # Require an actual cached prior frame so subsequent ground/act calls never fail
    # on uncached/dangling IDs and first-time callers still receive a live frame.
    if companion_unchanged and shot_obs is None and prior_cached_frame is not None:
        resolved_obs_id = (
            (inline_obs_id or "").strip()
            or (inline_obs.observation_id if inline_obs is not None else "")
            or prior_obs_id
            or prior_cached_frame.observation_id
        )
        resolved_frame_id = (
            (inline_frame_id or "").strip() or prior_frame_id or prior_cached_frame.frame_id
        )
        aliased_frame = Frame(
            frame_id=resolved_frame_id,
            mime_type=prior_cached_frame.mime_type or "image/jpeg",
            geometry=prior_cached_frame.geometry,
        )
        aliased_obs = _build_obs_preserving_metadata(resolved_obs_id, aliased_frame)
        if (
            _check_returned_observation_policy(oc, aliased_obs, requested_app_id=rpc_target.app_id)
            is not None
        ):
            return None, None, None, None, None, False, None

        prior_host_mv = (
            oc.controller.get_host_model_visible(
                prior_cached_frame.observation_id, prior_cached_frame.frame_id
            )
            or prior_cached_frame.host_model_visible
        )
        if prior_host_mv is not None:
            oc.controller.remember_host_model_visible(
                resolved_obs_id,
                resolved_frame_id,
                prior_host_mv,
            )
        oc.controller.remember_frame(
            observation_id=resolved_obs_id,
            frame_id=resolved_frame_id,
            image_bytes=prior_cached_frame.image_bytes,
            mime_type=prior_cached_frame.mime_type or "image/jpeg",
            geometry=prior_cached_frame.geometry,
            host_model_visible=prior_host_mv,
            app_id=prior_cached_frame.app_id or rpc_target.app_id,
            window_id=prior_cached_frame.window_id or rpc_target.window_id,
        )
        oc.controller.record_emitted_frame_digest(
            scope_key,
            image_bytes=prior_cached_frame.image_bytes,
            observation_id=resolved_obs_id,
            frame_id=resolved_frame_id,
            model_visible=(
                prior_cached_frame.geometry.model_visible.width,
                prior_cached_frame.geometry.model_visible.height,
            ),
        )
        _cache_merged_observation(
            oc.controller,
            aliased_obs,
            fallback_base_id=base_observation_id,
        )
        meta_parts = [f"observation_id={resolved_obs_id}", f"frame_id={resolved_frame_id}"]
        suffix = f" · {' '.join(meta_parts)}"
        return (
            f"[screenshot unchanged{suffix} — reuse prior frame]",
            None,
            None,
            resolved_obs_id,
            resolved_frame_id,
            True,
            None,
        )

    if shot_obs is None:
        model_max_edge = _model_max_edge()
        effective_max_edge: int | None
        if oc.params.max_edge is not None:
            effective_max_edge = min(oc.params.max_edge, model_max_edge)
        elif oc.params.scale is not None:
            # Explicit scale wins over the default edge cap (the companion gives
            # max_edge precedence); the decoded frame is still bounded client-side.
            effective_max_edge = None
        else:
            effective_max_edge = model_max_edge
        effective_format: ObserveFormat = oc.params.format or "jpeg"
        try:
            shot_obs = await oc.client.observe(
                target=rpc_target,
                cursor_intent=_cursor_intent(oc, rpc_target) if cursor_intent else None,
                mode="window_screenshot",
                session_id=oc.session_id,
                scale=oc.params.scale,
                format=effective_format,
                jpeg_quality=oc.params.jpeg_quality,
                max_edge=effective_max_edge,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
                lease_id=oc.effective_lease_id,
                cursor_scope=oc.cursor_scope,
            )
        except Exception as exc:  # noqa: BLE001 - screenshot is optional, lease signals aren't
            if isinstance(exc, ComputerHostError) and exc.code in (
                ErrorCode.USER_INTERRUPTED.value,
                ErrorCode.LEASE_EXPIRED.value,
            ):
                oc.handle_lease_error(exc.code)
                return None, None, None, None, None, False, exc.code
            logger.debug("post-action screenshot observe skipped/failed", exc_info=True)
            return None, None, None, None, None, False, None

    if (
        _check_returned_observation_policy(oc, shot_obs, requested_app_id=rpc_target.app_id)
        is not None
    ):
        return None, None, None, None, None, False, None

    frame = shot_obs.frame
    if frame is None:
        return None, None, None, shot_obs.observation_id, None, False, None

    orig_geo = frame.geometry
    orig_host_mv = (
        orig_geo.model_visible.width,
        orig_geo.model_visible.height,
    )
    raw_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, frame)
    digest_matched = False
    prev_obs_id: str | None = None
    prev_frame_id: str | None = None
    prev_emitted_mv: tuple[int, int] | None = None
    if raw_bytes:
        (
            digest_matched,
            prev_obs_id,
            prev_frame_id,
            prev_emitted_mv,
        ) = oc.controller.match_emitted_frame_digest(
            scope_key,
            image_bytes=raw_bytes,
        )

    # Resolve the exact model_visible geometry of the prior image still shown to
    # the model before omitting this frame. If prior geometry cannot be proven
    # (for instance, all caches were evicted and no emitted size was recorded),
    # fall through to decode and emit so model_visible never desynchronizes from
    # host_model_visible.
    prior_model_visible: CoordinateSpace | None = None
    if digest_matched:
        ref_cached = oc.controller.get_cached_frame(prev_obs_id) if prev_obs_id else None
        if ref_cached is not None and (not prev_frame_id or ref_cached.frame_id == prev_frame_id):
            prior_model_visible = ref_cached.geometry.model_visible
        elif prev_obs_id:
            ref_obs = _load_existing_obs(prev_obs_id)
            if ref_obs is not None:
                if ref_obs.frame is not None and (
                    not prev_frame_id or ref_obs.frame.frame_id == prev_frame_id
                ):
                    prior_model_visible = ref_obs.frame.geometry.model_visible
                elif ref_obs.frames:
                    matched_stream_frame = None
                    for item in ref_obs.frames:
                        sf = unwrap_stream_frame(item)
                        if prev_frame_id and sf.frame_id == prev_frame_id:
                            matched_stream_frame = sf
                            break
                    if matched_stream_frame is None and not prev_frame_id:
                        matched_stream_frame = unwrap_stream_frame(ref_obs.frames[-1])
                    if matched_stream_frame is not None:
                        prior_model_visible = matched_stream_frame.geometry.model_visible
        if prior_model_visible is None and prev_emitted_mv is not None:
            prior_model_visible = CoordinateSpace(
                width=prev_emitted_mv[0],
                height=prev_emitted_mv[1],
            )
    elif companion_unchanged and prior_cached_frame is not None:
        prior_model_visible = prior_cached_frame.geometry.model_visible

    is_unchanged = bool(
        (digest_matched or (companion_unchanged and prior_cached_frame is not None))
        and prior_model_visible is not None
    )

    if is_unchanged:
        # The model keeps viewing the prior emitted image (which may have been
        # downscaled to model_max_edge), while the host cached this new frame at
        # orig_host_mv. Sync model_visible to the prior shown image and preserve
        # orig_host_mv so subsequent clicks remap accurately.
        if prior_model_visible is not None and prior_model_visible != frame.geometry.model_visible:
            frame = frame.model_copy(
                update={
                    "geometry": frame.geometry.model_copy(
                        update={"model_visible": prior_model_visible}
                    )
                }
            )
            shot_obs = shot_obs.model_copy(update={"frame": frame})
            if shot_obs.ocr_blocks:
                shot_obs = shot_obs.model_copy(
                    update={
                        "ocr_blocks": rescale_ocr_blocks(
                            shot_obs.ocr_blocks,
                            target_geometry=frame.geometry,
                            source_geometry=orig_geo,
                        )
                    }
                )
        oc.controller.remember_host_model_visible(
            shot_obs.observation_id,
            frame.frame_id,
            orig_host_mv,
        )
        if raw_bytes:
            oc.controller.remember_frame(
                observation_id=shot_obs.observation_id,
                frame_id=frame.frame_id,
                image_bytes=raw_bytes,
                mime_type=frame.mime_type or "image/jpeg",
                geometry=frame.geometry,
                host_model_visible=orig_host_mv,
                app_id=rpc_target.app_id,
                window_id=rpc_target.window_id,
            )
            oc.controller.record_emitted_frame_digest(
                scope_key,
                image_bytes=raw_bytes,
                observation_id=shot_obs.observation_id,
                frame_id=frame.frame_id,
                model_visible=(
                    frame.geometry.model_visible.width,
                    frame.geometry.model_visible.height,
                ),
            )
        merged_shot = _cache_merged_observation(
            oc.controller,
            shot_obs,
            fallback_base_id=base_observation_id,
        )
        obs_clean = _strip_frame_b64(merged_shot.model_dump(mode="json"))
        text_line = (
            f"[screenshot unchanged · observation_id={merged_shot.observation_id} "
            f"frame_id={frame.frame_id} — image omitted to save tokens]"
        )
        return text_line, None, obs_clean, merged_shot.observation_id, frame.frame_id, True, None

    img_block, caption, synced_geo, _artifact = await asyncio.to_thread(
        _decode_frame_to_image_content,
        frame,
        worker_record=oc.worker_record,
        observation_id=shot_obs.observation_id,
        raw_bytes=raw_bytes,
    )
    if synced_geo is not None and synced_geo != frame.geometry:
        frame = frame.model_copy(update={"geometry": synced_geo})
        shot_obs = shot_obs.model_copy(update={"frame": frame})
        if shot_obs.ocr_blocks:
            shot_obs = shot_obs.model_copy(
                update={
                    "ocr_blocks": rescale_ocr_blocks(
                        shot_obs.ocr_blocks,
                        target_geometry=synced_geo,
                        source_geometry=orig_geo,
                    )
                }
            )
    oc.controller.remember_host_model_visible(
        shot_obs.observation_id,
        frame.frame_id,
        orig_host_mv,
    )
    if raw_bytes:
        oc.controller.remember_frame(
            observation_id=shot_obs.observation_id,
            frame_id=frame.frame_id,
            image_bytes=raw_bytes,
            mime_type=frame.mime_type or "image/jpeg",
            geometry=frame.geometry,
            host_model_visible=orig_host_mv,
            app_id=rpc_target.app_id,
            window_id=rpc_target.window_id,
        )
        oc.controller.record_emitted_frame_digest(
            scope_key,
            image_bytes=raw_bytes,
            observation_id=shot_obs.observation_id,
            frame_id=frame.frame_id,
            model_visible=(
                frame.geometry.model_visible.width,
                frame.geometry.model_visible.height,
            ),
        )
    merged_shot = _cache_merged_observation(
        oc.controller,
        shot_obs,
        fallback_base_id=base_observation_id,
    )
    obs_clean = _strip_frame_b64(merged_shot.model_dump(mode="json"))
    text_line = caption or (
        f"[screenshot observation_id={merged_shot.observation_id} frame_id={frame.frame_id}]"
    )
    if merged_shot.observation_id not in text_line:
        text_line = f"Post-action observation {merged_shot.observation_id}: {text_line}"
    return text_line, img_block, obs_clean, merged_shot.observation_id, frame.frame_id, False, None


def _mutation_result(
    oc: _OpContext,
    text_parts: list[str],
    receipt: dict[str, Any],
    post_error: str | None,
    *,
    is_error: bool = False,
    extra_blocks: Sequence[Content] = (),
) -> ToolResult:
    # Log the read failure *after* the mutation step. A top-level failure here
    # would hide the receipt and invite a duplicate action on resume.
    if post_error is not None:
        message = f"Post-action observation failed ({post_error})."
        if post_error == ErrorCode.USER_INTERRUPTED.value:
            message += " Stop until fresh instruction."
        text_parts.append(message)
        receipt["post_observation_error"] = {"code": post_error}
        oc.record_event(
            "host_error",
            target_app=oc.params.app_id,
            summary=message,
            data={"code": post_error, "operation": "post_observation"},
        )
    content: list[Content] = [TextContent(text="\n".join(text_parts)), *extra_blocks]
    return _ok_result(content=content, details=receipt, is_error=is_error)


#: Hard upper bound on cached screenshot artifact bytes read from disk (32 MiB).
_MAX_CACHED_ARTIFACT_BYTES = 32 * 1024 * 1024


def _allowed_artifact_roots(oc: _OpContext) -> tuple[Path, ...]:
    """Canonical root directories permitted to hold computer-use screenshot artifacts."""
    candidates: list[Path] = [
        oc.controller._effective_session_dir() / "computer-use" / "artifacts",
    ]
    if oc.worker_record is not None:
        candidates.append(oc.worker_record.trajectory.artifacts_dir)
    cfg_dir = oc.controller._config_dir or _resolve_config_dir(oc.active_ctx)
    if cfg_dir is not None:
        candidates.append(cfg_dir / "computer-use" / "artifacts")
        candidates.append(cfg_dir / "run" / "computer-use" / "artifacts")
    resolved: list[Path] = []
    for root in candidates:
        try:
            resolved.append(root.resolve(strict=False))
        except OSError:
            continue
    return tuple(resolved)


def _load_frame_from_cached_artifact(
    oc: _OpContext,
    observation_id: str,
) -> CachedFrame | None:
    """Fallback frame loader reading a contained, validated screenshot artifact from disk."""
    from local_operator.media import SUPPORTED_IMAGE_MIME_TYPES, sniff_image

    raw_obs = oc.controller.get_cached_observation(observation_id)
    if not isinstance(raw_obs, Mapping):
        return None
    try:
        parsed_obs = Observation.model_validate(raw_obs)
    except ValidationError:
        return None
    if parsed_obs.frame is None or not parsed_obs.frame.artifact_path:
        return None
    artifact = Path(parsed_obs.frame.artifact_path)
    if is_link(artifact):
        return None
    try:
        resolved = artifact.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_file():
        return None

    allowed_roots = _allowed_artifact_roots(oc)
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        return None

    try:
        st = resolved.stat()
        if st.st_size <= 0 or st.st_size > _MAX_CACHED_ARTIFACT_BYTES:
            return None
        with resolved.open("rb") as handle:
            raw_bytes = handle.read(_MAX_CACHED_ARTIFACT_BYTES + 1)
    except OSError:
        return None
    if not raw_bytes or len(raw_bytes) > _MAX_CACHED_ARTIFACT_BYTES:
        return None
    info = sniff_image(raw_bytes)
    if info is None or info.mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
        return None
    return CachedFrame(
        observation_id=parsed_obs.observation_id,
        frame_id=parsed_obs.frame.frame_id,
        image_bytes=raw_bytes,
        mime_type=info.mime_type,
        geometry=parsed_obs.frame.geometry,
        host_model_visible=oc.controller.get_host_model_visible(
            parsed_obs.observation_id,
            parsed_obs.frame.frame_id,
        ),
        app_id=parsed_obs.target.app_id if parsed_obs.target else None,
        window_id=parsed_obs.target.window_id if parsed_obs.target else None,
    )


def _extract_cached_ocr(
    raw_obs: Mapping[str, Any] | None,
) -> tuple[tuple[OcrBlock, ...], float | None, Frame | None]:
    """Parse cached OCR blocks + frame geometry from a remembered observation."""
    if not isinstance(raw_obs, Mapping):
        return (), None, None
    try:
        parsed = Observation.model_validate(raw_obs)
    except ValidationError:
        return (), None, None
    blocks = parsed.ocr_blocks or ()
    frame = parsed.frame
    if frame is None and parsed.frames:
        frame = unwrap_stream_frame(parsed.frames[-1])
    return blocks, parsed.ocr_latency_ms, frame


def _has_ocr_blocks(raw_obs: Mapping[str, Any] | None) -> bool:
    """Return True when a cached observation carries an OCR block list (even if empty)."""
    return isinstance(raw_obs, Mapping) and isinstance(raw_obs.get("ocr_blocks"), (list, tuple))


def _resolve_latest_grounding_cache(
    oc: _OpContext,
    *,
    app_id: str | None,
    window_id: str | None = None,
) -> tuple[CachedFrame | None, dict[str, Any] | None]:
    """Select the newest matching cached observation/frame for omitted ``observation_id``.

    Scans ``_recent_observations`` in reverse chronological order so a newer
    ``mode="ocr"`` observation is never shadowed by an older screenshot, and
    requires strict ``(app_id, window_id)`` matching to avoid cross-window stale
    frame reuse. Falls back to ``get_latest_cached_frame`` only if no matching
    entry exists in ``_recent_observations``.
    """
    recent = getattr(oc.controller, "_recent_observations", None)
    if isinstance(recent, Mapping):
        for obs_id, raw_obs in reversed(list(recent.items())):
            if not isinstance(obs_id, str) or not isinstance(raw_obs, Mapping):
                continue
            if not _obs_matches_target(raw_obs, app_id=app_id, window_id=window_id):
                continue
            frame = oc.controller.get_cached_frame(obs_id)
            has_ocr = _has_ocr_blocks(raw_obs)
            if frame is not None or has_ocr:
                return frame, (dict(raw_obs) if has_ocr else None)

    fallback_frame = oc.controller.get_latest_cached_frame(app_id=app_id, window_id=window_id)
    if fallback_frame is not None:
        maybe_obs = oc.controller.get_cached_observation(fallback_frame.observation_id)
        return fallback_frame, (
            dict(maybe_obs) if (maybe_obs is not None and _has_ocr_blocks(maybe_obs)) else None
        )
    return None, None


async def _op_ground(oc: _OpContext) -> ToolResult:
    """Fast visual grounding (on-device Vision OCR -> Jev 1.14 -> fast vision fallback)."""
    params = oc.params
    target_desc = (params.target_description or "").strip()
    if not target_desc:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='ground' requires a non-empty target_description.",
        )

    threshold = 0.75 if params.min_confidence is None else float(params.min_confidence)
    cached_frame: CachedFrame | None = None
    cached_ocr_obs: dict[str, Any] | None = None
    if params.observation_id:
        cached_frame = oc.controller.get_cached_frame(params.observation_id)
        if cached_frame is None:
            cached_frame = await asyncio.to_thread(
                _load_frame_from_cached_artifact, oc, params.observation_id
            )
        raw_explicit_obs = oc.controller.get_cached_observation(params.observation_id)
        if _has_ocr_blocks(raw_explicit_obs):
            assert isinstance(raw_explicit_obs, Mapping)
            cached_ocr_obs = dict(raw_explicit_obs)
        if cached_frame is None and cached_ocr_obs is None:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "No valid cached screenshot frame found for "
                f"observation_id={params.observation_id!r}.",
            )
    else:
        effective_ground_app = (
            params.app_id
            or (oc.lease.target.app_id if oc.lease is not None else None)
            or (
                oc.worker_record.target.app_id
                if (oc.worker_record is not None and oc.worker_record.target is not None)
                else None
            )
        )
        cached_frame, cached_ocr_obs = _resolve_latest_grounding_cache(
            oc,
            app_id=effective_ground_app,
            window_id=params.window_id,
        )

    grounding: VisualGroundingResult | None = None
    ground_obs_id: str = ""
    ground_frame_id: str = ""
    ground_app_id: str | None = None
    resolved_app: str = ""
    vet_image_bytes: bytes | None = None
    vet_mime_type: str | None = None

    # Validate cached observation/frame policy upfront before running OCR or VLM.
    if cached_frame is not None or cached_ocr_obs is not None:
        if params.app_id is not None and has_forbidden_app_id_chars(params.app_id):
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "app_id must not contain control characters, NUL bytes, "
                "or invisible format characters.",
            )
        if cached_frame is not None:
            cand_obs_id = cached_frame.observation_id
            cand_app_id = cached_frame.app_id
            cand_win_id = cached_frame.window_id
            cached_obs_for_policy = oc.controller.get_cached_observation(cand_obs_id)
        else:
            assert cached_ocr_obs is not None
            cand_obs_id = str(cached_ocr_obs.get("observation_id") or "")
            raw_t = cached_ocr_obs.get("target")
            cand_app_id = (
                raw_t.get("app_id")
                if isinstance(raw_t, Mapping) and isinstance(raw_t.get("app_id"), str)
                else None
            )
            cand_win_id = (
                raw_t.get("window_id")
                if isinstance(raw_t, Mapping) and isinstance(raw_t.get("window_id"), str)
                else None
            )
            cached_obs_for_policy = cached_ocr_obs

        if params.window_id and params.window_id != cand_win_id:
            return _error_result(
                ErrorCode.POLICY_DENIED.value, "Cached frame is outside this window."
            )
        # Enforce policy & anti-spoofing on cached frames/OCR too (fail-closed).
        if (
            params.app_id
            and cand_app_id
            and normalize_app_id(params.app_id) != normalize_app_id(cand_app_id)
        ):
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                f"target app_id {params.app_id!r} does not match cached frame target "
                f"{cand_app_id!r}.",
                details={
                    "app_id": params.app_id,
                    "observation_app_id": cand_app_id,
                },
            )
        resolved_app_candidate = (
            cand_app_id if isinstance(cand_app_id, str) and cand_app_id.strip() else None
        ) or (params.app_id if isinstance(params.app_id, str) and params.app_id.strip() else None)
        if not resolved_app_candidate:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                "op='ground' requires a target app_id on the cached frame or request parameters.",
            )
        obs_window_title = (
            cached_obs_for_policy.get("window_title")
            if isinstance(cached_obs_for_policy, Mapping)
            and isinstance(cached_obs_for_policy.get("window_title"), str)
            else None
        )
        obs_secure_input = (
            bool(cached_obs_for_policy.get("secure_input", False))
            if isinstance(cached_obs_for_policy, Mapping)
            else False
        )
        decision = oc.policy.check_target(
            resolved_app_candidate,
            session_id=oc.session_id,
            allowed_app_ids=oc.effective_allowed_apps,
            window_title=obs_window_title,
            is_secure_input=obs_secure_input,
        )
        if not decision.allowed:
            return _policy_denied_result(decision, session_id=oc.session_id)
        resolved_app = resolved_app_candidate

        # Fast tier: check cached Vision OCR blocks first ($0.00, <400ms).
        ocr_blocks, ocr_latency, ocr_frame = _extract_cached_ocr(cached_ocr_obs)
        ocr_geo = (
            cached_frame.geometry
            if cached_frame is not None
            else (ocr_frame.geometry if ocr_frame is not None else None)
        )
        ocr_fid = (
            cached_frame.frame_id
            if cached_frame is not None
            else (ocr_frame.frame_id if ocr_frame is not None else "")
        )
        if ocr_blocks and ocr_geo is not None and ocr_fid:
            ocr_match = match_ocr_target(
                target_desc,
                ocr_blocks,
                frame_geometry=ocr_geo,
                min_confidence=threshold,
                ocr_latency_ms=ocr_latency,
            )
            if ocr_match is not None and ocr_match.found:
                grounding = ocr_match
                ground_obs_id = cand_obs_id
                ground_frame_id = ocr_fid
                ground_app_id = cand_app_id or resolved_app
                if cached_frame is not None:
                    vet_image_bytes = cached_frame.image_bytes
                    vet_mime_type = cached_frame.mime_type

    if grounding is None and cached_frame is None:
        # Either nothing was cached or an OCR-only observation did not match the
        # target (e.g. an unlabeled icon). Capture one screenshot (with OCR if
        # advertised) when auto_observe=True and no explicit observation_id was pinned.
        if params.observation_id and cached_ocr_obs is not None:
            # Explicit OCR-only observation didn't match; return honest not-found.
            _, ocr_latency, ocr_frame = _extract_cached_ocr(cached_ocr_obs)
            ground_obs_id = str(cached_ocr_obs.get("observation_id") or params.observation_id)
            ground_frame_id = ocr_frame.frame_id if ocr_frame is not None else ""
            ground_app_id = resolved_app
            grounding = VisualGroundingResult(
                found=False,
                present_confidence=0.0,
                vendor="apple_vision",
                model="VNRecognizeTextRequest",
                mode="vision_ocr",
                latency_ms=int(round(ocr_latency)) if ocr_latency is not None else 0,
                cost_usd=0.0,
            )
        elif not params.auto_observe:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "No cached screenshot frame found for op='ground'; pass a valid "
                "observation_id or set auto_observe=True with app_id.",
            )
        else:
            target_app = params.app_id or (
                oc.worker_record.target.app_id
                if (oc.worker_record is not None and oc.worker_record.target is not None)
                else None
            )
            if not target_app:
                return _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    "op='ground' with auto_observe=True requires app_id when no frame is cached.",
                )
            target = Target(app_id=target_app, window_id=params.window_id)
            decision = oc.policy.check_target(
                target,
                session_id=oc.session_id,
                allowed_app_ids=oc.effective_allowed_apps,
            )
            if not decision.allowed:
                return _policy_denied_result(decision, session_id=oc.session_id)

            supports_ocr = host_supports_capability(oc.client, "vision_ocr")
            observe_lease_id = _observe_lease_id_for_target(oc, target)
            observation: Observation = await _observe_with_expired_direct_lease_fallback(
                oc,
                initial_lease_id=observe_lease_id,
                rpc_fn=lambda lid: oc.client.observe(
                    target=target,
                    cursor_intent=_cursor_intent(oc, target),
                    mode="window_screenshot",
                    session_id=oc.session_id,
                    scale=params.scale,
                    include_ocr=True if supports_ocr else None,
                    turn_id=oc.turn_id,
                    worker_id=oc.worker_id,
                    lease_id=lid,
                    cursor_scope=oc.cursor_scope,
                ),
            )
            post_err = _check_returned_observation_policy(
                oc, observation, requested_app_id=target_app
            )
            if post_err is not None:
                return post_err

            _cache_merged_observation(oc.controller, observation)
            if observation.frame is None:
                return _error_result(
                    ErrorCode.ACTION_FAILED.value,
                    "auto_observe did not return a screenshot frame for visual grounding.",
                )
            raw_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, observation.frame)
            if not raw_bytes:
                return _error_result(
                    ErrorCode.ACTION_FAILED.value,
                    "auto_observe returned an empty or invalid screenshot frame.",
                )
            obs_app_id = observation.target.app_id if observation.target is not None else target_app
            obs_win_id = (
                observation.target.window_id if observation.target is not None else params.window_id
            )
            oc.controller.remember_frame(
                observation_id=observation.observation_id,
                frame_id=observation.frame.frame_id,
                image_bytes=raw_bytes,
                mime_type=observation.frame.mime_type or "image/png",
                geometry=observation.frame.geometry,
                app_id=obs_app_id,
                window_id=obs_win_id,
            )
            if oc.worker_record is not None:
                try:
                    await asyncio.to_thread(
                        oc.worker_record.trajectory.save_screenshot_artifact,
                        raw_bytes,
                        mime_type=observation.frame.mime_type or "image/png",
                        observation_id=observation.observation_id,
                        frame_id=observation.frame.frame_id,
                        width=observation.frame.geometry.model_visible.width,
                        height=observation.frame.geometry.model_visible.height,
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("failed to save auto_observe screenshot artifact", exc_info=True)
            cached_frame = oc.controller.get_cached_frame(observation.observation_id)
            assert cached_frame is not None
            resolved_app = cached_frame.app_id or target_app

            # Try on-device Vision OCR FIRST on the single capture; only fall
            # back to remote System 1 / VLM when OCR does not match!
            if observation.ocr_blocks:
                ocr_match = match_ocr_target(
                    target_desc,
                    observation.ocr_blocks,
                    frame_geometry=cached_frame.geometry,
                    min_confidence=threshold,
                    ocr_latency_ms=observation.ocr_latency_ms,
                )
                if ocr_match is not None and ocr_match.found:
                    grounding = ocr_match
                    ground_obs_id = cached_frame.observation_id
                    ground_frame_id = cached_frame.frame_id
                    ground_app_id = cached_frame.app_id or resolved_app
                    vet_image_bytes = cached_frame.image_bytes
                    vet_mime_type = cached_frame.mime_type

    if grounding is None:
        assert cached_frame is not None
        ground_obs_id = cached_frame.observation_id
        ground_frame_id = cached_frame.frame_id
        ground_app_id = cached_frame.app_id or resolved_app
        vet_image_bytes = cached_frame.image_bytes
        vet_mime_type = cached_frame.mime_type
        if oc.lease is not None and oc.lease.mode == "input":
            # Keep the visible cursor alive while remote System-1 / VLM grounding runs.
            oc.controller.send_cursor_heartbeat_nowait(
                lease=oc.lease,
                mode="thinking",
                worker_record=oc.worker_record,
                turn_id=oc.turn_id,
                force=True,
            )
        grounding = await oc.controller.system1_adapter.ground_target(
            cached_frame.image_bytes,
            cached_frame.mime_type,
            target_desc,
            frame_geometry=cached_frame.geometry,
            min_confidence=threshold,
        )

    ground_trace: dict[str, Any] = {
        "observation_id": ground_obs_id,
        "frame_id": ground_frame_id,
        "target_description": target_desc,
        "found": grounding.found,
        "present_confidence": grounding.present_confidence,
        "box_confidence": grounding.box_confidence,
        "normalized_box": (
            grounding.normalized_box.model_dump(mode="json")
            if grounding.normalized_box is not None
            else None
        ),
        "frame_point": list(grounding.frame_point) if grounding.frame_point is not None else None,
        "screen_point": (
            list(grounding.screen_point) if grounding.screen_point is not None else None
        ),
        "vendor": grounding.vendor,
        "model": grounding.model,
        "mode": grounding.mode,
        "latency_ms": grounding.latency_ms,
        "cost_usd": grounding.cost_usd,
    }
    ground_summary = (
        f"ground {target_desc!r} found={grounding.found} "
        f"present={grounding.present_confidence:.2f} "
        f"frame_point={grounding.frame_point} "
        f"screen_point={grounding.screen_point} "
        f"via={grounding.vendor or 'none'}/{grounding.model or 'none'} "
        f"({grounding.latency_ms}ms)"
    )
    if oc.worker_record is not None:
        oc.record_event(
            "system1_ground",
            step_delta=1,
            target_app=resolved_app,
            summary=ground_summary,
            data=ground_trace,
        )
    else:
        oc.controller.direct_trajectory.append(
            "system1_ground",
            step_delta=1,
            latency_ms=grounding.latency_ms,
            target_app_id=resolved_app,
            summary=ground_summary,
            data=ground_trace,
        )

    vet_payload: dict[str, Any] | None = None
    if params.vet_action and params.vet_action.strip():
        vet_res = await oc.controller.system1_adapter.vet_action(
            params.vet_action.strip(),
            screen_context=f"app={resolved_app} target={target_desc}",
            image_bytes=vet_image_bytes,
            mime_type=vet_mime_type or "image/png",
        )
        vet_payload = vet_res.model_dump(mode="json")
        vet_trace = {
            "action_summary": params.vet_action.strip(),
            "safe_confidence": vet_res.safe_confidence,
            "action_kind": vet_res.action_kind,
            "allow_auto": vet_res.allow_auto,
            "vendor": vet_res.vendor,
            "model": vet_res.model,
            "mode": vet_res.mode,
            "latency_ms": vet_res.latency_ms,
            "cost_usd": vet_res.cost_usd,
        }
        vet_summary = (
            f"vet {params.vet_action.strip()!r} kind={vet_res.action_kind} "
            f"safe={vet_res.safe_confidence:.2f} allow_auto={vet_res.allow_auto}"
        )
        if oc.worker_record is not None:
            oc.record_event(
                "system1_vet",
                step_delta=0,
                target_app=resolved_app,
                summary=vet_summary,
                data=vet_trace,
            )
        else:
            oc.controller.direct_trajectory.append(
                "system1_vet",
                step_delta=0,
                latency_ms=vet_res.latency_ms,
                target_app_id=resolved_app,
                summary=vet_summary,
                data=vet_trace,
            )

    details: dict[str, Any] = grounding.model_dump(mode="json")
    details["observation_id"] = ground_obs_id
    details["frame_id"] = ground_frame_id
    details["app_id"] = ground_app_id or resolved_app
    # ClickAction coordinates MUST live in frame-local ``model_visible`` pixel
    # space (never display-offset ``screen_point``) so ``op="act"`` succeeds on
    # secondary right/left displays and cropped window frames.
    click_action: dict[str, Any] | None = None
    if grounding.found and grounding.frame_point is not None:
        click_action = {
            "kind": "click",
            "observation_id": ground_obs_id,
            "frame_id": ground_frame_id,
            "x": grounding.frame_point[0],
            "y": grounding.frame_point[1],
        }
        details["click_action"] = click_action
        details["suggested_click_action"] = dict(click_action)
    if vet_payload is not None:
        details["vet"] = vet_payload

    lines = [
        f"Visual grounding for {target_desc!r} (obs={ground_obs_id}, "
        f"frame={ground_frame_id}): found={grounding.found}, "
        f"present_confidence={grounding.present_confidence:.3f}, "
        f"mode={grounding.mode}, route={grounding.vendor or 'none'}/{grounding.model or 'none'}, "
        f"latency_ms={grounding.latency_ms}"
    ]
    if grounding.found and grounding.frame_point is not None and click_action is not None:
        point_line = (
            f"Resolved point: ({grounding.frame_point[0]}, {grounding.frame_point[1]}) "
            f"(ClickAction ready with observation_id={ground_obs_id!r}, "
            f"frame_id={ground_frame_id!r})"
        )
        if grounding.screen_point is not None and grounding.screen_point != grounding.frame_point:
            point_line += (
                f" [display screen_point=({grounding.screen_point[0]}, "
                f"{grounding.screen_point[1]})]"
            )
        lines.append(point_line)
        lines.append(f"click_action: {json.dumps(click_action, ensure_ascii=False)}")
    elif grounding.error:
        lines.append(f"Reason: {grounding.error}")
    else:
        lines.append(
            f"Target not grounded (threshold={threshold:.2f}); no click coordinates emitted."
        )
    if vet_payload is not None:
        lines.append(
            f"Action vet: kind={vet_payload['action_kind']}, "
            f"safe_confidence={vet_payload['safe_confidence']:.3f}, "
            f"allow_auto={vet_payload['allow_auto']}"
        )

    return _ok_result(content=[TextContent(text="\n".join(lines))], details=details)


def _background_safe(action: ComputerAction) -> bool:
    # Positive list: future input types and AX operations must opt in deliberately.
    return action.kind in ("wait", "wait_until") or (
        isinstance(action, AxAction) and action.ax_op in ("press", "set_value")
    )


def _check_background_observation(
    oc: _OpContext, cached: Mapping[str, Any] | None
) -> ToolResult | None:
    if not oc.background:
        return None
    target = cached.get("target") if cached else None
    if not isinstance(target, Mapping) or target.get("window_id") != oc.params.window_id:
        return _error_result(
            ErrorCode.STALE_OBSERVATION.value,
            "Observe the leased window before background actions.",
        )
    return None


async def _op_act(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not isinstance(params.action, dict):
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='act' requires an action object.",
        )
    normalized_action = _normalize_action_input(params.action, oc)
    try:
        parsed_action = validate_action(normalized_action)
    except ValidationError as exc:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            _format_action_validation_error(normalized_action, exc),
        )

    if params.lease_mode == "stream" or (oc.lease is not None and oc.lease.mode == "stream"):
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            "mode='stream' leases are strictly read-only; acquire mode='input' to act.",
        )
    if oc.background and not _background_safe(parsed_action):
        return _error_result(ErrorCode.POLICY_DENIED.value, "Unsafe background action.")
    cached_obs = (
        oc.controller.get_cached_observation(parsed_action.observation_id)
        if parsed_action.observation_id
        else None
    )
    if refusal := _check_background_observation(oc, cached_obs):
        return refusal
    parsed_obs: Observation | None = None
    if cached_obs is not None:
        parsed_obs = Observation.model_validate(cached_obs)
        try:
            validate_action_for_observation(parsed_action, parsed_obs)
        except ValueError as exc:
            return _error_result(ErrorCode.OUT_OF_BOUNDS.value, str(exc))

    rpc_target, policy_err = _check_policy_for_action(
        oc.policy,
        session_id=oc.session_id,
        target_app_id=params.app_id,
        target_window_id=params.window_id,
        allowed_app_ids=oc.effective_allowed_apps,
        action=parsed_action,
        cached_obs=cached_obs,
    )
    if policy_err is not None or rpc_target is None:
        return policy_err or _error_result(ErrorCode.POLICY_DENIED.value, "policy denied")

    guard_refusal = await _guardrail_check_single_action(
        action_dict=parsed_action.model_dump(mode="json", exclude_none=True),
        target_app_id=rpc_target.app_id,
        context=oc.active_ctx,
        action_index=None,
    )
    if guard_refusal is not None:
        return _error_result(ErrorCode.POLICY_DENIED.value, guard_refusal)

    effective_settle = params.settle
    if "settle" not in params.model_fields_set and parsed_action.kind in (
        "hover",
        "mouse_down",
        "mouse_up",
    ):
        # Never stall waiting for an AX tree change on hover or mouse press/release
        # unless the caller explicitly requested change/idle settle.
        effective_settle = "none"

    long_ms = _long_step_duration_ms([parsed_action])
    if long_ms >= 2_000 and oc.lease is not None and oc.lease.mode == "input":
        oc.controller.send_cursor_heartbeat_nowait(
            lease=oc.lease,
            mode="thinking",
            worker_record=oc.worker_record,
            turn_id=oc.turn_id,
            ttl_ms=min(60_000, max(15_000, long_ms + 5_000)),
            force=True,
        )

    try:
        dispatch_action = _remap_action_for_dispatch(oc.controller, parsed_action, parsed_obs)
    except ValueError as exc:
        return _error_result(ErrorCode.OUT_OF_BOUNDS.value, str(exc))

    if result := await _direct_navigation(oc, rpc_target, [parsed_action], parsed_obs):
        return result
    cursor_intent = _cursor_intent(oc, rpc_target, [parsed_action], cached_obs)
    rpc_timeout_s = compute_actions_rpc_timeout_s(
        [parsed_action], base_timeout_s=DEFAULT_CALL_TIMEOUT_S
    )
    receipt, lease_err = await _call_with_direct_input_lease_retry(
        oc,
        rpc_target,
        lambda: oc.client.act(
            action=dispatch_action,
            cursor_intent=cursor_intent,
            target=rpc_target,
            settle=effective_settle,
            return_diff=params.return_diff,
            return_screenshot=params.return_screenshot,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=oc.effective_lease_id,
            cursor_scope=oc.cursor_scope,
            timeout_s=rpc_timeout_s,
        ),
    )
    if lease_err is not None:
        return lease_err
    assert receipt is not None
    if oc.lease is not None and oc.lease.mode == "input":
        oc.controller.note_cursor_activity(oc.lease.lease_id)
    receipt_dump = _strip_frame_b64(receipt.model_dump(mode="json"))
    detail_suffix = (
        f": {json.dumps(receipt.details, ensure_ascii=False)}" if receipt.details else ""
    )
    text_parts = [
        f"Action {receipt.action_kind} "
        f"{'succeeded' if receipt.ok else 'failed'} "
        f"in {receipt.elapsed_ms:.1f}ms{detail_suffix}"
    ]

    post_error = None
    extra_blocks: list[Content] = []
    if params.return_diff and receipt.ok:
        diff_text, post_clean, post_error = await _resolve_post_diff(
            oc,
            inline_obs=receipt.post_observation,
            cursor_intent=cursor_intent,
            rpc_target=rpc_target,
            base_observation_id=parsed_action.observation_id,
        )
        if diff_text:
            text_parts.append(diff_text)
        receipt_dump["post_observation"] = post_clean
    if params.return_screenshot and receipt.ok and post_error is None:
        (
            shot_text,
            img_block,
            shot_clean,
            shot_obs_id,
            shot_frame_id,
            shot_unchanged,
            shot_err,
        ) = await _resolve_post_screenshot(
            oc,
            inline_obs=receipt.post_observation,
            inline_frame=receipt.screenshot,
            inline_obs_id=receipt.new_observation_id,
            inline_frame_id=receipt.frame_id,
            companion_unchanged=bool(receipt.screenshot_unchanged),
            rpc_target=rpc_target,
            cursor_intent=cursor_intent,
            base_observation_id=parsed_action.observation_id,
        )
        if shot_err is not None:
            post_error = shot_err
        if shot_text:
            text_parts.append(shot_text)
        if img_block is not None:
            extra_blocks.append(img_block)
        if shot_obs_id:
            receipt_dump["new_observation_id"] = shot_obs_id
            receipt_dump["post_observation_id"] = shot_obs_id
        if shot_frame_id:
            receipt_dump["frame_id"] = shot_frame_id
        if shot_unchanged:
            receipt_dump["screenshot_unchanged"] = True
        elif receipt_dump.get("screenshot_unchanged"):
            receipt_dump["screenshot_unchanged"] = False
        if shot_clean is not None and not params.return_diff:
            receipt_dump["post_observation"] = shot_clean
        if shot_clean is not None and isinstance(shot_clean.get("frame"), Mapping):
            receipt_dump["screenshot"] = dict(shot_clean["frame"])

    oc.record_event(
        "act",
        step_delta=1,
        target_app=rpc_target.app_id,
        summary=f"act {parsed_action.kind} ok={receipt.ok} ({receipt.elapsed_ms:.1f}ms)",
        data={
            "action": parsed_action.model_dump(mode="json", exclude_none=True),
            "receipt": receipt_dump,
        },
    )
    return _mutation_result(
        oc,
        text_parts,
        receipt_dump,
        post_error,
        is_error=not receipt.ok,
        extra_blocks=extra_blocks,
    )


async def _op_batch(oc: _OpContext, *, planned: bool = False) -> ToolResult:
    params = oc.params
    if not params.actions:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='batch' requires a non-empty actions list.",
        )
    if len(params.actions) > MAX_BATCH_SIZE:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            f"op='batch' exceeds maximum of {MAX_BATCH_SIZE} actions.",
        )

    if params.lease_mode == "stream" or (oc.lease is not None and oc.lease.mode == "stream"):
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            "mode='stream' leases are strictly read-only; acquire mode='input' to batch act.",
        )
    parsed_actions: list[ComputerAction] = []
    batch_obs_id: str | None = None
    for idx, raw_act in enumerate(params.actions):
        normalized_act = _normalize_action_input(raw_act, oc)
        try:
            parsed = validate_action(normalized_act)
        except ValidationError as exc:
            err_msg = _format_action_validation_error(normalized_act, exc)
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"batch action[{idx}] invalid: {err_msg}",
                details={
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(params.actions),
                },
            )
        if oc.background and not _background_safe(parsed):
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                f"Unsafe background action[{idx}]; nothing ran.",
                details={"failed_index": idx, "completed": 0, "remaining": len(params.actions)},
            )
        if parsed.observation_id is not None:
            if batch_obs_id is None:
                batch_obs_id = parsed.observation_id
            elif parsed.observation_id != batch_obs_id:
                return _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    f"batch action[{idx}] binds to observation_id "
                    f"{parsed.observation_id!r}, expected {batch_obs_id!r}: "
                    "batch actions must share one observation_id.",
                    details={
                        "failed_index": idx,
                        "completed": 0,
                        "remaining": len(params.actions),
                    },
                )
        parsed_actions.append(parsed)

    cached_obs = oc.controller.get_cached_observation(batch_obs_id or "")
    if refusal := _check_background_observation(oc, cached_obs):
        return refusal
    parsed_obs = Observation.model_validate(cached_obs) if cached_obs is not None else None
    rpc_target: Target | None = None

    # Validate AND authorize EVERY concrete action BEFORE dispatching ANY!
    for idx, action_item in enumerate(parsed_actions):
        if parsed_obs is not None:
            try:
                validate_action_for_observation(action_item, parsed_obs)
            except ValueError as exc:
                return _error_result(
                    ErrorCode.OUT_OF_BOUNDS.value,
                    f"batch action[{idx}] invalid for observation: {exc}",
                    details={
                        "failed_index": idx,
                        "completed": 0,
                        "remaining": len(parsed_actions),
                    },
                )
        action_target, policy_err = _check_policy_for_action(
            oc.policy,
            session_id=oc.session_id,
            target_app_id=params.app_id,
            target_window_id=params.window_id,
            allowed_app_ids=oc.effective_allowed_apps,
            action=action_item,
            cached_obs=cached_obs,
        )
        if policy_err is not None or action_target is None:
            err_details = dict(policy_err.details or {}) if policy_err is not None else {}
            handoff = err_details.pop("permission_handoff", None)
            return _error_result(
                str(err_details.get("code", ErrorCode.POLICY_DENIED.value)),
                f"batch blocked at action[{idx}]: {err_details.get('message', '')}",
                details={
                    **err_details,
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(parsed_actions),
                },
                permission_handoff=handoff if isinstance(handoff, dict) else None,
            )
        rpc_target = action_target

        guard_refusal = await _guardrail_check_single_action(
            action_dict=action_item.model_dump(mode="json", exclude_none=True),
            target_app_id=action_target.app_id,
            context=oc.active_ctx,
            action_index=idx,
        )
        if guard_refusal is not None:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                guard_refusal,
                details={
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(parsed_actions),
                    "guardrail_blocked": True,
                },
            )

    assert rpc_target is not None
    dispatch_actions: list[ComputerAction] = []
    for idx, action_item in enumerate(parsed_actions):
        try:
            dispatch_actions.append(
                _remap_action_for_dispatch(oc.controller, action_item, parsed_obs)
            )
        except ValueError as exc:
            return _error_result(
                ErrorCode.OUT_OF_BOUNDS.value,
                f"batch action[{idx}] invalid for observation: {exc}",
                details={
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(parsed_actions),
                },
            )
    if not planned:
        if result := await _direct_navigation(oc, rpc_target, parsed_actions, parsed_obs):
            return result
    long_ms = _long_step_duration_ms(parsed_actions)
    if long_ms >= 2_000 and oc.lease is not None and oc.lease.mode == "input":
        oc.controller.send_cursor_heartbeat_nowait(
            lease=oc.lease,
            mode="thinking",
            worker_record=oc.worker_record,
            turn_id=oc.turn_id,
            ttl_ms=min(60_000, max(15_000, long_ms + 5_000)),
            force=True,
        )
    cursor_intent = _cursor_intent(oc, rpc_target, parsed_actions, cached_obs)
    batch_target = rpc_target
    rpc_timeout_s = compute_actions_rpc_timeout_s(
        parsed_actions, base_timeout_s=DEFAULT_BATCH_TIMEOUT_S
    )
    result, lease_err = await _call_with_direct_input_lease_retry(
        oc,
        batch_target,
        lambda: oc.client.batch(
            actions=dispatch_actions,
            cursor_intent=cursor_intent,
            target=batch_target,
            settle=params.settle,
            return_diff=params.return_diff,
            return_screenshot=params.return_screenshot,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=oc.effective_lease_id,
            cursor_scope=oc.cursor_scope,
            timeout_s=rpc_timeout_s,
        ),
    )
    if lease_err is not None:
        return lease_err
    assert result is not None
    if oc.lease is not None and oc.lease.mode == "input":
        oc.controller.note_cursor_activity(oc.lease.lease_id)
    completed = int(result.get("completed", len(parsed_actions)))
    text_parts = [f"Batch completed {completed}/{len(parsed_actions)} action(s)."]

    raw_post = result.get("post_observation")
    inline_post: Observation | None = None
    if isinstance(raw_post, Mapping):
        try:
            inline_post = Observation.model_validate(raw_post)
        except ValidationError:
            inline_post = None
    raw_shot = result.get("screenshot")
    inline_shot: Frame | None = None
    if isinstance(raw_shot, Mapping):
        try:
            inline_shot = Frame.model_validate(raw_shot)
        except ValidationError:
            inline_shot = None

    result = _strip_frame_b64(result)
    post_error = None
    extra_blocks: list[Content] = []
    if params.return_diff and result.get("failed_index") is None and batch_obs_id:
        diff_text, post_clean, post_error = await _resolve_post_diff(
            oc,
            inline_obs=inline_post,
            cursor_intent=cursor_intent,
            rpc_target=rpc_target,
            base_observation_id=batch_obs_id,
        )
        if diff_text:
            text_parts.append(diff_text)
        result = {**result, "post_observation": post_clean}
    if params.return_screenshot and result.get("failed_index") is None and post_error is None:
        raw_obs_id = result.get("observation_id")
        raw_frame_id = result.get("frame_id")
        (
            shot_text,
            img_block,
            shot_clean,
            shot_obs_id,
            shot_frame_id,
            shot_unchanged,
            shot_err,
        ) = await _resolve_post_screenshot(
            oc,
            inline_obs=inline_post,
            inline_frame=inline_shot,
            inline_obs_id=raw_obs_id if isinstance(raw_obs_id, str) else None,
            inline_frame_id=raw_frame_id if isinstance(raw_frame_id, str) else None,
            companion_unchanged=bool(result.get("screenshot_unchanged", False)),
            rpc_target=rpc_target,
            cursor_intent=cursor_intent,
            base_observation_id=batch_obs_id,
        )
        if shot_err is not None:
            post_error = shot_err
        if shot_text:
            text_parts.append(shot_text)
        if img_block is not None:
            extra_blocks.append(img_block)
        updates: dict[str, Any] = {}
        if shot_obs_id:
            updates["observation_id"] = shot_obs_id
            updates["post_observation_id"] = shot_obs_id
        if shot_frame_id:
            updates["frame_id"] = shot_frame_id
        if shot_unchanged:
            updates["screenshot_unchanged"] = True
        elif result.get("screenshot_unchanged"):
            updates["screenshot_unchanged"] = False
        if shot_clean is not None and not params.return_diff:
            updates["post_observation"] = shot_clean
        if shot_clean is not None and isinstance(shot_clean.get("frame"), Mapping):
            updates["screenshot"] = dict(shot_clean["frame"])
        if updates:
            result = {**result, **updates}

    oc.record_event(
        "batch",
        step_delta=1,
        target_app=rpc_target.app_id,
        summary=f"batch completed {completed}/{len(parsed_actions)} actions",
        data={
            "actions": [a.model_dump(mode="json", exclude_none=True) for a in parsed_actions],
            "completed": completed,
            "failed_index": result.get("failed_index"),
            "remaining": result.get("remaining", 0),
        },
    )
    return _mutation_result(oc, text_parts, result, post_error, extra_blocks=extra_blocks)


#: Default/hard cap on ``command`` model decision rounds in ONE tool call.
#: 8 covers a typical 6-8 action goal (open, search, pick, confirm) in ONE call.
COMMAND_DEFAULT_MAX_STEPS = 8
COMMAND_MAX_STEPS_HARD_CAP = 12
#: Wall-clock budget for one ``command`` call (observe + plan + act per step).
COMMAND_WALL_TIME_BUDGET_S = 40.0
#: Minimum budget left to start another model round; below it the loop stops
#: cleanly with ``stop_reason="time_budget"`` instead of paying for a call
#: that cannot finish inside the budget.
COMMAND_MIN_PLAN_BUDGET_S = 1.5
#: Vision-call timeout ceiling; the remaining wall budget can shorten it.
COMMAND_PLAN_TIMEOUT_S = 8.0
#: Long-edge cap for command screenshots: the fast vision model only needs
#: enough resolution to find targets, so cap tighter than the main model's bound.
COMMAND_SHOT_MAX_EDGE = 1280


def _bound_command_frame(
    observation: Observation,
    raw_bytes: bytes,
    mime_type: str,
) -> tuple[Observation, bytes, str] | None:
    """Bound an explicitly-scaled command screenshot to the vision edge cap.

    When the caller passed an explicit ``scale`` the companion honoured it (no
    ``max_edge`` was sent, since max_edge takes precedence over scale), so the
    returned frame can exceed what the planner should see. Downscale it
    client-side to ``min(COMMAND_SHOT_MAX_EDGE, model_max_edge)`` (never
    upscaling) and sync ``model_visible`` so fractional targets stay relative to
    the same captured span. Returns ``None`` when the frame cannot be decoded.
    """
    from local_operator.imaging import bound_image_for_model
    from local_operator.media import sniff_image

    frame = observation.frame
    if frame is None:
        return None
    cap = min(COMMAND_SHOT_MAX_EDGE, _model_max_edge())
    info = sniff_image(raw_bytes)
    if info is None or info.width is None or info.height is None or info.width <= 0:
        return None
    if max(info.width, info.height) <= cap:
        return observation, raw_bytes, mime_type
    try:
        payload, wire_mime, _summary = bound_image_for_model(raw_bytes, info, max_edge=cap)
    except ValueError:
        return None
    out_info = sniff_image(payload)
    if out_info is None or out_info.width is None or out_info.height is None:
        return None
    geometry = frame.geometry
    if (
        out_info.width != geometry.model_visible.width
        or out_info.height != geometry.model_visible.height
    ):
        geometry = geometry.model_copy(
            update={"model_visible": CoordinateSpace(width=out_info.width, height=out_info.height)}
        )
    frame = frame.model_copy(update={"geometry": geometry, "mime_type": wire_mime})
    observation = observation.model_copy(update={"frame": frame})
    return observation, payload, wire_mime


async def _command_capture_screenshot(
    oc: _OpContext, target: Target, *, crop: Rect | None = None, include_ocr: bool = False
) -> tuple[Observation, bytes, str] | ToolResult:
    """One cheap ``window_screenshot`` observe for a ``command`` step."""
    params = oc.params
    explicit_scale = params.scale is not None and params.max_edge is None
    shot_max_edge: int | None
    if explicit_scale:
        # The companion gives max_edge precedence over scale: omit the default
        # cap so an explicit scale is honoured, then bound client-side below.
        shot_max_edge = None
    else:
        shot_max_edge = min(params.max_edge or _model_max_edge(), COMMAND_SHOT_MAX_EDGE)
    observe_lease_id = _observe_lease_id_for_target(oc, target)
    observation: Observation = await _observe_with_expired_direct_lease_fallback(
        oc,
        initial_lease_id=observe_lease_id,
        rpc_fn=lambda lid: oc.client.observe(
            target=target,
            cursor_intent=_cursor_intent(oc, target),
            mode="window_screenshot",
            session_id=oc.session_id,
            format="jpeg",
            jpeg_quality=params.jpeg_quality,
            scale=params.scale,
            crop=crop,
            max_edge=shot_max_edge,
            include_ocr=True if include_ocr else None,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=lid,
            cursor_scope=oc.cursor_scope,
        ),
    )
    post_err = _check_returned_observation_policy(oc, observation, requested_app_id=target.app_id)
    if post_err is not None:
        return post_err
    frame = observation.frame
    if frame is None:
        return _error_result(
            ErrorCode.ACTION_FAILED.value, "command screenshot observe returned no frame."
        )
    raw_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, frame)
    if not raw_bytes:
        return _error_result(
            ErrorCode.ACTION_FAILED.value, "command screenshot frame was empty or invalid."
        )
    mime_type = frame.mime_type or "image/jpeg"
    if explicit_scale:
        bounded = await asyncio.to_thread(_bound_command_frame, observation, raw_bytes, mime_type)
        if bounded is None:
            return _error_result(
                ErrorCode.ACTION_FAILED.value,
                "command screenshot frame could not be decoded after an explicit scale.",
            )
        observation, raw_bytes, mime_type = bounded
        frame = observation.frame
        if frame is None:  # pragma: no cover - _bound_command_frame keeps the frame
            return _error_result(
                ErrorCode.ACTION_FAILED.value, "command screenshot lost its frame after scaling."
            )
    _cache_merged_observation(oc.controller, observation)
    oc.controller.remember_frame(
        observation_id=observation.observation_id,
        frame_id=frame.frame_id,
        image_bytes=raw_bytes,
        mime_type=mime_type,
        geometry=frame.geometry,
        app_id=observation.target.app_id if observation.target is not None else target.app_id,
        window_id=(
            observation.target.window_id if observation.target is not None else target.window_id
        ),
    )
    return observation, raw_bytes, mime_type


#: Line budget for the one-shot AX structure snapshot a ``command`` keeps fresh.
COMMAND_AX_LINE_BUDGET = 400


def _command_zoom_crop(
    *,
    current_crop: Rect | None,
    window_span: tuple[float, float, float, float],
    zoom: Mapping[str, Any],
) -> Rect | None:
    """Resolve one planner ``zoom`` action to a window-relative logical crop.

    ``zoom`` carries fractions of the *current* screenshot; ``current_crop`` is
    the window-relative logical rect that screenshot covers (``None`` = whole
    window). Returns the new window-relative crop (``None`` = back to the full
    window: an explicit ``reset`` or a region that covers the whole view).
    Enforces the minimum crop side and keeps the crop strictly inside the window.
    """
    _, _, win_w, win_h = window_span
    if zoom.get("reset") is True:
        return None
    current = (
        current_crop
        if current_crop is not None
        else Rect(x=0.0, y=0.0, width=float(win_w), height=float(win_h))
    )
    x = float(zoom["x"])
    y = float(zoom["y"])
    width = float(zoom["width"])
    height = float(zoom["height"])
    new_x = current.x + x * current.width
    new_y = current.y + y * current.height
    new_w = width * current.width
    new_h = height * current.height
    min_w = min(COMMAND_ZOOM_MIN_CROP_PT, float(win_w))
    min_h = min(COMMAND_ZOOM_MIN_CROP_PT, float(win_h))
    if new_w < min_w:
        new_x -= (min_w - new_w) / 2.0
        new_w = min_w
    if new_h < min_h:
        new_y -= (min_h - new_h) / 2.0
        new_h = min_h
    new_w = min(new_w, float(win_w))
    new_h = min(new_h, float(win_h))
    new_x = min(max(new_x, 0.0), float(win_w) - new_w)
    new_y = min(max(new_y, 0.0), float(win_h) - new_h)
    if (
        new_w >= float(win_w) - 1e-9
        and new_h >= float(win_h) - 1e-9
        and new_x <= 1e-9
        and new_y <= 1e-9
    ):
        return None
    return Rect(x=new_x, y=new_y, width=new_w, height=new_h)


#: Consecutive failed AX snapshots before ``command`` stops trying for good.
COMMAND_AX_MAX_FETCH_FAILURES = 2


def _command_frame_digest(frame: Frame | None, image_bytes: bytes) -> str:
    """Exact identity (sha256) of the screenshot a command step was planned against.

    ``changed`` is pixel-exact screenshot identity, not semantic change: a
    frame that differs by a single byte (blinking caret, clock, spinner, an
    animating UI or a composited pointer) counts as changed.  Animating
    screens therefore report ``changed: true`` on every step and the no-op
    escalation simply never triggers — the loop degrades to the plain
    vision-only behaviour rather than guessing at "real" change.
    """
    if frame is not None and frame.sha256:
        return str(frame.sha256)
    return hashlib.sha256(image_bytes).hexdigest()


async def _command_capture_ax(
    oc: _OpContext, target: Target, *, title_only: bool = False
) -> Observation | None:
    """Best-effort AX structure snapshot of the target window for ``command``.

    Structure only refines targeting (the element directory and point snapping),
    so any failure degrades to the vision-only loop instead of failing the
    command. Keep the window identity and title for independent verification
    of named destinations, even when the app exposes no controls.
    """
    observe_lease_id = _observe_lease_id_for_target(oc, target)
    try:
        observation: Observation = await _observe_with_expired_direct_lease_fallback(
            oc,
            initial_lease_id=observe_lease_id,
            rpc_fn=lambda lid: oc.client.observe(
                target=target,
                cursor_intent=_cursor_intent(oc, target),
                mode="ax",
                session_id=oc.session_id,
                max_depth=1 if title_only else None,
                line_budget=1 if title_only else COMMAND_AX_LINE_BUDGET,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
                lease_id=lid,
                cursor_scope=oc.cursor_scope,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - optional structural refinement
        logger.debug("command AX snapshot skipped: %s", exc)
        return None
    if (
        _check_returned_observation_policy(oc, observation, requested_app_id=target.app_id)
        is not None
    ):
        return None
    _cache_merged_observation(oc.controller, observation)
    return observation


def _window_ref(observation: Observation) -> str | None:
    if observation.tree and observation.tree.nodes:
        root = observation.tree.nodes[0]
        if root.role == "AXWindow" and root.parent is None:
            return root.ref
    return None


def _titled_window(obs: Observation) -> bool:
    return bool(
        _window_ref(obs)
        and obs.tree
        and obs.tree.kind == "full"
        and obs.window_title
        and obs.tree.nodes[0].name == obs.window_title
    )


async def _anchor_navigation_window(oc: _OpContext, obs: Observation) -> None:
    """Only a titled, unpinned AX window can need a ref-transition witness."""
    turn = oc.navigation
    if not turn or not obs.target or obs.target.window_id or not _titled_window(obs):
        return
    oc.navigation_title = obs.window_title
    if turn.focused_window is None:
        identity = await _focused_window_identity(oc, obs.target, obs.window_title)
        if identity is None or turn.focused_window not in (None, identity):
            raise TargetingError("The active window could not be uniquely identified.")
        turn.focused_window = identity


def _fresh_destination_observation(
    previous: Sequence[Observation],
    current: Observation,
    *,
    require_root: bool = False,
    verified_retitle: bool = False,
) -> bool:
    """Reject stale or replayed evidence, including the latest preflight."""
    # An unpinned target identifies the app, not its window. Keep the same
    # AXWindow through the postcondition, even across intervening OCR frames.
    if current.target and not current.target.window_id and current.mode == "ax":
        windows = [s for s in previous if s.mode == "ax" or s.tree]
        roots = {_window_ref(s) for s in windows}
        if require_root or any(roots):
            root = _window_ref(current)
            if not root or None in roots or len(roots) != 1:
                return False
            # AXControl equality includes the title. Only bridge the exact
            # title transition after activation, never a changed preflight.
            if root not in roots and not (
                verified_retitle
                and _titled_window(current)
                and all(
                    _titled_window(s) and s.window_title != current.window_title for s in windows
                )
            ):
                return False
    return (
        current.target is not None
        and current.target == previous[0].target
        and not current.secure_input
        and all(
            current.observation_id != old.observation_id and current.captured_at > old.captured_at
            for old in previous
        )
    )


async def _command_control_ocr(
    oc: _OpContext, target: Target, evidence: list[Observation], digest: str, crop: Rect | None
) -> Observation | ToolResult:
    """One unchanged screenshot for all labels in this decision."""
    observed = evidence[0]
    if not host_supports_capability(oc.client, "vision_ocr"):
        raise TargetingError("No matching control or text recognition is available.")
    shot = await _command_capture_screenshot(oc, target, crop=crop, include_ocr=True)
    if isinstance(shot, ToolResult):
        return shot
    binding, raw, _ = shot
    if (
        binding.frame is None
        or observed.frame is None
        or not _fresh_destination_observation(evidence, binding)
        or binding.frame.geometry != observed.frame.geometry
        or binding.window_title != observed.window_title
        or _command_frame_digest(binding.frame, raw) != digest
    ):
        raise TargetingError("The destination window changed during planning.")
    evidence.append(binding)
    return binding


async def _command_ground_destination(
    oc: _OpContext,
    target: Target,
    *,
    destination: Destination,
    action: Mapping[str, Any],
    evidence: list[Observation],
    tree: Tree | None,
    digest: str,
    crop: Rect | None,
) -> tuple[dict[str, Any], dict[str, Any], Observation] | ToolResult:
    """Recheck the row after model latency. Only unmatched clicks pay for OCR."""
    observed = evidence[0]
    frame = observed.frame
    if (
        frame is None
        or observed.target is None
        or (target.window_id is not None and observed.target.window_id != target.window_id)
    ):
        raise TargetingError("The destination requires a window capture.")
    ax = destination_ax_target(tree, destination.name)
    projected = dict(action)
    binding = observed
    if ax is not None:
        # An AX ref belongs to one observation. Re-match the exact name and
        # bounds, never carry the ref into a different snapshot by itself.
        if "ref" in action and action["ref"] != ax.ref:
            raise TargetingError("The planned control does not match the requested destination.")
        fresh = await _command_capture_ax(oc, target)
        if (
            fresh is None
            or not _fresh_destination_observation(evidence, fresh)
            or (observed.window_title and fresh.window_title != observed.window_title)
        ):
            raise TargetingError("The destination window could not be revalidated.")
        evidence.append(fresh)
        tree = fresh.tree
        current = destination_ax_target(tree, destination.name)
        if current is None or (current.bounds, current.role) != (ax.bounds, ax.role):
            raise TargetingError("The matching control changed during planning.")
        ax = current
        if "ref" in action:
            projected["ref"] = ax.ref
    else:
        if "ref" in action:
            raise TargetingError("The requested accessibility control is not available.")
        shot = await _command_control_ocr(oc, target, evidence, digest, crop)
        if isinstance(shot, ToolResult):
            return shot
        binding = shot
        assert binding.frame
        projected.update(observation_id=binding.observation_id, frame_id=binding.frame.frame_id)
    grounded = destination_click(
        projected,
        destination,
        frame.geometry,
        tree,
        ax,
        binding.ocr_blocks or (),
        title=next((s.window_title for s in evidence if s.window_title), None),
    )
    # A recognized label is already precise. Never re-snap it to the edge
    # of a nearby control, or escalate it to an unrelated AX press.
    resolved, record = resolve_click_target(
        grounded,
        tree=tree if ax else None,
        geometry=frame.geometry,
        normalized_points=host_supports_capability(oc.client, NORMALIZED_POINTS_CAPABILITY),
    )
    assert record is not None
    record["index"] = 0
    record["source"] = "destination_ax" if ax else "destination_ocr"
    if "x" in action and "y" in action:
        record["planned_frame_point"] = [action["x"], action["y"]]
    return resolved, record, binding


async def _command_prepare_picker(
    oc: _OpContext,
    target: Target,
    evidence: list[Observation],
    destination: Destination,
    title: str,
    completed: list[str],
    digest: str | None,
    crop: Rect | None,
    *,
    allow_shortcut: bool = True,
) -> dict[str, Any] | ToolResult:
    """Resolve a keyboard proposal to one observation-bound row selection.

    Keep the usual batch gates, interruption checks and lease for each phase.
    No typing, submission, guessed point or additional model call is needed.
    The caller executes the final selection and verifies the resulting title.
    """

    async def refresh() -> Tree:
        obs = await _command_capture_ax(oc, target)
        if (
            not obs
            or not obs.tree
            or not obs.tree.nodes
            or obs.tree.kind != "full"
            or obs.window_title != title
            or not _fresh_destination_observation(evidence, obs, require_root=True)
        ):
            raise TargetingError("The picker window could not be revalidated.")
        evidence.append(obs)
        return obs.tree

    async def dispatch(**action: Any) -> ToolResult | None:
        if refusal := _command_interrupt_refusal(oc):
            return refusal
        action["observation_id"] = evidence[-1].observation_id
        result = await _command_execute_step(oc, [action])
        if oc.worker_record is None and oc.params.lease_id is None:
            oc.lease = oc.controller.direct_lease
        if result.is_error:
            return result
        completed.append(action["kind"])
        return None

    # Direct calls have no intervening vision round. Their first live AX
    # snapshot and one native OCR frame are the evidence (not the display
    # frame accompanying a previous action, even if it claims window mode).
    before = await refresh() if digest is not None else evidence[-1].tree
    if not before or before.kind != "full":
        raise TargetingError("The active window has no current accessibility snapshot.")
    # Repeated AX snapshots can agree on stale bounds while a list scrolls.
    # Prefer a live visual row over coordinates inferred from an AX ref.
    if (before.truncated or oc.navigation or not allow_shortcut) and host_supports_capability(
        oc.client, "vision_ocr"
    ):
        if digest is not None:
            proof = await _command_control_ocr(oc, target, evidence, digest, crop)
            if isinstance(proof, ToolResult):
                return proof
        else:
            shot = await _command_capture_screenshot(oc, target, include_ocr=True)
            if isinstance(shot, ToolResult):
                return shot
            proof = shot[0]
            if proof.window_title != title or not _fresh_destination_observation(evidence, proof):
                raise TargetingError("The requested window changed before selection.")
            evidence.append(proof)
        if point := picker_ocr_row(destination, title, proof.ocr_blocks or ()):
            if refusal := _command_interrupt_refusal(oc):
                return refusal
            assert proof.frame
            return destination_click(
                {
                    "kind": "click",
                    **point,
                    "observation_id": proof.observation_id,
                    "frame_id": proof.frame.frame_id,
                },
                destination,
                proof.frame.geometry,
                before,
                None,
                proof.ocr_blocks or (),
                title=title,
            )
        # Do not bind a ref from before OCR to the screenshot observation.
        before = await refresh()
    ref = picker_row(before, destination, title)
    if not ref:
        if not allow_shortcut or (destination.from_row and oc.navigation is None):
            raise TargetingError("No exact row in the visible list. Reveal it before selecting.")
        if not picker_may_open(before, destination, title):
            raise TargetingError("The current focus does not support opening a picker.")
        if oc.navigation is not None:
            if oc.navigation.picker_started:
                raise TargetingError("A picker shortcut already ran; do not toggle it again.")
            oc.navigation.picker_started = True
        if error := await dispatch(kind="key", keys=["meta", "k"]):
            return error
        panel = await refresh()
        field = None if panel == before else picker_field(panel, before)
        if field is None:
            await asyncio.sleep(0.12)
            field = picker_field(await refresh(), before)
        if field is None or field.value:
            raise TargetingError("An empty picker field was not confirmed.")
        if error := await dispatch(
            kind="ax_action", ref=field.ref, ax_op="set_value", value=destination.name
        ):
            return error
        # Allow asynchronous results one short retry, without replaying input.
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(0.12)
            tree = await refresh()
            current = picker_field(tree, before)
            if current is None:
                continue
            if (
                (current.parent, current.role) != (field.parent, field.role)
                or (
                    current.ref != field.ref
                    and (current.bounds != field.bounds or current.name != field.name)
                )
                or current.value != destination.name
            ):
                raise TargetingError("The picker did not confirm the requested query.")
            ref = picker_row(tree, destination, title, current)
            if ref:
                break
        if not ref:
            raise TargetingError("No exact picker result is available.")
    if refusal := _command_interrupt_refusal(oc):
        return refusal
    return {
        "kind": "ax_action",
        "observation_id": evidence[-1].observation_id,
        "ref": ref,
        "ax_op": "press",
    }


async def _selection_result(
    oc: _OpContext,
    target: Target,
    lines: list[str],
    receipt: dict[str, Any],
    *,
    active_crop: Rect | None = None,
) -> ToolResult:
    """Capture the requested frame after settling, not during the navigation."""
    extra_blocks: list[Content] = []
    post_error: str | None = None
    if oc.params.return_diff and oc.params.op in {"act", "batch"}:
        summary, diff, post_error = await _resolve_post_diff(
            oc,
            inline_obs=None,
            rpc_target=target,
            cursor_intent=_cursor_intent(oc, target),
            base_observation_id=receipt.get("base_observation_id"),
        )
        if summary:
            lines.append(summary)
        receipt["post_observation"] = diff
    if oc.params.return_screenshot and not post_error:
        post = await _command_capture_screenshot(oc, target, crop=active_crop)
        if isinstance(post, ToolResult):
            err_payload = post.details if isinstance(post.details, Mapping) else {}
            post_error = str(err_payload.get("code") or ErrorCode.ACTION_FAILED.value)
        else:
            final_obs, _final_bytes, _final_mime = post
            final_frame = final_obs.frame
            if final_frame is not None:
                image_block, caption, _geom, _ref = await asyncio.to_thread(
                    _decode_frame_to_image_content,
                    final_frame,
                    worker_record=oc.worker_record,
                    observation_id=final_obs.observation_id,
                )
                if image_block is not None:
                    extra_blocks.append(image_block)
                    receipt["observation_id"] = final_obs.observation_id
                    receipt["frame_id"] = final_frame.frame_id
                    if caption:
                        lines.append(caption)
    return _mutation_result(oc, lines, receipt, post_error, extra_blocks=extra_blocks)


async def _direct_navigation(
    oc: _OpContext,
    target: Target,
    actions: Sequence[ComputerAction],
    observed: Observation | None,
) -> ToolResult | None:
    """Constrain direct and batched proposals *after* validation, before input.

    No planned point or old observation is an activation capability. A trusted
    selection can instead be completed in this call, without a vision round.
    Ordinary operations stay on the original fast path.
    """
    turn = oc.navigation
    if turn is None:
        return None
    completed: list[str] = []
    try:
        title = observed.window_title if observed else None
        requested = turn.requested(title)
        proposal = [a.model_dump(mode="json", exclude_none=True) for a in actions]
        if requested is None and (title or not turn.needs_context):
            turn.guard_unbound_picker(proposal)
            return None
        selecting = turn.direct_selection(proposal, requested) if requested else None
        scrolling = any(a.kind == "scroll" for a in actions)
        if selecting is False and not turn.verified and not scrolling:
            return None
        if refusal := _command_interrupt_refusal(oc):
            return refusal
        async with asyncio.timeout(COMMAND_PLAN_TIMEOUT_S):
            live = await _command_capture_ax(oc, target)
            if (
                not live
                or not live.target
                or not live.window_title
                or live.secure_input
                or (not live.target.window_id and not _window_ref(live))
                or (target.window_id and live.target.window_id != target.window_id)
                or (
                    observed
                    and (
                        observed.captured_at >= live.captured_at
                        or observed.observation_id == live.observation_id
                        or (
                            observed.target
                            and observed.window_title
                            and observed.window_title != live.window_title
                        )
                        or (_window_ref(observed) and _window_ref(observed) != _window_ref(live))
                    )
                )
            ):
                raise TargetingError("Re-observe the active window before selecting a row.")
            destination = turn.requested(live.window_title)
            if requested and (not destination or destination.name != requested.name):
                raise TargetingError("The requested view could not be identified.")
            if not destination:
                turn.guard_unbound_picker(proposal)
                return None
            turn.bind(destination, live.target)
            await _anchor_navigation_window(oc, live)
            if selecting is None:
                # A display frame (or a keyboard-only proposal) did not
                # establish the type. Classify against this same live AX read
                # before allowing *any* input, not just a known shortcut.
                selecting = turn.direct_selection(proposal, destination)
            if not selecting and not turn.verified:
                if not scrolling or not turn.visible_plan(live.window_title, live.tree):
                    return None
            elif not selecting:
                if not destination.matches(live.window_title):
                    raise TargetingError("The active view changed after selection.")
                if not turn.completed_request or any(edit_payload(a) is not None for a in proposal):
                    return None
            evidence = [live]
            if not destination.matches(live.window_title):
                if turn.attempted:
                    raise TargetingError(
                        "A selection already ran. Check the view; do not click again."
                    )
                selection = await _command_prepare_picker(
                    oc,
                    target,
                    evidence,
                    destination,
                    live.window_title,
                    completed,
                    None,
                    None,
                    allow_shortcut=any(a.kind == "key" for a in actions),
                )
                if isinstance(selection, ToolResult):
                    return selection
                if turn.attempted:
                    raise TargetingError("Another selection is already in progress.")
                turn.attempted = True
                result = await _command_execute_step(oc, [selection])
                if result.is_error:
                    return result
                completed.append(selection["kind"])
                if oc.worker_record is None and oc.params.lease_id is None:
                    oc.lease = oc.controller.direct_lease
            if not await _command_verify_destination(oc, target, evidence, destination):
                raise TargetingError("The active window did not confirm the requested view.")
            turn.verified = True
            receipt: dict[str, Any] = {
                "op": oc.params.op,
                "verified_by": "window_title",
                "observation_id": evidence[-1].observation_id,
                "completed": len(completed),
                "actions": completed,
            }
            if oc.params.return_diff:
                receipt["base_observation_id"] = live.observation_id
            return await _selection_result(
                oc,
                target,
                ["Requested view verified open. Do not replay input or submission."],
                receipt,
            )
    except (TargetingError, TimeoutError) as exc:
        return _error_result(
            ErrorCode.ACTION_FAILED.value,
            str(exc) or "Destination check timed out.",
            details={
                "stop_reason": "unverified_target",
                "completed": len(completed),
                "actions": completed,
            },
        )


async def _command_verify_destination(
    oc: _OpContext, target: Target, evidence: list[Observation], destination: Destination
) -> bool:
    """A successful batch or pixel change says nothing about the selected item.

    Query the live AX window rather than a cached screenshot title. Give a
    still-settling app bounded, staggered retries. Never repeat the click.
    """
    for delay in (0, 0.06, 0.12, 0.24):
        if delay:
            await asyncio.sleep(delay)
        if _command_interrupt_refusal(oc) is not None:
            break
        post = await _command_capture_ax(oc, target, title_only=True)
        if post is None:
            break
        reached = destination.matches(post.window_title)
        turn = oc.navigation
        if (
            reached
            and turn
            and not await _navigation_in_foreground(oc, target, post_title=post.window_title)
        ):
            return False
        if not _fresh_destination_observation(
            evidence,
            post,
            verified_retitle=bool(reached and turn and turn.attempted and turn.focused_window),
        ):
            break
        evidence.append(post)
        if reached:
            return _command_interrupt_refusal(oc) is None
    return False


def _command_resolve_planned_actions(
    actions: Sequence[Mapping[str, Any]],
    *,
    tree: Tree | None,
    geometry: FrameGeometry | None,
    normalized_points: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Project planned clicks onto the observed AX structure.

    Returns ``(actions, clicks, error)``: actions ready for the shared batch
    pipeline, their click receipt records, and a fail-closed error string when
    an explicit element ``ref`` cannot be resolved.
    """
    resolved: list[dict[str, Any]] = []
    clicks: list[dict[str, Any]] = []
    for index, raw in enumerate(actions):
        try:
            action, record = resolve_click_target(
                raw, tree=tree, geometry=geometry, normalized_points=normalized_points
            )
        except TargetingError as exc:
            return [], [], f"action[{index}] {raw.get('kind')!r}: {exc}"
        resolved.append(action)
        if record is not None:
            record["index"] = index
            clicks.append(record)
    return resolved, clicks, None


def _command_click_key(
    click: Mapping[str, Any],
) -> tuple[str, tuple[int, int] | None, str, tuple[str, ...]]:
    """Identity of one click receipt record: kind, point, button, modifiers.

    A right-click (or a modified click) at the same point is a different
    action from the left-click that changed nothing, so it is never treated
    as a blind repeat.
    """
    point_raw = click.get("frame_point")
    point: tuple[int, int] | None = None
    if isinstance(point_raw, (list, tuple)) and len(point_raw) == 2:
        point = (int(point_raw[0]), int(point_raw[1]))
    modifiers_raw = click.get("modifiers")
    modifiers: tuple[str, ...] = ()
    if isinstance(modifiers_raw, (list, tuple)):
        modifiers = tuple(str(item) for item in modifiers_raw)
    return (
        str(click.get("kind") or ""),
        point,
        str(click.get("button") or "left"),
        modifiers,
    )


def _command_click_signature(
    clicks: Sequence[Mapping[str, Any]] | None,
) -> tuple[tuple[str, tuple[int, int] | None, str, tuple[str, ...]], ...]:
    """Click-family targets of a step, for detecting a blind repeat."""
    signature: list[tuple[str, tuple[int, int] | None, str, tuple[str, ...]]] = []
    for click in clicks or ():
        if isinstance(click, Mapping):
            signature.append(_command_click_key(click))
    return tuple(signature)


def _command_ax_escalation(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """AX press retrying a click that produced no visible change.

    Only a click already resolved onto a real AX element that supports
    ``AXPress`` can be escalated: the planner chose *that* element, so pressing
    it is the same intent through the structure instead of another blind pixel
    guess.
    """
    tree_obs_id = row.get("ax_observation_id")
    if not isinstance(tree_obs_id, str) or not tree_obs_id:
        return None
    clicks = row.get("clicks")
    if not isinstance(clicks, Sequence):
        return None
    for click in clicks:
        if not isinstance(click, Mapping) or click.get("press_op") != "press":
            continue
        element = click.get("element")
        if not isinstance(element, Mapping):
            continue
        ref = element.get("ref")
        if not isinstance(ref, str) or not ref:
            continue
        return {
            "observation_id": tree_obs_id,
            "ref": ref,
            "element": dict(element),
            "from_step": row.get("index"),
        }
    return None


async def _command_execute_step(oc: _OpContext, actions: Sequence[Mapping[str, Any]]) -> ToolResult:
    """Run one planned action list through the SAME pipeline ``op='batch'`` uses."""
    step_params = oc.params.model_copy(
        update={
            "op": "batch",
            "actions": [dict(action) for action in actions],
            "return_diff": False,
            "return_screenshot": False,
        }
    )
    return await _op_batch(replace(oc, params=step_params), planned=True)


def _command_stop_reason_for_code(code: str, *, default: str) -> str:
    """Truthful ``stop_reason`` for an error the shared pipeline returned."""
    if code in (
        ErrorCode.POLICY_DENIED.value,
        ErrorCode.HARD_DENIED_SURFACE.value,
        ErrorCode.SECURE_INPUT_ACTIVE.value,
    ):
        return "policy_denied"
    if code == ErrorCode.INVALID_REQUEST.value:
        return "invalid_action"
    if code == ErrorCode.USER_INTERRUPTED.value:
        return "interrupted"
    return default


def _command_interrupt_refusal(oc: _OpContext) -> ToolResult | None:
    """Cheap pre-round stop: never buy another vision call after an interrupt.

    Direct sessions flip ``controller.direct_interrupted``; worker sessions
    refuse through the same gate their RPCs do. Evaluated at the top of every
    decision round so an interrupt that landed during a vision call costs no
    further round trip.
    """
    if oc.worker_record is not None:
        if oc.navigation is not oc.worker_record.navigation:
            return _error_result(ErrorCode.USER_INTERRUPTED.value, "The worker turn changed.")
        return _worker_call_refusal(oc.controller, oc.worker_record, "command")
    if oc.navigation is not None and oc.navigation is not oc.controller.navigation_turn():
        return _error_result(ErrorCode.USER_INTERRUPTED.value, "The Computer turn changed.")
    if oc.controller.direct_interrupted:
        return _error_result(
            ErrorCode.USER_INTERRUPTED.value,
            "Desktop control was interrupted by physical human input (user_interrupted). "
            "Stop acting and report current state.",
        )
    return None


async def _op_command(oc: _OpContext) -> ToolResult:
    """ONE natural-language command, planned step-by-step by the fast vision tier.

    Each round: cheap ``window_screenshot`` -> ONE System 1 vision call (``done``
    or 1..N structured actions) -> those actions executed through the shared
    ``batch`` pipeline (policy, leases, guardrails, settle, frame validation).
    Stops on done, failure, policy denial, ``max_steps`` or the wall-time budget.
    """
    params = oc.params
    command_text = (params.command or "").strip()
    if not command_text:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value, "op='command' requires a non-empty command."
        )
    max_steps = COMMAND_DEFAULT_MAX_STEPS if params.max_steps is None else int(params.max_steps)
    if max_steps > COMMAND_MAX_STEPS_HARD_CAP:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            f"op='command' max_steps exceeds hard cap {COMMAND_MAX_STEPS_HARD_CAP}.",
        )
    target_app = (
        params.app_id
        or (oc.lease.target.app_id if oc.lease is not None else None)
        or (
            oc.worker_record.target.app_id
            if oc.worker_record is not None and oc.worker_record.target is not None
            else None
        )
    )
    if not target_app:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='command' requires app_id (or an active lease target).",
        )
    target = Target(app_id=target_app, window_id=params.window_id)
    decision = oc.policy.check_target(
        target, session_id=oc.session_id, allowed_app_ids=oc.effective_allowed_apps
    )
    if not decision.allowed:
        return _policy_denied_result(decision, session_id=oc.session_id)

    adapter = oc.controller.system1_adapter
    route = await adapter.route_status()
    if not route.get("system1_available"):
        return _error_result(
            ErrorCode.CAPABILITY_UNSUPPORTED.value,
            "op='command' needs a configured fast vision model tier; none is available. "
            "Use op='observe' with op='act' or op='batch' instead.",
            details={"op": "command", "system1": route},
        )

    started = time.monotonic()
    deadline = started + COMMAND_WALL_TIME_BUDGET_S
    steps: list[dict[str, Any]] = []
    stop_reason = "max_steps"
    stop_error: ToolResult | None = None
    last_observation: Observation | None = None
    input_label = ""
    input_target: Target | None = None
    verified_selection: tuple[Destination, Observation] | None = None
    # Structure (AX tree) state: refreshed whenever the screen changed, used to
    # aim clicks by element ref and to snap a vision point onto the element it
    # landed on. Optional refinement: no usable tree degrades to vision-only.
    ax_tree: Tree | None = None
    ax_tree_observation_id: str | None = None
    ax_stale = True
    ax_unavailable = False
    ax_fetch_failures = 0
    ref_replan_used = False
    vision_only_replan = False
    last_step_digest: str | None = None
    pending_escalation: dict[str, Any] | None = None
    # Last planned click step: its signature, the screenshot it was planned
    # against (cleared as soon as the screen changes), and its step index.
    # Kept across escalation rows so a click -> AX press -> identical click
    # sequence is still recognised as a blind repeat.
    last_click_signature: tuple[tuple[str, tuple[int, int] | None, str, tuple[str, ...]], ...] = ()
    last_click_digest: str | None = None
    last_click_index: int | None = None
    # Zoom state: the window-relative logical crop currently shown to the
    # planner, the full window's logical span (from the unzoomed capture), and
    # the number of zooms spent this command.
    active_crop: Rect | None = None
    window_span: tuple[float, float, float, float] | None = None
    zooms_used = 0

    for step_index in range(max_steps):
        interrupt = _command_interrupt_refusal(oc)
        if interrupt is not None:
            stop_error = interrupt
            interrupt_payload = interrupt.details if isinstance(interrupt.details, Mapping) else {}
            stop_reason = _command_stop_reason_for_code(
                str(interrupt_payload.get("code") or ""), default="interrupted"
            )
            break
        if deadline - time.monotonic() < COMMAND_MIN_PLAN_BUDGET_S:
            stop_reason = "time_budget"
            break
        captured = await _command_capture_screenshot(oc, target, crop=active_crop)
        if isinstance(captured, ToolResult):
            stop_error = captured
            capture_payload = captured.details if isinstance(captured.details, Mapping) else {}
            stop_reason = _command_stop_reason_for_code(
                str(capture_payload.get("code") or ""), default="observe_failed"
            )
            break
        observation, image_bytes, mime_type = captured
        last_observation = observation
        frame = observation.frame
        if frame is None:  # pragma: no cover - _command_capture_screenshot guarantees a frame
            return _error_result(
                ErrorCode.ACTION_FAILED.value, "command screenshot lost its frame."
            )
        if active_crop is None:
            # The unzoomed capture defines the window's logical span, which zoom
            # regions (window-relative logical points) are resolved against. A
            # frame carrying only pixel geometry (no capture_bounds/crop_rect)
            # cannot be cropped in logical points: keep window_span None so a
            # zoom request fails closed instead of emitting a pixel-unit crop.
            window_span = (
                frame_logical_span(frame.geometry)
                if frame_has_logical_span(frame.geometry)
                else None
            )
        shot_digest = _command_frame_digest(frame, image_bytes)

        # Close the previous step now that its post-state screenshot exists:
        # ``changed`` is what the next planning round sees. A click that changed
        # nothing on screen is never re-run blind: it queues the same intent as
        # an AX press on the element it resolved to, and a changed screen marks
        # the structure snapshot stale for the next plan.
        if steps and steps[-1].get("actions") and "changed" not in steps[-1]:
            changed = shot_digest != last_step_digest
            steps[-1]["changed"] = changed
            if changed:
                ax_stale = True
                # The screen moved (possibly because of the last click): a
                # later identical click is no longer a blind repeat.
                last_click_digest = None
            elif not steps[-1].get("verified_by"):
                pending_escalation = _command_ax_escalation(steps[-1])

        # Keep the AX structure current for the observation just captured.
        step_title = observation.window_title
        evidence = [observation]
        if observation.tree is not None:
            ax_tree = observation.tree
            ax_tree_observation_id = observation.observation_id
            ax_stale = False
        elif (ax_stale or ax_tree is None) and not ax_unavailable:
            fetched = await _command_capture_ax(oc, target)
            if fetched is not None and fetched.target != observation.target:
                # Never present controls from a sibling window to the planner
                # or use those controls as evidence of what this click hits.
                fetched = None
            if fetched is not None:
                step_title = step_title or fetched.window_title
                evidence.append(fetched)
            if fetched is not None and fetched.tree is not None:
                ax_tree, ax_tree_observation_id = fetched.tree, fetched.observation_id
                ax_stale = False
                ax_fetch_failures = 0
            else:
                # One transient failure is retried on the next stale step; only
                # repeated failures latch the command into vision-only mode.
                ax_fetch_failures += 1
                if ax_fetch_failures >= COMMAND_AX_MAX_FETCH_FAILURES:
                    ax_unavailable = True
                ax_tree, ax_tree_observation_id = None, None

        # A click that changed nothing: retry the same intent as an AX press on
        # the element it resolved to BEFORE paying for another vision call.
        if pending_escalation is not None:
            escalation = pending_escalation
            pending_escalation = None
            esc_result = await _command_execute_step(
                oc,
                [
                    {
                        "kind": "ax_action",
                        "observation_id": escalation["observation_id"],
                        "ref": escalation["ref"],
                        "ax_op": "press",
                    }
                ],
            )
            if oc.worker_record is None and params.lease_id is None:
                oc.lease = oc.controller.direct_lease
            esc_details = esc_result.details if isinstance(esc_result.details, Mapping) else {}
            esc_row: dict[str, Any] = {
                "index": step_index,
                "outcome": "ok" if not esc_result.is_error else "failed",
                "actions": ["ax_action"],
                "model_ms": 0,
                "escalation": {
                    "from_step": escalation.get("from_step"),
                    "ax_op": "press",
                    "ref": escalation["ref"],
                    "element": escalation.get("element"),
                },
            }
            if not esc_result.is_error:
                esc_row["completed"] = int(esc_details.get("completed", 1) or 0)
            steps.append(esc_row)
            last_step_digest = shot_digest
            if esc_result.is_error:
                code = str(esc_details.get("code") or "")
                escalation_stop = _command_stop_reason_for_code(code, default="action_failed")
                if escalation_stop in ("policy_denied", "interrupted"):
                    stop_error = esc_result
                    stop_reason = escalation_stop
                    break
                # Any other failed recovery press is surfaced in the step
                # history; the next round still gets a fresh screenshot and a
                # fresh plan instead of aborting the whole command.
                esc_row["error"] = code or "action_failed"
            continue

        # Anchor before the model round, not after it: focus can move to a
        # sibling showing the same title while the planner is running.
        if oc.navigation and not target.window_id and _titled_window(evidence[-1]):
            try:
                if oc.navigation.requested(step_title):
                    await _anchor_navigation_window(oc, evidence[-1])
            except TargetingError as exc:
                stop_reason = "unverified_target"
                stop_error = _error_result(ErrorCode.ACTION_FAILED.value, str(exc))
                break

        # Re-sample AFTER the observe: a round only buys a vision call when one
        # can still finish inside the wall budget.
        remaining = deadline - time.monotonic()
        if remaining < COMMAND_MIN_PLAN_BUDGET_S:
            stop_reason = "time_budget"
            break
        # The other lane may already have finished this exact request. Run
        # the usual live title/window verification below, without buying a
        # new plan that can scroll away from a confirmed selection.
        plan = None
        if oc.navigation:
            completed_view = oc.navigation.completed_request
            if completed_view and not steps:
                plan = CommandStepDecision(done=True, destination=completed_view.name)
            elif not ax_stale:
                plan = oc.navigation.visible_plan(step_title, ax_tree)
        if plan is None:
            plan = await adapter.plan_command_step(
                command_text,
                image_bytes=image_bytes,
                mime_type=mime_type,
                frame_geometry=frame.geometry,
                observation_id=observation.observation_id,
                frame_id=frame.frame_id,
                history=steps,
                max_steps=max_steps,
                timeout_s=min(COMMAND_PLAN_TIMEOUT_S, remaining),
                max_action_duration_ms=int(remaining * 1000),
                element_directory=(
                    None
                    if vision_only_replan
                    else format_ax_directory(ax_tree, geometry=frame.geometry)
                ),
            )
        vision_only_replan = False
        if plan.mode == "unavailable":
            stop_reason = "system1_unavailable"
            stop_error = _error_result(
                ErrorCode.CAPABILITY_UNSUPPORTED.value,
                "op='command' fast vision tier became unavailable mid-command; "
                "continue with op='observe' plus op='act' or op='batch'.",
            )
            break
        if plan.error:
            if time.monotonic() >= deadline - 0.05:
                # The wall budget expired inside the vision call (its timeout was
                # clamped to the remaining budget): a clean bounded stop, never an
                # error for steps that already ran.
                stop_reason = "time_budget"
                break
            stop_reason = "model_error"
            stop_error = _error_result(
                ErrorCode.ACTION_FAILED.value,
                f"command plan failed: {plan.error}",
                details={"step_index": step_index, "model_ms": plan.latency_ms},
            )
            break
        # Never send a guessed row or accept "done" as proof of a selection.
        # Only the planner knows if other work remains after this step.
        grounded_click = None
        click_record: dict[str, Any] = {}
        planned_actions = plan.actions
        picker_actions: list[str] = []
        next_input = ""
        try:
            # A split picker tail belongs to the preceding selection. A new
            # edit is different, but still needs the same view and workspace,
            # even across intermediate steps. Reuse this round's observations.
            turn = oc.navigation
            tail = bool(
                verified_selection
                and steps[-1].get("verified_by")
                and selection_tail(plan, verified_selection[0], turn.text if turn else command_text)
            )
            if verified_selection and (
                tail or any(edit_payload(a) is not None for a in plan.actions)
            ):
                selected, anchor = verified_selection
                if not selected.matches(step_title) or any(
                    not _fresh_destination_observation([anchor], s)
                    or (s.window_title and not selected.matches(s.window_title))
                    for s in evidence
                ):
                    raise TargetingError("The verified destination changed between steps.")
            if verified_selection and tail:
                check, anchor = verified_selection
                evidence.insert(0, anchor)
            else:
                # The nested instruction may paraphrase a goal, not erase it
                # or authorize a new write on the user's behalf.
                constraint = turn.requested(step_title) if turn else None
                if turn and not step_title and (constraint or turn.needs_context):
                    raise TargetingError("Observe the active window before navigation.")
                if turn and not constraint and not plan.destination:
                    turn.guard_unbound_picker(plan.actions)
                if turn and constraint and observation.target:
                    turn.bind(constraint, observation.target)
                    if turn.verified and (
                        not constraint.matches(step_title)
                        or any(
                            s.window_title and not constraint.matches(s.window_title)
                            for s in evidence
                        )
                    ):
                        raise TargetingError("The active view changed after selection.")
                check = command_destination(
                    (
                        turn.text
                        if turn and (constraint or plan.destination or turn.editing)
                        else command_text
                    ),
                    step_title,
                    plan,
                    ax_tree,
                    frame.geometry,
                    previously_verified=verified_selection is not None
                    or bool(turn and turn.editing and constraint and turn.verified),
                    previously_completed=any(
                        step.get("completed") and any(k != "wait" for k in step["actions"])
                        for step in steps
                    ),
                    previously_entered=any(
                        step.get("completed") and "type" in step["actions"] for step in steps
                    ),
                    input_label=input_label if input_target == observation.target else "",
                )
            destination = check if isinstance(check, Destination) else None
            if check:
                if observation.target is None or (
                    target.window_id is not None
                    and observation.target.window_id != target.window_id
                ):
                    raise TargetingError("The destination requires the requested target window.")
                if destination and oc.navigation:
                    oc.navigation.bind(destination, observation.target)
                    if oc.navigation.attempted and not destination.matches(step_title):
                        raise TargetingError(
                            "A selection already ran. Check the view; do not click again."
                        )
                if (
                    destination
                    and not observation.target.window_id
                    and ax_tree
                    and (
                        ax_tree.truncated
                        or (ax_tree.nodes and ax_tree.nodes[0].role == "AXApplication")
                    )
                    and not _window_ref(evidence[-1])
                ):
                    raise TargetingError("The destination requires a window-scoped observation.")
                if interrupt := _command_interrupt_refusal(oc):
                    stop_reason, stop_error = "interrupted", interrupt
                    break
                async with asyncio.timeout(
                    min(COMMAND_PLAN_TIMEOUT_S, deadline - time.monotonic())
                ):
                    if destination and (not plan.actions or destination.matches(step_title)):
                        if not await _command_verify_destination(oc, target, evidence, destination):
                            raise TargetingError("The requested view is not confirmed open.")
                        if oc.navigation:
                            oc.navigation.verified = True
                            last_observation = evidence[-1]
                        steps.append(
                            {
                                "index": step_index,
                                "outcome": "done" if plan.done else "already_open",
                                "actions": [],
                                "model_ms": plan.latency_ms,
                                "verified_by": "window_title",
                            }
                        )
                        if not plan.done:
                            verified_selection = destination, evidence[-1]
                            ax_stale = True
                            continue
                        stop_reason = "done"
                        break
                    if isinstance(check, DirectControl):
                        label = check.verify(plan.actions, frame.geometry, ax_tree)
                        if label is None:
                            proof = await _command_control_ocr(
                                oc, target, evidence, shot_digest, active_crop
                            )
                            if isinstance(proof, ToolResult):
                                stop_error, stop_reason = proof, "observe_failed"
                                break
                            label = check.verify(
                                plan.actions, frame.geometry, ax_tree, proof.ocr_blocks or ()
                            )
                            last_observation = proof
                            assert proof.frame is not None
                            planned_actions = [
                                {
                                    **action,
                                    "observation_id": proof.observation_id,
                                    **(
                                        {"frame_id": proof.frame.frame_id}
                                        if "frame_id" in action
                                        else {}
                                    ),
                                }
                                for action in plan.actions
                            ]
                        next_input = label or ""
                    elif (
                        plan.actions[0].get("kind") == "click"
                        and not oc.navigation
                        and not (ax_tree and ax_tree.truncated)
                        and not any("scroll" in step.get("actions", ()) for step in steps)
                    ):
                        # Legacy point-only plans can use the spatial prior only
                        # on an intact list, never after it was moved.
                        prepared = await _command_ground_destination(
                            oc,
                            target,
                            destination=check,
                            action=plan.actions[0],
                            evidence=evidence,
                            tree=ax_tree,
                            digest=shot_digest,
                            crop=active_crop,
                        )
                        if isinstance(prepared, ToolResult):
                            stop_error = prepared
                            stop_reason = _command_stop_reason_for_code(
                                str((prepared.details or {}).get("code")), default="observe_failed"
                            )
                            break
                        grounded_click, click_record, last_observation = prepared
                    else:
                        selection = await _command_prepare_picker(
                            oc,
                            target,
                            evidence,
                            check,
                            step_title or "",
                            picker_actions,
                            shot_digest,
                            active_crop,
                            allow_shortcut=plan.actions[0].get("kind") != "click",
                        )
                        if isinstance(selection, ToolResult):
                            stop_error = selection
                            stop_reason = _command_stop_reason_for_code(
                                str((selection.details or {}).get("code")), default="action_failed"
                            )
                            steps.append(
                                {
                                    "index": step_index,
                                    "outcome": "failed",
                                    "actions": picker_actions,
                                    "completed": len(picker_actions),
                                    "model_ms": plan.latency_ms,
                                    "error": stop_reason,
                                }
                            )
                            break
                        planned_actions = [selection]
                        last_observation = evidence[-1]
        except (TargetingError, TimeoutError) as exc:
            stop_reason = "unverified_target"
            stop_error = _error_result(
                ErrorCode.ACTION_FAILED.value, str(exc) or "Destination check timed out."
            )
            steps.append(
                {
                    "index": step_index,
                    "outcome": "invalid",
                    "actions": picker_actions,
                    "completed": len(picker_actions),
                    "model_ms": plan.latency_ms,
                    "error": stop_reason,
                }
            )
            break
        if plan.done and not plan.actions:
            stop_reason = "done"
            steps.append(
                {
                    "index": step_index,
                    "outcome": "done",
                    "actions": [],
                    "model_ms": plan.latency_ms,
                }
            )
            break

        # A zoom is a planning-time control action: it never dispatches to the
        # host. It crops the next screenshot so the planner can see (and aim at)
        # a small region at full available resolution, and fractions on the next
        # plan are relative to that crop.
        zoom_actions = [
            action for action in plan.actions if str(action.get("kind") or "") == COMMAND_ZOOM_KIND
        ]
        if zoom_actions:
            if len(zoom_actions) != len(plan.actions):
                stop_reason = "invalid_action"
                stop_error = _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    "command plan mixes a zoom action with other actions: emit a zoom as "
                    "the only action of its step, then act on the zoomed screenshot.",
                    details={"step_index": step_index, "model_ms": plan.latency_ms},
                )
                break
            if len(zoom_actions) > COMMAND_MAX_ZOOMS_PER_STEP:
                stop_reason = "invalid_action"
                stop_error = _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    f"command plan has {len(zoom_actions)} zoom actions "
                    f"(max {COMMAND_MAX_ZOOMS_PER_STEP} per step).",
                    details={"step_index": step_index, "model_ms": plan.latency_ms},
                )
                break
            if zooms_used + len(zoom_actions) > COMMAND_MAX_ZOOMS_PER_COMMAND:
                stop_reason = "invalid_action"
                stop_error = _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    f"command zoom budget exceeded (max {COMMAND_MAX_ZOOMS_PER_COMMAND} "
                    "zooms per command).",
                    details={"step_index": step_index, "model_ms": plan.latency_ms},
                )
                break
            if (
                window_span is None
                or window_span[2] <= 0.0
                or window_span[3] <= 0.0
                or not all(math.isfinite(value) for value in window_span)
            ):
                stop_reason = "invalid_action"
                stop_error = _error_result(
                    ErrorCode.INVALID_REQUEST.value,
                    "command cannot zoom: the current frame reports no logical capture bounds "
                    "(capture_bounds/crop_rect), so a window-relative logical crop cannot be "
                    "computed on this companion.",
                    details={"step_index": step_index, "model_ms": plan.latency_ms},
                )
                break
            zooms_used += len(zoom_actions)
            applied_zooms: list[dict[str, Any]] = []
            candidate_crop = active_crop
            for zoom in zoom_actions:
                candidate_crop = _command_zoom_crop(
                    current_crop=candidate_crop,
                    window_span=window_span,
                    zoom=zoom,
                )
                applied_zooms.append(dict(zoom))
            active_crop = candidate_crop
            zoom_row: dict[str, Any] = {
                "index": step_index,
                "outcome": "zoom",
                "actions": [COMMAND_ZOOM_KIND] * len(zoom_actions),
                "model_ms": plan.latency_ms,
                # Synthetic marker: the next screenshot is a different (cropped)
                # frame, not a page change, so the loop must not treat the zoom
                # as a screen change (the AX snapshot stays fresh and the
                # blind-click digest is kept).
                "changed": True,
                "zooms": applied_zooms,
                "crop": (
                    {
                        "x": active_crop.x,
                        "y": active_crop.y,
                        "width": active_crop.width,
                        "height": active_crop.height,
                    }
                    if active_crop is not None
                    else None
                ),
            }
            if plan.done:
                # done=true with actions means "run these, then stop": the zoom
                # is applied for the final view/receipt and the command stops.
                zoom_row["done"] = True
                steps.append(zoom_row)
                stop_reason = "done"
                break
            steps.append(zoom_row)
            continue

        # The vision model chose WHAT; the observed AX structure refines WHERE
        # (element ref -> exact centre, a point -> the element it landed on).
        if grounded_click is not None:
            # The only permitted tail is passive waits. When OCR refreshed
            # the click binding, bind the waits to that same observation too.
            resolved_actions = [grounded_click] + [
                dict(action, observation_id=grounded_click["observation_id"])
                for action in plan.actions[1:]
            ]
            clicks, resolve_error = [click_record], None
        else:
            resolved_actions, clicks, resolve_error = _command_resolve_planned_actions(
                planned_actions,
                # An OCR-bound picker point must not snap to a neighbor.
                tree=None if destination else ax_tree,
                geometry=frame.geometry,
                normalized_points=host_supports_capability(oc.client, NORMALIZED_POINTS_CAPABILITY),
            )
            if destination and clicks:
                clicks[0]["source"] = "destination_ocr"
        if resolve_error is not None:
            # An unresolvable ref degrades to ONE vision-only re-plan (no
            # directory next round) instead of aborting the command; a second
            # bad plan fails closed.
            steps.append(
                {
                    "index": step_index,
                    "outcome": "invalid",
                    "actions": [],
                    "model_ms": plan.latency_ms,
                    "error": resolve_error,
                }
            )
            if not ref_replan_used:
                ref_replan_used = True
                vision_only_replan = True
                continue
            stop_reason = "invalid_action"
            stop_error = _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"command plan action invalid: {resolve_error}",
                details={"step_index": step_index, "model_ms": plan.latency_ms},
            )
            break

        # Never re-run a click that changed nothing on an unchanged screen: the
        # repeated clicks are dropped from the plan (fresh non-click actions in
        # the same plan still run); an all-click repeat is a stall and stops.
        planned_action_kinds = [str(action.get("kind")) for action in resolved_actions]
        dropped_clicks: list[dict[str, Any]] = []
        if clicks and last_click_digest is not None and last_click_digest == shot_digest:
            repeat_counts: dict[Any, int] = {}
            for entry in last_click_signature:
                repeat_counts[entry] = repeat_counts.get(entry, 0) + 1
            for record in clicks:
                key = _command_click_key(record)
                if repeat_counts.get(key, 0) > 0:
                    repeat_counts[key] -= 1
                    dropped_clicks.append(record)
        if dropped_clicks:
            dropped_indices = {int(record.get("index") or 0) for record in dropped_clicks}
            resolved_actions = [
                action
                for index, action in enumerate(resolved_actions)
                if index not in dropped_indices
            ]
            clicks = [
                record for record in clicks if int(record.get("index") or 0) not in dropped_indices
            ]
            if not resolved_actions:
                steps.append(
                    {
                        "index": step_index,
                        "outcome": "no_change",
                        "actions": planned_action_kinds,
                        "model_ms": plan.latency_ms,
                        "changed": False,
                        "repeat_of": last_click_index,
                        "clicks": dropped_clicks,
                    }
                )
                stop_reason = "no_change"
                break

        # ``done=True`` with actions means "run these final actions, then stop":
        # the actions are executed (never silently dropped) and the stop reason
        # becomes ``done`` only if they all succeeded.
        if destination and oc.navigation:
            if oc.navigation.attempted:
                stop_reason = "unverified_target"
                stop_error = _error_result(
                    ErrorCode.ACTION_FAILED.value, "A selection already ran."
                )
                break
            oc.navigation.attempted = True
        step_result = await _command_execute_step(oc, resolved_actions)
        step_details = step_result.details if isinstance(step_result.details, Mapping) else {}
        # The shared batch pipeline auto-acquires or switches the foreground
        # input lease; adopt it here so the next step reuses THAT lease instead
        # of asking the host for a second, conflicting one.
        if oc.worker_record is None and params.lease_id is None:
            oc.lease = oc.controller.direct_lease
        last_step_digest = shot_digest
        if clicks:
            last_click_signature = _command_click_signature(clicks)
            last_click_digest = shot_digest
            last_click_index = step_index
        row: dict[str, Any] = {
            "index": step_index,
            "outcome": "ok" if not step_result.is_error else "failed",
            "actions": picker_actions + [str(action.get("kind")) for action in resolved_actions],
            "model_ms": plan.latency_ms,
        }
        if clicks:
            row["clicks"] = clicks
            if ax_tree_observation_id is not None:
                row["ax_observation_id"] = ax_tree_observation_id
        if dropped_clicks:
            row["dropped_clicks"] = dropped_clicks
        if not step_result.is_error:
            row["completed"] = len(picker_actions) + int(
                step_details.get("completed", len(resolved_actions)) or 0
            )
        if plan.done and not destination:
            row["done"] = True
        steps.append(row)
        if step_result.is_error:
            stop_error = step_result
            code = str(step_details.get("code") or "")
            stop_reason = _command_stop_reason_for_code(code, default="action_failed")
            break
        input_label, input_target = next_input, observation.target
        # Focus and list positions can change before the host's pixel digest
        # catches up. Never reuse the pre-input AX tree after scrolling.
        if any(a.get("kind") == "scroll" for a in resolved_actions):
            ax_stale = True
            ax_unavailable = False
        if destination:
            try:
                async with asyncio.timeout(min(1.5, deadline - time.monotonic())):
                    verified = await _command_verify_destination(oc, target, evidence, destination)
            except TimeoutError:
                verified = False
            if not verified:
                row["outcome"] = "unverified"
                stop_reason = "unverified_target"
                stop_error = _error_result(
                    ErrorCode.ACTION_FAILED.value,
                    "The action ran but the window did not confirm the requested destination.",
                )
                break
            row["verified_by"] = "window_title"
            if oc.navigation is not None:
                oc.navigation.verified = True
            verified_selection = destination, evidence[-1]
            ax_stale = True
        if plan.done:
            row["done"] = True
            stop_reason = "done"
            break

    if (
        oc.navigation
        and oc.navigation.destination
        and not oc.navigation.verified
        and not stop_error
        and stop_reason != "done"
    ):
        stop_error = _error_result(
            ErrorCode.ACTION_FAILED.value, "The requested view is not verified."
        )
    elapsed_ms = max(0, int(round((time.monotonic() - started) * 1000)))
    final_observation_id = last_observation.observation_id if last_observation is not None else None
    final_frame_id = (
        last_observation.frame.frame_id
        if last_observation is not None and last_observation.frame is not None
        else None
    )
    receipt: dict[str, Any] = {
        "ok": stop_error is None,
        "op": "command",
        "stop_reason": stop_reason,
        "steps": steps,
        "decisions": len(steps),
        "max_steps": max_steps,
        "elapsed_ms": elapsed_ms,
        "observation_id": final_observation_id,
        "frame_id": final_frame_id,
    }
    if stop_error is not None:
        payload = stop_error.details if isinstance(stop_error.details, Mapping) else {}
        raw_inner = payload.get("details")
        inner = dict(raw_inner) if isinstance(raw_inner, Mapping) else {}
        inner.update(
            {
                "stop_reason": stop_reason,
                "steps": steps,
                "decisions": len(steps),
                "max_steps": max_steps,
                "elapsed_ms": elapsed_ms,
            }
        )
        handoff = payload.get("permission_handoff")
        return _error_result(
            str(payload.get("code") or ErrorCode.ACTION_FAILED.value),
            str(payload.get("message") or "command failed."),
            details=inner,
            permission_handoff=handoff if isinstance(handoff, dict) else None,
        )

    lines = [f"command stop={stop_reason} steps={len(steps)}/{max_steps} elapsed_ms={elapsed_ms}"]
    for row in steps:
        kinds = "+".join(row["actions"]) if row["actions"] else row["outcome"]
        line = f"[{row['index']}] {row['outcome']} {kinds}" + (
            f" completed={row['completed']}" if "completed" in row else ""
        )
        if row.get("verified_by") == "window_title":
            line += " requested view verified open"
        if "changed" in row:
            line += " changed=" + ("yes" if row["changed"] else "no")
        if row["outcome"] == "no_change":
            line += f" (repeat of step {row.get('repeat_of')}; not executed)"
        lines.append(line)
        escalation = row.get("escalation")
        if isinstance(escalation, Mapping):
            lines.append(
                f"  ax_press {escalation.get('ref')} after step {escalation.get('from_step')} "
                "changed nothing"
            )
        for click in row.get("clicks") or ():
            if not isinstance(click, Mapping):
                continue
            parts: list[str] = []
            planned = click.get("planned_frame_point")
            if planned is not None and planned != click.get("frame_point"):
                parts.append(f"planned={tuple(planned)}")
            if click.get("frame_point") is not None:
                parts.append(f"frame={tuple(click['frame_point'])}")
            if click.get("screen_point") is not None:
                parts.append(f"screen={tuple(click['screen_point'])}")
            element = click.get("element")
            if isinstance(element, Mapping):
                parts.append(
                    "element="
                    f"{element.get('ref')} {element.get('role')} "
                    f"{json.dumps(element.get('name'), ensure_ascii=False)}"
                )
            parts.append(f"via={click.get('source')}")
            lines.append(f"  click[{click.get('index')}] " + " ".join(parts))
        if row["outcome"] != "no_change":
            for dropped in row.get("dropped_clicks") or ():
                if isinstance(dropped, Mapping):
                    lines.append(
                        f"  click[{dropped.get('index')}] dropped: repeat on an unchanged screen"
                    )

    oc.record_event(
        "command",
        step_delta=0,
        target_app=target.app_id,
        summary=f"command stop={stop_reason} steps={len(steps)}/{max_steps}",
        data={"command": command_text[:200], "stop_reason": stop_reason, "steps": steps},
    )
    return await _selection_result(oc, target, lines, receipt, active_crop=active_crop)


async def _op_lease_acquire(oc: _OpContext) -> ToolResult:
    params = oc.params
    resolved_app_id = (params.app_id or "").strip() or None
    resolved_window_id = (params.window_id or "").strip() or None
    resolved_window_title: str | None = None
    if resolved_app_id is None:
        if resolved_window_id is None:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "op='lease_acquire' requires app_id.",
            )
        # Resolve app_id unambiguously from the host's running windows when a
        # caller supplies window_id without app_id; fail closed on unreadable
        # policy BEFORE touching the host and run the FULL policy check below.
        try:
            oc.policy.list_blocked_apps()
        except PolicyError as exc:
            return _error_result(exc.code.value, exc.message)
        apps_res = await oc.client.apps(
            operation="list",
            cursor_intent=None,
            target=None,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
            lease_id=None,
            cursor_scope=oc.cursor_scope,
        )
        matched_apps: dict[str, tuple[str, str | None]] = {}
        for app_row in apps_res.get("apps") or ():
            if not isinstance(app_row, Mapping):
                continue
            aid = app_row.get("app_id")
            if not isinstance(aid, str) or not aid.strip():
                continue
            for win in app_row.get("windows") or ():
                if not isinstance(win, Mapping):
                    continue
                if str(win.get("window_id") or "").strip() == resolved_window_id:
                    wtitle = win.get("title") if isinstance(win.get("title"), str) else None
                    matched_apps.setdefault(normalize_app_id(aid), (aid.strip(), wtitle))
        if not matched_apps:
            return _error_result(
                ErrorCode.WINDOW_NOT_FOUND.value,
                f"No running window found for window_id={resolved_window_id!r}.",
            )
        if len(matched_apps) > 1:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"window_id={resolved_window_id!r} matched multiple apps; "
                "specify app_id explicitly.",
            )
        resolved_app_id, resolved_window_title = next(iter(matched_apps.values()))
    lease_mode = params.lease_mode or "input"
    target = Target(app_id=resolved_app_id, window_id=resolved_window_id)
    decision = oc.policy.check_target(
        target,
        session_id=oc.session_id,
        allowed_app_ids=oc.effective_allowed_apps,
        window_title=resolved_window_title,
    )
    if not decision.allowed:
        return _policy_denied_result(decision, session_id=oc.session_id)
    # Idempotently adopt an already-preacquired worker input lease for the same
    # app/window instead of forcing a release/reacquire round-trip.
    if (
        oc.worker_record is not None
        and oc.lease is not None
        and oc.lease.preacquired
        and oc.lease.mode == lease_mode == "input"
        and params.lease_id is None
        and params.capture_stream is None
        and normalize_app_id(oc.lease.target.app_id) == normalize_app_id(target.app_id)
        and (resolved_window_id is None or oc.lease.target.window_id == resolved_window_id)
    ):
        adopted = replace(oc.lease, preacquired=False)
        oc.worker_record.lease = adopted
        oc.lease = adopted
        oc.controller.ensure_cursor_heartbeat(adopted, worker_record=oc.worker_record)
        return _ok_result(
            content=[
                TextContent(
                    text=(
                        f"Using active {lease_mode} lease {adopted.lease_id} "
                        f"for {adopted.target.app_id}."
                    )
                )
            ],
            details={
                "lease_id": adopted.lease_id,
                "mode": lease_mode,
                "target": adopted.target.model_dump(mode="json", exclude_none=True),
                "reused": True,
            },
        )
    # If an unpinned desktop-scope worker holds a pre-acquired t=0 lease for a
    # different app/window and explicitly requests lease_acquire for another
    # allowed target, release the pre-acquired lease cleanly first (already
    # inside _lease_lock). Target-pinned workers (worker.target is not None)
    # are excluded by _is_desktop_worker_foreground().
    if (
        oc._is_desktop_worker_foreground()
        and oc.lease is not None
        and oc.lease.preacquired
        and oc.lease.mode == lease_mode == "input"
        and oc.lease.cursor_scope == "desktop"
        and params.capture_stream is None
    ):
        old_pre_id = oc.lease.lease_id
        try:
            await oc.client.lease_release(
                lease_id=old_pre_id,
                session_id=oc.session_id,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
            )
        except ComputerHostError as exc:
            if exc.code not in (*_EXPIRED_LEASE_CODES, ErrorCode.LEASE_REQUIRED.value):
                raise
        oc.clear_bound_lease()
        oc.lease = None
    capture_cfg: CaptureStreamConfig | None = None
    if params.capture_stream is not None:
        if lease_mode == "background":
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "capture_stream is not supported on mode='background' leases.",
            )
        try:
            capture_cfg = CaptureStreamConfig.model_validate(params.capture_stream)
        except ValidationError as exc:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value, f"invalid capture_stream config: {exc}"
            )
    result = await oc.client.lease_acquire(
        mode=lease_mode,
        cursor_scope=oc.cursor_scope,
        target=target,
        ttl_s=params.ttl_s,
        capture_stream=capture_cfg,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    lease_id = result.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id.strip():
        return _error_result(ErrorCode.LEASE_REQUIRED.value, "Host did not return a lease id.")
    known_ttl_s = (
        _extract_lease_ttl_s(result, fallback_ttl_s=params.ttl_s)
        if oc.worker_record is None
        else None
    )
    expires_at_mono = time.monotonic() + float(known_ttl_s) if known_ttl_s is not None else None
    lease = ComputerLease(
        lease_id,
        lease_mode,
        target,
        oc.cursor_scope,
        oc.turn_id,
        ttl_s=known_ttl_s,
        expires_at_mono=expires_at_mono,
    )
    if oc.worker_record is not None:
        worker = oc.worker_record
        worker.lease = lease
        if worker.app_ids and len(worker.app_ids) == 1 and oc.background:
            # A worker may discover its window, but cannot swap it on reacquisition.
            worker.target = target
    else:
        oc.controller.direct_lease = lease
        oc.controller.pending_direct_cursor_scope = None
    if lease.mode == "input":
        oc.controller.ensure_cursor_heartbeat(lease, worker_record=oc.worker_record)
    oc.record_event(
        "lease_acquired",
        target_app=target.app_id,
        summary=f"Acquired {lease_mode} lease {lease_id}",
        data={"lease_id": lease_id, "mode": lease_mode},
    )
    return _ok_result(
        content=[TextContent(text=f"Acquired {lease_mode} lease {lease_id} for {target.app_id}.")],
        details=result,
    )


async def _op_lease_update(oc: _OpContext) -> ToolResult:
    params = oc.params
    lease_id = oc.effective_lease_id
    if not lease_id:
        return _error_result(
            ErrorCode.LEASE_REQUIRED.value,
            "op='lease_update' requires an active lease or explicit lease_id.",
        )
    if params.lease_action is None:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='lease_update' requires lease_action "
            "('renew', 'pause_stream', or 'resume_stream').",
        )
    result = await oc.client.lease_update(
        lease_id=lease_id,
        action=params.lease_action,
        ttl_s=params.ttl_s,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    if (
        params.lease_action == "renew"
        and oc.worker_record is None
        and oc.lease is not None
        and oc.lease.lease_id == lease_id
        and _same_lease(oc.controller.direct_lease, oc.lease)
    ):
        renewed_ttl_s = _extract_lease_ttl_s(
            result,
            fallback_ttl_s=params.ttl_s if params.ttl_s is not None else oc.lease.ttl_s,
        )
        if renewed_ttl_s is not None:
            updated = replace(
                oc.lease,
                ttl_s=renewed_ttl_s,
                expires_at_mono=time.monotonic() + float(renewed_ttl_s),
            )
            oc.lease = updated
            oc.controller.direct_lease = updated
    oc.record_event(
        "lease_updated",
        summary=f"Updated lease {lease_id} ({params.lease_action})",
        data={"lease_id": lease_id, "action": params.lease_action, "ttl_s": params.ttl_s},
    )
    return _ok_result(
        content=[TextContent(text=f"Updated lease {lease_id} ({params.lease_action}).")],
        details=result,
    )


async def _op_lease_release(oc: _OpContext) -> ToolResult:
    if oc.worker_record is None and oc.lease is None and oc.params.lease_id is None:
        oc.controller.pending_direct_cursor_scope = None
        return _ok_result(
            content=[TextContent(text="No active desktop lease to release.")],
            details={
                "released": True,
                "already_released": True,
                "lease_id": None,
            },
        )
    released_id = oc.effective_lease_id
    try:
        result = await oc.client.lease_release(
            lease_id=released_id,
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
        )
    except ComputerHostError as exc:
        # Releasing this session's own already-expired bound lease is idempotent:
        # clear local state so subsequent calls start clean. Explicit lease_id
        # calls, unbound calls, user_interrupted, owner mismatches, and policy
        # denials continue to surface errors normally.
        if oc.params.lease_id is None and oc.lease is not None and exc.code in _EXPIRED_LEASE_CODES:
            oc.clear_bound_lease()
            oc.lease = None
            if oc.worker_record is None:
                oc.controller.pending_direct_cursor_scope = None
            oc.record_event(
                "lease_released",
                summary=f"Lease {released_id or 'active'} already expired; cleared",
                data={"lease_id": released_id, "already_expired": True},
            )
            return _ok_result(
                content=[TextContent(text="Desktop lease already expired; cleared.")],
                details={
                    "released": True,
                    "already_expired": True,
                    "lease_id": released_id,
                },
            )
        raise
    oc.clear_bound_lease()
    if oc.worker_record is None:
        oc.controller.pending_direct_cursor_scope = None
    oc.record_event(
        "lease_released",
        summary=f"Released lease {released_id or 'active'}",
        data={"lease_id": released_id},
    )
    return _ok_result(
        content=[TextContent(text="Released desktop lease.")],
        details=result,
    )


async def _op_permissions_guide(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.permission:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='permissions_guide' requires permission.",
        )
    result = await oc.client.permissions_guide(
        permission=params.permission,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    return _ok_result(
        content=[
            TextContent(
                text=(
                    f"Permission {result.get('permission', params.permission)}: "
                    f"state={result.get('state', 'unknown')}, "
                    f"restart_required={result.get('restart_required', False)}. "
                    f"{result.get('instructions', '')}"
                ).strip()
            )
        ],
        details=result,
    )


def _resolve_authorized_worker_controller(
    oc: _OpContext, worker_id: str
) -> tuple[ComputerUseWorkerController | None, ToolResult | None]:
    """Resolve ``worker_id`` on the caller's controller or authorized executive cross-session.

    Allows steering/inspecting a worker owned by another session ONLY when
    ``record.executive_session_id == oc.session_id`` or
    ``record.session_id == oc.session_id``; denies arbitrary cross-session access.
    """
    local = oc.controller.get_record(worker_id)
    if local is not None:
        return oc.controller, None
    found = find_live_worker(worker_id, config_dir=oc.controller.config_dir)
    if found is None:
        return oc.controller, None
    target_ctrl, target_rec = found
    if target_rec.session_id == oc.session_id or target_rec.executive_session_id == oc.session_id:
        return target_ctrl, None
    return (
        None,
        _error_result(
            ErrorCode.PERMISSION_DENIED.value,
            f"session {oc.session_id!r} is not authorized to access worker {worker_id!r}.",
        ),
    )


async def _op_worker_start(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.goal:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='worker_start' requires goal.",
        )
    if params.window_id and not params.app_id:
        return _error_result(ErrorCode.INVALID_REQUEST.value, "A window requires an app_id.")
    target = Target(app_id=params.app_id, window_id=params.window_id) if params.app_id else None
    if target:
        decision = oc.policy.check_target(
            target, session_id=oc.session_id, allowed_app_ids=oc.effective_allowed_apps
        )
        if not decision.allowed:
            return _policy_denied_result(decision, session_id=oc.session_id)
    try:
        record = await oc.controller.start(
            goal=params.goal,
            target=target,
            # The enclosing tool's allowlist is a ceiling, not a multi-app worker request.
            app_ids=(
                [target.app_id] if target and params.app_ids is None else oc.effective_allowed_apps
            ),
            lease_mode=params.lease_mode,
            cursor_scope=params.cursor_scope,
            max_steps=params.max_steps or DEFAULT_WORKER_MAX_STEPS,
            executive_session_id=params.executive_session_id,
            parent_allowed_app_ids=oc.parent_allowed_app_ids,
        )
    except ExecutiveAuthorizationError as exc:
        return _error_result(ErrorCode.PERMISSION_DENIED.value, str(exc))
    snap = record.snapshot()
    return _ok_result(
        content=[
            TextContent(
                text=(
                    f"Started computer worker {record.worker_id} "
                    f"(state={record.state}, max_steps={record.max_steps}"
                    + (f", lease={record.lease_id}" if record.lease_id else "")
                    + "). "
                    "Peer with op='worker_status' (pass wait_s=15 to await progress/completion "
                    "without polling) or steer with op='worker_steer'."
                )
            )
        ],
        details=snap,
    )


async def _op_worker_status(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.worker_id:
        workers = oc.controller.list_workers()
        return _ok_result(
            content=[
                TextContent(
                    text=f"{len(workers)} computer worker(s): "
                    + ", ".join(f"{w['worker_id']}({w['state']})" for w in workers)
                )
            ],
            details={"workers": workers},
        )
    target_ctrl, refusal = _resolve_authorized_worker_controller(oc, params.worker_id)
    if refusal is not None:
        return refusal
    assert target_ctrl is not None
    if params.wait_s is not None and params.wait_s > 0.0:
        snap = await target_ctrl.wait_status(
            params.worker_id,
            wait_s=params.wait_s,
            from_step=params.from_step,
            to_step=params.to_step,
            tail=params.tail,
            after_seq=params.after_seq,
        )
    else:
        snap = target_ctrl.status(
            params.worker_id,
            from_step=params.from_step,
            to_step=params.to_step,
            tail=params.tail,
            after_seq=params.after_seq,
        )
    traj = snap.get("trajectory", {})
    events = traj.get("events", [])
    lines = [
        f"Worker {snap['worker_id']}: state={snap['state']} "
        f"gen={snap['generation']} steps={snap['step_count']}/{snap['max_steps']} "
        f"lease={snap['lease_id'] or 'none'}"
    ]
    pending_esc = snap.get("pending_escalation")
    if isinstance(pending_esc, Mapping):
        lines.append(
            f"Pending escalation {pending_esc.get('escalation_id')}: "
            f"{pending_esc.get('question')}"
        )
    if snap.get("final_summary"):
        lines.append(f"Summary: {snap['final_summary']}")
    if snap.get("last_error"):
        lines.append(f"Last error: {snap['last_error']}")
    for ev in events:
        lines.append(f"  [seq={ev['seq']} step={ev['step']} {ev['event_type']}] {ev['summary']}")
    return _ok_result(content=[TextContent(text="\n".join(lines))], details=snap)


async def _op_worker_steer(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.worker_id or not params.command:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='worker_steer' requires worker_id and command.",
        )
    if params.command not in ("instruct", "pause", "resume", "cancel"):
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='worker_steer' command must be one of instruct, pause, resume, cancel.",
        )
    target_ctrl, refusal = _resolve_authorized_worker_controller(oc, params.worker_id)
    if refusal is not None:
        return refusal
    assert target_ctrl is not None
    try:
        snap = await target_ctrl.steer(
            params.worker_id,
            command=params.command,
            instruction=params.instruction,
            escalation_id=params.escalation_id,
        )
    except StaleEscalationError:
        return ToolResult(
            tool_call_id=_CURRENT_CALL_ID.get(),
            tool_name="computer",
            content=[TextContent(text=json.dumps({"ok": False, "error": "stale_escalation"}))],
            is_error=True,
            details={"ok": False, "error": "stale_escalation"},
        )
    return _ok_result(
        content=[
            TextContent(
                text=(
                    f"Steered worker {snap['worker_id']} ({params.command}, "
                    f"generation={snap['generation']}, state={snap['state']})."
                )
            )
        ],
        details=snap,
    )


async def _op_worker_stop(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.worker_id:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='worker_stop' requires worker_id.",
        )
    target_ctrl, refusal = _resolve_authorized_worker_controller(oc, params.worker_id)
    if refusal is not None:
        return refusal
    assert target_ctrl is not None
    snap = await target_ctrl.stop(params.worker_id)
    return _ok_result(
        content=[TextContent(text=f"Stopped worker {snap['worker_id']} (state={snap['state']}).")],
        details=snap,
    )


async def _op_ask_executive(oc: _OpContext) -> ToolResult:
    """Worker-only escalation ping to the Layer-2 Executive session."""
    if oc.worker_record is None:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "ask_executive is worker-only.",
        )
    question = (oc.params.question or "").strip()
    if not question:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='ask_executive' requires a non-empty question.",
        )
    outcome = await oc.controller.ask_executive(
        oc.worker_record,
        question=question,
        context_summary=(oc.params.context_summary or "").strip(),
    )
    if not outcome.get("ok"):
        return ToolResult(
            tool_call_id=_CURRENT_CALL_ID.get(),
            tool_name="computer",
            content=[TextContent(text=json.dumps(outcome))],
            is_error=True,
            details=outcome,
        )
    payload_json = json.dumps(outcome)
    return _ok_result(
        content=[
            TextContent(
                text=(
                    f"{payload_json}\n"
                    "Executive answered. Re-acquire your desktop lease and re-observe "
                    "before executing the next action."
                )
            )
        ],
        details=outcome,
    )


async def _op_record_start(oc: _OpContext) -> ToolResult:
    from local_operator.paths import config_dir as default_config_dir
    from local_operator.tools.confinement import confinement_of

    params = oc.params
    cfg_dir = (
        oc.controller._config_dir or _resolve_config_dir(oc.active_ctx) or default_config_dir()
    )
    cwd = (
        Path(oc.active_ctx.cwd) if (oc.active_ctx is not None and oc.active_ctx.cwd) else Path.cwd()
    )
    raw_session_id: str | None = None
    if oc.active_ctx is not None and oc.active_ctx.session_id:
        raw_session_id = oc.active_ctx.session_id
    elif oc.controller.session_id and oc.controller.session_id not in ("anonymous",):
        raw_session_id = oc.controller.session_id

    # 1. Validate options and enforce ComputerPolicyStore BEFORE resolving/creating
    #    any recording directory so policy refusals leave zero filesystem side effects.
    record_events = True if params.record_events is None else params.record_events
    options = validate_record_start_options(
        scope=params.scope,
        app_id=params.app_id,
        window_id=params.window_id,
        fps=params.fps,
        max_width=params.max_width,
        show_cursor=params.show_cursor,
        timeout_s=params.timeout_s,
        max_bytes=params.max_bytes,
        record_events=record_events,
    )

    target_app_id = options["app_id"]
    target_window_id = options["window_id"]
    if target_app_id is not None:
        decision = oc.policy.check_target(
            Target(app_id=target_app_id, window_id=target_window_id),
            session_id=oc.session_id,
            allowed_app_ids=oc.effective_allowed_apps,
        )
        if not decision.allowed:
            return _policy_denied_result(decision, session_id=oc.session_id)
    else:
        # Display scope or window_id-only calls still read ComputerPolicyStore
        # fail-closed so corrupt, unreadable, or symlinked policy files always
        # block before any directory creation or host RPC.
        try:
            oc.policy.list_blocked_apps()
        except PolicyError as exc:
            return _error_result(exc.code.value, exc.message)
        if oc.effective_allowed_apps is not None:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                "a narrowed app_ids scope requires an explicit allowed app_id for record_start.",
            )

    # 2. Enforce session confinement and read-only path preconditions BEFORE any
    #    directory creation or host RPC.
    explicit_path = bool((params.path or "").strip())
    confinement = confinement_of(oc.active_ctx)
    pinned_instance: str | None = None
    if explicit_path:
        resolved_path = resolve_recording_path(
            params.path,
            cwd=cwd,
            config_dir=cfg_dir,
            session_id=raw_session_id,
            check_sidecar=options["record_events"],
        )
        if confinement is not None:
            denial = confinement.path_denial(resolved_path, resolvable=True)
            if denial is not None:
                return _error_result(ErrorCode.POLICY_DENIED.value, denial)
    else:
        if confinement is not None:
            try:
                default_target_dir = cfg_dir.expanduser().resolve() / COMPUTER_RECORDINGS_DIRNAME
                resolvable = True
            except (OSError, RuntimeError):
                default_target_dir = cfg_dir / COMPUTER_RECORDINGS_DIRNAME
                resolvable = False
            denial = confinement.path_denial(default_target_dir, resolvable=resolvable)
            if denial is not None:
                return _error_result(ErrorCode.POLICY_DENIED.value, denial)
        # Validate default recording directory preconditions without creating it yet.
        validate_default_recording_dir(cfg_dir)
        # Verify host capability BEFORE creating <cfg_dir>/computer-recordings/ so
        # unsupported or unavailable hosts leave zero disk side effects.
        pinned_instance = await oc.client.require_screen_recording_capability(
            session_id=oc.session_id,
            turn_id=oc.turn_id,
            worker_id=oc.worker_id,
        )
        resolved_path = resolve_recording_path(
            None,
            cwd=cwd,
            config_dir=cfg_dir,
            session_id=raw_session_id,
            check_sidecar=options["record_events"],
        )
        if confinement is not None:
            denial = confinement.path_denial(resolved_path, resolvable=True)
            if denial is not None:
                return _error_result(ErrorCode.POLICY_DENIED.value, denial)

    validated = validate_record_start_args(
        path=resolved_path,
        scope=options["scope"],
        app_id=target_app_id,
        window_id=target_window_id,
        fps=options["fps"],
        max_width=options["max_width"],
        show_cursor=options["show_cursor"],
        timeout_s=options["timeout_s"],
        max_bytes=options["max_bytes"],
        record_events=options["record_events"],
    )

    result = await oc.client.record_start(
        path=validated["path"],
        scope=validated["scope"],
        app_id=target_app_id,
        window_id=target_window_id,
        fps=validated["fps"],
        max_width=validated["max_width"],
        show_cursor=validated["show_cursor"],
        timeout_s=validated["timeout_s"],
        max_bytes=validated["max_bytes"],
        record_events=validated["record_events"],
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
        pinned_instance=pinned_instance,
    )
    return _ok_result(
        content=[TextContent(text=format_record_start_result(result))],
        details=result.model_dump(mode="json"),
    )


async def _op_record_stop(oc: _OpContext) -> ToolResult:
    recording_id = clean_optional_id("recording_id", oc.params.recording_id)
    result = await oc.client.record_stop(
        recording_id=recording_id,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    return _ok_result(
        content=[TextContent(text=format_record_stop_result(result))],
        details=result.model_dump(mode="json"),
    )


async def _op_record_status(oc: _OpContext) -> ToolResult:
    result = await oc.client.record_status(
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    return _ok_result(
        content=[TextContent(text=format_record_status_result(result))],
        details=result.model_dump(mode="json"),
    )


_OP_HANDLERS: dict[str, Callable[[_OpContext], Any]] = {
    "status": _op_status,
    "apps": _op_apps,
    "observe": _op_observe,
    "ground": _op_ground,
    "act": _op_act,
    "batch": _op_batch,
    "command": _op_command,
    "lease_acquire": _op_lease_acquire,
    "lease_update": _op_lease_update,
    "lease_release": _op_lease_release,
    "permissions_guide": _op_permissions_guide,
    "record_start": _op_record_start,
    "record_stop": _op_record_stop,
    "record_status": _op_record_status,
    "worker_start": _op_worker_start,
    "worker_status": _op_worker_status,
    "worker_steer": _op_worker_steer,
    "worker_stop": _op_worker_stop,
    "ask_executive": _op_ask_executive,
}


def _computer_platform_supported() -> bool:
    """True on desktop platforms Local Operator Computer ships for."""
    return sys.platform in ("darwin", "win32", "linux")


def _computer_host_unavailable_result(
    message: str,
    *,
    params: ComputerParams,
    config_dir: Path | None,
) -> ToolResult:
    """Structured setup error when the companion is absent or cannot be launched.

    The tool stays advertised even without a staged binary, so the call carries
    the setup guidance instead of vanishing from the inventory.
    """
    from local_operator.computer_use.backend import discover_companion_path

    setup: dict[str, Any] = {
        "kind": "computer_companion_unavailable",
        "operation": params.op,
        "error": message,
        "staged_path": str(discover_companion_path()),
        "start_command": "lop computer start",
        "status_command": "lop computer status",
        "install_hint": (
            "Install or repair Local Operator Computer from the desktop app, then run "
            "'lop computer start'; 'lop computer status' stays read-only."
        ),
        "guide_route": "/v1/desktop/computer/permissions/guide",
        "can_resume_after_setup": True,
    }
    if config_dir is not None:
        setup["config_dir"] = str(config_dir)
    return _error_result(
        ErrorCode.HOST_UNAVAILABLE.value,
        f"Local Operator Computer is unavailable ({message}). Run 'lop computer status' "
        "for setup details.",
        details={"setup": setup},
    )


def _worker_call_refusal(
    controller: ComputerUseWorkerController,
    record: ComputerUseWorkerRecord,
    op: str,
) -> ToolResult | None:
    """Refuse a worker's ``computer`` op while its record cannot act.

    The worker child is an ordinary background subagent with the standard
    ``computer`` tool, so this is the ONE place a worker record's state, step
    budget and steering-generation fence gate desktop work (the deleted
    restricted surface used to gate every tool call). ``ask_executive`` is
    exempt: it is how a waiting worker speaks.
    """
    if op == "ask_executive":
        return None
    if record.state == "cancelled":
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            "Worker has been cancelled. Release any lease and stop immediately.",
        )
    if record.state == "waiting_executive":
        eid = (
            record.pending_escalation.escalation_id
            if record.pending_escalation is not None
            else "pending"
        )
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            f"Worker is waiting for the Executive session to answer escalation {eid}. "
            "Do not execute desktop actions; call ask_executive only once and wait.",
        )
    if record.state == "paused":
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            "Worker is paused and its desktop lease has been released. "
            "Do not execute desktop actions until resumed.",
        )
    if record.state == "interrupted":
        return _error_result(
            ErrorCode.USER_INTERRUPTED.value,
            "Desktop control was interrupted by physical human input "
            "(user_interrupted). Stop acting and report current state; "
            "never auto-resume.",
        )
    if record.step_count >= record.max_steps:
        return _error_result(
            ErrorCode.POLICY_DENIED.value,
            f"Worker reached max_steps ({record.max_steps}). "
            "Release the lease and summarize current progress.",
        )
    stale_notice = controller.consume_stale_generation(record)
    if stale_notice is not None:
        return _error_result(ErrorCode.STALE_OBSERVATION.value, stale_notice)
    return None


def build_computer_tool(
    context: ToolContext | None,
    *,
    worker_record: ComputerUseWorkerRecord | None = None,
    allowed_app_ids: Sequence[str] | None = None,
    controller_override: ComputerUseWorkerController | None = None,
) -> AgentTool | None:
    """Build the ``computer`` AgentTool (always available on supported platforms).

    Advertisement is not gated on ``run/computer-use/host.json``: the first
    real call auto-starts the staged companion, and a missing binary returns a
    structured setup error from the call rather than dropping the tool.
    """
    if controller_override is None and not _computer_platform_supported():
        return None

    schema = ComputerParams.model_json_schema()

    # Reuse one fallback controller per tool instance when neither
    # controller_override nor context.computer_worker is attached, so cached
    # observations and the pooled HTTP/1.1 client persist across calls.
    fallback_controllers: dict[tuple[str, str], ComputerUseWorkerController] = {}

    def _get_controller(active_ctx: ToolContext | None) -> ComputerUseWorkerController:
        if controller_override is not None:
            return controller_override
        if active_ctx is not None:
            existing = getattr(active_ctx, "computer_worker", None) or getattr(
                active_ctx, "computer_worker_controller", None
            )
            if isinstance(existing, ComputerUseWorkerController):
                return existing
        resolved_cfg = _resolve_config_dir(active_ctx)
        session_dir = (
            Path(active_ctx.session_dir)
            if (active_ctx is not None and active_ctx.session_dir)
            else None
        )
        session_id = (active_ctx.session_id if active_ctx is not None else "") or "anonymous"
        cache_key = (session_id, str(resolved_cfg or ""))
        cached = fallback_controllers.get(cache_key)
        if cached is not None:
            return cached
        created = ComputerUseWorkerController(
            session_id=session_id,
            config_dir=resolved_cfg,
            session_dir=session_dir,
        )
        fallback_controllers[cache_key] = created
        return created

    async def execute_computer(
        tool_call_id: str,
        raw_params: dict[str, Any],
        signal: Any = None,
        on_update: Any = None,
        call_context: ToolContext | None = None,
    ) -> ToolResult:
        del signal, on_update
        call_id_token = _CURRENT_CALL_ID.set(tool_call_id)
        try:
            return await _execute_computer_inner(raw_params, call_context)
        finally:
            _CURRENT_CALL_ID.reset(call_id_token)

    async def _execute_computer_inner(
        raw_params: dict[str, Any],
        call_context: ToolContext | None,
    ) -> ToolResult:
        active_ctx = call_context or context
        try:
            params = ComputerParams.model_validate(raw_params)
        except ValidationError as exc:
            return _error_result(ErrorCode.INVALID_REQUEST.value, str(exc))

        if params.op != "worker_start" and params.executive_session_id is not None:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                "executive_session_id is only accepted on op='worker_start'.",
            )

        controller = _get_controller(active_ctx)
        resolved_worker = worker_record
        if resolved_worker is None and active_ctx is not None:
            # A worker's own subagent runs as an ordinary background child with
            # the standard computer tool, so it carries no worker binding: its
            # job id is the identity that resolves its controller and record.
            # Any other child's job id matches no record.
            job_id = getattr(active_ctx, "job_id", None)
            if isinstance(job_id, str) and job_id:
                found = find_live_worker_by_job(job_id, config_dir=controller.config_dir)
                if found is not None:
                    controller, resolved_worker = found
        if resolved_worker is not None:
            refusal = _worker_call_refusal(controller, resolved_worker, params.op)
            if refusal is not None:
                return refusal
        session_id = (
            (active_ctx.session_id if active_ctx is not None else "")
            or controller.session_id
            or "session"
        )
        turn_id = getattr(active_ctx, "send_turn_id", None) if active_ctx is not None else None
        if resolved_worker is not None:
            # Cleanup runs under the assigning controller, not the child transcript id.
            session_id = resolved_worker.session_id or session_id
        worker_id = resolved_worker.worker_id if resolved_worker is not None else None
        lease = resolved_worker.lease if resolved_worker else controller.direct_lease
        effective_allowed = _effective_allowed_app_ids(allowed_app_ids, params.app_ids)
        t0 = time.monotonic()

        def _record_worker_event(
            event_type: str,
            *,
            step_delta: int = 0,
            target_app: str | None = None,
            summary: str = "",
            data: dict[str, Any] | None = None,
        ) -> None:
            if resolved_worker is None:
                return
            latency_ms = max(0, int((time.monotonic() - t0) * 1000))
            event = resolved_worker.trajectory.append(
                event_type,
                step_delta=step_delta,
                latency_ms=latency_ms,
                generation=resolved_worker.generation,
                target_app_id=target_app
                or (resolved_worker.target.app_id if resolved_worker.target else None),
                summary=summary,
                data=data,
            )
            resolved_worker.step_count = event.step
            resolved_worker.updated_at = time.time()
            if step_delta > 0:
                resolved_worker.notify_status_change()

        handler = _OP_HANDLERS.get(params.op)
        if handler is None:
            return _error_result(ErrorCode.INVALID_REQUEST.value, f"unknown op: {params.op!r}")

        parent_allowed_tuple = (
            tuple(dict.fromkeys(normalize_app_id(a) for a in allowed_app_ids if str(a).strip()))
            if allowed_app_ids is not None
            else None
        )
        oc = _OpContext(
            params=params,
            active_ctx=active_ctx,
            controller=controller,
            client=controller.client,
            policy=controller.policy_store,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            worker_record=resolved_worker,
            lease=lease,
            effective_allowed_apps=effective_allowed,
            record_event=_record_worker_event,
            navigation=(
                resolved_worker.navigation if resolved_worker else controller.navigation_turn()
            ),
            parent_allowed_app_ids=parent_allowed_tuple,
        )

        try:
            refusal = oc.bind_lease()
            if refusal is not None:
                return refusal
            if worker_record and params.op in ("lease_acquire", "lease_release"):
                # Pause/cancel must see a lease even while its preflight was in flight.
                async with worker_record._lease_lock:
                    # Missing permissions must not strand exclusive control. The
                    # owner may give it back, never take a new lease while waiting.
                    active = worker_record.state in ("starting", "running")
                    yielding = (
                        worker_record.state == "waiting_approval"
                        and params.op == "lease_release"
                        and lease is not None
                    )
                    if worker_record.lease is not lease or not (active or yielding):
                        return _error_result(ErrorCode.POLICY_DENIED.value, "Worker lease changed.")
                    return await handler(oc)
            return await handler(oc)
        except ComputerHostError as exc:
            _record_worker_event(
                "host_error",
                target_app=params.app_id,
                summary=f"{exc.code}: {exc.message}",
                data={"code": exc.code, "details": exc.details},
            )
            oc.handle_lease_error(exc.code)
            handoff: dict[str, Any] | None = None
            worker_app_id = (
                worker_record.target.app_id
                if (worker_record is not None and worker_record.target is not None)
                else None
            )
            handoff_app_id = (
                str(exc.details.get("app_id") or params.app_id or worker_app_id or "") or None
            )
            if exc.code == ErrorCode.PERMISSION_DENIED.value:
                handoff = _build_permission_handoff(
                    reason="os_permission_missing",
                    missing_permissions=_extract_missing_permissions(exc.details, params),
                    app_id=handoff_app_id,
                    session_id=session_id,
                )
            return _error_result(
                exc.code,
                _format_host_error_message(exc.code, exc.message, exc.details),
                details=exc.details,
                permission_handoff=handoff,
            )
        except ComputerHostUnreachable as exc:
            return _computer_host_unavailable_result(
                str(exc),
                params=params,
                config_dir=_resolve_config_dir(active_ctx),
            )
        except (KeyError, ValueError) as exc:
            return _error_result(ErrorCode.INVALID_REQUEST.value, str(exc))

    return AgentTool(
        name="computer",
        label="Computer",
        describe_approval=_describe_computer_approval,
        description=(
            "Drive native desktop apps via the Computer companion. AX-first (auto-screenshots "
            "sparse AX), pointer/key/type actions, batches, NL `command`. No prior observe on "
            "'direct_actions' hosts (click/type/key/scroll/drag take display coords); else "
            "observe first. Leases; steerable workers (executive_session_id/ask_executive). "
            "Use `browser` for web, `bash`/`console` for terminals. "
            "background=one-window AX; input=foreground. `guide://computer`."
        ),
        parameters=schema,
        approval_tier="exec",
        call_approval_tier=_computer_tier_for,
        concurrency="shared",
        resource_keys=_computer_resource_keys,
        interruptible=False,
        execute=execute_computer,
    )


__all__ = [
    "DEFAULT_AUTO_DIRECT_INPUT_TTL_S",
    "DIRECT_LEASE_SLIDING_RENEW_WINDOW_S",
    "READ_ONLY_OPS",
    "ComputerOp",
    "ComputerParams",
    "build_computer_tool",
    "format_ax_tree",
]
