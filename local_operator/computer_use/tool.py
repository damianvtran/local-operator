"""First-class ``computer`` builtin tool with per-action Guardrails & policy.

Provides one op-based tool surface covering:

* Direct host inspection & automation: ``status``, ``apps``, ``observe``,
  ``act``, ``batch``, ``lease_acquire``, ``lease_release``,
  ``permissions_guide``.
* Fast steerable background worker orchestration: ``worker_start``,
  ``worker_status``, ``worker_steer``, ``worker_stop``.

Security & UX invariants enforced at every call:

1. **Strict ``agent_tool`` silence:** Every RPC sent by this tool uses
   :class:`ComputerHostClient`, which unconditionally stamps
   ``invocation_source="agent_tool"`` and never carries the private control key
   (``permissions_guide`` always passes ``open=False``).
2. **Per-action Guardrails & Policy on ``batch``:** NEVER dispatches an
   unchecked batch. Every concrete action inside ``batch`` is individually
   schema-validated, checked against cached (merged) observation geometry /
   refs, checked against :class:`ComputerPolicyStore` (hard deny-list +
   narrowed ``app_ids`` + anti-spoofing target identity match + ``secure_input``
   + signed per-app approval), verified through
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
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
)
from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    is_hard_denied_node,
    normalize_app_id,
)
from local_operator.computer_use.protocol import (
    AxAction,
    ComputerAction,
    ErrorCode,
    Frame,
    Node,
    Observation,
    Target,
    Tree,
    apply_tree_diff,
    validate_action,
    validate_action_for_observation,
)
from local_operator.computer_use.worker import (
    DEFAULT_WORKER_MAX_STEPS,
    WORKER_ALLOWED_COMPUTER_OPS,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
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
    "act",
    "batch",
    "lease_acquire",
    "lease_release",
    "permissions_guide",
    "worker_start",
    "worker_status",
    "worker_steer",
    "worker_stop",
]

READ_ONLY_OPS: frozenset[str] = frozenset(
    {"status", "observe", "permissions_guide", "worker_status"}
)


class ComputerParams(BaseModel):
    """Flat, op-discriminated parameters for the ``computer`` tool."""

    model_config = ConfigDict(extra="forbid")

    op: ComputerOp = Field(
        description=(
            "Operation: status, apps, observe, act, batch, lease_acquire, lease_release, "
            "permissions_guide, worker_start, worker_status, worker_steer, worker_stop."
        )
    )
    # Target / apps fields
    operation: Literal["list", "focus", "launch"] | None = Field(
        default=None, description="For op='apps': list, focus, or launch."
    )
    app_id: str | None = Field(
        default=None,
        description="Target application bundle/process id (e.g. 'com.apple.TextEdit').",
    )
    window_id: str | None = Field(default=None, description="Optional window id within app_id.")
    # Observe / lease fields
    mode: str | None = Field(
        default=None,
        description=(
            "For observe: ax, ax_diff, window_screenshot, screenshot. "
            "For lease_acquire: input or stream."
        ),
    )
    base_observation_id: str | None = Field(
        default=None, description="Previous observation_id for mode='ax_diff'."
    )
    max_depth: int | None = Field(default=None, ge=1, le=64, description="AX traversal depth.")
    line_budget: int | None = Field(default=None, ge=1, le=4000, description="AX line budget.")
    scale: float | None = Field(default=None, gt=0.0, le=4.0, description="Screenshot scale.")
    lease_mode: Literal["input", "stream"] | None = Field(
        default=None, description="For op='lease_acquire': 'input' or 'stream'."
    )
    lease_id: str | None = Field(default=None, description="Active desktop lease id.")
    ttl_s: int | None = Field(default=None, ge=5, le=300, description="Lease TTL seconds.")
    # Act / batch fields
    action: dict[str, Any] | None = Field(
        default=None, description="Single action object for op='act'."
    )
    actions: list[dict[str, Any]] | None = Field(
        default=None, description="Ordered action objects for op='batch' (same observation_id)."
    )
    settle: Literal["none", "change", "idle"] = Field(
        default="change", description="Post-action settle policy for act/batch."
    )
    return_diff: bool = Field(
        default=False,
        description="For act/batch: include a compact post-action AX diff observation.",
    )
    # Permissions guide
    permission: Literal["accessibility", "screen_recording", "microphone", "input"] | None = Field(
        default=None, description="Permission name for op='permissions_guide'."
    )
    # Worker orchestration & narrowing scope fields
    goal: str | None = Field(default=None, description="Task goal for op='worker_start'.")
    app_ids: list[str] | None = Field(
        default=None,
        description="Narrowing-only app_id allowlist for direct ops and worker_start.",
    )
    max_steps: int | None = Field(
        default=None, ge=1, le=200, description="Step cap for op='worker_start'."
    )
    worker_id: str | None = Field(
        default=None, description="Worker id for worker_status/worker_steer/worker_stop."
    )
    from_step: int | None = Field(default=None, ge=0, description="Trajectory start step.")
    to_step: int | None = Field(default=None, ge=0, description="Trajectory end step.")
    tail: int | None = Field(default=None, ge=1, le=500, description="Last N trajectory events.")
    after_seq: int | None = Field(
        default=None, ge=0, description="Return trajectory events with seq > after_seq."
    )
    command: Literal["instruct", "pause", "resume", "cancel"] | None = Field(
        default=None, description="Steer command for op='worker_steer'."
    )
    instruction: str | None = Field(default=None, description="Instruction text for worker_steer.")


def _computer_tier_for(args: Mapping[str, Any]) -> Literal["read", "write", "exec"]:
    op = str(args.get("op") or "").strip()
    if op in READ_ONLY_OPS:
        return "read"
    if op == "apps" and (args.get("operation") or "list") == "list":
        return "read"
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
    if op == "worker_start":
        goal = str(args.get("goal") or "")[:80]
        return f"computer worker_start: {goal}"
    return f"computer {op}" + (f" ({app_id})" if app_id else "")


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


def _decode_frame_to_image_content(
    frame: Frame,
    *,
    worker_record: ComputerUseWorkerRecord | None = None,
    observation_id: str = "",
) -> tuple[ImageContent | None, str | None]:
    """Decode base64 screenshot frame into bounded ImageContent off the event loop."""
    if not frame.data_b64:
        return None, None
    try:
        raw = base64.b64decode(frame.data_b64.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None, "[screenshot error: invalid base64 frame data]"
    if not raw:
        return None, "[screenshot error: empty frame data]"

    from local_operator.imaging import (
        IMAGE_INGEST_MAX_EDGE,
        IMAGE_MAX_EDGE,
        IMAGE_SCREEN_MAX_EDGE,
        bound_image_for_model,
    )
    from local_operator.media import sniff_image

    info = sniff_image(raw)
    if info is None:
        return None, f"[screenshot error: unrecognized image bytes ({len(raw)} bytes)]"

    max_edge = min(IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE, IMAGE_MAX_EDGE)
    try:
        payload, wire_mime, summary = bound_image_for_model(raw, info, max_edge=max_edge)
    except ValueError as exc:
        return None, f"[screenshot error: cannot decode frame ({exc})]"

    source_sha256 = hashlib.sha256(raw).hexdigest()
    if worker_record is not None:
        try:
            worker_record.trajectory.save_screenshot_artifact(
                frame_id=frame.frame_id,
                observation_id=observation_id or "obs",
                raw_bytes=raw,
                mime_type=wire_mime,
                width=frame.geometry.model_visible.width,
                height=frame.geometry.model_visible.height,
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
            f"model_visible={frame.geometry.model_visible.width}"
            f"x{frame.geometry.model_visible.height} "
            f"native={frame.geometry.native.width}x{frame.geometry.native.height} ({summary})]"
        ),
    )


def _strip_frame_b64(payload: dict[str, Any]) -> dict[str, Any]:
    """Never return raw base64 screenshot strings in tool text or details."""
    cleaned = dict(payload)
    frame = cleaned.get("frame")
    if isinstance(frame, Mapping) and "data_b64" in frame:
        fcopy = dict(frame)
        fcopy.pop("data_b64", None)
        cleaned["frame"] = fcopy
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
        base = {normalize_app_id(item) for item in closure_allowed if item.strip()}
        narrow = {normalize_app_id(item) for item in param_allowed if item.strip()}
        return sorted(base & narrow)
    chosen = closure_allowed if closure_allowed is not None else param_allowed
    assert chosen is not None
    return sorted({normalize_app_id(item) for item in chosen if item.strip()})


def _cache_merged_observation(
    controller: ComputerUseWorkerController,
    observation: Observation,
    *,
    fallback_base_id: str | None = None,
) -> Observation:
    """Merge ``ax_diff`` trees onto their cached base tree before caching.

    Preserves surviving element refs AND unchanged ``AXSecureTextField`` /
    ``redacted=True`` nodes across incremental diff observations.
    """
    merged = observation
    if observation.tree is not None and observation.tree.kind == "diff":
        base_id = observation.tree.base_observation_id or fallback_base_id
        base_raw = controller.get_cached_observation(base_id) if base_id else None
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


def _error_result(
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> ToolResult:
    payload: dict[str, Any] = {"ok": False, "code": code, "message": message}
    if details:
        payload["details"] = details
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
                obs_app_id = maybe_app.strip()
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

    # Anti-spoofing check: if caller supplies app_id AND cached observation names
    # a target app_id, they MUST match (fail closed).
    if (
        target_app_id is not None
        and target_app_id.strip()
        and obs_app_id is not None
        and normalize_app_id(target_app_id) != normalize_app_id(obs_app_id)
    ):
        return None, _error_result(
            ErrorCode.POLICY_DENIED.value,
            f"target app_id {target_app_id!r} does not match cached observation target "
            f"{obs_app_id!r}; refused to prevent target-app spoofing.",
            details={"app_id": target_app_id, "observation_app_id": obs_app_id},
        )

    resolved_app = (
        target_app_id.strip() if isinstance(target_app_id, str) and target_app_id.strip() else None
    ) or obs_app_id
    if not resolved_app:
        return None, _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "target app_id is required (pass app_id or observe the target app first).",
        )

    resolved_window = (
        target_window_id.strip()
        if isinstance(target_window_id, str) and target_window_id.strip()
        else None
    ) or obs_window_id
    resolved_target = Target(app_id=resolved_app, window_id=resolved_window)

    decision = policy.check_target(
        resolved_target,
        session_id=session_id,
        allowed_app_ids=allowed_app_ids,
        node=target_node,
        is_secure_input=is_secure_input,
        window_title=window_title,
    )
    if not decision.allowed:
        return None, _error_result(
            decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
            decision.reason,
            details={
                "app_id": decision.app_id,
                "requires_approval": decision.requires_approval,
            },
        )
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
    effective_lease_id: str | None
    effective_allowed_apps: list[str] | None
    record_event: Callable[..., None]


async def _op_status(oc: _OpContext) -> ToolResult:
    status = await oc.client.status(
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    perms = status.permissions
    summary = (
        f"Computer host ready ({status.platform}/{status.arch} v{status.app_version}); "
        f"permissions: accessibility={perms.accessibility}, "
        f"screen_recording={perms.screen_recording}, "
        f"microphone={perms.microphone}, input={perms.input}; "
        f"frontmost={status.frontmost_app_id or 'none'}; "
        f"capture_tier={status.capture_tier}; "
        f"active_lease={status.active_lease.lease_id if status.active_lease else 'none'}"
    )
    return _ok_result(
        content=[TextContent(text=summary)],
        details=status.model_dump(mode="json"),
    )


async def _op_apps(oc: _OpContext) -> ToolResult:
    params = oc.params
    operation = params.operation or "list"
    target: Target | None = None
    if operation in ("focus", "launch"):
        if not params.app_id:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"op='apps' operation={operation!r} requires app_id.",
            )
        target = Target(app_id=params.app_id, window_id=params.window_id)
        decision = oc.policy.check_target(
            target,
            session_id=oc.session_id,
            allowed_app_ids=oc.effective_allowed_apps,
        )
        if not decision.allowed:
            return _error_result(
                decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
                decision.reason,
                details={
                    "app_id": decision.app_id,
                    "requires_approval": decision.requires_approval,
                },
            )
    result = await oc.client.apps(
        operation=operation,
        target=target,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
        lease_id=oc.effective_lease_id,
    )
    apps = result.get("apps") or []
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
            front = " [frontmost]" if app.get("frontmost") else ""
            win_count = len(app.get("windows") or [])
            lines.append(
                f"- {app.get('app_id')} ({app.get('name', '')}){front} windows={win_count}"
            )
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
    requested_app_id: str,
) -> ToolResult | None:
    """Re-verify returned observation app_id & window_title before emitting/caching."""
    returned_app = observation.target.app_id if observation.target is not None else requested_app_id
    decision = oc.policy.check_target(
        returned_app,
        session_id=oc.session_id,
        allowed_app_ids=oc.effective_allowed_apps,
        window_title=observation.window_title,
    )
    if not decision.allowed:
        return _error_result(
            decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
            decision.reason,
            details={
                "app_id": decision.app_id,
                "requires_approval": decision.requires_approval,
            },
        )
    return None


async def _op_observe(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.app_id:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='observe' requires app_id.",
        )
    obs_mode = params.mode or "ax"
    if obs_mode not in ("ax", "ax_diff", "window_screenshot", "screenshot"):
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            f"unsupported observe mode: {obs_mode!r}",
        )
    target = Target(app_id=params.app_id, window_id=params.window_id)
    decision = oc.policy.check_target(
        target,
        session_id=oc.session_id,
        allowed_app_ids=oc.effective_allowed_apps,
    )
    if not decision.allowed:
        return _error_result(
            decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
            decision.reason,
            details={
                "app_id": decision.app_id,
                "requires_approval": decision.requires_approval,
            },
        )
    observation: Observation = await oc.client.observe(
        target=target,
        mode=obs_mode,  # type: ignore[arg-type]
        session_id=oc.session_id,
        base_observation_id=params.base_observation_id,
        max_depth=params.max_depth,
        line_budget=params.line_budget,
        scale=params.scale,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
        lease_id=oc.effective_lease_id,
    )
    # Re-check returned observation target & window_title against policy before
    # caching or emitting any content (blocks OS security sheets hosted inside
    # an approved app or unexpected app redirects).
    post_err = _check_returned_observation_policy(oc, observation, requested_app_id=params.app_id)
    if post_err is not None:
        return post_err

    # Cache the merged full tree (for ax_diff ref + redaction retention), while
    # emitting the compact wire tree/diff to the model.
    _cache_merged_observation(
        oc.controller,
        observation,
        fallback_base_id=params.base_observation_id,
    )
    obs_clean = _strip_frame_b64(observation.model_dump(mode="json"))

    obs_app_id = observation.target.app_id if observation.target is not None else params.app_id
    obs_window_id = (
        observation.target.window_id if observation.target is not None else params.window_id
    )
    blocks: list[Content] = []
    text_lines = [
        f"Observation {observation.observation_id} "
        f"(app={obs_app_id}"
        + (f" window={obs_window_id}" if obs_window_id else "")
        + f" mode={observation.mode})"
    ]
    if observation.tree is not None:
        text_lines.append(format_ax_tree(observation.tree, max_lines=params.line_budget or 120))
    if observation.frame is not None:
        img_block, caption = await asyncio.to_thread(
            _decode_frame_to_image_content,
            observation.frame,
            worker_record=oc.worker_record,
            observation_id=observation.observation_id,
        )
        if caption:
            text_lines.append(caption)
        blocks.append(TextContent(text="\n".join(text_lines)))
        if img_block is not None:
            blocks.append(img_block)
    else:
        blocks.append(TextContent(text="\n".join(text_lines)))

    oc.record_event(
        "observe",
        step_delta=1,
        target_app=obs_app_id,
        summary=text_lines[0],
        data={
            "observation_id": observation.observation_id,
            "mode": observation.mode,
            "node_count": len(observation.tree.nodes) if observation.tree else 0,
            "has_frame": observation.frame is not None,
        },
    )
    return _ok_result(content=blocks, details=obs_clean)


async def _resolve_post_diff(
    oc: _OpContext,
    *,
    inline_obs: Observation | None,
    rpc_target: Target,
    base_observation_id: str,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve and cache a compact post-action AX diff when ``return_diff=True``."""
    post_obs = inline_obs
    if post_obs is None:
        try:
            post_obs = await oc.client.observe(
                target=rpc_target,
                mode="ax_diff",
                session_id=oc.session_id,
                base_observation_id=base_observation_id,
                max_depth=oc.params.max_depth,
                line_budget=oc.params.line_budget,
                turn_id=oc.turn_id,
                worker_id=oc.worker_id,
                lease_id=oc.effective_lease_id,
            )
        except Exception:  # noqa: BLE001 - best-effort post-diff never masks action receipt
            logger.debug("post-action ax_diff observe skipped/failed", exc_info=True)
            return None, None

    if (
        _check_returned_observation_policy(oc, post_obs, requested_app_id=rpc_target.app_id)
        is not None
    ):
        return None, None

    _cache_merged_observation(oc.controller, post_obs, fallback_base_id=base_observation_id)
    post_clean = _strip_frame_b64(post_obs.model_dump(mode="json"))
    lines = [f"Post-action observation {post_obs.observation_id} (mode={post_obs.mode})"]
    if post_obs.tree is not None:
        lines.append(format_ax_tree(post_obs.tree, max_lines=oc.params.line_budget or 120))
    return "\n".join(lines), post_clean


async def _op_act(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not isinstance(params.action, dict):
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='act' requires an action object.",
        )
    try:
        parsed_action = validate_action(params.action)
    except ValidationError as exc:
        return _error_result(ErrorCode.INVALID_REQUEST.value, str(exc))

    cached_obs = oc.controller.get_cached_observation(parsed_action.observation_id)
    if cached_obs is not None:
        try:
            validate_action_for_observation(parsed_action, Observation.model_validate(cached_obs))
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

    receipt = await oc.client.act(
        action=parsed_action,
        target=rpc_target,
        settle=params.settle,
        return_diff=params.return_diff,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
        lease_id=oc.effective_lease_id,
    )
    receipt_dump = receipt.model_dump(mode="json")
    detail_suffix = (
        f": {json.dumps(receipt.details, ensure_ascii=False)}" if receipt.details else ""
    )
    text_parts = [
        f"Action {receipt.action_kind} "
        f"{'succeeded' if receipt.ok else 'failed'} "
        f"in {receipt.elapsed_ms:.1f}ms{detail_suffix}"
    ]

    if params.return_diff and receipt.ok:
        diff_text, post_clean = await _resolve_post_diff(
            oc,
            inline_obs=receipt.post_observation,
            rpc_target=rpc_target,
            base_observation_id=parsed_action.observation_id,
        )
        if diff_text:
            text_parts.append(diff_text)
        if post_clean is not None:
            receipt_dump["post_observation"] = post_clean
    elif receipt.post_observation is not None:
        # Strip any inline frame b64 from receipt dump even if return_diff=False.
        receipt_dump["post_observation"] = _strip_frame_b64(
            receipt.post_observation.model_dump(mode="json")
        )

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
    return _ok_result(
        content=[TextContent(text="\n".join(text_parts))],
        details=receipt_dump,
        is_error=not receipt.ok,
    )


async def _op_batch(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.actions:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='batch' requires a non-empty actions list.",
        )

    parsed_actions: list[ComputerAction] = []
    batch_obs_id: str | None = None
    for idx, raw_act in enumerate(params.actions):
        try:
            parsed = validate_action(raw_act)
        except ValidationError as exc:
            return _error_result(
                ErrorCode.INVALID_REQUEST.value,
                f"batch action[{idx}] invalid: {exc}",
                details={
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(params.actions),
                },
            )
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
            return _error_result(
                str(err_details.get("code", ErrorCode.POLICY_DENIED.value)),
                f"batch blocked at action[{idx}]: {err_details.get('message', '')}",
                details={
                    **err_details,
                    "failed_index": idx,
                    "completed": 0,
                    "remaining": len(parsed_actions),
                },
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
    result = await oc.client.batch(
        actions=parsed_actions,
        target=rpc_target,
        settle=params.settle,
        return_diff=params.return_diff,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
        lease_id=oc.effective_lease_id,
    )
    completed = int(result.get("completed", len(parsed_actions)))
    text_parts = [f"Batch completed {completed}/{len(parsed_actions)} action(s)."]

    if params.return_diff and result.get("failed_index") is None and batch_obs_id:
        raw_post = result.get("post_observation")
        inline_post: Observation | None = None
        if isinstance(raw_post, Mapping):
            try:
                inline_post = Observation.model_validate(raw_post)
            except ValidationError:
                inline_post = None
        diff_text, post_clean = await _resolve_post_diff(
            oc,
            inline_obs=inline_post,
            rpc_target=rpc_target,
            base_observation_id=batch_obs_id,
        )
        if diff_text:
            text_parts.append(diff_text)
        if post_clean is not None:
            result = {**result, "post_observation": post_clean}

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
    return _ok_result(
        content=[TextContent(text="\n".join(text_parts))],
        details=result,
    )


async def _op_lease_acquire(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.app_id:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='lease_acquire' requires app_id.",
        )
    lease_mode = params.lease_mode or params.mode or "input"
    if lease_mode not in ("input", "stream"):
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            f"invalid lease mode: {lease_mode!r}; expected 'input' or 'stream'.",
        )
    target = Target(app_id=params.app_id, window_id=params.window_id)
    decision = oc.policy.check_target(
        target,
        session_id=oc.session_id,
        allowed_app_ids=oc.effective_allowed_apps,
    )
    if not decision.allowed:
        return _error_result(
            decision.code.value if decision.code else ErrorCode.POLICY_DENIED.value,
            decision.reason,
            details={
                "app_id": decision.app_id,
                "requires_approval": decision.requires_approval,
            },
        )
    result = await oc.client.lease_acquire(
        mode=lease_mode,  # type: ignore[arg-type]
        target=target,
        ttl_s=params.ttl_s,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    lease_id = result.get("lease_id")
    if isinstance(lease_id, str) and lease_id:
        if oc.worker_record is not None:
            oc.worker_record.lease_id = lease_id
            oc.worker_record.lease_mode = lease_mode  # type: ignore[assignment]
            oc.worker_record.target = target
        else:
            oc.controller.record_direct_lease(lease_id, turn_id=oc.turn_id)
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


async def _op_lease_release(oc: _OpContext) -> ToolResult:
    result = await oc.client.lease_release(
        lease_id=oc.effective_lease_id,
        session_id=oc.session_id,
        turn_id=oc.turn_id,
        worker_id=oc.worker_id,
    )
    if oc.worker_record is not None:
        oc.worker_record.lease_id = None
        oc.worker_record.lease_mode = None
    else:
        oc.controller.record_direct_lease(None)
    oc.record_event(
        "lease_released",
        summary=f"Released lease {oc.effective_lease_id or 'active'}",
        data={"lease_id": oc.effective_lease_id},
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


async def _op_worker_start(oc: _OpContext) -> ToolResult:
    params = oc.params
    if not params.goal:
        return _error_result(
            ErrorCode.INVALID_REQUEST.value,
            "op='worker_start' requires goal.",
        )
    target = Target(app_id=params.app_id, window_id=params.window_id) if params.app_id else None
    record = await oc.controller.start(
        goal=params.goal,
        target=target,
        app_ids=oc.effective_allowed_apps,
        max_steps=params.max_steps or DEFAULT_WORKER_MAX_STEPS,
    )
    snap = record.snapshot()
    return _ok_result(
        content=[
            TextContent(
                text=(
                    f"Started computer worker {record.worker_id} "
                    f"(state={record.state}, max_steps={record.max_steps}). "
                    "Peer with op='worker_status' or steer with op='worker_steer'."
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
    snap = oc.controller.status(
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
    snap = await oc.controller.steer(
        params.worker_id,
        command=params.command,
        instruction=params.instruction,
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
    snap = await oc.controller.stop(params.worker_id)
    return _ok_result(
        content=[TextContent(text=f"Stopped worker {snap['worker_id']} (state={snap['state']}).")],
        details=snap,
    )


_OP_HANDLERS: dict[str, Callable[[_OpContext], Any]] = {
    "status": _op_status,
    "apps": _op_apps,
    "observe": _op_observe,
    "act": _op_act,
    "batch": _op_batch,
    "lease_acquire": _op_lease_acquire,
    "lease_release": _op_lease_release,
    "permissions_guide": _op_permissions_guide,
    "worker_start": _op_worker_start,
    "worker_status": _op_worker_status,
    "worker_steer": _op_worker_steer,
    "worker_stop": _op_worker_stop,
}


def build_computer_tool(
    context: ToolContext | None,
    *,
    worker_mode: bool = False,
    worker_record: ComputerUseWorkerRecord | None = None,
    allowed_app_ids: Sequence[str] | None = None,
    controller_override: ComputerUseWorkerController | None = None,
) -> AgentTool | None:
    """Build the ``computer`` AgentTool (createIf-gated on companion discovery).

    In normal session construction (``worker_mode=False``), returns ``None``
    unless ``run/computer-use/host.json`` is advertisable (FRESH or STALE-alive)
    or a ``controller_override`` was supplied by a harness/test.
    """
    cfg_dir = _resolve_config_dir(context)
    if not worker_mode and controller_override is None:
        if not state_store.advertisable(cfg_dir):
            return None

    schema = ComputerParams.model_json_schema()
    if worker_mode:
        # Narrow op enum strictly to non-recursive ops for ComputerUseWorker children.
        op_prop = schema.get("properties", {}).get("op")
        if isinstance(op_prop, dict):
            op_prop["enum"] = sorted(WORKER_ALLOWED_COMPUTER_OPS)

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

        if worker_mode and params.op not in WORKER_ALLOWED_COMPUTER_OPS:
            return _error_result(
                ErrorCode.POLICY_DENIED.value,
                f"op={params.op!r} is forbidden inside a computer_worker child.",
            )

        controller = _get_controller(active_ctx)
        session_id = (
            (active_ctx.session_id if active_ctx is not None else "")
            or controller.session_id
            or "session"
        )
        turn_id = getattr(active_ctx, "send_turn_id", None) if active_ctx is not None else None
        worker_id = worker_record.worker_id if worker_record is not None else None
        effective_lease_id = params.lease_id or (
            worker_record.lease_id if worker_record is not None else controller.direct_lease_id
        )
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
            if worker_record is None:
                return
            latency_ms = max(0, int((time.monotonic() - t0) * 1000))
            event = worker_record.trajectory.append(
                event_type,
                step_delta=step_delta,
                latency_ms=latency_ms,
                generation=worker_record.generation,
                target_app_id=target_app
                or (worker_record.target.app_id if worker_record.target else None),
                summary=summary,
                data=data,
            )
            worker_record.step_count = event.step
            worker_record.updated_at = time.time()

        handler = _OP_HANDLERS.get(params.op)
        if handler is None:
            return _error_result(ErrorCode.INVALID_REQUEST.value, f"unknown op: {params.op!r}")

        oc = _OpContext(
            params=params,
            active_ctx=active_ctx,
            controller=controller,
            client=controller.client,
            policy=controller.policy_store,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            worker_record=worker_record,
            effective_lease_id=effective_lease_id,
            effective_allowed_apps=effective_allowed,
            record_event=_record_worker_event,
        )

        try:
            return await handler(oc)
        except ComputerHostError as exc:
            _record_worker_event(
                "host_error",
                target_app=params.app_id,
                summary=f"{exc.code}: {exc.message}",
                data={"code": exc.code, "details": exc.details},
            )
            if exc.code == ErrorCode.USER_INTERRUPTED.value and worker_record is not None:
                worker_record.state = "interrupted"
                worker_record.lease_id = None
                worker_record.lease_mode = None
            return _error_result(exc.code, exc.message, details=exc.details)
        except ComputerHostUnreachable as exc:
            return _error_result(ErrorCode.HOST_UNAVAILABLE.value, str(exc))
        except (KeyError, ValueError) as exc:
            return _error_result(ErrorCode.INVALID_REQUEST.value, str(exc))

    return AgentTool(
        name="computer",
        label="Computer",
        describe_approval=_describe_computer_approval,
        description=(
            "Drive native desktop apps via the Local Operator Computer companion "
            "(AX-first observation, single-shot window screenshots, semantic AX and "
            "pointer/keyboard actions, verified batches, leases, and steerable background "
            "workers). Prefer `browser` for web DOM work and `bash`/`console` for terminal "
            "work. Strict agent_tool silence: zero visible windows or focus changes on "
            "errors. Playbook: `guide://computer`."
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
    "READ_ONLY_OPS",
    "ComputerOp",
    "ComputerParams",
    "build_computer_tool",
    "format_ax_tree",
]
