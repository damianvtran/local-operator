"""Steerable background ComputerUseWorker backed by ``harness.subagent.run_subagent``.

A :class:`ComputerUseWorkerController` is owned by a :class:`Session` and
injected into :class:`ToolContext` (excluded from wire serialization). It gives
both parent agents (via ``computer(op="worker_*")``) and the Desktop UI (via
``/v1/desktop/computer/workers``) fast, observable, interruptible desktop
automation:

* Launches a focused child subagent with a code-defined ``profile_override``
  and a :class:`ChildSurface` restricted to non-recursive ``computer`` ops
  (``status``, ``apps``, ``observe``, ``act``, ``batch``, ``lease_acquire``,
  ``lease_release``) plus name-based local ``send`` handoffs.
* Records every step into an append-only redacted JSONL
  :class:`TrajectoryStore` (``<session_dir>/computer-use/<worker_id>.jsonl``)
  without inline base64, supporting live peering by ``from_step``, ``to_step``,
  ``tail``, and ``after_seq``.
* Supports mid-flight steering (``instruct``, ``pause``, ``resume``, ``cancel``)
  guarded by a monotonic ``generation`` counter checked before EVERY action so
  stale plans from an earlier generation drop immediately.
* Releases desktop leases immediately on ``pause``, ``cancel``, human
  ``user_interrupted``, attention-turn completion/cancellation, and session
  disposal.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from local_operator.computer_use.backend import (
    ComputerHostClient,
    release_session_lease_best_effort,
)
from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    is_hard_denied_app,
    normalize_app_id,
    validate_app_id,
)
from local_operator.computer_use.protocol import (
    CursorScope,
    ErrorCode,
    FrameGeometry,
    LeaseMode,
    Target,
)
from local_operator.computer_use.trajectory import (
    TrajectoryQueryResult,
    TrajectoryStore,
)

if TYPE_CHECKING:
    from local_operator.computer_use.system1 import System1VisualAdapter
    from local_operator.harness.types import AgentTool
    from local_operator.providers.model_tiers import TierTarget
    from local_operator.session.session import Session

logger = logging.getLogger(__name__)

WorkerState = Literal[
    "starting",
    "running",
    "paused",
    "waiting_approval",
    "interrupted",
    "completed",
    "failed",
    "cancelled",
]
SteerCommand = Literal["instruct", "pause", "resume", "cancel"]

TERMINAL_WORKER_STATES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})

#: Non-recursive ops allowed inside a ComputerUseWorker child session.
WORKER_ALLOWED_COMPUTER_OPS: frozenset[str] = frozenset(
    {
        "status",
        "apps",
        "observe",
        "ground",
        "act",
        "batch",
        "lease_acquire",
        "lease_update",
        "lease_release",
    }
)

#: Builtin send is deliberately gated by shape; attaching it as a host tool
#: would bypass that gate. Raw session/pid/peer addressing stays unavailable.
_WORKER_ALLOWED_SEND_KEYS: frozenset[str] = frozenset({"target", "message", "wake", "i"})

DEFAULT_WORKER_MAX_STEPS = 40
MAX_WORKER_MAX_STEPS = 200

#: Fast Skydive-class system prompt for the code-defined computer worker profile.
COMPUTER_WORKER_SYSTEM_INSTRUCTIONS = """\
You are a fast, disciplined Local Operator Computer Use worker executing one \
bounded desktop task.

Fast Hybrid Speed & Efficiency Rules:
1. Tier-0 Accessibility first: Start with `computer(op="observe", mode="ax")` \
and use `mode="ax_diff"` with `base_observation_id` on subsequent steps for \
zero-Screen-Recording native controls. Use `op="apps", operation="list"` \
to find the exact window_id first if missing. Prefer `ax_action` on known refs.
2. System 1 Visual Grounding (`op="ground"`): When a target is visual-only \
(canvas, icon, custom widget, or web widget missing AX) or ambiguous, call \
`computer(op="ground", target_description=...)` to get calibrated System 1 \
coordinates in a single pass (reusing cached frames or capturing a single \
Tier-1 window screenshot automatically). If `found` is false, re-observe \
instead of guessing coordinates.
3. Batch deterministic, same-window steps with `computer(op="batch", actions=[...])`. \
Clicks, typing, keys and focus require an assigned foreground input lease.
4. Single-frame screenshots only when needed (Tier 1): Request \
`mode="window_screenshot"` ONLY when AX nodes are missing, ambiguous, canvas/\
visual-only, or to verify final visual state. Never request persistent capture \
streams unless explicitly instructed.
5. Event-driven waits: Prefer `wait_until` (`ax_change`, `window_title`, \
`element_present`) over blind fixed `wait` sleeps.
6. Acquire the assigned lease with `op="lease_acquire", app_id=..., window_id=...` \
before mutating. Release with `op="lease_release"` before changing apps and \
when done or blocked. Background: AX press/set_value and waits ONLY. No focus, \
launch, raising, global captures or input fallback. The app itself may open UI. \
If unsupported, stop and report it. Never replace a revoked lease on your own.

Local Session Handoff:
- When asked to tell an existing local session such as Ada to do something, \
use `send(target="Ada", message="...")` once, with optional `wake=False` for \
a quiet mailbox drop. Do not send a second confirmation copy.
- Use only a conversation name in `target`. Never use recursive `task`, raw \
session/pid IDs, `peer`/remote routing, model switches, `now`/mid-turn steer, \
`patience`, or `repeat`.

Safety & Steering Rules:
- Web tasks belong to `browser`; never work around a browser or site denial.
- Keep the assigned app-only or cross-app cursor scope. On supported hosts a \
click-through agent cursor shows your public `i` label. \
Describe the goal briefly, never typed text, credentials, window titles or reasoning.
- Never attempt to automate security dialogs, password fields, Keychain, TCC, \
UAC, polkit, credential managers, or Local Operator Computer's own controls.
- If a tool call reports `user_interrupted`, `paused`, or a new steering \
generation, immediately stop your old plan, respect the new instruction, and \
re-observe before acting.
- End with a concise factual summary of what you did and observed.
"""

#: Process-local registry of live controllers keyed by session_id so Desktop API
#: routes (`/v1/desktop/computer/workers`) can peer into and steer live workers.
_LIVE_CONTROLLERS_LOCK = threading.Lock()
_LIVE_CONTROLLERS: dict[str, "weakref.ref[ComputerUseWorkerController]"] = {}


def find_active_workers_for_session(
    session_id: str,
) -> list[tuple["ComputerUseWorkerController", "ComputerUseWorkerRecord"]]:
    """Return all live non-terminal ComputerUseWorker records owned by ``session_id``.

    Used by desktop ``mode="steer"`` and voice admission routes to synchronously
    forward mid-turn instructions directly to running workers in-process (bumping
    ``record.generation`` before the next OS action fires).
    """
    if not session_id:
        return []
    matches: list[tuple[ComputerUseWorkerController, ComputerUseWorkerRecord]] = []
    for controller in list_live_controllers():
        if controller.session_id != session_id:
            continue
        for record in list(controller._workers.values()):
            if not record.is_terminal():
                matches.append((controller, record))
    return matches


def register_live_controller(controller: "ComputerUseWorkerController") -> None:
    if not controller.session_id:
        return
    with _LIVE_CONTROLLERS_LOCK:
        _LIVE_CONTROLLERS[controller.session_id] = weakref.ref(controller)


def unregister_live_controller(controller: "ComputerUseWorkerController") -> None:
    if not controller.session_id:
        return
    with _LIVE_CONTROLLERS_LOCK:
        ref = _LIVE_CONTROLLERS.get(controller.session_id)
        if ref is not None and (ref() is None or ref() is controller):
            _LIVE_CONTROLLERS.pop(controller.session_id, None)


def list_live_controllers() -> list["ComputerUseWorkerController"]:
    out: list[ComputerUseWorkerController] = []
    dead: list[str] = []
    with _LIVE_CONTROLLERS_LOCK:
        for sid, ref in _LIVE_CONTROLLERS.items():
            inst = ref()
            if inst is None:
                dead.append(sid)
            else:
                out.append(inst)
        for sid in dead:
            _LIVE_CONTROLLERS.pop(sid, None)
    return out


def find_live_worker(
    worker_id: str, *, session_id: str | None = None
) -> tuple["ComputerUseWorkerController", "ComputerUseWorkerRecord"] | None:
    """Locate a live worker record across registered controllers."""
    for controller in list_live_controllers():
        if session_id is not None and controller.session_id != session_id:
            continue
        record = controller.get_record(worker_id)
        if record is not None:
            return controller, record
    return None


@dataclass(frozen=True)
class ComputerLease:
    """Keep authority and presentation tied to the same verified lease lifetime."""

    lease_id: str
    mode: LeaseMode
    target: Target
    cursor_scope: CursorScope
    turn_id: str | None


@dataclass
class ComputerUseWorkerRecord:
    """Mutable runtime state for one background ComputerUseWorker."""

    worker_id: str
    session_id: str
    goal: str
    trajectory: TrajectoryStore
    target: Target | None = None
    app_ids: tuple[str, ...] | None = None
    max_steps: int = DEFAULT_WORKER_MAX_STEPS
    state: WorkerState = "starting"
    generation: int = 0
    observed_generation: int = 0
    latest_instruction: str | None = None
    job_id: str | None = None
    # The parent assignment survives pause/release, unlike the active lease.
    required_mode: LeaseMode | None = None
    cursor_scope: CursorScope = "app"
    lease: ComputerLease | None = None
    step_count: int = 0
    last_error: str | None = None
    final_summary: str | None = None
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    _watcher_task: asyncio.Task[None] | None = field(default=None, repr=False)
    _custom_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    _pause_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _lease_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.target is not None and self.app_ids is None:
            self.app_ids = (normalize_app_id(self.target.app_id),)
        if self.required_mode is None:
            single_app = self.app_ids is not None and len(set(self.app_ids)) == 1
            self.required_mode = "background" if single_app else "input"
        if self.required_mode == "background":
            self.cursor_scope = "app"
        self._pause_event.set()

    @property
    def lease_id(self) -> str | None:
        return self.lease.lease_id if self.lease else None

    @property
    def lease_mode(self) -> LeaseMode | None:
        return self.lease.mode if self.lease else None

    def is_terminal(self) -> bool:
        return self.state in TERMINAL_WORKER_STATES

    def snapshot(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "session_id": self.session_id,
            "job_id": self.job_id,
            "goal": self.goal,
            "state": self.state,
            "generation": self.generation,
            "target": (
                self.target.model_dump(mode="json", exclude_none=True)
                if self.target is not None
                else None
            ),
            "app_ids": list(self.app_ids) if self.app_ids is not None else None,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "lease_id": self.lease_id,
            "lease_mode": self.lease_mode,
            "required_mode": self.required_mode,
            "cursor_scope": self.cursor_scope,
            "latest_instruction": self.latest_instruction,
            "last_error": self.last_error,
            "final_summary": self.final_summary,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
            "trajectory_path": str(self.trajectory.path),
        }


@dataclass(frozen=True)
class CachedFrame:
    """In-memory raw screenshot frame cache entry for fast ``op="ground"`` reuse.

    Raw bytes stay strictly in process memory (bounded to 8 recent frames) and
    are NEVER serialized into tool text, details, or JSONL trajectory files.
    """

    observation_id: str
    frame_id: str
    image_bytes: bytes
    mime_type: str
    geometry: FrameGeometry
    app_id: str | None = None
    window_id: str | None = None


WorkerRunnerFactory = Callable[
    ["ComputerUseWorkerRecord", "AgentTool"],
    Awaitable[str | None],
]


class ComputerUseWorkerController:
    """Session-owned controller managing computer-use workers and active leases."""

    def __init__(
        self,
        *,
        session_id: str,
        config_dir: Path | None = None,
        session_dir: Path | None = None,
        parent_session: "Session | None" = None,
        client: ComputerHostClient | None = None,
        policy_store: ComputerPolicyStore | None = None,
        runner_factory: WorkerRunnerFactory | None = None,
        system1_adapter: "System1VisualAdapter | None" = None,
        direct_trajectory: TrajectoryStore | None = None,
    ) -> None:
        self.session_id = session_id
        self._config_dir = config_dir
        self._session_dir = session_dir
        self._parent_session_ref: weakref.ref[Session] | None = (
            weakref.ref(parent_session) if parent_session is not None else None
        )
        self._client = client or ComputerHostClient(config_dir)
        self._policy_store = policy_store or ComputerPolicyStore(config_dir)
        self._runner_factory = runner_factory
        self._system1_adapter = system1_adapter
        self._owns_system1_adapter = system1_adapter is None
        self._direct_trajectory = direct_trajectory
        self._workers: dict[str, ComputerUseWorkerRecord] = {}
        #: Direct (non-worker) lease held by the parent session in the current turn.
        self.direct_lease: ComputerLease | None = None
        self.direct_interrupted = False
        #: Preserved direct cursor_scope when a desktop-scoped switch released its
        #: previous lease and could not immediately re-acquire on either target.
        self.pending_direct_cursor_scope: CursorScope | None = None
        #: Recent observation cache for coordinate/ref validation (`observation_id -> dict`).
        self._recent_observations: dict[str, dict[str, Any]] = {}
        #: Bounded in-memory frame cache for ``op="ground"`` (`observation_id -> CachedFrame`).
        self._recent_frames: dict[str, CachedFrame] = {}
        self._lock = asyncio.Lock()
        register_live_controller(self)

    @property
    def client(self) -> ComputerHostClient:
        return self._client

    @property
    def policy_store(self) -> ComputerPolicyStore:
        return self._policy_store

    @property
    def system1_adapter(self) -> "System1VisualAdapter":
        if self._system1_adapter is None:
            from local_operator.computer_use.system1 import System1VisualAdapter

            parent = self._parent_session()
            parent_auth = getattr(getattr(parent, "_stream_fn", None), "_auth_store", None)
            self._system1_adapter = System1VisualAdapter(
                config_dir=self._config_dir,
                auth_store=parent_auth,
                session_id=self.session_id,
            )
            self._owns_system1_adapter = True
        return self._system1_adapter

    @property
    def direct_trajectory(self) -> TrajectoryStore:
        if self._direct_trajectory is None:
            self._direct_trajectory = TrajectoryStore(
                self._effective_session_dir(),
                "direct",
                self.session_id or "session",
            )
        return self._direct_trajectory

    def _parent_session(self) -> "Session | None":
        return self._parent_session_ref() if self._parent_session_ref is not None else None

    def _effective_session_dir(self) -> Path:
        if self._session_dir is not None:
            return self._session_dir
        parent = self._parent_session()
        if parent is not None:
            parent_dir = getattr(parent, "_session_dir", None)
            if callable(parent_dir):
                resolved = parent_dir()
                if isinstance(resolved, (str, os.PathLike)) and str(resolved):
                    return Path(resolved)
        fallback = Path(tempfile.gettempdir()) / "lop-computer-use" / (self.session_id or "anon")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    @property
    def direct_lease_id(self) -> str | None:
        return self.direct_lease.lease_id if self.direct_lease else None

    def remember_observation(self, obs_data: Mapping[str, Any]) -> None:
        obs_id = obs_data.get("observation_id")
        if not isinstance(obs_id, str) or not obs_id:
            return
        self._recent_observations.pop(obs_id, None)
        self._recent_observations[obs_id] = dict(obs_data)
        # Keep bounded (last 32 observations) so memory stays tiny.
        if len(self._recent_observations) > 32:
            oldest = next(iter(self._recent_observations))
            self._recent_observations.pop(oldest, None)

    def get_cached_observation(self, observation_id: str) -> dict[str, Any] | None:
        return self._recent_observations.get(observation_id)

    def get_cached_window_titles(self, *, app_id: str | None = None) -> set[str]:
        """Display vetoes only, never evidence of the current window for policy or RPCs."""
        # A diff can omit the title, and focus can omit or change the window ID.
        # Check every recent title for this app, including unscoped observations
        # that can't safely be attributed to a different app. For display-scoped
        # captures (app_id=None), veto against all recent cached window titles.
        app = normalize_app_id(app_id) if app_id is not None else None
        titles: set[str] = set()
        for observation in self._recent_observations.values():
            title = observation.get("window_title")
            if not isinstance(title, str) or not title:
                continue
            if app is None:
                titles.add(title)
                continue
            target = observation.get("target")
            observed_app = target.get("app_id") if isinstance(target, Mapping) else None
            if not isinstance(observed_app, str) or normalize_app_id(observed_app) == app:
                titles.add(title)
        return titles

    def remember_frame(
        self,
        *,
        observation_id: str,
        frame_id: str,
        image_bytes: bytes,
        mime_type: str,
        geometry: FrameGeometry,
        app_id: str | None = None,
        window_id: str | None = None,
    ) -> None:
        """Cache raw screenshot bytes in memory (bounded to 8 entries) for ``op='ground'``."""
        if not observation_id or not image_bytes:
            return
        self._recent_frames.pop(observation_id, None)
        self._recent_frames[observation_id] = CachedFrame(
            observation_id=observation_id,
            frame_id=frame_id,
            image_bytes=image_bytes,
            mime_type=mime_type,
            geometry=geometry,
            app_id=app_id,
            window_id=window_id,
        )
        while len(self._recent_frames) > 8:
            oldest = next(iter(self._recent_frames))
            self._recent_frames.pop(oldest, None)

    def get_cached_frame(self, observation_id: str) -> CachedFrame | None:
        return self._recent_frames.get(observation_id)

    def get_latest_cached_frame(
        self,
        *,
        app_id: str | None = None,
        window_id: str | None = None,
    ) -> CachedFrame | None:
        """Return the most recent cached screenshot frame matching optional target filters."""
        norm_filter = normalize_app_id(app_id) if app_id else None
        for cached in reversed(list(self._recent_frames.values())):
            if norm_filter is not None and (
                not cached.app_id or normalize_app_id(cached.app_id) != norm_filter
            ):
                continue
            if window_id and cached.window_id != window_id:
                continue
            return cached
        return None

    def get_record(self, worker_id: str) -> ComputerUseWorkerRecord | None:
        return self._workers.get(worker_id)

    def list_workers(self) -> list[dict[str, Any]]:
        return [rec.snapshot() for rec in self._workers.values()]

    def _build_worker_profile(self) -> Any:
        from local_operator.agent_profiles import AgentProfile

        return AgentProfile(
            name="computer_worker",
            description="Fast, steerable native desktop automation worker.",
            instructions=COMPUTER_WORKER_SYSTEM_INSTRUCTIONS,
            tools=("computer", "send"),
            may_delegate=False,
        )

    def _make_worker_tool_gate(self, record: ComputerUseWorkerRecord) -> Callable[..., str | None]:
        """Generation + pause + cancel gate checked before EVERY worker tool call."""

        def gate(tool_name: str, args: Mapping[str, Any] | None = None) -> str | None:
            if tool_name == "send":
                send_args = args or {}
                if not set(send_args).issubset(_WORKER_ALLOWED_SEND_KEYS):
                    return (
                        "ComputerUseWorker send allows only target, message, wake, and i; "
                        "raw IDs, remote routing, model switches, and mid-turn steer are forbidden."
                    )
                target = send_args.get("target")
                if not isinstance(target, str) or not target.strip():
                    return "ComputerUseWorker send requires a name-based local target."
            elif tool_name != "computer":
                return (
                    f"ComputerUseWorker may only call 'computer' or name-based 'send', "
                    f"not {tool_name!r}."
                )
            if record.state == "cancelled":
                return "Worker has been cancelled. Release any lease and stop immediately."
            if record.state == "paused":
                return (
                    "Worker is paused and its desktop lease has been released. "
                    "Do not execute desktop actions until resumed."
                )
            if record.state == "interrupted":
                return (
                    "Desktop control was interrupted by physical human input "
                    "(user_interrupted). Stop acting and report current state; "
                    "never auto-resume."
                )
            if record.step_count >= record.max_steps:
                return (
                    f"Worker reached max_steps ({record.max_steps}). "
                    "Release the lease and summarize current progress."
                )
            if record.generation > record.observed_generation:
                gen = record.generation
                record.observed_generation = gen
                note = record.latest_instruction or "Follow the updated steering direction."
                record.trajectory.append(
                    "stale_plan_dropped",
                    generation=gen,
                    target_app_id=record.target.app_id if record.target else None,
                    summary=f"Dropped stale action plan before generation {gen}",
                    data={"instruction": note},
                )
                return (
                    f"Stale plan dropped (new steering generation {gen}): {note}. "
                    "Re-observe the target before issuing the next action."
                )
            return None

        return gate

    def check_generation(
        self,
        record: ComputerUseWorkerRecord,
        expected_generation: int,
    ) -> str | None:
        """Return a stale-plan notice when steering has advanced ``record.generation``."""
        if record.generation > expected_generation:
            gen = record.generation
            record.observed_generation = max(record.observed_generation, gen)
            note = record.latest_instruction or "Follow the updated steering direction."
            return (
                f"Stale plan dropped (new steering generation {gen}): {note}. "
                "Re-observe the target before issuing the next action."
            )
        return None

    async def wait_if_paused(self, record: ComputerUseWorkerRecord) -> None:
        """Block while ``record`` is paused; wakes immediately on resume or cancel."""
        await record._pause_event.wait()
        if record.state == "cancelled":
            raise asyncio.CancelledError("computer worker cancelled while paused")

    async def start(
        self,
        *,
        goal: str,
        target: Target | None = None,
        app_ids: Sequence[str] | None = None,
        lease_mode: LeaseMode | None = None,
        cursor_scope: CursorScope = "app",
        max_steps: int = DEFAULT_WORKER_MAX_STEPS,
        tier_target: "TierTarget | None" = None,
    ) -> ComputerUseWorkerRecord:
        """Start a fast, steerable background ComputerUseWorker."""
        clean_goal = goal.strip()
        if not clean_goal:
            raise ValueError("worker goal must be non-empty")
        bounded_steps = max(1, min(int(max_steps), MAX_WORKER_MAX_STEPS))

        # Validate app_ids & hard deny-list up front (fail fast before spawning a child).
        normalized_apps: tuple[str, ...] | None = None
        if app_ids is not None:
            validated: list[str] = []
            for item in app_ids:
                try:
                    norm_item = validate_app_id(item)
                except PolicyError as exc:
                    raise ValueError(exc.message) from exc
                if is_hard_denied_app(norm_item):
                    raise ValueError(
                        f"app_id {norm_item!r} is on the non-overridable security deny-list"
                    )
                validated.append(norm_item)
            if not validated:
                raise ValueError("app_ids, when provided, must contain at least one app_id")
            normalized_apps = tuple(dict.fromkeys(validated))
        if target is not None:
            if is_hard_denied_app(target.app_id):
                raise ValueError(
                    f"target app_id {target.app_id!r} is on the non-overridable security deny-list"
                )
            if (
                normalized_apps is not None
                and normalize_app_id(target.app_id) not in normalized_apps
            ):
                raise ValueError(
                    f"target app_id {target.app_id!r} is outside the narrowed app_ids scope"
                )

        worker_id = f"cw-{uuid.uuid4().hex[:12]}"
        trajectory = TrajectoryStore(
            self._effective_session_dir(),
            worker_id,
            self.session_id or "session",
        )
        record = ComputerUseWorkerRecord(
            worker_id=worker_id,
            session_id=self.session_id,
            goal=clean_goal,
            trajectory=trajectory,
            target=target,
            app_ids=normalized_apps,
            required_mode=lease_mode,
            cursor_scope=cursor_scope,
            max_steps=bounded_steps,
            state="starting",
        )
        normalized_apps = record.app_ids
        self._workers[worker_id] = record
        trajectory.append(
            "worker_start",
            step_delta=0,
            generation=0,
            target_app_id=target.app_id if target else None,
            summary=f"Starting computer-use worker: {clean_goal[:160]}",
            data={
                "goal": clean_goal,
                "target": (target.model_dump(mode="json", exclude_none=True) if target else None),
                "app_ids": list(normalized_apps) if normalized_apps is not None else None,
                "max_steps": bounded_steps,
            },
        )

        # Build the restricted, non-recursive worker `computer` tool.
        from local_operator.computer_use.tool import build_computer_tool

        worker_tool = build_computer_tool(
            None,
            worker_mode=True,
            worker_record=record,
            allowed_app_ids=normalized_apps,
            controller_override=self,
        )
        if worker_tool is None:
            record.state = "failed"
            record.last_error = "computer tool unavailable"
            record.ended_at = time.time()
            trajectory.append("worker_error", summary=record.last_error)
            raise RuntimeError(record.last_error)

        if self._runner_factory is not None:
            record.state = "running"
            record.updated_at = time.time()
            record._custom_task = asyncio.create_task(self._run_custom_worker(record, worker_tool))
            return record

        parent = self._parent_session()
        if parent is None:
            record.state = "failed"
            record.last_error = "no parent session available to launch run_subagent worker"
            record.ended_at = time.time()
            trajectory.append("worker_error", summary=record.last_error)
            raise RuntimeError(record.last_error)

        jobs_manager = getattr(parent, "jobs", None)
        if jobs_manager is None:
            record.state = "failed"
            record.last_error = "parent session has no job manager for computer-use worker"
            record.ended_at = time.time()
            trajectory.append("worker_error", summary=record.last_error)
            raise RuntimeError(record.last_error)

        from local_operator.harness.subagent import ChildSurface, run_subagent

        def _on_assistant_message(
            text: str, tool_names: tuple[str, ...], stop_reason: str | None
        ) -> None:
            if not tool_names and stop_reason != "error" and text.strip():
                record.final_summary = text.strip()
                record.updated_at = time.time()

        def _on_tool_result(
            tool_name: str,
            args: dict[str, Any],
            content: list[Any],
            is_error: bool,
        ) -> None:
            del args
            record.updated_at = time.time()
            parent = self._parent_session()
            comms = getattr(parent, "subagent_comms", None)
            child_session = getattr(comms, "child_session", None)
            child = child_session(record.job_id) if callable(child_session) else None
            if child is not None:
                request_if_due = getattr(child, "request_route_reprobe_if_due", None)
                if callable(request_if_due) and request_if_due():
                    record.trajectory.append(
                        "route_reprobe_requested",
                        step_delta=0,
                        generation=record.generation,
                        target_app_id=record.target.app_id if record.target else None,
                        summary="Metered primary route re-probe requested after tool result",
                        data={"tool_name": tool_name},
                    )
            if not is_error:
                return
            combined = " ".join(
                getattr(block, "text", "") for block in content if hasattr(block, "text")
            )
            if ErrorCode.USER_INTERRUPTED.value in combined:
                record.state = "interrupted"
                record.last_error = "user_interrupted"
            elif ErrorCode.PERMISSION_DENIED.value in combined:
                record.state = "waiting_approval"
                record.last_error = "permission_denied"
            elif ErrorCode.POLICY_DENIED.value in combined:
                record.last_error = "policy_denied"

        # Only builtin `send` sits in the ceiling; the restricted worker
        # `computer` remains a host tool so the unrestricted builtin computer
        # can never shadow it. Send is NOT a host tool: host tools bypass this
        # gate, while `_loop_surface_tool_gate` checks every call's shape and
        # the existing generation/pause/cancel/step-budget rules.
        surface = ChildSurface(
            ceiling=frozenset({"send"}),
            host_tools=(worker_tool,),
            on_assistant_message=_on_assistant_message,
            on_tool_result=_on_tool_result,
            tool_gate=self._make_worker_tool_gate(record),
            send_name_only=True,
            minimal_system_prompt=True,
            share_provider_lineage=True,
        )

        # Resolve optional mid-tier worker model from explicit caller override or
        # ComputerSession's tier resolver; fall back cleanly to parent's model.
        resolved_tier: Any = tier_target
        if resolved_tier is None:
            resolver_fn = getattr(parent, "resolve_worker_mid_tier", None)
            if callable(resolver_fn):
                try:
                    resolved_tier = resolver_fn()
                except Exception:  # noqa: BLE001 — degrade cleanly to parent large
                    resolved_tier = None

        worker_model_spec: Any = None
        if resolved_tier is not None:
            from local_operator.harness.types import ModelSpec

            tier_provider = getattr(resolved_tier, "provider", None)
            tier_model_id = getattr(resolved_tier, "model_id", None)
            tier_effort = getattr(resolved_tier, "reasoning_effort", None)
            if isinstance(tier_provider, str) and isinstance(tier_model_id, str):
                parent_model = getattr(parent, "model", None)
                if (
                    parent_model is None
                    or tier_provider != getattr(parent_model, "provider", None)
                    or tier_model_id != getattr(parent_model, "model_id", None)
                    or tier_effort != getattr(parent_model, "reasoning_effort", None)
                ):
                    worker_model_spec = ModelSpec(
                        provider=tier_provider,
                        model_id=tier_model_id,
                        reasoning_effort=tier_effort if isinstance(tier_effort, str) else None,
                    )

        prompt_lines = [f"Task: {clean_goal}"]
        if target is not None:
            target_desc = f"app_id={target.app_id}"
            if target.window_id:
                target_desc += f", window_id={target.window_id}"
            prompt_lines.append(f"Primary target: {target_desc}")
        if normalized_apps is not None:
            prompt_lines.append(f"Narrowed app scope: {', '.join(normalized_apps)}")
        prompt_lines.append(
            f"Required lease_mode={record.required_mode}; cursor_scope={record.cursor_scope}. "
            "These settings are inherited. Do not override them."
        )
        prompt_lines.append(f"Step budget: {bounded_steps} steps.")

        job_id = run_subagent(
            f"computer:{worker_id}",
            "\n".join(prompt_lines),
            parent_session=parent,
            jobs_manager=jobs_manager,
            model_spec=worker_model_spec,
            pin_model=False,
            agent="computer_worker",
            profile_override=self._build_worker_profile(),
            surface=surface,
            announce=False,
        )
        record.job_id = job_id
        record.state = "running"
        record.updated_at = time.time()
        record._watcher_task = asyncio.create_task(
            self._watch_subagent_job(record, jobs_manager, job_id)
        )
        return record

    async def _run_custom_worker(
        self, record: ComputerUseWorkerRecord, worker_tool: "AgentTool"
    ) -> None:
        assert self._runner_factory is not None
        try:
            summary = await self._runner_factory(record, worker_tool)
            if not record.is_terminal() and record.state not in {"interrupted", "paused"}:
                record.state = "completed"
                record.final_summary = summary or record.final_summary or "completed"
        except asyncio.CancelledError:
            record.state = "cancelled"
        except Exception as exc:  # noqa: BLE001
            record.state = "failed"
            record.last_error = f"{type(exc).__name__}: {exc}"
            record.trajectory.append(
                "worker_error",
                generation=record.generation,
                target_app_id=record.target.app_id if record.target else None,
                summary=record.last_error,
            )
        finally:
            await self._release_worker_lease_best_effort(record)
            record.ended_at = time.time()
            record.updated_at = record.ended_at
            record.trajectory.append(
                "worker_end",
                generation=record.generation,
                target_app_id=record.target.app_id if record.target else None,
                summary=f"Worker ended with state={record.state}",
                data={
                    "state": record.state,
                    "final_summary": record.final_summary,
                    "last_error": record.last_error,
                },
            )

    async def _watch_subagent_job(
        self,
        record: ComputerUseWorkerRecord,
        jobs_manager: Any,
        job_id: str,
    ) -> None:
        """Await settlement of the underlying subagent job and guarantee lease release."""
        try:
            settled_evt_fn = getattr(jobs_manager, "settled_event", None)
            if callable(settled_evt_fn):
                evt = settled_evt_fn(job_id)
                wait_fn = getattr(evt, "wait", None)
                if callable(wait_fn):
                    wait_res = wait_fn()
                    if inspect.isawaitable(wait_res):
                        try:
                            await wait_res
                        except asyncio.CancelledError:
                            raise
                        except Exception:  # noqa: BLE001 - inspect settled job state below
                            pass
            else:
                job = jobs_manager.get(job_id) if hasattr(jobs_manager, "get") else None
                task = getattr(job, "task", None) if job is not None else None
                if task is not None:
                    try:
                        await task
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        pass
                elif hasattr(jobs_manager, "wait"):
                    try:
                        wait_res = jobs_manager.wait(job_id)
                        if inspect.isawaitable(wait_res):
                            await wait_res
                    except Exception:  # noqa: BLE001
                        pass

            settled = jobs_manager.get(job_id) if hasattr(jobs_manager, "get") else None
            job_status = getattr(settled, "status", None) if settled is not None else None
            job_result = getattr(settled, "result_text", None) if settled is not None else None
            if job_result is None and settled is not None:
                job_result = getattr(settled, "result", None)
            job_error = getattr(settled, "error_text", None) if settled is not None else None
            if job_error is None and settled is not None:
                job_error = getattr(settled, "error", None)

            if record.state == "cancelled" or job_status == "cancelled":
                record.state = "cancelled"
            elif record.state == "interrupted":
                pass
            elif job_status == "failed" or job_error:
                record.state = "failed"
                record.last_error = str(job_error or "subagent job failed")
            else:
                record.state = "completed"
                if record.final_summary is None and isinstance(job_result, str) and job_result:
                    record.final_summary = job_result
        except asyncio.CancelledError:
            if not record.is_terminal():
                record.state = "cancelled"
        finally:
            await self._release_worker_lease_best_effort(record)
            record.ended_at = time.time()
            record.updated_at = record.ended_at
            record.trajectory.append(
                "worker_end",
                generation=record.generation,
                target_app_id=record.target.app_id if record.target else None,
                summary=f"Worker ended with state={record.state}",
                data={
                    "state": record.state,
                    "final_summary": record.final_summary,
                    "last_error": record.last_error,
                },
            )

    async def _release_worker_lease_best_effort(self, record: ComputerUseWorkerRecord) -> None:
        # Serialize lease teardown across concurrent cancel/pause/watcher paths
        # so callers awaiting stop() or pause() never return while the companion
        # /lease release RPC is still in flight on another coroutine.
        async with record._lease_lock:
            lease_id = record.lease_id
            record.lease = None
            if lease_id is None:
                return
            try:
                await self._client.lease_release(
                    lease_id=lease_id,
                    session_id=self.session_id or "session",
                    worker_id=record.worker_id,
                    timeout_s=5.0,
                )
                record.trajectory.append(
                    "lease_released",
                    generation=record.generation,
                    target_app_id=record.target.app_id if record.target else None,
                    summary=f"Released lease {lease_id}",
                    data={"lease_id": lease_id},
                )
            except Exception:  # noqa: BLE001 - teardown must never raise
                logger.debug("worker lease release failed for %s", record.worker_id, exc_info=True)

    def status(
        self,
        worker_id: str,
        *,
        from_step: int | None = None,
        to_step: int | None = None,
        tail: int | None = None,
        after_seq: int | None = None,
    ) -> dict[str, Any]:
        """Inspect live worker status and query its redacted trajectory slice."""
        record = self._workers.get(worker_id)
        if record is None:
            raise KeyError(f"unknown computer-use worker: {worker_id}")
        query: TrajectoryQueryResult = record.trajectory.query(
            from_step=from_step,
            to_step=to_step,
            tail=tail,
            after_seq=after_seq,
        )
        snap = record.snapshot()
        snap["trajectory"] = query.model_dump(mode="json")
        return snap

    async def steer(
        self,
        worker_id: str,
        *,
        command: SteerCommand,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Mid-flight steer a live worker (instruct / pause / resume / cancel).

        Every command increments the monotonic ``generation`` counter checked
        before every worker action so stale plans drop immediately.
        """
        record = self._workers.get(worker_id)
        if record is None:
            raise KeyError(f"unknown computer-use worker: {worker_id}")

        if command == "instruct" and (not instruction or not instruction.strip()):
            raise ValueError("command='instruct' requires a non-empty instruction")

        async with self._lock:
            record.generation += 1
            gen = record.generation
            clean_instruction = (
                instruction.strip()
                if isinstance(instruction, str) and instruction.strip()
                else None
            )
            if clean_instruction is not None:
                record.latest_instruction = clean_instruction
            record.updated_at = time.time()

            record.trajectory.append(
                "steer",
                generation=gen,
                target_app_id=record.target.app_id if record.target else None,
                summary=f"Steer {command} (gen={gen})"
                + (f": {clean_instruction[:120]}" if clean_instruction else ""),
                data={"command": command, "instruction": clean_instruction},
            )

            parent = self._parent_session()
            comms = getattr(parent, "subagent_comms", None) if parent is not None else None
            jobs_manager = getattr(parent, "jobs", None) if parent is not None else None

            async def _deliver_steer(text: str) -> None:
                if comms is None or record.job_id is None or not hasattr(comms, "steer"):
                    return
                # SubagentComms.steer is synchronous in production; also support
                # async test doubles via inspect.isawaitable.
                res = comms.steer(record.job_id, text)
                if inspect.isawaitable(res):
                    await res

            if command == "pause":
                if not record.is_terminal():
                    record.state = "paused"
                    record._pause_event.clear()
                await self._release_worker_lease_best_effort(record)
                try:
                    await _deliver_steer(
                        f"[computer_worker steer gen={gen}: PAUSE] "
                        "Desktop lease released; pause all actions until resumed."
                    )
                except Exception:  # noqa: BLE001 - best-effort delivery
                    logger.debug("pause steer delivery skipped", exc_info=True)

            elif command == "resume":
                if record.is_terminal():
                    raise ValueError(f"cannot resume terminal worker in state {record.state!r}")
                record.state = "running"
                record.last_error = None
                record._pause_event.set()
                resume_text = (
                    f"[computer_worker steer gen={gen}: RESUME] Re-acquire the desktop lease "
                    "and re-observe before acting."
                )
                if clean_instruction:
                    resume_text += f" Instruction: {clean_instruction}"
                try:
                    await _deliver_steer(resume_text)
                except Exception:  # noqa: BLE001
                    logger.debug("resume steer delivery skipped", exc_info=True)

            elif command == "instruct":
                if record.is_terminal():
                    raise ValueError(f"cannot instruct terminal worker in state {record.state!r}")
                assert clean_instruction is not None
                try:
                    await _deliver_steer(f"[computer_worker steer gen={gen}] {clean_instruction}")
                except Exception:  # noqa: BLE001
                    logger.debug("instruct steer delivery skipped", exc_info=True)

            elif command == "cancel":
                record.state = "cancelled"
                record._pause_event.set()
                record.ended_at = time.time()
                if jobs_manager is not None and record.job_id is not None:
                    try:
                        cancel_res = jobs_manager.cancel(record.job_id)
                        if inspect.isawaitable(cancel_res):
                            await cancel_res
                    except Exception:  # noqa: BLE001
                        logger.debug("subagent job cancel failed", exc_info=True)
                if record._custom_task is not None and not record._custom_task.done():
                    record._custom_task.cancel()
                await self._release_worker_lease_best_effort(record)

            return record.snapshot()

    async def stop(self, worker_id: str) -> dict[str, Any]:
        """Stop/cancel a worker and immediately release its desktop lease."""
        return await self.steer(worker_id, command="cancel")

    async def cleanup_turn(
        self,
        *,
        turn_id: str | None = None,
        cancel_workers: bool = False,
    ) -> None:
        """Attention-turn teardown hook: release direct leases and optionally cancel workers."""
        lease = self.direct_lease
        self.direct_interrupted = False
        self.pending_direct_cursor_scope = None
        if lease is not None and (turn_id is None or lease.turn_id in (None, turn_id)):
            lease_id = lease.lease_id
            self.direct_lease = None
            try:
                await self._client.lease_release(
                    lease_id=lease_id,
                    session_id=self.session_id or "session",
                    turn_id=turn_id,
                    timeout_s=3.0,
                )
            except Exception:  # noqa: BLE001 - teardown never raises
                await release_session_lease_best_effort(
                    self.session_id,
                    root=self._config_dir,
                    lease_id=lease_id,
                )

        if cancel_workers:
            for worker_id, record in list(self._workers.items()):
                if not record.is_terminal():
                    try:
                        await self.stop(worker_id)
                    except Exception:  # noqa: BLE001
                        logger.debug("worker cancel during turn cleanup failed", exc_info=True)
                elif record.lease_id is not None:
                    await self._release_worker_lease_best_effort(record)

    async def dispose(self) -> None:
        """Session disposal hook: cancel all active workers, release leases, close HTTP pool."""
        try:
            await self.cleanup_turn(cancel_workers=True)
            for record in list(self._workers.values()):
                for task in (record._watcher_task, record._custom_task):
                    if task is not None and not task.done():
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):  # noqa: BLE001
                            pass
        finally:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                logger.debug("computer client pool close failed", exc_info=True)
            if self._system1_adapter is not None and self._owns_system1_adapter:
                try:
                    await self._system1_adapter.aclose()
                except Exception:  # noqa: BLE001
                    logger.debug("system1 adapter close failed", exc_info=True)
            unregister_live_controller(self)


__all__ = [
    "COMPUTER_WORKER_SYSTEM_INSTRUCTIONS",
    "DEFAULT_WORKER_MAX_STEPS",
    "MAX_WORKER_MAX_STEPS",
    "TERMINAL_WORKER_STATES",
    "WORKER_ALLOWED_COMPUTER_OPS",
    "CachedFrame",
    "ComputerUseWorkerController",
    "ComputerUseWorkerRecord",
    "SteerCommand",
    "WorkerRunnerFactory",
    "WorkerState",
    "find_live_worker",
    "list_live_controllers",
    "register_live_controller",
    "unregister_live_controller",
]
