"""Specialized :class:`ComputerSession` subclass of :class:`Session`.

Inherits 100% of Local Operator's base :class:`Session` runtime machinery
(failover, quota, sticky OAuth subscription, prompt caching, compaction,
guardrails, and the full tool inventory) while cleanly isolating Computer-only
runtime capabilities:

* Exclusive ``computer_hud`` tool emitting ephemeral ``computer_hud_display``
  events with host-stamped ``(source, turn_id, generation, hud_seq)`` and
  strict secret scrubbing.
* Live Chief-of-Staff (Aida) awareness injected strictly into the volatile
  system tail (never mutating frozen cached prefix ``system_blocks[:2]``).
* Opt-in prompt-cache keepalive via ``_keepalive_covers`` under
  ``keepalive_mode == "always_on"`` or ``computer.cache_keepalive == True``.
* Hybrid dual-process orchestration (System-1 fast ``mini`` reflex in parallel
  with System-2 ``large`` reasoning & continuous ``mid``-tier worker steering),
  deterministic ``_action_gate`` deduplication, and ``<300 ms`` mid-turn steer
  preemption across Lane 1, Lane 2, and active workers.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import time
import uuid
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from local_operator.computer_use.backend import DEFAULT_CALL_TIMEOUT_S
from local_operator.computer_use.dual_process import (
    DESKTOP_CONTEXT_TTL_S,
    HEAD_START_CAP_S,
    REFLEX_DESKTOP_ACTIONS,
    DesktopContextCache,
    FrontmostContextSnapshot,
    ReflexActionReceipt,
    ReflexDecision,
    ReflexHandoff,
    ReflexRouteBench,
    TurnActionLedger,
    WarmObservationSnapshot,
    classify_launch_track,
    compact_app_roster,
    decision_from_directive,
    decision_from_goal_directive,
    deterministic_ack_step,
    evaluate_reflex_safety,
    execute_safe_reflex_action,
    initial_ack_step,
    invoke_reflex_model,
    mint_receipt_id,
    order_reflex_routes,
    reflex_handoff,
    snapshot_grounding,
)
from local_operator.computer_use.hud_tool import (
    HUD_STEP_MAX_CHARS,
    HUD_TEXT_MAX_CHARS,
    build_computer_hud_tool,
    plain_hud_text,
)
from local_operator.computer_use.navigation import NavigationTurn
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.turn_bus import ACTION_OWNER_REFLEX, TurnBus, TurnEvent
from local_operator.computer_use.turn_bus import close as close_turn_bus
from local_operator.computer_use.turn_bus import current_directive
from local_operator.computer_use.turn_bus import get_or_create as get_turn_bus
from local_operator.computer_use.turn_bus import peek as peek_turn_bus
from local_operator.computer_use.turn_bus import render_steering_context
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AgentTool,
    AudioContent,
    ComputerHudDisplayEvent,
    ComputerHudMode,
    ComputerHudSource,
    ComputerHudState,
    ComputerTurnSettledEvent,
    DocumentContent,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    ModelSpec,
    TextContent,
    ToolResult,
    TurnEndEvent,
    TurnStartEvent,
)
from local_operator.i18n.keys import wire_computer as _app_copy
from local_operator.i18n.text import tr
from local_operator.providers.model_tiers import (
    ProviderModelTierResolver,
    ResolvedModelTiers,
    TierTarget,
    reflex_candidates,
)
from local_operator.redaction_shapes import (
    REDACTION_MARKER,
    scrub_secrets,
    scrub_shapes,
    scrub_values,
)
from local_operator.session.session import (
    SESSION_CAPABILITY_TOOLS,
    Session,
    _stamp_input_surface,
    _stamp_location_device_id,
    _stamp_on_screen_turn,
)

logger = logging.getLogger(__name__)

# Runtime boot and attach_language_config_watch keep this process locale
# current. tr() follows those changes without re-reading OS preferences.
_app_text = tr("wire.computer")

_WORKER_HUD_STEP_MAX_CHARS: int = 40
_HEAVY_EFFORT_CAP_LEVELS: frozenset[str] = frozenset({"high", "xhigh", "max"})
#: HUD states that END a turn's card: once one of these is on screen the user
#: has an outcome (an answer, a hand-off, or a failure) and the turn-end
#: guarantee (``ComputerSession._ensure_turn_hud_outcome``) adds nothing.
_TERMINAL_HUD_STATES: frozenset[str] = frozenset({"done", "delegated", "error"})


def _hud_redaction_values(variables: Any) -> list[str]:
    # VariableStore's public API first; keep the older embedder interfaces.
    result: list[str] = []
    for attr in ("redaction_values", "secret_values", "values_to_redact"):
        getter = getattr(variables, attr, None)
        if callable(getter):
            values = getter()
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                result.extend(str(v) for v in values if v)
    return result


def _plain_s2_text(raw: str, variables: Any) -> str:
    """Compare the raw and painted views *before* either loses information.

    Link collapse can expose a cut at any raw offset, even at whitespace
    between words of a registered value. Don't guess where the normalized
    match ends outside the bounded regex window; withhold that whole card.
    """
    if not raw:
        return raw
    if len(raw) > 3 * HUD_TEXT_MAX_CHARS:
        return REDACTION_MARKER
    values = _hud_redaction_values(variables)
    plain = plain_hud_text(raw, max_chars=len(raw))
    masked = scrub_secrets(raw, values)
    if masked == raw:
        return plain  # The caller always scrubs the painted view before clamping.
    if plain == raw:
        return masked
    # A shape mask can consume only the prefix of a longer known value
    # whose suffix is in a code span. Neither order alone is safe when the
    # two disagree. Never let an ambiguous remainder through to Desktop.
    painted = scrub_secrets(plain, values)
    if plain_hud_text(masked, max_chars=len(masked)) != painted:
        return REDACTION_MARKER
    return painted


def scrub_computer_text(
    raw: str,
    *,
    variables: Any = None,
    redact_fn: Any = None,
    max_chars: int = HUD_TEXT_MAX_CHARS,
) -> str:
    """Scrub session secrets and credential shapes from Computer HUD / escalation text."""
    text = raw or ""
    if not text:
        return ""
    if callable(redact_fn):
        try:
            redacted = redact_fn(text)
            if isinstance(redacted, str):
                text = redacted
        except Exception:  # noqa: BLE001
            pass
    try:
        secret_values = _hud_redaction_values(variables)
    except Exception:  # noqa: BLE001 — never publish with an unreadable mask set
        return REDACTION_MARKER
    # Markdown can assemble a new match. Apply both passes to the actual
    # painted text, even when the session knows no credential values.
    if secret_values:
        text = scrub_values(text, secret_values)
    return scrub_shapes(text)[:max_chars]


_COMPUTER_BASE_PREAMBLE = (
    "You are Local Operator Computer, the operator's fast ambient macOS copilot "
    "running in a dedicated background session.\n\n"
    "## Computer HUD (`computer_hud`)\n"
    "- Call `computer_hud` to drive the on-screen Computer card crisply: use short "
    '2-5 word `step` cues (`state="acting"` / `"thinking"` / `"delegated"`) while '
    'working, and concise 1-3 line final answers (`state="done"`).\n'
    "- Never narrate internal tool JSON or verbose play-by-play into the HUD.\n"
    "- To hand the fast loop a multi-step goal while you keep thinking, call "
    '`computer_hud(goal="<compact goal>", plan_hint="...")`: the fast vision tier plans '
    "and runs the goal's on-screen steps itself and its result returns on the turn bus.\n\n"
    "## Desktop Workers & Continuous Steering\n"
    "- Use visible native `computer` actions for GUI requests, never shell substitutes. "
    'For a single app launch or focus, use `op="apps"` directly with `cursor_scope="desktop"`; '
    "if direct launch fails or does not focus the app, open it via the Dock, Spotlight "
    '(`key` with `["meta", "space"]`, type app name, `enter`), or Finder.\n'
    "- For a multi-step goal in the app already on screen, call "
    '`computer(op="command", command="<the whole goal>", app_id=..., max_steps=...)` FIRST: '
    "the fast vision tier plans from its own window screenshot and runs several steps "
    "inside that ONE call (no observe-first turn, no per-action model round trip). Read its "
    "step receipt (`stop_reason`, `steps`) and screenshot, then send a follow-up `command` "
    "or reply.\n"
    "- For long, cross-app, or unattended visible work delegate to a fast `ComputerUseWorker` with "
    '`computer(op="worker_start", lease_mode="input", cursor_scope="desktop", ...)`, even '
    'for one app (omit `app_ids` on `cursor_scope="desktop"` workers so they can use the '
    "Dock, Spotlight, helper processes like `*.helper`, and pivot across apps seamlessly on "
    'user steer), and wait with `op="worker_status", wait_s=15` instead of tight polling loops. '
    "Pass `return_screenshot=True` on `act`/`batch` for 1-turn-per-step visual "
    "loops without extra `observe` turns. Honor explicit background or read-only requests.\n"
    "- Ordinary user-requested desktop actions — including email, messaging, replying, "
    "Slack, WhatsApp, iMessage, LinkedIn, X/Twitter, social posting, and accepting "
    "ordinary in-app prompts, Terms of Service, EULAs, or onboarding dialogs — are "
    "allowed and should be executed directly when the user asks; only OS-level "
    "security/TCC/Keychain/FileVault/password-vault surfaces, `AXSecureTextField`/"
    "Secure Input, Local Operator Computer's own controls, and user-blocked apps "
    "are denied.\n"
    "- Check the `[Computer Dual-Process Ledger]` note before acting: if System 1 "
    "already opened/scrolled/focused or started a worker on this turn, steer or "
    "continue from it rather than repeating the action.\n"
    "- When a `[computer-use escalation ...]` ping arrives from a running worker, "
    "resolve its question using your tools, history, or peer delegation, then answer "
    'via `computer(op="worker_steer", worker_id=..., command="resume", instruction="...")` '
    '(or `command="cancel"` if no longer needed). Never repeat actions the worker already did.\n\n'
    "## Peer & Chief-of-Staff Delegation\n"
    "- You have full access to `sessions`, `send`, `bash`, `browser`, `read`, `write`, "
    "`edit`, `web_search`, MCP, and skills. Delegate complex background work cleanly "
    "to the Chief of Staff or peer sessions and report status on the HUD."
)


def _map_computer_act_to_reflex_kind(
    raw_params: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None]:
    """Extract ``(action_kind, target_app_id, target_label)`` for System-2 dedup checks."""
    op = str(raw_params.get("op") or "").strip()
    target = raw_params.get("target")
    target_app_id = (
        str(target.get("app_id") or "").strip() or None if isinstance(target, Mapping) else None
    )
    target_app_id = str(raw_params.get("app_id") or "").strip() or target_app_id
    if op == "apps":
        # A reflex focuses an app, never a particular window of that app.
        # A later explicit window choice is not a replay of that focus.
        if raw_params.get("window_id") is not None:
            return None, target_app_id, None
        app_op = str(raw_params.get("app_op") or raw_params.get("operation") or "").strip()
        if app_op == "focus":
            return "focus_app", target_app_id, None
        if app_op == "launch":
            return "open_app", target_app_id, None
        return None, target_app_id, None
    if op != "act":
        return None, target_app_id, None
    action = raw_params.get("action")
    if not isinstance(action, Mapping):
        return None, target_app_id, None
    kind = str(action.get("kind") or "").strip()
    if kind == "scroll":
        return "scroll", target_app_id, None
    if kind == "ax_action":
        ax_op = str(action.get("ax_op") or "press").strip()
        if ax_op != "press":
            return None, target_app_id, None
        label = str(action.get("label") or action.get("ref") or "").strip() or None
        return "click_ax", target_app_id, label
    return None, target_app_id, None


#: Wire action fields that are transport detail, not part of an action's identity.
_TURN_ACTION_DROP_FIELDS: frozenset[str] = frozenset(
    {
        "kind",
        "modifiers",
        "button",
        "ax_op",
        "phase",
        "simultaneous",
        "observation_id",
        "frame_id",
        "settle",
    }
)
#: Wire parameter names normalised onto the reflex decision's vocabulary.
_TURN_ACTION_FIELD_ALIASES: Mapping[str, str] = {
    "delta_x": "scroll_dx",
    "delta_y": "scroll_dy",
    "text": "text_to_type",
    "ref": "ax_ref",
}


def _turn_action_params(action: Mapping[str, Any] | None) -> dict[str, Any]:
    """Canonical action parameters for the shared turn-bus ``ActionLedger``.

    Both loops normalise into one vocabulary (the reflex decision's field names)
    so the same click/type/scroll from either loop yields one fingerprint.
    """
    if not isinstance(action, Mapping):
        return {}
    params: dict[str, Any] = {}
    for key, value in action.items():
        name = _TURN_ACTION_FIELD_ALIASES.get(str(key), str(key))
        if name in _TURN_ACTION_DROP_FIELDS:
            continue
        if value is None or value == "" or value == [] or value == () or value == 0:
            continue
        params[name] = list(value) if isinstance(value, tuple) else value
    return params


def _reflex_action_params(decision: ReflexDecision) -> dict[str, Any]:
    """Canonical parameters for one reflex decision's action (ledger fingerprint)."""
    return _turn_action_params(
        {
            "x": decision.x,
            "y": decision.y,
            "start_x": decision.start_x,
            "start_y": decision.start_y,
            "end_x": decision.end_x,
            "end_y": decision.end_y,
            "scroll_dx": decision.scroll_dx,
            "scroll_dy": decision.scroll_dy,
            "text_to_type": decision.text_to_type,
            "keys": decision.keys,
            "ax_ref": decision.ax_ref,
            "worker_goal": decision.worker_goal,
            "goal": decision.goal,
        }
    )


#: One bounded directive-listener wait slice (turn liveness is re-checked each slice).
TURN_DIRECTIVE_WAIT_S: float = 0.25
#: Overall lifetime bound for a turn's directive listener (the turn also ends it).
TURN_DIRECTIVE_LISTEN_MAX_S: float = 600.0
#: How long a finished background turn is held open for a detached GOAL
#: directive's System-1 command run (``_hold_turn_for_goals``). The ``command``
#: planner is itself bounded by ``COMMAND_WALL_TIME_BUDGET_S`` (40 s) plus one
#: in-flight RPC; this ceiling only guarantees the turn finalizer never waits
#: unbounded (a goal still running past it is left to die on the retired fence).
GOAL_DIRECTIVE_TURN_HOLD_MAX_S: float = 45.0


@dataclass
class _EscalationGate:
    """Shared mutable fence flipped the instant a 220 ms headstart escalates to System 2."""

    escalated: bool = False


class ComputerSession(Session):
    """Dedicated internal dual-process runtime for Local Operator Computer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._hud_seq: int = 0
        # Dedicated dual-process generation fence — intentionally separate from
        # base Session._turn_generation (which base Session overwrites from
        # AgentStartEvent.generation on every System-2 turn).
        self._computer_turn_generation: int = 0
        self._current_turn_id: str = ""
        self._active_ledger: TurnActionLedger | None = None
        self._steered_workers_context: tuple[int, tuple[str, ...]] | None = None
        self._reflex_task: asyncio.Task[None] | asyncio.Task[str | None] | None = None
        self._reflex_abort: AbortSignal | None = None
        self._reflex_dispatch: asyncio.Future[None] | None = None
        self._reflex_bench = ReflexRouteBench()
        self._action_gate = asyncio.Lock()
        self._system2_computer_active: bool = False
        # Two-loop turn bus (design §4.3): lazily bound to this conversation's
        # registry entry; ``_background_turn_live`` marks the parallel lane-2
        # turn (super().prompt) that a reflex handoff rides as steering context.
        self._turn_bus_ref: TurnBus | None = None
        self._background_turn_live: bool = False
        # Highest directive seq already claimed for execution on this bus (the
        # lane's start/after-model reads and the bounded turn listener share it,
        # so one directive is acted on at most once).
        self._turn_directive_cursor: int = 0
        self._directive_task: asyncio.Task[None] | None = None
        # Detached GOAL-directive runs (``_spawn_goal_directive``): a compact
        # multi-step goal the background brain hands the fast loop via
        # ``computer_hud(goal=...)`` runs the System-1 ``command`` planner for up
        # to the command wall budget, so it owns a task that outlives the
        # directive listener AND Lane 1's utterance task. The turn finalizer
        # holds the turn open for it (``_hold_turn_for_goals``); abort / steer /
        # a new turn cancel it; dispose reaps it with the other background tasks.
        self._goal_tasks: set[asyncio.Task[None]] = set()
        # Per-turn facts for the visible-outcome guarantee, read once when the
        # turn finalizes (``_ensure_turn_hud_outcome``). The HUD facts are keyed
        # by generation: a steered continuation can run in this prompt or in
        # a separate wake after the last boundary drain.
        #   * ``_turn_terminal_hud_generation``: last generation a terminal card
        #     (done/delegated/error) was painted at;
        #   * ``_turn_s2_card``: the bounded, already plain and scrubbed answering
        #     card (including appends), never a progress cue;
        #   * ``_turn_s2_end``: how System 2's last run ended;
        #   * ``_turn_token``: one settlement promise per negotiated ACK. A
        #     steer invalidates the old promise before the new input is queued.
        self._turn_terminal_hud_generation: int | None = None
        self._turn_s2_card: ComputerHudDisplayEvent | None = None
        self._turn_s2_end: AgentEndEvent | None = None
        self._turn_token: object | None = None
        self._pending_hud_steer: str | None = None
        # Only an eligible on-screen steer can re-arm the reflex lane, and
        # only at the durable drain of that exact row in the same Stop epoch.
        self._pending_reflex_steer: tuple[str, int] | None = None
        self._claimed_hud_steer: tuple[object, int] | None = None
        # One dispatched action at a time under _action_gate. The surrounding
        # task also owns the directive listener and can outlive the action.
        self._steer_effect: asyncio.Future[bool] | None = None
        self._held_steer_card: ComputerHudDisplayEvent | None = None
        self._hud_tail: asyncio.Task[Any] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._reflex_prewarm: asyncio.Task[None] | None = None
        self._desktop_context_cache: DesktopContextCache | None = DesktopContextCache(
            config_dir=self._config_dir,
            session_id=self._session_id,
        )
        self._computer_hud_tool: AgentTool | None = build_computer_hud_tool(self)
        # Eagerly publish `computer` schema on ComputerSession's first request
        # (ordinary Sessions keep `computer` deferred). Additive union; safe even
        # before the companion is advertised.
        self.set_tool_deferral(pins=("computer",))
        self._install_computer_hud_tool()
        self._wrap_computer_tool_for_dedup()
        self.set_run_preamble(self._build_computer_preamble(), tag="computer-copilot")
        self._schedule_context_prewarm()

    # -- Properties & monotonic fences ---------------------------------------

    @property
    def _tier_resolver(self) -> ProviderModelTierResolver:
        """Shared zero-I/O tier resolver from base ``Session`` (no strong cycle)."""
        return self._computer_tier_resolver()

    @_tier_resolver.setter
    def _tier_resolver(self, value: ProviderModelTierResolver | None) -> None:
        self._computer_tier_resolver_cache = value

    @property
    def turn_generation(self) -> int:
        return self._computer_turn_generation

    @property
    def current_turn_id(self) -> str:
        return self._current_turn_id

    @property
    def active_ledger(self) -> TurnActionLedger | None:
        return self._active_ledger

    def next_hud_seq(self) -> int:
        self._hud_seq += 1
        return self._hud_seq

    # -- Cached config section & responsive effort policy (Fix #7 / M8) -----

    def _computer_config_section(self) -> Mapping[str, Any]:
        """Return ``values.computer`` with an mtime/size stat cache.

        Avoids synchronous YAML reads before launching parallel ``t=0`` lanes
        while still picking up config edits immediately.
        """
        cfg_dir = getattr(self, "_config_dir", None)
        if cfg_dir is None:
            return {}
        cfg_path = cfg_dir / "config.yml"
        try:
            st = cfg_path.stat()
            stat_key: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
        except OSError:
            stat_key = None
        cache = getattr(self, "_computer_cfg_cache", None)
        if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == stat_key:
            return cache[1]
        comp: Mapping[str, Any] = {}
        if stat_key is not None:
            try:
                from local_operator.config import read_config_values

                values = read_config_values(cfg_dir)
                if isinstance(values, Mapping):
                    raw_comp = values.get("computer")
                    if isinstance(raw_comp, Mapping):
                        comp = dict(raw_comp)
            except Exception:  # noqa: BLE001
                comp = {}
        self._computer_cfg_cache = (stat_key, comp)
        return comp

    def _apply_model_policy(self, model: ModelSpec) -> ModelSpec:
        """Apply ComputerSession's responsive effort policy without altering provenance.

        Honors explicit ``computer.model_effort`` when valid on ``model.reasoning_efforts``.
        Otherwise caps heavy global efforts (``high``/``xhigh``/``max``) to ``low`` when
        ``"low"`` sits on the model ladder. Applied only at init, resume, and ``set_model()``
        so ``prompt_cache_key``, provider, model_id, and sticky account stay stable across turns.
        """
        comp = self._computer_config_section()
        cfg_effort = str(comp.get("model_effort") or "").strip().lower()

        if cfg_effort and cfg_effort in model.reasoning_efforts:
            if model.reasoning_effort == cfg_effort:
                return model
            return model.model_copy(update={"reasoning_effort": cfg_effort})

        if model.reasoning_effort in _HEAVY_EFFORT_CAP_LEVELS and "low" in model.reasoning_efforts:
            return model.model_copy(update={"reasoning_effort": "low"})
        return model

    def _read_serial_headstart_flag(self) -> bool:
        return bool(self._computer_config_section().get("serial_headstart", False))

    def _schedule_context_prewarm(self) -> None:
        """Kick off a non-blocking background prewarm of DesktopContextCache.

        The cache's single-flight prewarm task is created synchronously (not from a
        wrapper task that has not run yet) so a first turn arriving before the loop
        next yields can still join it. The cache owns and cancels it in ``aclose()``.
        """
        cache = self._desktop_context_cache
        if cache is None or self._disposed:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        cache.start_prewarm()
        # The first actual turn can also re-advertise the companion. Its
        # resolver already ran, so avoid a second probe on that path.
        if self._reflex_prewarm is None:
            self._prewarm_reflex_dependencies()

    def _prewarm_reflex_dependencies(self) -> None:
        """Populate the resolver's local cache during attach and speech onset.

        No classification, live provider lookup or model invocation here.
        Always resolve again on admission: the resolver checks the current
        model, credential and usage stamps before accepting a cache hit.
        """
        if self._reflex_prewarm is not None and not self._reflex_prewarm.done():
            return
        resolve = self.resolve_model_tiers
        has_computer = any(tool.name == "computer" for tool in self._tools)

        def prepare() -> None:
            if self._disposed:
                return
            with contextlib.suppress(Exception):
                resolve()
            if has_computer and not self._disposed:
                # The first real action can otherwise block the loop for
                # ~100 ms importing the guard checkpoint. Warm only the code:
                # the runner still checks every call against live policy.
                with contextlib.suppress(Exception):
                    importlib.import_module("local_operator.guardrails.check")

        async def warm() -> None:
            # Cancelling to_thread cannot stop an auth-store read already in
            # progress. Drain the worker at teardown before final hooks close
            # the store. No turn or speech-onset handler joins this task.
            worker = asyncio.create_task(asyncio.to_thread(prepare))
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                await asyncio.gather(worker, return_exceptions=True)
                raise

        # This is session maintenance, never a Computer wake or steer. The
        # session task group cancels and joins it on either shutdown path.
        self._reflex_prewarm = self._spawn_background(warm())

    def trigger_context_prewarm(
        self,
        *,
        force: bool = True,
        include_observation: bool = True,
    ) -> bool:
        """Trigger non-blocking speech-onset prewarm (status + apps + warm observation)."""
        cache = self._desktop_context_cache
        if cache is None or self._disposed:
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = cache.start_prewarm(force=force, include_observation=include_observation)
        self._prewarm_reflex_dependencies()
        return task is not None

    def _computer_policy_store(self) -> ComputerPolicyStore:
        """Resolve this session's :class:`ComputerPolicyStore` (fail-closed on disk)."""
        controller = getattr(self, "_computer_worker", None)
        ctrl_store = getattr(controller, "policy_store", None) if controller is not None else None
        if isinstance(ctrl_store, ComputerPolicyStore):
            return ctrl_store
        cfg_dir = getattr(self, "_config_dir", None)
        if cfg_dir is None:
            cache = getattr(self, "_desktop_context_cache", None)
            cfg_dir = getattr(cache, "_config_dir", None) if cache is not None else None
        return ComputerPolicyStore(cfg_dir)

    def _sync_warm_observation_to_controller(self) -> WarmObservationSnapshot | None:
        """Register any fresh, policy-allowed warm observation on the worker controller."""
        cache = self._desktop_context_cache
        if cache is None or self._disposed:
            return None
        peek_warm = getattr(cache, "peek_warm_observation", None)
        if not callable(peek_warm):
            return None
        warm_obs = peek_warm()
        if not isinstance(warm_obs, WarmObservationSnapshot):
            return None
        if getattr(warm_obs, "mode", None) == "screenshot":
            return None
        warm_app = warm_obs.app_id.strip() if isinstance(warm_obs.app_id, str) else ""
        if not warm_app:
            return None
        decision = self._computer_policy_store().evaluate_target(
            warm_app,
            window_title=warm_obs.window_title,
        )
        if not decision.allowed:
            return None
        controller = getattr(self, "_computer_worker", None)
        if controller is not None and callable(
            getattr(controller, "register_warm_observation", None)
        ):
            if controller.register_warm_observation(warm_obs) is False:
                return None
        return warm_obs

    # -- Model tier resolution -----------------------------------------------

    def resolve_model_tiers(self) -> ResolvedModelTiers:
        """Resolve ``mini`` / ``mid`` / ``large`` tiers with zero network I/O."""
        return super().resolve_model_tiers()

    def resolve_worker_mid_tier(self) -> TierTarget | None:
        """Return the resolved fast tier for :class:`ComputerUseWorkerController`."""
        return super().resolve_worker_mid_tier()

    # -- Exclusive computer_hud tool & dedup-wrapped computer tool -----------

    def _install_computer_hud_tool(self) -> None:
        """Ensure ``computer_hud`` is installed exclusively on ``ComputerSession``."""
        hud_tool = getattr(self, "_computer_hud_tool", None)
        if hud_tool is None:
            return
        merged = [tool for tool in self._tools if tool.name != "computer_hud"]
        merged.append(hud_tool)
        self._tools = merged
        self._context.tools = self._tools
        self._refresh_tool_roster()

    def _wrap_computer_tool_for_dedup(self) -> None:
        """Wrap the ``computer`` tool so concurrent System-2 calls deduplicate against Lane 1.

        Uses a weak reference to ``self`` so tool closures never prevent GC of a
        disposed ``ComputerSession``.
        """
        wrapped_any = False
        updated: list[AgentTool] = []
        self_ref = weakref.ref(self)
        for tool in self._tools:
            if tool.name == "computer" and not getattr(
                tool.execute, "_computer_dedup_wrapped", False
            ):
                orig_execute = tool.execute

                async def _dedup_execute(
                    tool_call_id: str,
                    raw_params: dict[str, Any],
                    signal: Any = None,
                    on_update: Any = None,
                    call_context: Any = None,
                    _orig: Any = orig_execute,
                    _self_ref: Any = self_ref,
                ) -> ToolResult:
                    inst = _self_ref()
                    if inst is None:
                        return await _orig(
                            tool_call_id, raw_params, signal, on_update, call_context
                        )
                    return await inst._execute_computer_tool_with_dedup(
                        _orig,
                        tool_call_id,
                        raw_params,
                        signal=signal,
                        on_update=on_update,
                        call_context=call_context,
                    )

                setattr(_dedup_execute, "_computer_dedup_wrapped", True)
                setattr(_dedup_execute, "_computer_original", orig_execute)
                updated.append(tool.model_copy(update={"execute": _dedup_execute}))
                wrapped_any = True
            else:
                updated.append(tool)
        if wrapped_any:
            self._tools = updated
            self._context.tools = self._tools

    async def _execute_computer_tool_with_dedup(
        self,
        orig_execute: Any,
        tool_call_id: str,
        raw_params: dict[str, Any],
        *,
        signal: Any = None,
        on_update: Any = None,
        call_context: Any = None,
    ) -> ToolResult:
        """Serialize desktop mutations under ``_action_gate`` and prevent double-actions."""
        params_map = raw_params if isinstance(raw_params, Mapping) else {}
        op = str(params_map.get("op") or "").strip()
        # Ensure any speech-onset warm observation is registered in the worker
        # controller before Turn-1 act/batch/ground validates observation_id/frame_id.
        if op in {"act", "batch", "ground", "command"}:
            self._sync_warm_observation_to_controller()
        is_mutating = op in {"worker_start", "act", "batch", "command", "apps"}
        if not is_mutating:
            return await orig_execute(tool_call_id, raw_params, signal, on_update, call_context)

        epoch = self._abort_epoch
        async with self._action_gate:
            # A worker start can be parked behind an in-flight native action.
            # Stop must invalidate that plan too, not only already listed jobs.
            if epoch != self._abort_epoch or self._disposed or getattr(signal, "aborted", False):
                return ToolResult(
                    tool_call_id=tool_call_id, tool_name="computer", content=[], is_error=True
                )
            # System 2 now owns desktop execution; suppress any unstarted Lane 1 action
            # and prevent any late pre-output short-circuit.
            self._system2_computer_active = True
            self._turn_visible_output_started = True
            ledger = self._active_ledger

            if (
                op == "worker_start"
                and ledger is not None
                and ledger.generation == self._computer_turn_generation
            ):
                target = params_map.get("target")
                req_app = (
                    str(target.get("app_id") or "").strip() or None
                    if isinstance(target, Mapping)
                    else None
                )
                req_app_ids = (
                    params_map.get("app_ids")
                    if isinstance(params_map.get("app_ids"), Sequence)
                    and not isinstance(params_map.get("app_ids"), (str, bytes))
                    else None
                )
                controller = getattr(self, "_computer_worker", None)
                existing_wid = ledger.find_overlapping_live_worker(
                    app_id=req_app,
                    app_ids=req_app_ids,
                    controller=controller,
                )
                if existing_wid is not None and controller is not None:
                    goal_text = (
                        str(params_map.get("goal") or "").strip() or "Continue with updated goal."
                    )
                    steered = await controller.steer(
                        existing_wid,
                        command="instruct",
                        instruction=goal_text,
                    )
                    ledger.reflex_outcome = "deduplicated_worker"
                    return ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name="computer",
                        content=[
                            TextContent(
                                text=json.dumps(
                                    {
                                        "ok": True,
                                        "deduplicated": True,
                                        "steered_worker_id": existing_wid,
                                        "worker_status": steered,
                                    }
                                )
                            )
                        ],
                        is_error=False,
                    )

            if (
                op in {"act", "apps"}
                and ledger is not None
                and ledger.generation == self._computer_turn_generation
            ):
                kind, app_id, label = _map_computer_act_to_reflex_kind(params_map)
                if kind is not None:
                    existing_receipt = ledger.find_recent_duplicate_action(
                        action_kind=kind,
                        target_app_id=app_id,
                        target_label=label,
                    )
                    if existing_receipt is not None:
                        ledger.reflex_outcome = "deduplicated_action"
                        return ToolResult(
                            tool_call_id=tool_call_id,
                            tool_name="computer",
                            content=[
                                TextContent(
                                    text=json.dumps(
                                        {
                                            "ok": True,
                                            "already_executed_by_reflex": True,
                                            "receipt_id": existing_receipt.receipt_id,
                                            "action_kind": existing_receipt.action_kind,
                                            "target_app_id": existing_receipt.target_app_id,
                                            "target_label": existing_receipt.target_label,
                                        }
                                    )
                                )
                            ],
                            is_error=False,
                        )

            result = await orig_execute(tool_call_id, raw_params, signal, on_update, call_context)
            if not result.is_error:
                # Only mutations reach this branch, except read-only app
                # discovery. A foreground action can invalidate focus even
                # inside the replay window, or recover a failed correction.
                app_op = params_map.get("app_op") or params_map.get("operation") or "list"
                if op != "apps" or app_op != "list":
                    self._mark_system2_turn_action(params_map)
                    if ledger is not None:
                        ledger.invalidate_focus()
                        if ledger is self._active_ledger:
                            self._steer_effect = None
            return result

    def _merge_capability_tools(self, names: Sequence[str] = SESSION_CAPABILITY_TOOLS) -> None:
        super()._merge_capability_tools(names)
        self.set_tool_deferral(pins=("computer",))
        self._install_computer_hud_tool()
        self._wrap_computer_tool_for_dedup()

    def refresh_tools(self, tools: Sequence[AgentTool], *, republish: bool = True) -> bool:
        changed = super().refresh_tools(tools, republish=republish)
        self.set_tool_deferral(pins=("computer",))
        self._install_computer_hud_tool()
        self._wrap_computer_tool_for_dedup()
        return changed

    def _reconcile_computer_tool(self) -> None:
        was_advertisable = self._computer_host_advertisable
        super()._reconcile_computer_tool()
        if self._computer_host_advertisable and not was_advertisable:
            self.set_tool_deferral(pins=("computer",))
            self._schedule_context_prewarm()

    def _active_scoped_tool_gate(
        self,
        tool_name: str = "",
        arguments: dict[str, Any] | None = None,
    ) -> str | None:
        # Immediately latch System-2 ownership before approval/execution if it calls computer.
        if tool_name == "computer":
            self._system2_computer_active = True
            self._turn_visible_output_started = True
        elif tool_name == "computer_hud":
            self._turn_visible_output_started = True
        return super()._active_scoped_tool_gate(tool_name, arguments)

    # -- HUD display emission & secret scrubbing -----------------------------

    def _scrub_hud_value(self, raw: str, *, max_chars: int) -> str:
        """Scrub session secrets and credential shapes from HUD text before clamping."""
        return scrub_computer_text(
            raw,
            variables=getattr(self, "_variables", None),
            redact_fn=getattr(self, "_redact_tool_result_text", None),
            max_chars=max_chars,
        )

    def emit_hud_display(
        self,
        *,
        text: str = "",
        state: ComputerHudState = "answering",
        step: str | None = None,
        speak: bool = False,
        mode: ComputerHudMode = "replace",
        source: ComputerHudSource = "system2",
        turn_id: str | None = None,
        generation: int | None = None,
    ) -> ComputerHudDisplayEvent:
        """Scrub, fence, sequence, and emit one ephemeral ``ComputerHudDisplayEvent``."""
        event = self._build_hud_display(
            text=text,
            state=state,
            step=step,
            speak=speak,
            mode=mode,
            source=source,
            turn_id=turn_id,
            generation=generation,
        )
        self._queue_hud(event)
        return event

    def _queue_hud(self, event: ComputerHudDisplayEvent) -> None:
        """Keep synchronous tools/steers nonblocking, but order their deliveries.

        Chain only this generation's HUD work, not the session's unrelated
        background jobs. A steer starts a fresh chain immediately.
        """
        # An early background success must never be painted or spoken
        # before the host confirms the correction. Keep only the latest
        # candidate, without blocking newer progress or an actual error.
        effect = self._steer_effect
        if effect is not None and event.generation == self._computer_turn_generation:
            self._held_steer_card = None
            if event.source == "system2" and event.state in ("done", "delegated"):
                if not effect.done():
                    self._held_steer_card = event
                    return
                if not effect.result():
                    return
        token = self._turn_token
        if token is None:
            self._emit_nowait(event)
            return
        previous = self._hud_tail

        async def deliver() -> None:
            if previous is not None and not previous.done():
                await previous
            if token is self._turn_token and event.generation == self._computer_turn_generation:
                await self._emit(event)

        self._hud_tail = self._spawn_background(deliver())

    def _build_hud_display(
        self,
        *,
        text: str = "",
        state: ComputerHudState = "answering",
        step: str | None = None,
        speak: bool = False,
        mode: ComputerHudMode = "replace",
        source: ComputerHudSource = "system2",
        turn_id: str | None = None,
        generation: int | None = None,
        already_plain: bool = False,
    ) -> ComputerHudDisplayEvent:
        """Scrub, fence and sequence one HUD event, recording its turn facts.

        Split from :meth:`emit_hud_display` so the turn finalizer can AWAIT the
        delivery: the fire-and-forget path lands on a later loop pass, after
        ``prompt()`` has returned, and the end-of-turn card must reach every
        subscriber before the turn is reported over.
        """
        if source == "system2":
            self._turn_visible_output_started = True
            if not already_plain:
                try:
                    text = _plain_s2_text(text, self._variables)
                    if step is not None:
                        step = _plain_s2_text(step, self._variables)
                except Exception:  # noqa: BLE001 — a masking fault must fail closed
                    text, step = REDACTION_MARKER, None
        clean_text = self._scrub_hud_value(text, max_chars=HUD_TEXT_MAX_CHARS)
        clean_step = (
            self._scrub_hud_value(step, max_chars=HUD_STEP_MAX_CHARS) if step is not None else None
        )
        event = ComputerHudDisplayEvent(
            text=clean_text,
            state=state,
            step=clean_step,
            speak=bool(speak),
            mode=mode,
            turn_id=self._current_turn_id if turn_id is None else turn_id,
            generation=self._computer_turn_generation if generation is None else generation,
            hud_seq=self.next_hud_seq(),
            source=source,
        )
        if source == "system2":
            event = self._record_s2_card(event)
        return event

    def _record_s2_card(self, event: ComputerHudDisplayEvent) -> ComputerHudDisplayEvent:
        """Return the safe live update, caching only intentional answers.

        Desktop joins a raw append immediately. Sending the pieces separately
        can expose a registered value before the final, masked replacement.
        Own every System 2 join here, without re-parsing plain code literals.
        """
        if event.mode == "clear":
            self._turn_s2_card = None
            return event
        text = event.text.strip()
        step = event.step
        previous = self._turn_s2_card
        if event.mode == "append":
            if previous and previous.generation == event.generation:
                sep = "\n" if event.text.startswith(("\n", "\r")) else " "
                joined = previous.text + sep + text if text else previous.text
                text = self._scrub_hud_value(joined, max_chars=HUD_TEXT_MAX_CHARS + 1)
                if len(text) > HUD_TEXT_MAX_CHARS:
                    text = text[: HUD_TEXT_MAX_CHARS - 3] + "..."
                if step is None:
                    step = previous.step
            event = event.model_copy(update={"text": text, "step": step, "mode": "replace"})
        if event.state == "answering" and text:
            self._turn_s2_card = event.model_copy(update={"text": text})
        return event

    async def _emit(self, event: AgentEvent) -> None:
        # A built card can be withheld or superseded. Only a delivered
        # terminal can suppress the finalizer's localized failure card.
        if isinstance(event, ComputerHudDisplayEvent) and event.state in _TERMINAL_HUD_STATES:
            self._turn_terminal_hud_generation = event.generation
        # Remember how System 2's run ended so the turn finalizer can tell a
        # failed turn (provider error, cut-off) from a clean or stopped one.
        # Read BEFORE the base choke point re-labels it: ``error``/``aborted``/
        # ``cut_off_cause`` already carry the verdict the finalizer needs.
        if isinstance(event, AgentEndEvent) and self._pending_hud_steer is None:
            self._turn_s2_end = event
        await super()._emit(event)
        if isinstance(event, AgentEndEvent):
            # The consuming pipeline has flushed its held end (including
            # continuations). Don't make the HUD wait for unrelated journal
            # and background bookkeeping before releasing the wake's answer.
            await self._finish_steer()

    async def _settle_hud(
        self,
        token: object,
        ledger: TurnActionLedger,
        *,
        abort_epoch: int,
        cancelled: bool,
        failed: bool,
    ) -> None:
        """One explicit live boundary, after the last card, even on early return.

        An agent_end is neither this boundary nor necessarily the end of the
        prompt. A subscriber may suspend, so recheck ownership after each await.
        Disposal and supersession withdraw the old turn rather than settling it.
        """
        while token is self._turn_token and not self._disposed:
            tail = self._hud_tail
            if tail is not None and not tail.done():
                await asyncio.shield(tail)
                continue
            generation = self._computer_turn_generation
            end = self._turn_s2_end
            stopped = (
                cancelled
                or self._abort_epoch != abort_epoch
                # The loop also uses aborted=True for an involuntary output
                # limit. Session classifies it as an error after we see it.
                or bool(end and end.aborted and not (end.error or end.cut_off_cause))
            )
            if not stopped:
                if failed:
                    await self._show_turn_failure_hud(token)
                else:
                    await self._ensure_turn_hud_outcome(token=token, ledger=ledger)
            if token is not self._turn_token or self._disposed:
                return
            if generation != self._computer_turn_generation or self._hud_tail is not tail:
                continue
            await self._emit(
                ComputerTurnSettledEvent(
                    turn_id=ledger.turn_id,
                    generation=generation,
                    outcome=(
                        "stopped" if stopped or self._abort_epoch != abort_epoch else "complete"
                    ),
                )
            )
            return

    async def _show_turn_failure_hud(self, token: object) -> None:
        """Put the short, localized failure card on the HUD for the turn ``token``."""
        if self._disposed or token is not self._turn_token:
            return
        generation = self._computer_turn_generation
        if self._turn_terminal_hud_generation == generation:
            return
        from local_operator.i18n.keys import wire_computer_hud as _hud_copy

        _t = tr("wire.computer_hud")
        await self._emit(
            self._build_hud_display(
                text=_t(_hud_copy.turn_failed_text()),
                state="error",
                step=_t(_hud_copy.turn_failed_step()),
                mode="replace",
                source="system2",
                generation=generation,
            )
        )

    async def _ensure_turn_hud_outcome(self, *, token: object, ledger: TurnActionLedger) -> None:
        """Fill a missing answer or failure on a normal Computer turn.

        System 2 reaches the HUD only through the ``computer_hud`` tool, so a
        run that FAILED (a provider error such as Vertex's HTTP 400, a cut-off)
        or answered in plain text without calling it left the user looking at
        System 1's "On it…" ack forever -- the turn was over and nothing said
        so. Measured live on google-vertex/gemini-4-neon: 3 of 3 turns ended
        that way. This runs once, when the turn finalizes, at the generation
        the turn ENDS on (a steered continuation's, never the superseded
        one's), and adds at most one card -- none when a terminal card
        (done/delegated/error) is already showing at that generation:

        * a deliberate stop (``aborted`` without an error) adds nothing;
        * a clean run where System 2 painted an answering card keeps THAT card's
          text -- it is the answer the model chose to show; a trailing chat
          line ("I showed it on the HUD.") must not replace it. A non-terminal
          card (``answering``, the tool's default) is settled by re-emitting
          the same text as ``done``, because non-terminal states keep the live
          turn active on the HUD;
        * a clean run that painted only progress or no card but whose final assistant
          row has text mirrors that answer as the ``done`` card. The answer is
          read from the run's own end event, NOT by index into the context:
          end-of-turn compaction replaces the message list first (review M1);
        * a clean run with no card and no text that still acted (a
          ``computer`` call) is left as it is;
        * anything else -- a failed run, or a clean run with no output at
          all -- gets the short localized failure card.
        """
        if self._disposed or token is not self._turn_token:
            return
        generation = self._computer_turn_generation
        steered = ledger.generation != generation
        if self._turn_terminal_hud_generation == generation or (
            ledger.reflex_completed_alone and not steered
        ):
            return
        end = self._turn_s2_end
        failed = end is not None and bool(end.error or end.cut_off_cause)
        if not failed:
            card = self._turn_s2_card
            if card is not None and card.generation == generation:
                await self._emit(
                    self._build_hud_display(
                        text=card.text,
                        state="done",
                        step=card.step,
                        already_plain=True,
                        mode="replace",
                        source="system2",
                        generation=generation,
                    )
                )
                return
            answer = ""
            for message in reversed(end.messages if end is not None else []):
                if getattr(message, "role", None) == "user":
                    break  # Never search beyond the input that owns this reply.
                if getattr(message, "role", None) == "assistant":
                    answer = str(getattr(message, "text", "") or "").strip()
                    if answer:
                        break
            if answer:
                await self._emit(
                    self._build_hud_display(
                        text=answer,
                        state="done",
                        mode="replace",
                        source="system2",
                        generation=generation,
                    )
                )
                return
            if self._turn_visible_output_started:
                return
        await self._show_turn_failure_hud(token)

    def emit_worker_hud(
        self,
        step: str,
        *,
        worker_id: str,
        token: int,
        turn_id: str,
        state: Literal["acting", "ack"] = "acting",
    ) -> ComputerHudDisplayEvent | None:
        """Emit a subtle, generation-fenced System-1 progress cue from a running worker.

        Drops silently whenever the session has advanced past ``token`` (a newer
        user steer or System-2 turn) or is disposed so stale workers can never
        clobber live HUD chrome. Never emits ``done`` or ``answering``.
        """
        del worker_id
        if self._disposed or self._computer_turn_generation != token:
            return None
        safe_state: ComputerHudState = "ack" if state == "ack" else "acting"
        clean_step = self._scrub_hud_value(step, max_chars=_WORKER_HUD_STEP_MAX_CHARS).strip()
        if not clean_step:
            return None
        return self.emit_hud_display(
            text="",
            state=safe_state,
            step=clean_step,
            speak=False,
            mode="replace",
            source="system1",
            turn_id=turn_id or self._current_turn_id,
            generation=token,
        )

    # -- Volatile Chief-of-Staff (Aida) awareness & prompt cache hygiene -----

    def _read_aida_awareness(self) -> tuple[str, str] | None:
        """Return ``(live_display_name, session_id)`` when Aida is configured."""
        try:
            from local_operator.aida import naming as aida_naming
            from local_operator.aida import state as aida_state

            state = aida_state.read_state(self._config_dir)
            if not isinstance(state, Mapping):
                return None
            aida_sid = state.get("session_id")
            if not isinstance(aida_sid, str) or not aida_sid.strip():
                return None
            name = aida_naming.live_display_name(self._config_dir).strip() or "Aida"
            return name, aida_sid.strip()
        except Exception:  # noqa: BLE001
            return None

    def _build_aida_directive(self) -> str:
        """Build the volatile 2-line Chief-of-Staff (Aida) directive when configured."""
        aida = self._read_aida_awareness()
        if aida is None:
            return ""
        aida_name, aida_sid = aida
        return (
            f"Chief of Staff: {aida_name} (session_id={aida_sid}). "
            f"When the user asks to tell/ask {aida_name} or their Chief of Staff "
            f"to handle something, "
            f'delegate via send(target="{aida_name}", message="...") '
            f'(or session="{aida_sid}" if disambiguating) and update the HUD via '
            f'computer_hud(state="delegated", step="Sent to {aida_name}", text="...").'
        )

    def _build_computer_preamble(self) -> str:
        """Build the volatile Computer preamble preserving ``COMPUTER_COPILOT_PREAMBLE``."""
        from local_operator.session_factory import COMPUTER_COPILOT_PREAMBLE

        base = f"{COMPUTER_COPILOT_PREAMBLE}\n\n{_COMPUTER_BASE_PREAMBLE}"
        directive = self._build_aida_directive()
        if not directive:
            return base
        return f"{base}\n\n{directive}"

    async def _prepare_system_blocks(
        self, model: Any = None, *, commit_state: bool = True
    ) -> list[str]:
        """Refresh volatile Aida awareness without breaking frozen prompt-cache prefix.

        Under ``append_only_state=True``, ``super()._prepare_system_blocks()``
        already emits any change in ``self._goal_state.run_brief`` as an
        append-only ``[session-state]`` delta while keeping
        ``self._frozen_system_blocks`` 100% byte-identical across turns and
        Aida renames. Only legacy non-append-only providers append the
        directive to ``blocks[-1]``.
        """
        updated_preamble = self._build_computer_preamble()
        if self._goal_state.run_brief != updated_preamble:
            self._goal_state.run_brief = updated_preamble
            self._goal_state.run_brief_tag = "computer-copilot"
        blocks = await super()._prepare_system_blocks(model, commit_state=commit_state)
        if not getattr(self._system_blocks_provider, "append_only_state", False):
            directive = self._build_aida_directive()
            if directive and len(blocks) >= 3 and directive not in blocks[-1]:
                blocks = list(blocks)
                blocks[-1] = f"{blocks[-1]}\n\n{directive}" if blocks[-1] else directive
                if getattr(self, "_context", None) is not None:
                    self._context.system_blocks = list(blocks)
        return blocks

    # -- Opt-in prompt-cache keepalive ---------------------------------------

    def _computer_cache_keepalive_opted_in(self) -> bool:
        """Return True when ``computer.cache_keepalive`` is explicitly enabled in config."""
        return bool(self._computer_config_section().get("cache_keepalive", False))

    def _keepalive_settings(self) -> Any | None:
        """Honor explicit ``computer.cache_keepalive=True`` even when global mode is ``off``."""
        base = super()._keepalive_settings()
        if base is not None:
            return base
        if self._disposed or self._parent_session_id:
            return None
        if not self._computer_cache_keepalive_opted_in():
            return None
        from local_operator.compaction import api as compaction_api

        return self._compaction_settings or compaction_api.CompactionSettings()

    def _keepalive_covers(self, mode: str) -> bool:
        """Opt resident Computer sessions into keepalive under always_on or config opt-in."""
        if super()._keepalive_covers(mode):
            return True
        if mode == "always_on":
            return True
        return self._computer_cache_keepalive_opted_in()

    # -- Transient TurnActionLedger & Turn-1 Warm Context injection ----------

    def _render_steered_workers_fallback_note(self, controller: Any) -> str | None:
        """Fallback steered-worker notice when a steer arrived without an active ledger."""
        ctx = self._steered_workers_context
        if ctx is None or ctx[0] != self._computer_turn_generation:
            return None
        live_ids: list[str] = []
        for wid in ctx[1]:
            if not wid:
                continue
            if controller is not None:
                try:
                    detail = controller.status(wid, tail=1)
                    if str(detail.get("state") or "") in ("completed", "failed", "cancelled"):
                        continue
                except Exception:  # noqa: BLE001
                    continue
            if wid not in live_ids:
                live_ids.append(wid)
        if not live_ids:
            return None
        ids_str = ", ".join(live_ids)
        return (
            f"[Active computer worker(s) {ids_str} already steered in-flight with this "
            "instruction — do NOT stop them or spawn duplicate workers; coordinate or "
            "summarize as they progress]"
        )

    def _build_turn1_warm_context_blocks(
        self, shaped: Sequence[Any]
    ) -> list[TextContent | ImageContent]:
        """Inject speech-onset prewarmed desktop + screenshot context on Turn 1 only."""
        if self._system2_computer_active or self._disposed:
            return []
        if not shaped or getattr(shaped[-1], "role", None) != "user":
            return []
        cache = self._desktop_context_cache
        if cache is None:
            return []
        warm_obs = self._sync_warm_observation_to_controller()
        if warm_obs is None:
            return []

        parts = [f"observation_id={warm_obs.observation_id}"]
        if warm_obs.frame_id:
            parts.append(f"frame_id={warm_obs.frame_id}")
        if warm_obs.app_id:
            parts.append(f"app_id={warm_obs.app_id}")
        if warm_obs.window_id:
            parts.append(f"window_id={warm_obs.window_id}")
        if warm_obs.model_visible_width and warm_obs.model_visible_height:
            parts.append(
                f"model_visible={warm_obs.model_visible_width}x{warm_obs.model_visible_height}"
            )
        lines = [
            f"[Pre-warmed Desktop Snapshot · {', '.join(parts)} — ready for immediate "
            "Turn-1 act/ground without a separate observe turn]"
        ]
        peek_snap = getattr(cache, "peek", None)
        snap = peek_snap(max_age_s=DESKTOP_CONTEXT_TTL_S * 4) if callable(peek_snap) else None
        if (
            isinstance(snap, FrontmostContextSnapshot)
            and snap.companion_available
            and snap.running_apps
        ):
            policy_store = self._computer_policy_store()
            visible_running: list[str] = []
            for aid, name in snap.running_apps:
                if not isinstance(aid, str) or not aid.strip():
                    continue
                if not policy_store.evaluate_target(aid).allowed:
                    continue
                label = name.strip() if isinstance(name, str) and name.strip() else aid.strip()
                visible_running.append(f"{label}({aid.strip()})")
                if len(visible_running) >= 10:
                    break
            if visible_running:
                lines.append(f"Running apps: {', '.join(visible_running)}")

        blocks: list[TextContent | ImageContent] = [TextContent(text="\n".join(lines))]
        model = getattr(self, "_model", None)
        supports_images = getattr(model, "supports_images", True) if model is not None else True
        if supports_images and warm_obs.image_content is not None:
            blocks.append(warm_obs.image_content)
        return blocks

    def _compose_transform_context(self) -> Any:
        base_transform = super()._compose_transform_context()

        def transform(messages: list[Any]) -> list[Any]:
            shaped = base_transform(messages)
            controller = getattr(self, "_computer_worker", None)
            ledger = self._active_ledger
            text_sections: list[str] = []
            if ledger is not None and ledger.generation == self._computer_turn_generation:
                note = ledger.render_context_note(controller)
                if note:
                    text_sections.append(note)
            else:
                fallback_note = self._render_steered_workers_fallback_note(controller)
                if fallback_note:
                    text_sections.append(fallback_note)

            # Reflex-loop observation/result/handoff facts from the turn bus: the
            # background loop reads what the other loop has seen and done.
            bus_note = self._turn_bus_steering_note()
            if bus_note:
                text_sections.append(bus_note)

            warm_blocks = self._build_turn1_warm_context_blocks(shaped)
            if not text_sections and not warm_blocks:
                return shaped

            blocks: list[Any] = []
            if text_sections:
                blocks.append(TextContent(text="\n\n".join(text_sections)))
            blocks.extend(warm_blocks)
            # Append AFTER cached history prefix with _ephemeral=True so provider
            # prompt-cache breakpoints remain pinned on the durable history.
            ephemeral = Message(role="user", content=blocks)
            ephemeral._ephemeral = True
            return [*shaped, ephemeral]

        return transform

    # -- Parallel Dual-Process Turn Orchestration (Fix #5) -------------------

    async def _emit_initial_hud_ack(
        self,
        utterance: str,
        snapshot: FrontmostContextSnapshot | None,
        *,
        turn_id: str,
        generation: int,
    ) -> ComputerHudDisplayEvent:
        """Emit and flush a deterministic <=5 ms local HUD ack before any LLM call runs.

        Awaits ``self._emit`` directly instead of scheduling a fire-and-forget task
        so subscribers / Desktop SSE bridges receive the ack immediately (<1 ms)
        before synchronous tier lookup or ``super().prompt()`` setup runs.

        ``snapshot`` is whatever the desktop cache already holds (``None`` on a
        session's first turn), never a fresh probe: the ack must not wait on
        desktop I/O. An app name is used only from a companion-available snapshot.
        """
        app_name: str | None = None
        aida_name: str | None = None
        if snapshot is not None:
            aida_name = snapshot.aida_name
            if snapshot.companion_available:
                app_name = snapshot.app_name
        step = initial_ack_step(
            utterance,
            app_name=app_name,
            aida_name=aida_name,
        )
        clean_step = self._scrub_hud_value(step, max_chars=HUD_STEP_MAX_CHARS)
        event = ComputerHudDisplayEvent(
            text="",
            state="ack",
            step=clean_step,
            speak=False,
            mode="replace",
            turn_id=turn_id,
            generation=generation,
            hud_seq=self.next_hud_seq(),
            source="system1",
            await_settlement=True,
        )
        if generation == self._computer_turn_generation and not self._disposed:
            await self._emit(event)
        return event

    def _pop_reflex_assistant_message(self) -> AgentMessage | None:
        """Return the single reflex assistant message when System 2 short-circuited pre-output."""
        ledger = self._active_ledger
        if (
            ledger is None
            or ledger.reflex_outcome != "skipped_s2"
            or ledger.reflex_completed_alone
            or self._turn_visible_output_started
        ):
            return None
        ledger.reflex_completed_alone = True
        return Message.assistant(ledger.reflex_final_text or "Done.")

    async def _finalize_reflex_assistant_message(self, assistant_text: str) -> None:
        """Append ONLY the reflex assistant row when base ``prompt()`` aborted with zero S2 rows.

        Unlike :meth:`_record_reflex_only_turn`, never writes a second user row or
        ``AgentStartEvent`` because base ``prompt()`` already persisted the user row.
        """
        assistant_msg = Message.assistant(assistant_text or "Done.")
        try:
            await self._transcript.append_message(assistant_msg)
            self._context.messages.append(assistant_msg)
            await self._emit(MessageStartEvent(message=assistant_msg))
            await self._emit(MessageEndEvent(message=assistant_msg))
            await self._emit(TurnEndEvent(message=assistant_msg))
        finally:
            self.refresh_frontend_state()

    def _maybe_reflex_short_circuit_locked(
        self,
        *,
        final_text: str,
        hud_step: str | None,
        speak: bool,
        turn_id: str,
        generation: int,
        ledger: TurnActionLedger,
        escalation_gate: _EscalationGate | None,
        parallel_abort: bool,
    ) -> bool:
        """Attempt pre-output System-2 short-circuit; caller MUST hold ``self._action_gate``."""
        if (
            generation != self._computer_turn_generation
            or self._disposed
            or (escalation_gate is not None and escalation_gate.escalated)
            or self._system2_computer_active
            or self._turn_visible_output_started
        ):
            if escalation_gate is not None:
                escalation_gate.escalated = True
            return False

        ledger.reflex_outcome = "skipped_s2"
        ledger.reflex_final_text = final_text
        if escalation_gate is not None and parallel_abort:
            escalation_gate.escalated = True
        self.emit_hud_display(
            text=final_text,
            state="done",
            step=hud_step,
            speak=speak,
            mode="replace",
            source="system1",
            turn_id=turn_id,
            generation=generation,
        )
        if parallel_abort:
            self._abort_active_turn(reason="reflex_resolved")
        return True

    def _cancel_reflex_lane(self, reason: str = "steer_superseded") -> None:
        """Abort and cancel any active Lane 1 reflex task immediately."""
        self._held_steer_card = None
        effect, self._steer_effect = self._steer_effect, None
        if effect is not None and not effect.done():
            effect.set_result(False)
        abort = self._reflex_abort
        self._reflex_abort = None
        if abort is not None:
            abort.abort(reason)
        task = self._reflex_task
        self._reflex_dispatch = None
        self._reflex_task = None
        if task is not None and not task.done():
            task.cancel()
        if self._active_ledger is not None:
            self._active_ledger.mark_planned_superseded()

    async def _dispatch_reflex_tool(
        self,
        args: dict[str, Any],
        *,
        ledger: TurnActionLedger,
        abort: AbortSignal,
        opening_label: str | None,
    ) -> ToolResult:
        """Run one vetted effect through the session's actual scoped Computer tool.

        We already hold _action_gate. Use the executor under our own dedup
        wrapper, not a newly built tool (which could broaden app_ids). The
        ordinary planner/runner still owns tool gates, approval and Guard.
        """
        from local_operator.computer_use.tool import REFLEX_FENCE
        from local_operator.guard.session_scope import require_session_writable
        from local_operator.harness.loop import LoopContext
        from local_operator.harness.types import LoopConfig, ToolCall

        bound = next((t for t in self._tools if t.name == "computer"), None)
        execute = getattr(getattr(bound, "execute", None), "_computer_original", None)
        if bound is None or execute is None:
            return ToolResult(
                tool_call_id=ledger.turn_id, tool_name="computer", content=[], is_error=True
            )
        controller = self._ensure_computer_worker()
        context = LoopContext(
            tools=[bound.model_copy(update={"execute": execute})],
            messages=list(self._context.messages),
            tool_context=self._build_tool_context().model_copy(
                update={"send_turn_id": ledger.turn_id}
            ),
        )
        config = LoopConfig(
            model=self._model,
            convert_to_llm=self._render_for_request,
            stream_fn=self._stream_fn,
            tool_gate=super()._active_scoped_tool_gate,
            guard_system1=self._guard_system1,
            redact_tool_arguments=(
                self._redact_tool_arguments_text if self._variables is not None else None
            ),
        )
        call = ToolCall(name="computer", arguments=args)
        plan = await self._loop._plan_call(call, context, config)
        if args["op"] == "apps":
            # Public label only: never put a transcript, a title, or a model's
            # proposed HUD string on the wire as a cursor intent.
            plan.intent = opening_label

        def current(bound_controller: Any) -> bool:
            require_session_writable(self._config_dir, self._session_id)
            return (
                plan.guard_checked
                and not abort.aborted
                and not self._disposed
                and self._active_ledger is ledger
                and ledger.generation == self._computer_turn_generation
                and not self._system2_computer_active
                and self.pending_gate is None
                and bound_controller is controller
                and self._computer_worker is controller
                and any(t is bound for t in self._tools)
            )

        token = REFLEX_FENCE.set(current)
        try:
            return await self._loop._runner_result(
                plan,
                context,
                config,
                abort,
                asyncio.Queue(),
                allow_one_turn_secret=False,
            )
        finally:
            REFLEX_FENCE.reset(token)

    # -- Turn bus: two-loop handoff, directives & steering context -----------

    def _turn_bus(self) -> TurnBus:
        """Return this conversation's shared reflex/background turn bus."""
        bus: TurnBus | None = getattr(self, "_turn_bus_ref", None)
        if bus is None or bus.closed:
            bus = get_turn_bus(self._session_id)
            self._turn_bus_ref = bus
            # Sequence numbers restart with a fresh bus: release any old claim.
            self._turn_directive_cursor = 0
        return bus

    def _claim_turn_directive(self, event: TurnEvent | None) -> bool:
        """Claim one directive event for execution (at most once per bus seq).

        The lane's start-of-turn read, its post-model read and the bounded turn
        listener all run on the same event loop, so this check-and-set is
        atomic: no directive can be executed twice by two claimers.
        """
        if event is None or event.kind != "directive":
            return False
        cursor = int(getattr(self, "_turn_directive_cursor", 0))
        if event.seq <= cursor:
            return False
        self._turn_directive_cursor = event.seq
        return True

    async def _execute_turn_directive(
        self,
        event: TurnEvent,
        *,
        turn_id: str,
        generation: int,
        snapshot: FrontmostContextSnapshot,
        tiers: ResolvedModelTiers,
        ledger: TurnActionLedger,
    ) -> None:
        """Run one turn-bus directive through the reflex action path.

        A directive is the brain's next concrete on-screen step: a structured
        action executes directly, a text-only directive gets one bounded
        fast-tier call with the directive in the prompt. This never
        short-circuits the background turn (the brain is driving it).
        """
        await self._run_reflex_lane(
            utterance=ledger.utterance,
            turn_id=turn_id,
            generation=generation,
            snapshot=snapshot,
            tiers=tiers,
            ledger=ledger,
            abort=AbortSignal(),
            headstart_done=None,
            allow_skip_system2=False,
            escalation_gate=None,
            parallel_short_circuit=False,
            directive=event,
            publish_observation=False,
        )

    def _spawn_goal_directive(
        self,
        event: TurnEvent,
        *,
        turn_id: str,
        generation: int,
        snapshot: FrontmostContextSnapshot,
        tiers: ResolvedModelTiers,
        ledger: TurnActionLedger,
    ) -> asyncio.Task[None] | None:
        """Run a GOAL directive's System-1 command plan in its OWN task.

        A goal is the background brain handing the fast loop a compact
        multi-step goal: ``_run_reflex_lane`` resolves it to the ``command_goal``
        decision (no reflex model call) and runs ``computer(op='command')``,
        which plans and executes several steps for up to
        ``COMMAND_WALL_TIME_BUDGET_S``. That lifetime is far longer than one
        action, so the goal owns a task here instead of running inline in the
        directive listener (cancelled when ``super().prompt()`` returns) or in
        Lane 1's utterance task (cancelled by ``_finish_hud``). The turn
        finalizer holds the turn open for it (``_hold_turn_for_goals``), so the
        ledger and generation fence it acts under stay live; ``abort`` / ``steer``
        / a new prompt cancel it, and ``dispose`` reaps it with the other
        background tasks.
        """
        if self._disposed:
            return None
        task = asyncio.create_task(
            self._execute_turn_directive(
                event,
                turn_id=turn_id,
                generation=generation,
                snapshot=snapshot,
                tiers=tiers,
                ledger=ledger,
            )
        )
        self._goal_tasks.add(task)
        self._bg_tasks.add(task)
        task.add_done_callback(self._goal_tasks.discard)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _cancel_goal_directives(self, reason: str = "superseded") -> None:
        """Cancel every in-flight detached GOAL directive (stop / steer / new turn)."""
        del reason
        for task in list(self._goal_tasks):
            if not task.done():
                task.cancel()

    async def _hold_turn_for_goals(self) -> None:
        """Hold the finished background turn open until its GOAL directives land.

        A goal runs under this turn's ledger and generation fence, which
        ``_finish_hud`` retires. Awaiting the goal tasks BEFORE that finalizer
        keeps both valid for the whole System-1 command plan — the same lifetime
        a model-issued ``computer(op='command')`` tool call has. Bounded by
        ``GOAL_DIRECTIVE_TURN_HOLD_MAX_S`` (the planner itself is capped at
        ``COMMAND_WALL_TIME_BUDGET_S``): a goal still running past the bound is
        left to die on the retired fence instead of waiting unbounded.
        """
        deadline = time.monotonic() + GOAL_DIRECTIVE_TURN_HOLD_MAX_S
        while True:
            pending = [task for task in self._goal_tasks if not task.done()]
            if not pending:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.wait(pending, timeout=remaining)

    async def _follow_turn_directives(
        self,
        *,
        turn_id: str,
        generation: int,
        snapshot: FrontmostContextSnapshot,
        tiers: ResolvedModelTiers,
        ledger: TurnActionLedger,
    ) -> None:
        """Bounded listener: execute directives that arrive after Lane 1 finished.

        Runs while the background (lane-2) turn is live. Every wait is bounded
        (``TURN_DIRECTIVE_WAIT_S`` slice, ``TURN_DIRECTIVE_LISTEN_MAX_S`` total)
        and the loop ends with the turn, a generation change, a closed bus or
        the budget — nothing waits unbounded. A single-step directive executes
        inline; a GOAL directive is handed to its own detached task
        (``_spawn_goal_directive``) so the turn boundary cannot cancel it.
        """
        bus = self._turn_bus()
        # Scan from the start of the ring: the claim cursor (not the wait cursor)
        # is what makes a directive execute at most once, so a directive that
        # landed between Lane 1's last read and this listener starting is still
        # picked up, and anything Lane 1 already claimed is skipped.
        cursor = 0
        deadline = time.monotonic() + TURN_DIRECTIVE_LISTEN_MAX_S
        while (
            not self._disposed
            and generation == self._computer_turn_generation
            and self._background_turn_active()
            and not bus.closed
            and time.monotonic() < deadline
        ):
            event = await bus.wait_for(
                "directive", generation, TURN_DIRECTIVE_WAIT_S, after_seq=cursor
            )
            if event is None:
                continue
            cursor = event.seq
            if event.generation != bus.generation or event.generation != generation:
                continue  # superseded by a newer generation
            if not self._claim_turn_directive(event):
                continue  # the lane already acted on this one
            if event.goal().strip():
                # A GOAL directive runs the System-1 command planner for up to
                # the command wall budget; detached, so cancelling this listener
                # at turn end cannot kill it.
                self._spawn_goal_directive(
                    event,
                    turn_id=turn_id,
                    generation=generation,
                    snapshot=snapshot,
                    tiers=tiers,
                    ledger=ledger,
                )
                continue
            await self._execute_turn_directive(
                event,
                turn_id=turn_id,
                generation=generation,
                snapshot=snapshot,
                tiers=tiers,
                ledger=ledger,
            )

    async def _reflex_context(self) -> tuple[FrontmostContextSnapshot, ResolvedModelTiers]:
        """Overlap the desktop probe with independent auth and usage lookups."""
        cache = self._desktop_context_cache
        controller = getattr(self, "_computer_worker", None)
        active_worker_id: str | None = None
        active_worker_goal: str | None = None
        if controller is not None:
            for row in controller.list_workers():
                if str(row.get("state") or "") not in (
                    "completed",
                    "failed",
                    "cancelled",
                ):
                    active_worker_id = str(row.get("worker_id") or "") or None
                    active_worker_goal = str(row.get("goal") or "") or None
                    break
        if cache is not None:
            snapshot, tiers = await asyncio.gather(
                cache.snapshot(
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                ),
                asyncio.to_thread(self.resolve_model_tiers),
            )
        else:
            tiers = await asyncio.to_thread(self.resolve_model_tiers)
            snapshot = FrontmostContextSnapshot(
                captured_at_ms=int(time.time() * 1000),
                focus_epoch=None,
                app_id=None,
                app_name=None,
                window_title=None,
                secure_input=False,
                running_apps=(),
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=None,
                companion_available=False,
            )

        return snapshot, tiers

    async def _ordered_reflex_candidates(
        self, tiers: ResolvedModelTiers
    ) -> AsyncGenerator[TierTarget, None]:
        """Only pay for the large-model classification fork on failover.

        Both the metadata and legacy rosters are already health-filtered.
        A provider without cached metadata may have served every recent
        request from its legacy roster. Include it in the same local ranking
        without calling the large model to classify any new candidates.
        """
        seen: set[tuple[str, str]] = set()
        if tiers.fast is not None:
            if tiers.fast.source == "effort_tier_override":
                # Try the user's choice before any history lookup.
                seen.add((tiers.fast.provider, tiers.fast.model_id))
                yield tiers.fast
            fast = {(t.provider, t.model_id) for t in (tiers.fast, *tiers.fast_fallbacks)}
            candidates = reflex_candidates(tiers)
            if len(candidates) > 1 and fast - seen:
                candidates = await asyncio.to_thread(
                    order_reflex_routes,
                    candidates,
                    config_dir=self._config_dir,
                    session_id=self._session_id,
                )
            # Only a proven route promoted into a fast slot can jump the
            # classifier. Keep displaced fast routes available on failover.
            for index, target in enumerate(candidates):
                key = (target.provider, target.model_id)
                if key not in seen and (index < len(fast) or key in fast):
                    seen.add(key)
                    yield target
        for target in await self._tier_resolver.resolve_reflex_candidates(tiers):
            key = (target.provider, target.model_id)
            if key not in seen:
                seen.add(key)
                yield target

    async def _invoke_reflex_candidates(
        self,
        *,
        tiers: ResolvedModelTiers,
        utterance: str,
        snapshot: FrontmostContextSnapshot,
        abort: AbortSignal,
        generation: int,
        directive: TurnEvent | None,
    ) -> tuple[ReflexDecision | None, bool]:
        """Ask the fast-tier candidates for one decision; returns ``(decision, called)``."""
        called = False
        # Fast tier first (metadata-ranked + one-time classified), legacy
        # mini roster deduped behind it as a backstop (design §4.12).
        ledger = getattr(self, "_active_ledger", None)
        async for cand in self._ordered_reflex_candidates(tiers):
            if abort.aborted or generation != self._computer_turn_generation:
                return None, called
            if self._reflex_bench.is_benched(cand):
                continue
            called = True
            try:
                decision = await invoke_reflex_model(
                    self._stream_fn,
                    tier=cand,
                    utterance=utterance,
                    snapshot=snapshot,
                    abort=abort,
                    directive=directive,
                    dispatched=self._reflex_dispatch,
                )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — bench failing mini candidate and try fallback
                self._reflex_bench.bench(cand)
                continue
            if decision is not None:
                if ledger is not None:
                    # Surface which provider/model served the reflex loop.
                    ledger.reflex_route = f"{cand.provider}/{cand.model_id}"
                return decision, called
            if abort.aborted or generation != self._computer_turn_generation:
                return None, called
            self._reflex_bench.bench(cand)
        return None, called

    def _sync_turn_bus_generation(self, generation: int | None = None) -> int:
        """Fence the bus to this session's turn generation.

        Advancing the generation makes every earlier directive inert. Called on
        every new utterance and on a steer (barge-in).
        """
        target = self._computer_turn_generation if generation is None else int(generation)
        return self._turn_bus().advance_generation(target)

    def publish_turn_directive(
        self,
        text: str,
        plan_hint: str = "",
        *,
        action: Mapping[str, Any] | None = None,
        goal: str | None = None,
    ) -> TurnEvent | None:
        """Publish the brain's next step (or goal) for the reflex loop.

        ``action`` carries optional structured reflex-decision fields
        (``action_kind`` + coordinates/text/keys) so the reflex loop turns the
        directive straight into a tool call; without it the directive is prompt
        context only. ``goal`` publishes a GOAL directive: one compact multi-step
        goal the fast loop runs through the System-1 ``command`` planner.
        """
        if self._disposed:
            return None
        if goal:
            return self._turn_bus().publish_directive(text, plan_hint, action=action, goal=goal)
        return self._turn_bus().publish_directive(text, plan_hint, action=action)

    def _turn_bus_steering_note(self) -> str | None:
        """Render recent reflex observation/result/handoff events for System 2."""
        bus = peek_turn_bus(self._session_id)
        if bus is None:
            return None
        generation = self._computer_turn_generation
        if bus.generation != generation:
            return None
        note = render_steering_context(
            bus.events(generation=generation),
            kinds=("observation", "result", "handoff"),
        )
        if not note:
            return None
        return f"[Turn bus · gen={generation} · reflex loop facts]\n{note}"

    def _publish_reflex_observation(
        self,
        *,
        utterance: str,
        turn_id: str,
        generation: int,
        snapshot: FrontmostContextSnapshot,
    ) -> TurnEvent | None:
        """Publish what is on screen (and the new speech) for the background loop."""
        bus = self._turn_bus()
        bus.advance_generation(generation)
        return bus.publish_nowait(
            "observation",
            {
                "turn_id": turn_id,
                "utterance": utterance,
                "app_id": snapshot.app_id,
                "app_name": snapshot.app_name,
                "window_title": snapshot.window_title,
                "secure_input": snapshot.secure_input,
                "active_worker_id": snapshot.active_worker_id,
                "active_worker_goal": snapshot.active_worker_goal,
                "companion_available": snapshot.companion_available,
                "running_apps": [
                    f"{name}({aid})" for aid, name in compact_app_roster(snapshot, utterance)
                ],
            },
            generation=generation,
        )

    def _publish_reflex_result(
        self,
        *,
        turn_id: str,
        generation: int,
        decision: ReflexDecision,
        status: str,
        ok: bool,
        target_app_id: str | None,
        target_label: str | None = None,
        worker_id: str | None = None,
        error: str | None = None,
    ) -> TurnEvent | None:
        """Publish what the reflex loop executed and record it in the shared ledger."""
        bus = self._turn_bus()
        if ok and str(decision.action_kind) != "hud_answer":
            bus.actions.mark_reflex(
                str(decision.action_kind),
                target_app_id or target_label or "",
                _reflex_action_params(decision),
            )
        return bus.publish_nowait(
            "result",
            {
                "turn_id": turn_id,
                "intent_class": "safe_immediate_action",
                "action_kind": decision.action_kind,
                "status": status,
                "target_app_id": target_app_id,
                "target_label": target_label,
                "worker_id": worker_id,
                "error": error,
            },
            generation=generation,
        )

    def _mark_system2_turn_action(self, params_map: Mapping[str, Any]) -> None:
        """Record a System-2 computer action in the shared turn-bus ``ActionLedger``."""
        kind, app_id, label = _map_computer_act_to_reflex_kind(params_map)
        bus: TurnBus | None = getattr(self, "_turn_bus_ref", None)
        if bus is None or bus.closed:
            return
        if kind is None:
            bus.actions.invalidate_focus()
            return
        action = params_map.get("action")
        bus.actions.mark_system2(
            kind,
            app_id or label or "",
            _turn_action_params(action if isinstance(action, Mapping) else None),
        )

    def _background_turn_active(self) -> bool:
        return bool(getattr(self, "_background_turn_live", False))

    def _enqueue_background_utterance(self, utterance: str) -> bool:
        """Put ``utterance`` on the background loop's queue (True when scheduled).

        The normal dual-process prompt already runs the lane-2 turn
        (``super().prompt``) for this same utterance in parallel, so nothing new
        is queued and the ``handoff`` event reaches that turn as steering
        context. Without a live background turn the utterance goes on the
        session's steering path, which opens its own wake for the background
        loop.
        """
        if self._background_turn_active() or self._disposed or not utterance.strip():
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = asyncio.create_task(self._deliver_background_utterance(utterance))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return True

    async def _deliver_background_utterance(self, utterance: str) -> None:
        try:
            self.steer(utterance)
        except Exception:  # noqa: BLE001 — handoff delivery must never break the loop
            logger.debug("Computer handoff delivery failed", exc_info=True)

    async def _handoff_to_background(self, handoff: ReflexHandoff) -> TurnEvent | None:
        """Publish ``handoff`` on the turn bus and enqueue the utterance on lane 2."""
        bus = self._turn_bus()
        background_live = self._background_turn_active()
        event = await bus.publish(
            "handoff",
            {
                "turn_id": handoff.turn_id,
                "utterance": handoff.utterance,
                "plan_hint": handoff.plan_hint,
                "intent_class": handoff.intent_class,
                "hud_step": handoff.hud_step,
                "hud_text": handoff.hud_text,
                "background_turn_active": background_live,
            },
            generation=handoff.generation,
        )
        if event is None:
            return None
        if not background_live:
            self._enqueue_background_utterance(handoff.utterance)
        return event

    async def _run_reflex_lane(
        self,
        *,
        utterance: str,
        turn_id: str,
        generation: int,
        snapshot: FrontmostContextSnapshot,
        tiers: ResolvedModelTiers,
        ledger: TurnActionLedger,
        abort: AbortSignal,
        headstart_done: asyncio.Event | None = None,
        allow_skip_system2: bool = False,
        escalation_gate: _EscalationGate | None = None,
        parallel_short_circuit: bool = False,
        directive: TurnEvent | None = None,
        publish_observation: bool = True,
    ) -> None:
        """Execute Lane 1 (System-1 fast reflex on ``mini``, ``isolated=True``).

        ``directive`` is a turn-bus directive already claimed by the caller (the
        bounded listener); ``None`` lets the lane read and claim the current one
        itself. Re-entry for a directive passes ``publish_observation=False``.
        """
        effect: asyncio.Future[bool] | None = None
        ok = False
        try:
            controller = getattr(self, "_computer_worker", None)

            bus = self._turn_bus()
            if publish_observation:
                self._publish_reflex_observation(
                    utterance=utterance,
                    turn_id=turn_id,
                    generation=generation,
                    snapshot=snapshot,
                )
            # The brain's current directive takes precedence over the reflex
            # model's own choice; a superseded generation is inert and each
            # directive seq is claimed at most once.
            decision: ReflexDecision | None = None
            directive_event = directive
            if directive_event is None:
                candidate_directive = current_directive(bus, generation)
                if candidate_directive is not None and self._claim_turn_directive(
                    candidate_directive
                ):
                    directive_event = candidate_directive
                    if directive_event.goal().strip():
                        # A GOAL directive claimed in Lane 1's own utterance pass
                        # runs in its own detached task (``_spawn_goal_directive``)
                        # — its System-1 command plan outlives this lane task,
                        # which ``_finish_hud`` cancels at turn end.
                        self._spawn_goal_directive(
                            directive_event,
                            turn_id=turn_id,
                            generation=generation,
                            snapshot=snapshot,
                            tiers=tiers,
                            ledger=ledger,
                        )
                        return
            if directive_event is not None:
                decision = decision_from_goal_directive(
                    directive_event, current_generation=bus.generation
                ) or decision_from_directive(directive_event, current_generation=bus.generation)
            model_called = False
            if decision is None:
                decision, model_called = await self._invoke_reflex_candidates(
                    tiers=tiers,
                    utterance=utterance,
                    snapshot=snapshot,
                    abort=abort,
                    generation=generation,
                    directive=directive_event,
                )
            if model_called and decision is not None:
                # A directive the brain published while the model call ran takes
                # precedence over the model's own choice (fenced by generation).
                late_directive = current_directive(bus, generation)
                if late_directive is not None and (
                    directive_event is None or late_directive.seq > directive_event.seq
                ):
                    if not self._claim_turn_directive(late_directive):
                        # Another caller (the bounded turn listener) already owns
                        # this directive and is executing it: a directive from the
                        # brain supersedes the model's own choice, so the lane must
                        # not also run it — one action per directive.
                        return
                    if late_directive.goal().strip():
                        # A late GOAL directive supersedes the model's own choice
                        # and runs in its own detached task (``_spawn_goal_directive``)
                        # so the turn boundary cannot cancel its System-1 plan.
                        self._spawn_goal_directive(
                            late_directive,
                            turn_id=turn_id,
                            generation=generation,
                            snapshot=snapshot,
                            tiers=tiers,
                            ledger=ledger,
                        )
                        return
                    late_decision = decision_from_directive(
                        late_directive, current_generation=bus.generation
                    )
                    if late_decision is None:
                        # Text-only directive: one bounded fast-tier call with the
                        # directive in the prompt turns it into a concrete decision.
                        late_decision, _ = await self._invoke_reflex_candidates(
                            tiers=tiers,
                            utterance=utterance,
                            snapshot=snapshot,
                            abort=abort,
                            generation=generation,
                            directive=late_directive,
                        )
                    if late_decision is not None:
                        decision, directive_event = late_decision, late_directive
            if decision is None or generation != self._computer_turn_generation or abort.aborted:
                return

            # Two-loop handoff: the model's own decision (needs_system2 /
            # delegate_or_plan) hands the utterance to the background session.
            # Publish it on the turn bus and enqueue it on the lane-2 path.
            handoff = reflex_handoff(
                decision, utterance=utterance, turn_id=turn_id, generation=generation
            )
            if handoff is not None:
                await self._handoff_to_background(handoff)

            # Deterministic grounding gate: correctness must not depend on the model
            # obeying the "not observed yet" prompt line. Text drawn from a snapshot
            # that never observed the frontmost app and the roster may be a confident
            # falsehood ("no app is open" while Chrome is frontmost), so it can
            # neither end the turn nor reach the HUD, whatever the intent class.
            grounding = snapshot_grounding(snapshot)
            grounded = grounding["frontmost"] and grounding["roster"]

            # Emit fast System-1 HUD cue immediately when still current generation
            # and System 2 has not already started visible output.
            if decision.intent_class == "delegate_or_plan":
                if not self._turn_visible_output_started:
                    if grounded:
                        step = decision.hud_step or "Thinking…"
                        text = decision.hud_text
                    else:
                        # Same rule as an ungrounded instant answer: ack copy only.
                        step = deterministic_ack_step(utterance, snapshot.aida_name)
                        text = ""
                    self.emit_hud_display(
                        text=text,
                        state="ack",
                        step=step,
                        speak=False,
                        mode="replace",
                        source="system1",
                        turn_id=turn_id,
                        generation=generation,
                    )
                return

            if decision.intent_class == "instant_answer":
                ledger.record(
                    ReflexActionReceipt(
                        receipt_id=mint_receipt_id(),
                        turn_id=turn_id,
                        generation=generation,
                        ts_ms=time.time_ns() // 1_000_000,
                        intent_class="instant_answer",
                        status="succeeded" if grounded else "refused_safety",
                        action_kind="hud_answer",
                        hud_text=decision.hud_text if grounded else None,
                        error=None if grounded else "ungrounded_desktop_snapshot",
                    )
                )
                self._publish_reflex_result(
                    turn_id=turn_id,
                    generation=generation,
                    decision=decision,
                    status="succeeded" if grounded else "refused_safety",
                    ok=grounded,
                    target_app_id=None,
                    error=None if grounded else "ungrounded_desktop_snapshot",
                )
                if not grounded:
                    # System 2 answers. Show only neutral ack copy (never the reflex
                    # hud_text or hud_step, either of which may carry the falsehood),
                    # and never regress a HUD System 2 has already started driving.
                    async with self._action_gate:
                        if (
                            generation == self._computer_turn_generation
                            and not self._turn_visible_output_started
                        ):
                            self.emit_hud_display(
                                text="",
                                state="ack",
                                step=deterministic_ack_step(utterance, snapshot.aida_name),
                                speak=False,
                                mode="replace",
                                source="system1",
                                turn_id=turn_id,
                                generation=generation,
                            )
                    return
                eligible_skip = (
                    allow_skip_system2
                    and not decision.needs_system2
                    and bool(decision.hud_text.strip())
                )
                async with self._action_gate:
                    short_circuited = False
                    if eligible_skip:
                        short_circuited = self._maybe_reflex_short_circuit_locked(
                            final_text=decision.hud_text,
                            hud_step=decision.hud_step,
                            speak=decision.speak,
                            turn_id=turn_id,
                            generation=generation,
                            ledger=ledger,
                            escalation_gate=escalation_gate,
                            parallel_abort=parallel_short_circuit,
                        )
                    if not short_circuited and generation == self._computer_turn_generation:
                        # System 2 owns the turn: NEVER emit state="done" or speak=True
                        # from a late Lane 1 completion while System 2 is mid-turn.
                        self.emit_hud_display(
                            text=decision.hud_text,
                            state="answering",
                            step=decision.hud_step,
                            speak=False,
                            mode="replace",
                            source="system1",
                            turn_id=turn_id,
                            generation=generation,
                        )
                return

            # Resolve the public label once for both the HUD and cursor.
            # Cold catalogue reads stay off the loop and outside the gate.
            # No desktop action has been claimed yet: Stop and a newer
            # correction must still win while the worker resolves the copy.
            opening_label = None
            if decision.action_kind in ("open_app", "focus_app"):
                epoch = self._abort_epoch
                opening_label = await asyncio.to_thread(_app_text, _app_copy.opening())
                if (
                    abort.aborted
                    or self._disposed
                    or epoch != self._abort_epoch
                    or generation != self._computer_turn_generation
                ):
                    return

            # Safe immediate action: MUST pass the non-overridable code safety gate.
            policy_store = (
                controller.policy_store
                if controller is not None
                else ComputerPolicyStore(self._config_dir)
            )

            async with self._action_gate:
                verdict = await evaluate_reflex_safety(
                    decision=decision,
                    utterance=utterance,
                    snapshot=snapshot,
                    decision_generation=generation,
                    current_generation=self._computer_turn_generation,
                    pending_card=self.pending_gate is not None,
                    system2_computer_active=self._system2_computer_active,
                    policy_store=policy_store,
                )
                if not verdict.allowed:
                    ledger.record(
                        ReflexActionReceipt(
                            receipt_id=mint_receipt_id(),
                            turn_id=turn_id,
                            generation=generation,
                            ts_ms=time.time_ns() // 1_000_000,
                            intent_class=decision.intent_class,
                            status="refused_safety",
                            action_kind=(
                                decision.action_kind
                                if decision.action_kind in REFLEX_DESKTOP_ACTIONS
                                or decision.action_kind == "hud_answer"
                                else "hud_answer"
                            ),
                            target_app_id=decision.target_app_id,
                            target_label=decision.target_label,
                            error=verdict.reason,
                        )
                    )
                    ledger.reflex_outcome = "refused_safety"
                    if (
                        generation == self._computer_turn_generation
                        and not self._turn_visible_output_started
                    ):
                        self.emit_hud_display(
                            text="",
                            state="thinking",
                            step=decision.hud_step or "Reviewing…",
                            speak=False,
                            mode="replace",
                            source="system1",
                            turn_id=turn_id,
                            generation=generation,
                        )
                    return

                # The shared ActionLedger keeps the two loops from repeating the
                # same click/type: if the background loop already ran this exact
                # action inside the ledger window, this reflex action is inert.
                if bus.actions.seen_by_other(
                    str(decision.action_kind),
                    verdict.normalized_app_id or decision.target_label or "",
                    _reflex_action_params(decision),
                    owner=ACTION_OWNER_REFLEX,
                ):
                    ledger.record(
                        ReflexActionReceipt(
                            receipt_id=mint_receipt_id(),
                            turn_id=turn_id,
                            generation=generation,
                            ts_ms=time.time_ns() // 1_000_000,
                            intent_class="safe_immediate_action",
                            status="superseded",
                            action_kind=decision.action_kind,  # type: ignore[arg-type]
                            target_app_id=verdict.normalized_app_id,
                            target_label=decision.target_label,
                            error="duplicate_action_other_loop",
                        )
                    )
                    ledger.reflex_outcome = "deduplicated_action"
                    return

                # Announce acting state before executing the policy-vetted OS call.
                if generation == self._computer_turn_generation:
                    self.emit_hud_display(
                        # The model's answer can claim success before the
                        # companion has even accepted the request.
                        text="",
                        state="acting",
                        step=(
                            opening_label
                            if opening_label is not None
                            else decision.hud_step or "Acting…"
                        ),
                        speak=False,
                        mode="replace",
                        source="system1",
                        turn_id=turn_id,
                        generation=generation,
                    )

                if abort.aborted or self._disposed or generation != self._computer_turn_generation:
                    return
                active_controller = self._ensure_computer_worker()
                claim = self._claimed_hud_steer
                if (
                    claim is not None
                    and claim[0] is self._turn_token
                    and ledger is self._active_ledger
                    and decision.action_kind != "command_goal"
                ):
                    # Register only after policy, ownership and dedup pass.
                    # Speculative model calls never hold up a finished turn.
                    effect = self._steer_effect = asyncio.get_running_loop().create_future()
                try:
                    ok, worker_id, err = await execute_safe_reflex_action(
                        decision=decision,
                        normalized_app_id=verdict.normalized_app_id,
                        controller=active_controller,
                        dispatch=lambda args: self._dispatch_reflex_tool(
                            args, ledger=ledger, abort=abort, opening_label=opening_label
                        ),
                        mid_tier=tiers.mid,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 — record failed receipt & clear acting HUD
                    ok, worker_id, err = False, None, f"{type(exc).__name__}: {exc}"
                status: Literal["succeeded", "failed"] = "succeeded" if ok else "failed"
                ledger.record(
                    ReflexActionReceipt(
                        receipt_id=mint_receipt_id(),
                        turn_id=turn_id,
                        generation=generation,
                        ts_ms=time.time_ns() // 1_000_000,
                        intent_class="safe_immediate_action",
                        status=status,
                        action_kind=decision.action_kind,  # type: ignore[arg-type]
                        target_app_id=verdict.normalized_app_id,
                        # The apps RPC only carries the ID. An optional model
                        # label is not an AX element and must not defeat dedup.
                        target_label=(
                            None
                            if decision.action_kind in ("focus_app", "open_app")
                            else decision.target_label
                        ),
                        worker_id=worker_id,
                        hud_text=decision.hud_text or None,
                        error=err,
                    )
                )
                self._publish_reflex_result(
                    turn_id=turn_id,
                    generation=generation,
                    decision=decision,
                    status=status,
                    ok=ok,
                    target_app_id=verdict.normalized_app_id,
                    target_label=decision.target_label,
                    worker_id=worker_id,
                    error=err,
                )
                if not ok:
                    # Never leave the HUD stranded in state="acting" after a failed reflex RPC.
                    if (
                        generation == self._computer_turn_generation
                        and not self._turn_visible_output_started
                    ):
                        self.emit_hud_display(
                            text="",
                            state="thinking",
                            step="Continuing…",
                            speak=False,
                            mode="replace",
                            source="system1",
                            turn_id=turn_id,
                            generation=generation,
                        )
                    return

                eligible_skip = (
                    ok
                    and allow_skip_system2
                    and not decision.needs_system2
                    and decision.action_kind not in ("worker_start", "command_goal")
                )
                if eligible_skip:
                    self._maybe_reflex_short_circuit_locked(
                        final_text=decision.hud_text or (decision.hud_step or "Done."),
                        hud_step=decision.hud_step,
                        speak=decision.speak,
                        turn_id=turn_id,
                        generation=generation,
                        ledger=ledger,
                        escalation_gate=escalation_gate,
                        parallel_abort=parallel_short_circuit,
                    )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — Lane 1 never breaks System 2's turn
            logger.debug(
                "ComputerSession Lane 1 reflex failed; yielding to System 2",
                exc_info=True,
            )
        finally:
            if effect is not None and not effect.done():
                # Keep a completed failure until settlement, unless the
                # background loop recovers with another desktop action.
                effect.set_result(ok)
                card, self._held_steer_card = self._held_steer_card, None
                if ok and card is not None and card.generation == self._computer_turn_generation:
                    self._queue_hud(card)
            if headstart_done is not None:
                headstart_done.set()

    def abort(self, reason: str = "interrupted") -> None:
        super().abort(reason)
        self._cancel_reflex_lane(reason)
        self._cancel_goal_directives(reason)

    async def stop_computer_workers(self) -> None:
        """Interrupt only this owner's workers, including those outliving a turn."""
        controller = self._computer_worker
        if controller is None or controller.session_id != self._session_id:
            return
        # Snapshot before yielding: a subsequent request is new work, not part
        # of this stop. Never look up an executive's or a peer's controllers.
        workers = [
            row["worker_id"]
            for row in controller.list_workers()
            if row["session_id"] == self._session_id
            and row["state"] not in {"completed", "failed", "cancelled"}
        ]
        for worker_id in workers:
            await controller.stop(worker_id)

    async def _record_reflex_only_turn(
        self,
        *,
        user_text: str,
        delivered: Message | None = None,
        assistant_text: str = "",
        resolve: Callable[[], Awaitable[Message | None]] | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        message_id: str | None = None,
        producer_command_id: str | None = None,
        admitted: asyncio.Future[None] | None = None,
        input_surface: str | None = None,
        location_device_id: str | None = None,
        on_screen: bool = False,
    ) -> Message | None:
        """Persist transcript & emit lifecycle events when Lane 1 resolved a trivial turn.

        When ``resolve`` returns ``None`` (operational fallthrough to System 2),
        returns the durably admitted ``user_msg`` without emitting ``AgentStart``
        / ``AgentEnd`` or an assistant message so System 2 can answer cleanly.
        """
        extra: dict[str, Any] = {}
        if message_id:
            extra["id"] = message_id
        user_msg = delivered or Message.user(
            user_text, input_mode=input_mode, input_path=input_path, **extra
        )
        if on_screen and delivered is None:
            # A headstart reflex resolution never enters ``Session.prompt``, so
            # stamp the row here or it would be the one HUD turn left unmarked.
            _stamp_on_screen_turn(user_msg)
        if delivered is None:
            # Same reason as ``on_screen``: without ``Session.prompt``'s row
            # stamps, a reflex-only turn would drop origin-device attribution.
            _stamp_input_surface(user_msg, input_surface or "tui")
            _stamp_location_device_id(user_msg, location_device_id)

        try:
            # A replacement went through the sole durable steering drain: its
            # producer id, spool cleanup and user echo have already landed.
            if delivered is None:
                await self._transcript.append_message(
                    user_msg,
                    producer_command_id=producer_command_id,
                )
            self._context.messages.append(user_msg)
            if admitted is not None and not admitted.done():
                admitted.set_result(None)

            assistant_msg = (
                await resolve() if resolve is not None else Message.assistant(assistant_text)
            )
            if assistant_msg is None:
                # Move the already-durable row back out of live context before
                # handing it into `_run_turn_pipeline` (the documented contract
                # of `_drop_already_held_input`) so `_run_turn` presents it once
                # cleanly without duplicate transcript writes or warnings.
                if self._context.messages and self._context.messages[-1] is user_msg:
                    self._context.messages.pop()
                self._is_streaming = False
                return user_msg

            self._generation += 1
            event_gen = self._generation
            self._turn_generation = event_gen
            await self._emit(AgentStartEvent(generation=event_gen))
            await self._emit(TurnStartEvent())
            if delivered is None:
                await self._emit(MessageStartEvent(message=user_msg))
            await self._emit(MessageEndEvent(message=user_msg))

            await self._transcript.append_message(assistant_msg)
            self._context.messages.append(assistant_msg)
            await self._emit(MessageStartEvent(message=assistant_msg))
            await self._emit(MessageEndEvent(message=assistant_msg))

            # The terminal event rebuilds the canonical frontend from this flag.
            # Clearing it only after publication makes the next idle delta steer.
            self._is_streaming = False
            await self._emit(TurnEndEvent(message=assistant_msg))
            await self._emit(
                AgentEndEvent(messages=[user_msg, assistant_msg], generation=event_gen)
            )
            return None
        finally:
            self.refresh_frontend_state()

    def _check_base_prompt_admission(self, *, owns_lock: bool = False) -> None:
        """Mirror base ``Session.prompt`` admission guards before any Lane 1 work."""
        if self._disposed:
            raise RuntimeError("session is disposed")
        from local_operator.guard.session_scope import require_session_writable

        require_session_writable(self._config_dir, self._session_id)
        if self._standalone_agent_recovery is not None:
            from local_operator.session.errors import AttachmentUnavailable

            raise AttachmentUnavailable()
        self._require_team_follow_handoff()
        if not owns_lock and self._turn_lock.locked():
            from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

            raise TurnInFlight(
                "context compaction is running; the prompt can be sent once it finishes"
                if self._compacting
                else TURN_IN_FLIGHT
            )

    async def prompt(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        *,
        message_id: str | None = None,
        producer_command_id: str | None = None,
        admitted: asyncio.Future[None] | None = None,
        harness_injected: bool = False,
        _loop_iteration: bool = False,
        input_mode: str | None = None,
        input_path: str | None = None,
        audio: Sequence[AudioContent] | None = None,
        documents: Sequence[DocumentContent] | None = None,
        owner_typed: bool = True,
        machine_input: bool = False,
        mesh_origin: Mapping[str, Any] | None = None,
        _file_capture: Any = ...,
        input_surface: str | None = None,
        location_device_id: str | None = None,
        inline_ui: bool | None = None,
        on_screen: bool = False,
        admitted_at: float | None = None,
    ) -> None:
        """Hybrid dual-process turn entry: System-1 fast reflex || System-2 reasoning."""
        # Harness injections, loop iterations, or multimodal/file prompts bypass Lane 1,
        # but STILL advance generation and clear any stale ledger so Turn 1 never leaks!
        if (
            harness_injected
            or _loop_iteration
            or images
            or audio
            or documents
            or not text.strip()
            or not owner_typed
            or machine_input
            or mesh_origin is not None
        ):
            if not self._turn_lock.locked():
                self._cancel_reflex_lane("bypass_turn")
                self._cancel_goal_directives("bypass_turn")
                self._turn_token = None
                self._pending_hud_steer = None
                self._hud_tail = None
                self._computer_turn_generation += 1
                self._sync_turn_bus_generation()
                self._active_ledger = None
                self._steered_workers_context = None
                self._system2_computer_active = False
                self._turn_reflex_abort = None
            await super().prompt(
                text,
                images,
                message_id=message_id,
                producer_command_id=producer_command_id,
                admitted=admitted,
                harness_injected=harness_injected,
                _loop_iteration=_loop_iteration,
                input_mode=input_mode,
                input_path=input_path,
                audio=audio,
                documents=documents,
                owner_typed=owner_typed,
                machine_input=machine_input,
                mesh_origin=mesh_origin,
                _file_capture=_file_capture,
                input_surface=input_surface,
                location_device_id=location_device_id,
                inline_ui=inline_ui,
                on_screen=on_screen,
                admitted_at=admitted_at,
            )
            return

        # 0. Fail closed on disposed, Guard-sealed, recovery-blocked, or busy sessions
        #    BEFORE launching Lane 1 or touching transcript/HUD!
        self._check_base_prompt_admission()
        epoch = self._abort_epoch

        # 1. Monotonic fence + fresh TurnActionLedger.
        self._cancel_reflex_lane("new_turn")
        self._cancel_goal_directives("new_turn")
        self._computer_turn_generation += 1
        generation = self._computer_turn_generation
        self._sync_turn_bus_generation(generation)
        turn_id = f"ct-{uuid.uuid4().hex[:10]}"
        self._current_turn_id = turn_id
        self._system2_computer_active = False
        ledger = TurnActionLedger(
            turn_id=turn_id,
            generation=generation,
            utterance=text,
        )
        self._active_ledger = ledger
        # The lane-2 turn (super().prompt below) is the background loop for this
        # utterance: a reflex handoff rides it instead of queueing a second turn.
        self._background_turn_live = True
        self._steered_workers_context = None
        escalation_gate = _EscalationGate(escalated=False)
        self._turn_visible_output_started = False
        self._turn_terminal_hud_generation = None
        self._turn_s2_card = None
        self._turn_s2_end = None
        turn_token = object()
        self._turn_token = turn_token
        self._pending_hud_steer = None
        self._hud_tail = None
        abort_epoch = self._abort_epoch
        cancelled = failed = False
        turn_reflex_abort: AbortSignal | None = None
        self._turn_reflex_abort = None
        directive_task: asyncio.Task[None] | None = None
        messages_before_turn = len(self._context.messages)

        try:
            # 2. Always emit the deterministic <=5 ms local HUD ack FIRST, from the
            #    cache's already-held snapshot (None on a fresh session -> "On it…").
            #    It must not wait on desktop I/O (a cold status probe pushed it to
            #    329 ms live), tier lookup, or any LLM work; never a final answer.
            cache = self._desktop_context_cache
            await self._emit_initial_hud_ack(
                text,
                # App identity older than the status TTL is dropped: the user may
                # have switched apps since, and the ack must not name the wrong one.
                cache.peek(max_age_s=DESKTOP_CONTEXT_TTL_S) if cache is not None else None,
                turn_id=turn_id,
                generation=generation,
            )

            # 3. Recheck both Stop and steer fences *after* both lookups.
            snapshot, tiers = await self._reflex_context()
            if snapshot is not None:
                ledger.navigation.note_context(snapshot.window_title)

            if epoch != self._abort_epoch:
                raise RuntimeError("Computer prompt interrupted before admission")
            # A steer while the opening ACK or desktop snapshot was suspended
            # already opened its own wake. Never compete for that wake's lock.
            if turn_token is not self._turn_token:
                if admitted is not None and not admitted.done():
                    admitted.cancel()
                return

            track, _ack_step = classify_launch_track(
                text,
                has_mini=bool(reflex_candidates(tiers)),
                aida_name=snapshot.aida_name,
                serial_headstart=self._read_serial_headstart_flag(),
            )

            if track == "no_mini_ack":
                # Single-provider / local setup: initial 0 ms ack already emitted.
                ledger.reflex_outcome = "no_mini_ack"
            elif track == "headstart_220ms":
                # Legacy opt-in serial headstart (computer.serial_headstart=true only).
                resolved_alone = False
                async with self._turn_lock:
                    if self._disposed:
                        raise RuntimeError("session is disposed")
                    from local_operator.guard.session_scope import (
                        require_session_writable,
                    )

                    require_session_writable(self._config_dir, self._session_id)

                    abort = AbortSignal()
                    self._reflex_abort = abort
                    done_evt = asyncio.Event()
                    task = asyncio.create_task(
                        self._run_reflex_lane(
                            utterance=text,
                            turn_id=turn_id,
                            generation=generation,
                            snapshot=snapshot,
                            tiers=tiers,
                            ledger=ledger,
                            abort=abort,
                            headstart_done=done_evt,
                            allow_skip_system2=True,
                            escalation_gate=escalation_gate,
                            parallel_short_circuit=False,
                        )
                    )
                    self._reflex_task = task
                    try:
                        await asyncio.wait_for(done_evt.wait(), timeout=HEAD_START_CAP_S)
                    except asyncio.TimeoutError:
                        escalation_gate.escalated = True
                        ledger.reflex_outcome = "headstart_escalated"

                    if (
                        not escalation_gate.escalated
                        and ledger.reflex_outcome == "skipped_s2"
                        and generation == self._computer_turn_generation
                        and not self._disposed
                    ):
                        last_hud = ledger.reflex_final_text or next(
                            (
                                r.hud_text
                                for r in reversed(ledger.receipts)
                                if r.hud_text and r.status == "succeeded"
                            ),
                            "Done.",
                        )
                        await self._record_reflex_only_turn(
                            user_text=text,
                            input_mode=input_mode,
                            input_path=input_path,
                            assistant_text=last_hud,
                            message_id=message_id,
                            producer_command_id=producer_command_id,
                            admitted=admitted,
                            input_surface=input_surface,
                            location_device_id=location_device_id,
                            on_screen=on_screen,
                        )
                        ledger.reflex_completed_alone = True
                        resolved_alone = True
                    else:
                        escalation_gate.escalated = True
                if resolved_alone:
                    return
                if epoch != self._abort_epoch:
                    raise RuntimeError("Computer prompt interrupted before admission")
            else:
                # Default (Fix #5): true parallel t=0 launch — start Lane 1 and
                # System 2 concurrently with pre-output short-circuit enabled.
                # Arm ``_turn_reflex_abort`` ONLY on this track so non-reflex
                # tracks (``no_mini_ack``, ``headstart_220ms``, bypass turns)
                # leave ``LoopConfig.reflex_preempt`` as ``None``.
                ledger.reflex_outcome = "parallel_s2"
                turn_reflex_abort = AbortSignal()
                self._turn_reflex_abort = turn_reflex_abort
                abort = AbortSignal()
                self._reflex_abort = abort
                if input_mode == "dictated" and tiers.fast is not None:
                    self._reflex_dispatch = asyncio.get_running_loop().create_future()
                self._reflex_task = asyncio.create_task(
                    self._run_reflex_lane(
                        utterance=text,
                        turn_id=turn_id,
                        generation=generation,
                        snapshot=snapshot,
                        tiers=tiers,
                        ledger=ledger,
                        abort=abort,
                        headstart_done=None,
                        allow_skip_system2=True,
                        escalation_gate=escalation_gate,
                        parallel_short_circuit=True,
                    )
                )

            # Bounded listener while this background turn is live: a directive the
            # brain publishes after Lane 1 finished is still turned into a tool call.
            if track != "no_mini_ack" and generation == self._computer_turn_generation:
                directive_task = asyncio.create_task(
                    self._follow_turn_directives(
                        turn_id=turn_id,
                        generation=generation,
                        snapshot=snapshot,
                        tiers=tiers,
                        ledger=ledger,
                    )
                )
                self._directive_task = directive_task

            await super().prompt(
                text,
                images,
                message_id=message_id,
                producer_command_id=producer_command_id,
                admitted=admitted,
                harness_injected=harness_injected,
                _loop_iteration=_loop_iteration,
                input_mode=input_mode,
                input_path=input_path,
                audio=audio,
                documents=documents,
                owner_typed=owner_typed,
                machine_input=machine_input,
                mesh_origin=mesh_origin,
                _file_capture=_file_capture,
                input_surface=input_surface,
                location_device_id=location_device_id,
                inline_ui=inline_ui,
                on_screen=on_screen,
                admitted_at=admitted_at,
            )

            # Fallback finalizer if super().prompt() returned after pre-output
            # short-circuit without the loop hook having emitted the assistant row.
            if (
                ledger.reflex_outcome == "skipped_s2"
                and not ledger.reflex_completed_alone
                and not self._turn_visible_output_started
                and generation == self._computer_turn_generation
                and not self._disposed
            ):
                new_turn_rows = self._context.messages[messages_before_turn:]
                has_assistant_row = any(
                    getattr(m, "role", None) == "assistant" for m in new_turn_rows
                )
                if not has_assistant_row:
                    ledger.reflex_completed_alone = True
                    await self._finalize_reflex_assistant_message(ledger.reflex_final_text)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            # Includes setup after the ACK, not only exceptions from System 2.
            failed = True
            raise
        finally:
            self._background_turn_live = False
            if directive_task is not None and not directive_task.done():
                directive_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await directive_task
            if self._directive_task is directive_task:
                self._directive_task = None
            if turn_reflex_abort is not None and self._turn_reflex_abort is turn_reflex_abort:
                self._turn_reflex_abort = None
            if cancelled or failed:
                # A stopped or failed background turn is not held open: any GOAL
                # directive it handed over is cancelled with it.
                self._cancel_goal_directives("turn_cancelled")
                await self._finish_hud(turn_token, ledger, abort_epoch, cancelled, failed)
            else:
                try:
                    # A detached GOAL directive (``_spawn_goal_directive``) is
                    # still running its System-1 command plan under THIS turn's
                    # ledger and generation fence: hold the turn open until it
                    # lands, then retire the fences in ``_finish_hud``. The
                    # finalizer still runs if that wait is cancelled.
                    await self._hold_turn_for_goals()
                finally:
                    await self._finish_hud(turn_token, ledger, abort_epoch, cancelled, failed)

    async def _run_steered_reflex(self, ledger: TurnActionLedger, abort: AbortSignal) -> None:
        """Run a delivered voice correction alongside the continuing background turn.

        The continuation owns its transcript and final answer. Never preempt it
        a second time or enqueue a second copy of the steer. The normal action
        gate, live tool, policy, worker ownership and dedup ledger still apply.
        """
        try:
            snapshot, tiers = await self._reflex_context()
            if (
                abort.aborted
                or self._disposed
                or self._active_ledger is not ledger
                or not self._background_turn_active()
                or snapshot.active_worker_id
                or not reflex_candidates(tiers)
            ):
                return
            # The previous listener is generation-fenced. Run its replacement
            # alongside the decision so a slow model cannot block a directive.
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(
                    self._run_reflex_lane(
                        utterance=ledger.utterance,
                        turn_id=ledger.turn_id,
                        generation=ledger.generation,
                        snapshot=snapshot,
                        tiers=tiers,
                        ledger=ledger,
                        abort=abort,
                    )
                )
                tasks.create_task(
                    self._follow_turn_directives(
                        turn_id=ledger.turn_id,
                        generation=ledger.generation,
                        snapshot=snapshot,
                        tiers=tiers,
                        ledger=ledger,
                    )
                )
        except Exception:  # noqa: BLE001 — optional fast lane, the steer is already delivered
            logger.debug("Computer steer reflex failed", exc_info=True)

    async def _drain_steering(
        self, *, single: bool = False, admission_epoch: int | None = None
    ) -> list[AgentMessage]:
        """Claim a negotiated steer only after the base drain actually takes its row."""
        messages = await super()._drain_steering(single=single)
        pending = self._pending_hud_steer
        if (
            pending is not None
            and self._turn_token is not None
            and any(m.id == pending for m in messages)
        ):
            self._pending_hud_steer = None
            reflex, self._pending_reflex_steer = self._pending_reflex_steer, None
            ledger = self._active_ledger
            if (
                reflex == (pending, self._abort_epoch)
                and self._background_turn_active()
                and ledger is not None
                and ledger.generation == self._computer_turn_generation
                and messages[-1].id == pending
                and not self._disposed
            ):
                self._reflex_abort = AbortSignal()
                self._reflex_task = asyncio.create_task(
                    self._run_steered_reflex(ledger, self._reflex_abort)
                )
            # The native lock may have outlived Stop. Its accepted correction
            # must settle against its own epoch, not the later journal append.
            self._claimed_hud_steer = (
                self._turn_token,
                self._abort_epoch if admission_epoch is None else admission_epoch,
            )
            self._turn_s2_end = None
            self._turn_visible_output_started = False
        return messages

    async def _run_turn_pipeline(
        self,
        initial: list[AgentMessage],
        *,
        preserve_claimed_steer: bool = False,
        **kwargs: Any,
    ) -> None:
        """Settle a steer on the pipeline that consumed it, which may be a wake.

        Session holds the turn lock across this entire pipeline, including
        automatic continuations. A steer past the final drain (e.g. during
        compaction) stays pending for the next pipeline's opening drain. No
        competing queue reader or guess based on the last agent_end is needed.
        """
        if not preserve_claimed_steer:
            self._claimed_hud_steer = None
        try:
            # create_task alone does not start a request. On a resumed voice
            # turn the synchronous opening work can monopolize this loop while
            # the fast lane is still awaiting local route and metadata reads.
            # Yield priority only to its first dispatch, never to the answer.
            # The base prompt already holds the turn lock. Reuse the existing
            # head-start ceiling so a slow lookup cannot strand the slow lane.
            dispatch, lane = self._reflex_dispatch, self._reflex_task
            if dispatch is not None and lane is not None:
                if not dispatch.done() and not lane.done():
                    await asyncio.wait(
                        {dispatch, lane},
                        timeout=HEAD_START_CAP_S,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                if dispatch is self._reflex_dispatch:
                    self._reflex_dispatch = None
            await super()._run_turn_pipeline(initial, **kwargs)
        except asyncio.CancelledError:
            await self._finish_steer(cancelled=True)
            raise
        except Exception:
            await self._finish_steer(failed=True)
            raise
        # Fallback for a pipeline that returned without emitting an end.
        await self._finish_steer()

    async def _finish_steer(self, *, cancelled: bool = False, failed: bool = False) -> None:
        claim = self._claimed_hud_steer
        self._claimed_hud_steer = None
        ledger = self._active_ledger
        if claim is not None and ledger is not None:
            token, abort_epoch = claim
            try:
                if token is self._turn_token:
                    if self._turn_ended_stopped(
                        abort_epoch=abort_epoch, cancelled=cancelled, failed=failed
                    ):
                        self._cancel_goal_directives("steer_cancelled")
                    else:
                        # AgentEnd can beat a dispatched correction to the HUD.
                        # Keep its ledger and fence until the receipt arrives,
                        # bounded by one host call. Never join the listener.
                        effect = self._steer_effect
                        if effect is not None:
                            if not effect.done():
                                await asyncio.wait({effect}, timeout=DEFAULT_CALL_TIMEOUT_S)
                            # A newer steer owns its own ACK. Cancellation of
                            # the old effect must not withdraw that promise.
                            if token is self._turn_token:
                                failed = not effect.done() or not effect.result()
                                if not effect.done():
                                    self._cancel_goal_directives("steer_timeout")
                        if token is self._turn_token and self._goal_tasks:
                            await self._hold_turn_for_goals()
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                await self._finish_hud(token, ledger, abort_epoch, cancelled, failed)

    def _turn_ended_stopped(self, *, abort_epoch: int, cancelled: bool, failed: bool) -> bool:
        """Whether a turn finishing on ``abort_epoch`` was stopped or failed."""
        if cancelled or failed or self._abort_epoch != abort_epoch:
            return True
        end = self._turn_s2_end
        return bool(end is not None and (end.aborted or end.error or end.cut_off_cause))

    async def _withdraw_pending_steer_ack(self) -> None:
        """Settle a steer ACK whose consuming turn will never settle it.

        ``steer()`` mints a new ``_turn_token`` and one settlement promise (the
        ``ack`` with ``await_settlement=True``) for the pipeline that drains
        the queued row. A superseded turn that ends stopped/failed before any
        drain claimed it leaves that promise with no owner: no
        ``computer_turn_settled`` for its generation would ever be emitted and
        the companion card stays on "Updating…" indefinitely. Emit the stopped
        settlement here and drop the pending marker so a later drain cannot
        claim and settle the same generation twice.
        """
        if self._pending_hud_steer is None or self._claimed_hud_steer is not None:
            return
        if self._disposed:
            return
        self._pending_hud_steer = None
        await self._emit(
            ComputerTurnSettledEvent(
                turn_id=self._current_turn_id,
                generation=self._computer_turn_generation,
                outcome="stopped",
            )
        )

    async def _finish_hud(
        self,
        token: object,
        ledger: TurnActionLedger,
        abort_epoch: int,
        cancelled: bool,
        failed: bool,
    ) -> None:
        if token is not self._turn_token:
            # A steer superseded this turn (it minted the new ``_turn_token``
            # and the ACK promise). If the turn is ending stopped/failed and
            # nothing has claimed that ACK yet, the promise has no owner left:
            # withdraw it so the companion card cannot stay on "Updating…".
            if self._turn_ended_stopped(
                abort_epoch=abort_epoch, cancelled=cancelled, failed=failed
            ):
                await self._withdraw_pending_steer_ack()
            return
        self._cancel_reflex_lane("turn_complete")
        try:
            await self._settle_hud(
                token, ledger, abort_epoch=abort_epoch, cancelled=cancelled, failed=failed
            )
        finally:
            # A subscriber can suspend even during marker delivery. A new
            # steer has its own token before its ACK, so this cleanup can
            # never retire that new promise.
            if token is self._turn_token:
                self._turn_token = None
                self._hud_tail = None
                self._active_ledger = None
                self._steered_workers_context = None
                self._system2_computer_active = False
                self._schedule_context_prewarm()

    # -- <300 ms Mid-Turn User Steer Preemption ------------------------------

    def _schedule_worker_steers(
        self,
        instruction: str,
        *,
        steer_id: str | None = None,
        widen_desktop_scope: bool = False,
    ) -> list[str]:
        """Steer all live non-terminal ``ComputerUseWorker``s off the sync steer path."""
        controller = getattr(self, "_computer_worker", None)
        if controller is None or not instruction.strip():
            return []
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return []
        epoch = self._abort_epoch
        # Capture one trusted turn for all workers now. The parent ledger may
        # already have settled, or may change before the scheduled steer runs.
        navigation = None
        if widen_desktop_scope:
            navigation = (
                self._active_ledger.navigation
                if self._active_ledger is not None
                else NavigationTurn(instruction)
            )
        steered_ids: list[str] = []
        for row in controller.list_workers():
            state = str(row.get("state") or "")
            wid = str(row.get("worker_id") or "")
            if not wid or state in ("completed", "failed", "cancelled"):
                continue
            steered_ids.append(wid)

            async def _steer_one(worker_id: str = wid) -> None:
                if epoch != self._abort_epoch or self._disposed:
                    return
                try:
                    await controller.steer(
                        worker_id,
                        command="instruct",
                        instruction=instruction,
                        steer_id=steer_id,
                        widen_desktop_scope=widen_desktop_scope,
                        navigation=navigation,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.debug("worker steer failed for %s", worker_id, exc_info=True)

            task = loop.create_task(_steer_one())
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
        return steered_ids

    def steer(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        *,
        message_id: str | None = None,
        producer_command_id: str | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
        audio: Sequence[AudioContent] | None = None,
        documents: Sequence[DocumentContent] | None = None,
        harness_injected: bool = False,
        owner_typed: bool = True,
        machine_input: bool = False,
        delivery: Any = None,
        mesh_origin: Mapping[str, Any] | None = None,
        _file_capture: Any = ...,
        input_surface: str | None = None,
        location_device_id: str | None = None,
        inline_ui: bool | None = None,
        on_screen: bool = False,
    ) -> None:
        """Preempt Lane 1, Lane 2 stream, and active workers in <300 ms."""
        if not harness_injected and text.strip():
            # 1. Atomically advance generation fence & cancel obsolete Lane 1 reflex.
            self._computer_turn_generation += 1
            gen_new = self._computer_turn_generation
            self._sync_turn_bus_generation(gen_new)
            bus = self._turn_bus()
            # New user speech is an observation: the reflex loop reads it next turn.
            bus.publish_nowait(
                "observation",
                {"utterance": text, "source": "user_steer"},
                generation=gen_new,
            )
            if self._turn_token is not None:
                # Session.steer enqueues the user row with this same id. Until
                # the actual drain, neither an old tool nor an old end belongs
                # to the new generation, even if it arrives after this ACK.
                message_id = message_id or uuid.uuid4().hex
                self._pending_hud_steer = message_id
                self._turn_token = object()
            self._hud_tail = None
            self._turn_s2_end = None
            self._turn_visible_output_started = False
            self._cancel_reflex_lane("voice_steer_superseded")
            self._cancel_goal_directives("voice_steer_superseded")
            self._system2_computer_active = False
            if self._active_ledger is not None:
                previous = self._active_ledger
                self._active_ledger = TurnActionLedger(
                    turn_id=self._current_turn_id or f"ct-{uuid.uuid4().hex[:10]}",
                    generation=gen_new,
                    utterance=text,
                )
                # Only a local human steer can replace the original user constraint.
                if not owner_typed or machine_input or mesh_origin is not None:
                    self._active_ledger.navigation = previous.navigation
            # 2. Preempt obsolete non-tool System-2 stream with zero failover penalty.
            self.interrupt_stream_for_steer("voice_steer_superseded")
            # 3. Steer all active ComputerUseWorkers in-flight without stopping them
            #    or releasing their leases, passing a stable steer_id for dedup.
            #    Direct human operator steers widen desktop-scope workers back to
            #    the parent session's desktop scope ceiling so the user can pivot
            #    across apps (e.g. Steam -> Slack) seamlessly.
            is_human_user_steer = bool(
                owner_typed and not machine_input and not harness_injected and mesh_origin is None
            )
            steered_ids = self._schedule_worker_steers(
                text,
                steer_id=producer_command_id or message_id,
                widen_desktop_scope=is_human_user_steer,
            )
            if steered_ids:
                self._steered_workers_context = (gen_new, tuple(steered_ids))
                if self._active_ledger is not None:
                    self._active_ledger.steered_worker_ids = list(steered_ids)
            else:
                self._steered_workers_context = None
            # Voice admission uses steer while the session is streaming. Arm
            # only a plain local on-screen correction, never another worker
            # for a request that already went to an active desktop worker.
            self._pending_reflex_steer = None
            if (
                on_screen
                and is_human_user_steer
                and mesh_origin is None
                and not (steered_ids or images or audio or documents)
                and message_id
                and message_id == self._pending_hud_steer
            ):
                self._pending_reflex_steer = (message_id, self._abort_epoch)
            # 4. Only a normal active prompt owns a settlement promise. A
            #    bypassed/idle steer must not make a legacy peer wait for one.
            ack = self._build_hud_display(
                text="",
                state="ack",
                step="Updating…",
                speak=False,
                mode="replace",
                source="system1",
                generation=gen_new,
                turn_id=self._current_turn_id,
            )
            ack.await_settlement = self._turn_token is not None
            self._queue_hud(ack)

        try:
            super().steer(
                text,
                images,
                message_id=message_id,
                producer_command_id=producer_command_id,
                input_mode=input_mode,
                input_path=input_path,
                audio=audio,
                documents=documents,
                harness_injected=harness_injected,
                owner_typed=owner_typed,
                machine_input=machine_input,
                delivery=delivery,
                mesh_origin=mesh_origin,
                _file_capture=_file_capture,
                input_surface=input_surface,
                location_device_id=location_device_id,
                inline_ui=inline_ui,
                on_screen=on_screen,
            )
        except BaseException:
            # The row never reached the queue, so nothing will drain the ACK
            # queued above. Withdraw its settlement promise instead of leaving
            # the companion card on "Updating…". ``_withdraw_pending_steer_ack``
            # is idempotent, so a refusal here cannot settle anything twice.
            self._schedule_steer_ack_withdrawal()
            raise

    def _schedule_steer_ack_withdrawal(self) -> None:
        """Emit the withdrawn steer ACK from the sync ``steer()`` refusal path."""
        if self._pending_hud_steer is None or self._claimed_hud_steer is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._pending_hud_steer = None
            return
        task = loop.create_task(self._withdraw_pending_steer_ack())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    # -- Cleanup -------------------------------------------------------------

    async def dispose(self) -> None:
        # Invalidate before any cleanup await can resume prompt's finalizer.
        self._turn_token = None
        self._pending_hud_steer = None
        self._hud_tail = None
        self._cancel_reflex_lane("session_disposed")
        self._active_ledger = None
        self._background_turn_live = False
        directive_task = getattr(self, "_directive_task", None)
        self._directive_task = None
        if directive_task is not None and not directive_task.done():
            directive_task.cancel()
        self._steered_workers_context = None
        bus = getattr(self, "_turn_bus_ref", None)
        if bus is not None and peek_turn_bus(self._session_id) is bus:
            close_turn_bus(self._session_id)
        self._turn_bus_ref = None
        self._turn_reflex_abort = None
        bg = list(self._bg_tasks)
        self._bg_tasks.clear()
        for task in bg:
            if not task.done():
                task.cancel()
        if bg:
            await asyncio.gather(*bg, return_exceptions=True)
        cache = self._desktop_context_cache
        self._desktop_context_cache = None
        if cache is not None:
            with contextlib.suppress(Exception):
                await cache.aclose()
        await super().dispose()
        # Break any remaining reference cycles cleanly so disposed sessions collect.
        self._reflex_prewarm = None
        self._computer_tier_resolver_cache = None
        self._computer_hud_tool = None
        self._reflex_task = None
        self._reflex_abort = None
        self._tools = []
        if getattr(self, "_context", None) is not None:
            self._context.tools = []


__all__ = ["ComputerSession", "scrub_computer_text"]
