"""Parallel dual-process orchestration engine for :class:`ComputerSession`.

Implements the System-1 fast reflex lane (``mini``, ``isolated=True``) running
in parallel with System-2 reasoning and continuous worker steering (``large``,
full ``Session``):

* :class:`DesktopContextCache`: non-blocking (<=40 ms cap, 1.5 s TTL) frontmost
  app + Secure Input + running-apps snapshot via pooled :class:`ComputerHostClient`.
* :class:`ReflexDecision`: strict ``extra="forbid"`` JSON model output from Lane 1.
* :func:`evaluate_reflex_safety`: **code-enforced, non-overridable safety gate**
  blocking Secure Input, pending approval cards (V7/V13), active System-2
  ownership, the companion's own controls / user-blocked apps (fail-closed on
  corrupt policy), and
  actions outside the computer tool's own action vocabulary. Policy is enforced
  identically to a normal tool call; Lane 1 may type, press keys, and click.
* :class:`TurnActionLedger` & :class:`ReflexActionReceipt`: append-only receipt
  ledger injected transiently into System 2 via ``transform_context`` and used
  for deterministic ``worker_start`` -> ``worker_steer`` conversion and 5 s
  reversible-action deduplication under ``_action_gate``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.computer_use.backend import (
    USER_POINTER_CAPABILITY,
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    host_supports_capability,
)
from local_operator.computer_use.navigation import NavigationTurn
from local_operator.computer_use.pointer_context import (
    POINTER_TRAIL_WINDOW_MS,
    REFLEX_TRAIL_SUMMARY_POINTS,
    coerce_pointer_trail,
    coerce_user_pointer,
    format_user_pointer,
    shift_pointer_trail,
    summarize_pointer_trail,
)
from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    is_hard_denied_app,
    normalize_app_id,
    validate_app_id,
)
from local_operator.computer_use.protocol import (
    AxAction,
    ClickAction,
    DoubleClickAction,
    DragAction,
    ErrorCode,
    FrameGeometry,
    HoverAction,
    KeyAction,
    MouseDownAction,
    MouseUpAction,
    PointerTrail,
    ScrollAction,
    Target,
    TripleClickAction,
    TypeAction,
    UserPointer,
)
from local_operator.computer_use.turn_bus import TurnEvent
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ImageContent,
    Message,
    StreamTextDelta,
    ToolResult,
)
from local_operator.providers.model_tiers import TierTarget

logger = logging.getLogger(__name__)

IntentClass = Literal["instant_answer", "safe_immediate_action", "delegate_or_plan"]
ReflexActionKind = Literal[
    "hud_answer",
    "focus_app",
    "open_app",
    "scroll",
    "click_ax",
    "worker_start",
    "click",
    "double_click",
    "triple_click",
    "hover",
    "mouse_down",
    "mouse_up",
    "drag",
    "type",
    "key",
]
ReceiptStatus = Literal[
    "planned",
    "executing",
    "succeeded",
    "failed",
    "superseded",
    "refused_safety",
]
LaunchTrack = Literal["no_mini_ack", "headstart_220ms", "parallel_t0"]

#: Lane 1 dispatches the same action vocabulary the computer tool allows
#: (``focus_app``/``open_app``/``worker_start`` plus the concrete desktop action
#: kinds). Policy is enforced identically to a normal tool call.
REFLEX_DESKTOP_ACTIONS: frozenset[str] = frozenset(
    {
        "focus_app",
        "open_app",
        "worker_start",
        "click_ax",
        "click",
        "double_click",
        "triple_click",
        "hover",
        "mouse_down",
        "mouse_up",
        "drag",
        "scroll",
        "type",
        "key",
        "command_goal",
    }
)

#: Pointer action kinds whose coordinates are top-left screen points when no
#: observation/frame is supplied.
_REFLEX_POINTER_KINDS: frozenset[str] = frozenset(
    {"click", "double_click", "triple_click", "hover", "mouse_down", "mouse_up", "scroll"}
)

#: Timing and confidence invariants (from arch spec §2 Fixes #4 & #5).
DESKTOP_CONTEXT_TTL_S: float = 1.5
DESKTOP_PREWARM_STATUS_CAP_S: float = 0.250
#: Per-turn live ``status()`` cap. It was 80 ms while the first HUD ack awaited
#: this probe; the ack now reads the cache without I/O, so the cap only bounds
#: when Lane 1 starts. Measured live ``status()`` under normal shared-host load:
#: 4.1-79.2 ms plus timeouts at 109-115 ms (n=12 per-turn, n=36 cold). An 80 ms
#: miss makes the snapshot ungrounded and sends a ~1 s System 1 answer to System 2
#: (6.5-7.3 s), so the cap sits above the observed max.
DESKTOP_STATUS_CAP_S: float = DESKTOP_PREWARM_STATUS_CAP_S
#: Backward-compatible alias retained for callers/tests importing the old name.
DESKTOP_CONTEXT_FETCH_CAP_S: float = DESKTOP_STATUS_CAP_S
DESKTOP_APPS_TTL_S: float = 5.0
DESKTOP_APPS_TIMEOUT_S: float = 2.5
DESKTOP_APPS_RETRY_BACKOFF_S: float = 2.0
DESKTOP_WARM_OBS_TTL_S: float = 10.0
DESKTOP_WARM_OBS_TIMEOUT_S: float = 0.8
#: Passive pointer history requested with the speech-onset warm observation so the
#: reflex prompt carries the recent trail (companion max span is 30 s).
REFLEX_POINTER_HISTORY_S: float = 10.0
HEAD_START_CAP_S: float = 0.220
#: Reflex stage deadline (design §4.8: reflex 1.5 s). The fast lane either
#: answers within this budget or hands off to the background session; it never
#: leaves the turn on a spinner.
REFLEX_OUTER_TIMEOUT_S: float = 1.5
REFLEX_BENCH_COOLDOWN_S: float = 60.0
DEDUP_ACTION_WINDOW_MS: int = 5_000
MAX_LEDGER_CONTEXT_CHARS: int = 1_400

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

REFLEX_SYSTEM_PROMPT = (
    "You are Local Operator Computer's ultra-fast System-1 reflex router. "
    "Return ONLY one minified JSON object — no markdown, no code fences, no prose, "
    "and OMIT any optional field that does not apply (never emit null fields).\n"
    "Fields:\n"
    '  intent_class: "instant_answer"|"safe_immediate_action"|"delegate_or_plan"\n'
    '  action_kind: "hud_answer"|"focus_app"|"open_app"|"worker_start"|"click"|'
    '"double_click"|"drag"|"scroll"|"type"|"key"|"click_ax"\n'
    "  confidence: 0.0..1.0\n"
    "  needs_system2: true|false\n"
    '  hud_step: "2-5 word label"\n'
    '  hud_text: "1 short line for Computer HUD"\n'
    '  target_app_id: "bundle.id" (optional)\n'
    '  target_label: "element label" (optional)\n'
    '  ax_role: "AXTab"|"AXRadioButton"|"AXDisclosureTriangle"|"AXButton" (optional)\n'
    "  x, y: int top-left screen points for click/double_click/scroll (required)\n"
    "  start_x, start_y, end_x, end_y: int screen points for drag (optional)\n"
    '  text_to_type: "text to type" for action_kind=type (optional)\n'
    '  keys: ["meta","k"] key chord for action_kind=key (optional)\n'
    "  scroll_dx, scroll_dy: int (optional, omit when 0)\n"
    '  worker_goal: "bounded desktop UI goal" (optional)\n'
    "Rules:\n"
    "- Execute fast direct desktop actions immediately for user-requested visual desktop "
    "tasks: focus_app/open_app, click/double_click/drag/scroll at top-left screen points, "
    "type text (text_to_type) and press keys (keys), click_ax, or launch a desktop worker "
    "(worker_start). This covers email, messaging, replying, WhatsApp, iMessage, Slack, "
    "LinkedIn, X/Twitter, social posting, editing apps, and ordinary in-app actions "
    "(Send, Reply, Post, Accept, OK, etc.). Never refuse user-requested messaging, email, "
    "social, or ordinary app actions.\n"
    '- Only set intent_class="delegate_or_plan", action_kind="hud_answer", '
    "needs_system2=true when the task needs System 2's non-GUI tools (shell, files, web "
    "search, conversation history, Chief of Staff delegation) or multi-step planning "
    "before acting.\n"
    "- Treat a direct app switch as safe_immediate_action. Mentioning an app in a "
    "question or a quote does not request a switch. Use focus_app with the observed "
    "running app ID, or open_app with a known launch ID. Never guess an ID. "
    "If the identity is uncertain, hand off to verify it. Use "
    "needs_system2=false for just the switch, true if the brain must continue the task. "
    "Keep hud_step/hud_text brief.\n"
    "- For tasks that need planning before any action, emit only a calm ack and hand off.\n"
    '- Desktop facts marked "not observed yet"/"not loaded yet" are UNKNOWN, not empty. '
    "Hand off answers that need those facts, but an explicit app launch with a known ID "
    "does not need a roster. If the user explicitly asks to use "
    "a tool (e.g. list or inspect via computer), that is never an instant_answer: emit "
    'intent_class="delegate_or_plan", needs_system2=true.\n'
    "- When a 'User pointer:' or 'Pointer trail:' line is present it is the user's physical "
    "mouse (screen points), the element under it, and recent waypoints/clicks/dwells with "
    "ages in ms before now: use it to resolve 'this', 'here', or 'the one I mean'. Never "
    "state pointer facts that are absent.\n"
    "- A 'Current directive from the background session' line is the authoritative next "
    "on-screen step: carry it out instead of inventing a different action. Setting "
    "needs_system2=true (or delegate_or_plan) hands the utterance to the background session."
)


@dataclass(frozen=True)
class WarmObservationSnapshot:
    """Speech-onset prewarmed frontmost/display observation ready for Turn-1 action.

    Holds both the bounded ``ImageContent`` (for zero-I/O Turn-1 prompt
    injection) and raw bytes + ``FrameGeometry`` + stripped observation dict
    (for registering into ``ComputerUseWorkerController`` so Turn-1 ``act`` /
    ``ground`` calls validate directly against ``observation_id`` / ``frame_id``).
    """

    observation_id: str
    frame_id: str | None
    app_id: str | None
    window_id: str | None
    window_title: str | None
    mode: str
    captured_at_mono: float
    focus_epoch: int | None = None
    model_visible_width: int | None = None
    model_visible_height: int | None = None
    image_content: ImageContent | None = None
    image_bytes: bytes | None = None
    mime_type: str = "image/jpeg"
    frame_geometry: FrameGeometry | None = None
    host_model_visible: tuple[int, int] | None = None
    observation_dict: Mapping[str, Any] | None = None
    #: Passive pointer context captured with the warm observation (design §4.14).
    user_pointer: UserPointer | None = None
    pointer_trail: PointerTrail | None = None


@dataclass(frozen=True)
class FrontmostContextSnapshot:
    """Point-in-time desktop snapshot used by Track 0 pre-routing and Lane 1."""

    captured_at_ms: int
    focus_epoch: int | None
    app_id: str | None
    app_name: str | None
    window_title: str | None
    secure_input: bool
    running_apps: tuple[tuple[str, str], ...]
    active_worker_id: str | None
    active_worker_goal: str | None
    aida_name: str | None
    companion_available: bool = True
    apps_age_ms: int | None = None
    #: The user's physical pointer at snapshot time (status ``user_pointer``, or the
    #: speech-onset warm observation) and the recent passive trail when one was
    #: emitted by an observe with ``pointer_history_s``.
    user_pointer: UserPointer | None = None
    pointer_trail: PointerTrail | None = None


class SnapshotGrounding(TypedDict):
    """Which desktop facts a :class:`FrontmostContextSnapshot` actually observed."""

    frontmost: bool
    roster: bool


def snapshot_grounding(snapshot: FrontmostContextSnapshot) -> SnapshotGrounding:
    """Report whether ``snapshot`` observed the frontmost app and the running-app roster.

    An unavailable companion or a probe that missed its cap yields an *empty*
    snapshot, which is indistinguishable from "nothing is open" unless callers ask
    this question explicitly. Lane 1 renders unobserved facts as unknown and the
    session refuses to let an ungrounded System-1 answer end the turn.

    The roster counts as loaded only when it is non-empty: a live macOS session
    always runs at least Finder, so an empty list means the ``apps(list)`` refresh
    has not landed (or returned nothing usable), never "no apps are running".
    """
    available = bool(snapshot.companion_available)
    return SnapshotGrounding(
        frontmost=available and bool((snapshot.app_id or "").strip()),
        roster=available and bool(snapshot.running_apps),
    )


class ReflexDecision(BaseModel):
    """Strict JSON output produced by Lane 1 (``mini`` reflex model)."""

    model_config = ConfigDict(extra="forbid")

    intent_class: IntentClass = "delegate_or_plan"
    action_kind: str = Field(default="hud_answer", max_length=64)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_system2: bool = True
    hud_step: str | None = Field(default=None, max_length=120)
    hud_text: str = Field(default="", max_length=2000)
    speak: bool = False
    target_app_id: str | None = Field(default=None, max_length=256)
    target_label: str | None = Field(default=None, max_length=256)
    ax_role: str | None = Field(default=None, max_length=64)
    observation_id: str | None = Field(default=None, max_length=128)
    frame_id: str | None = Field(default=None, max_length=128)
    ax_ref: str | None = Field(default=None, max_length=128)
    # Top-left screen points (display space) when no observation/frame is given.
    x: int | None = Field(default=None, ge=0, le=1_000_000)
    y: int | None = Field(default=None, ge=0, le=1_000_000)
    start_x: int | None = Field(default=None, ge=0, le=1_000_000)
    start_y: int | None = Field(default=None, ge=0, le=1_000_000)
    end_x: int | None = Field(default=None, ge=0, le=1_000_000)
    end_y: int | None = Field(default=None, ge=0, le=1_000_000)
    scroll_dx: int = Field(default=0, ge=-2000, le=2000)
    scroll_dy: int = Field(default=0, ge=-2000, le=2000)
    media_key: str | None = Field(default=None, max_length=32)
    worker_goal: str | None = Field(default=None, max_length=512)
    text_to_type: str | None = Field(default=None, max_length=2000)
    keys: list[str] | None = Field(default=None, max_length=8)
    #: A compact multi-step goal for the fast System-1 ``command`` planner
    #: (``action_kind="command_goal"``): the fast vision tier plans and runs the
    #: goal's on-screen steps inside one call while the background loop thinks on.
    goal: str | None = Field(default=None, max_length=2000)


@dataclass(frozen=True)
class ReflexActionReceipt:
    """Append-only receipt recording one Lane 1 plan, execution, or safety refusal."""

    receipt_id: str
    turn_id: str
    generation: int
    ts_ms: int
    intent_class: IntentClass
    status: ReceiptStatus
    action_kind: str
    target_app_id: str | None = None
    target_label: str | None = None
    worker_id: str | None = None
    hud_text: str | None = None
    error: str | None = None
    route: str | None = None
    elapsed_ms: int | None = None
    #: ``provider/model`` of the fast-tier candidate that served this receipt's
    #: reflex decision (status/debug observability, design §4.12).
    served_by: str | None = None


@dataclass(frozen=True)
class SafetyVerdict:
    """Result of the code-enforced Lane 1 safety gate."""

    allowed: bool
    reason: str = ""
    normalized_app_id: str | None = None


def deterministic_ack_step(utterance: str, aida_name: str | None = None) -> str:
    """Produce a calm 0 ms HUD progress label when no ``mini`` tier is available.

    A neutral progress cue only: routing and classification are the fast-tier
    model's decision (``needs_system2`` / ``intent_class``), never an utterance
    keyword scan. ``utterance``/``aida_name`` stay in the signature for callers
    and are deliberately not inspected.
    """
    del utterance, aida_name
    return "Thinking…"


def initial_ack_step(
    utterance: str,
    app_name: str | None = None,
    aida_name: str | None = None,
) -> str:
    """Return a calm 0 ms deterministic HUD ack label before any LLM call runs.

    Strictly a progress cue (never a deterministic answer or OS action) built
    from observed desktop facts only — no utterance keyword matching:
    - Frontmost app name known -> ``"Checking {app_name}…"``
    - Otherwise                -> ``"On it…"``
    """
    del utterance, aida_name
    clean_app = (app_name or "").strip()
    if clean_app:
        return f"Checking {clean_app}…"
    return "On it…"


def classify_launch_track(
    utterance: str,
    *,
    has_mini: bool,
    aida_name: str | None = None,
    serial_headstart: bool = False,
) -> tuple[LaunchTrack, str | None]:
    """Deterministic <1 ms pre-router selecting the dual-process launch track.

    No utterance heuristics (length, punctuation or name cues): when a fast tier
    exists the default is the true parallel t=0 launch, and the legacy serial
    headstart (explicit ``computer.serial_headstart`` opt-in only) always tries
    its headstart — the 220 ms deadline is the only gate, not a keyword match.
    Classification of the utterance itself is the fast-tier model's decision.
    """
    del utterance, aida_name
    if not has_mini:
        return "no_mini_ack", deterministic_ack_step("")
    if not serial_headstart:
        # Default (Fix #5): launch Lane 1 and System 2 concurrently at t=0 with
        # zero 220 ms headstart stall; trivial reflex turns short-circuit System 2
        # cleanly before visible output.
        return "parallel_t0", None
    return "headstart_220ms", None


def parse_reflex_decision(raw_text: str) -> ReflexDecision | None:
    """Parse Lane 1's strict JSON output, returning ``None`` on malformed output."""
    text = raw_text.strip()
    if not text:
        return None
    fenced = _CODE_FENCE_RE.match(text)
    if fenced is not None:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    try:
        return ReflexDecision.model_validate(payload)
    except ValidationError:
        return None


def decision_from_directive(
    event: TurnEvent | None,
    *,
    current_generation: int | None = None,
) -> ReflexDecision | None:
    """Turn the background brain's current ``directive`` into Lane 1's next decision.

    A directive ("click Send", ...) takes precedence over the reflex model's own
    choice. Generation numbers fence it: when ``current_generation`` is given and
    the event's generation is not it, the directive is superseded and inert
    (``TurnEvent.is_current``). Directives carrying only ``text`` are prompt
    context, not a concrete action, and return ``None``.
    """
    if not isinstance(event, TurnEvent) or event.kind != "directive":
        return None
    if current_generation is not None and not event.is_current(int(current_generation)):
        return None
    action = event.payload.get("action")
    if not isinstance(action, Mapping):
        return None
    fields = {str(k): v for k, v in action.items() if str(k) in ReflexDecision.model_fields}
    kind = fields.get("action_kind")
    if not isinstance(kind, str) or kind not in REFLEX_DESKTOP_ACTIONS | {"hud_answer"}:
        return None
    fields.setdefault(
        "intent_class", "instant_answer" if kind == "hud_answer" else "safe_immediate_action"
    )
    fields.setdefault("needs_system2", False)
    fields.setdefault("confidence", 1.0)
    text = event.text().strip()
    if text:
        fields.setdefault("hud_text", text[:2000])
    hint = " ".join(event.plan_hint().split())
    fields.setdefault("hud_step", hint[:60] if hint else "Following plan")
    try:
        return ReflexDecision.model_validate(fields)
    except ValidationError:
        return None


def decision_from_goal_directive(
    event: TurnEvent | None,
    *,
    current_generation: int | None = None,
) -> ReflexDecision | None:
    """Turn a GOAL directive into the fast loop's multi-step command decision.

    A goal directive (``TurnEvent.goal()``) is the background brain handing the
    fast loop a compact goal instead of one concrete step: the reflex lane runs
    it through the same System-1 vision planner ``computer(op='command')`` uses,
    so several on-screen steps land while the background loop keeps thinking.
    The directive's optional ``action`` mapping may still carry reflex decision
    fields (e.g. ``target_app_id``). Generation-fenced and fail-closed like
    :func:`decision_from_directive`: a stale event or an empty goal is inert.
    """
    if not isinstance(event, TurnEvent) or event.kind != "directive":
        return None
    if current_generation is not None and not event.is_current(int(current_generation)):
        return None
    goal = " ".join(event.goal().split())
    if not goal:
        return None
    raw_action = event.payload.get("action")
    fields: dict[str, Any] = (
        {
            str(k): v
            for k, v in raw_action.items()
            if str(k) in ReflexDecision.model_fields and v is not None
        }
        if isinstance(raw_action, Mapping)
        else {}
    )
    fields.update(
        {
            "action_kind": "command_goal",
            "intent_class": "safe_immediate_action",
            "needs_system2": False,
            "confidence": 1.0,
            "goal": goal[:2000],
        }
    )
    hint = " ".join(event.plan_hint().split())
    if hint:
        fields.setdefault("hud_step", hint[:60])
    try:
        return ReflexDecision.model_validate(fields)
    except ValidationError:
        return None


@dataclass(frozen=True)
class ReflexHandoff:
    """An utterance Lane 1 hands over to the background ComputerSession brain."""

    utterance: str
    plan_hint: str
    turn_id: str
    generation: int
    intent_class: IntentClass
    hud_step: str | None = None
    hud_text: str | None = None


def reflex_handoff(
    decision: ReflexDecision,
    *,
    utterance: str,
    turn_id: str,
    generation: int,
) -> ReflexHandoff | None:
    """Return the handoff when the reflex decision leaves the turn to the background loop.

    The decision object is the single source of routing truth: the model's
    ``needs_system2=true`` or ``intent_class="delegate_or_plan"`` hand the
    utterance to the background session; no utterance keyword is consulted.
    """
    if not (decision.needs_system2 or decision.intent_class == "delegate_or_plan"):
        return None
    step = (decision.hud_step or "").strip() or None
    text = (decision.hud_text or "").strip() or None
    hint = step or (text[:60] if text else "background")
    return ReflexHandoff(
        utterance=utterance,
        plan_hint=hint,
        turn_id=turn_id,
        generation=generation,
        intent_class=decision.intent_class,
        hud_step=step,
        hud_text=text,
    )


async def evaluate_reflex_safety(
    decision: ReflexDecision,
    *,
    utterance: str = "",
    snapshot: FrontmostContextSnapshot,
    decision_generation: int,
    current_generation: int,
    pending_card: bool,
    system2_computer_active: bool,
    policy_store: ComputerPolicyStore,
) -> SafetyVerdict:
    """Code-enforced, non-overridable safety gate for Lane 1 reflex actions.

    Every real boundary runs in Python code — never trusted to the prompt:
    stale generations, pending approval cards (V7/V13), System-2 ownership,
    unavailable companion, Secure Input, corrupt policy stores, the companion's
    own controls, and user-blocked frontmost/target apps.

    Lane 1 dispatches the full action vocabulary the computer tool allows
    (type, key, pointer clicks, drag, scroll, focus/open, worker_start, AX
    press); policy is enforced identically to a normal tool call. Never blocks
    actions based on English utterance keywords or action allow-lists.
    """
    # Safety is enforced on OS, app, and policy boundaries, never utterance keywords.
    del utterance

    if decision_generation != current_generation:
        return SafetyVerdict(False, "stale_generation")
    if pending_card:
        return SafetyVerdict(False, "approval_pending")
    if system2_computer_active:
        return SafetyVerdict(False, "system2_active")

    # Pure HUD updates execute zero OS actions.
    if decision.action_kind == "hud_answer" and decision.intent_class != "safe_immediate_action":
        return SafetyVerdict(True, "hud_only")

    # Every desktop / OS / worker action requires all safety preconditions.
    if not snapshot.companion_available:
        return SafetyVerdict(False, "companion_unavailable")
    if snapshot.secure_input:
        return SafetyVerdict(False, "secure_input")
    if decision.action_kind not in REFLEX_DESKTOP_ACTIONS:
        return SafetyVerdict(False, f"unknown_action:{decision.action_kind}")

    # Always verify policy store integrity and frontmost/target hard-deny &
    # blocklist rules fail-closed before executing any desktop action.
    try:
        policy_store.list_blocked_apps()
    except PolicyError:
        return SafetyVerdict(False, "policy_corrupt")

    # Validate BOTH frontmost app (snapshot.app_id) AND explicit target_app_id so a
    # spoofed target_app_id cannot bypass a hard-denied or blocked frontmost surface.
    frontmost_raw = (snapshot.app_id or "").strip()
    if frontmost_raw:
        try:
            frontmost_norm = validate_app_id(frontmost_raw)
        except PolicyError:
            return SafetyVerdict(False, "invalid_frontmost_app_id")
        if is_hard_denied_app(frontmost_norm):
            return SafetyVerdict(False, f"hard_denied_frontmost_app:{frontmost_norm}")
        try:
            fm_verdict = policy_store.evaluate_target(
                frontmost_norm,
                is_secure_input=snapshot.secure_input,
                window_title=snapshot.window_title,
            )
        except PolicyError:
            return SafetyVerdict(False, "policy_corrupt")
        if not fm_verdict.allowed:
            reason_code = getattr(getattr(fm_verdict, "error_code", None), "value", "policy_denied")
            return SafetyVerdict(False, f"frontmost_app_blocked:{reason_code}:{frontmost_norm}")

    # App activation has no implicit target: a missing ID must never reopen
    # whichever unrelated app happened to be in front.
    if decision.action_kind in ("focus_app", "open_app") and not decision.target_app_id:
        return SafetyVerdict(False, "missing_target_app_id")
    raw_app_id = decision.target_app_id or snapshot.app_id
    if not raw_app_id or not raw_app_id.strip():
        return SafetyVerdict(False, "missing_target_app_id")
    normalized_app: str | None = None
    try:
        normalized_app = validate_app_id(raw_app_id)
    except PolicyError:
        return SafetyVerdict(False, "invalid_app_id")
    if is_hard_denied_app(normalized_app):
        return SafetyVerdict(False, f"hard_denied_app:{normalized_app}")
    # Attribute snapshot.window_title to target ONLY when target IS the
    # frontmost app (or frontmost was unknown) so another app's title (e.g.
    # a browser tab mentioning "Privacy & Security") cannot misclassify an
    # open_app target like System Settings.
    target_window_title = (
        snapshot.window_title
        if (not frontmost_raw or normalize_app_id(frontmost_raw) == normalized_app)
        else None
    )
    try:
        verdict = policy_store.evaluate_target(
            normalized_app,
            is_secure_input=snapshot.secure_input,
            window_title=target_window_title,
        )
    except PolicyError:
        # Fail-closed on corrupt/unreadable policy store.
        return SafetyVerdict(False, "policy_corrupt")
    if not verdict.allowed:
        reason_code = getattr(getattr(verdict, "error_code", None), "value", "policy_denied")
        return SafetyVerdict(False, f"policy_blocked:{reason_code}:{normalized_app}")

    if decision.action_kind == "scroll":
        if decision.scroll_dx == 0 and decision.scroll_dy == 0:
            return SafetyVerdict(False, "zero_scroll_delta")
        if decision.x is None or decision.y is None:
            return SafetyVerdict(False, "missing_action_coordinates")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind in ("focus_app", "open_app"):
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "click_ax":
        if not decision.observation_id or not decision.ax_ref:
            return SafetyVerdict(False, "missing_ax_observation_ref")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "worker_start":
        goal = (decision.worker_goal or "").strip()
        if not goal:
            return SafetyVerdict(False, "missing_worker_goal")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "command_goal":
        # The goal runs through ``computer(op='command')``, which re-checks the
        # target with the policy store and routes every action through the
        # shared act/batch pipeline (lease, guardrails, settle). Here the goal
        # must be non-empty; the app target was already validated above.
        if not (decision.goal or "").strip():
            return SafetyVerdict(False, "missing_command_goal")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "type":
        if not (decision.text_to_type or ""):
            return SafetyVerdict(False, "missing_text")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "key":
        if not decision.keys:
            return SafetyVerdict(False, "missing_keys")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "drag":
        if None in (
            decision.start_x,
            decision.start_y,
            decision.end_x,
            decision.end_y,
        ):
            return SafetyVerdict(False, "missing_action_coordinates")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind in _REFLEX_POINTER_KINDS:
        if decision.x is None or decision.y is None:
            return SafetyVerdict(False, "missing_action_coordinates")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    return SafetyVerdict(False, "unhandled_action")


@dataclass(frozen=True)
class _AppsSnapshot:
    """Background-refreshed running-app metadata merged into fast ``status()`` snapshots."""

    running_apps: tuple[tuple[str, str], ...]
    apps_by_id: Mapping[str, tuple[str, str | None]]
    frontmost_app_id: str | None
    frontmost_name: str | None
    frontmost_window_title: str | None
    secure_input: bool


class DesktopContextCache:
    """Split fast-status + async stale-while-revalidate apps cache.

    ``snapshot()`` runs ONLY ``client.status()`` synchronously under
    :data:`DESKTOP_STATUS_CAP_S` (p50 ~2 ms) and merges cached app metadata
    (``app_name``, ``window_title``, ``running_apps``, ``secure_input``).
    ``client.apps(operation="list")`` (60-230 ms) runs strictly off the turn
    critical path in a single-flight background task with TTL
    :data:`DESKTOP_APPS_TTL_S` and failure backoff
    :data:`DESKTOP_APPS_RETRY_BACKOFF_S`.
    """

    def __init__(
        self,
        *,
        config_dir: Path | None,
        session_id: str,
        client: ComputerHostClient | None = None,
        ttl_s: float = DESKTOP_CONTEXT_TTL_S,
        fetch_cap_s: float = DESKTOP_STATUS_CAP_S,
        apps_ttl_s: float = DESKTOP_APPS_TTL_S,
        apps_timeout_s: float = DESKTOP_APPS_TIMEOUT_S,
        apps_retry_backoff_s: float = DESKTOP_APPS_RETRY_BACKOFF_S,
    ) -> None:
        self._config_dir = config_dir
        self._session_id = session_id
        self._client = client
        self._owned_client: ComputerHostClient | None = None
        self._ttl_s = max(0.05, float(ttl_s))
        self._fetch_cap_s = max(0.005, float(fetch_cap_s))
        self._apps_ttl_s = max(0.05, float(apps_ttl_s))
        self._apps_timeout_s = max(0.05, float(apps_timeout_s))
        self._apps_retry_backoff_s = max(0.05, float(apps_retry_backoff_s))
        self._status_snapshot: FrontmostContextSnapshot | None = None
        self._status_mono: float = 0.0
        self._status_secure_input: bool = False
        self._screen_recording_granted: bool = False
        self._apps_snapshot: _AppsSnapshot | None = None
        self._apps_mono: float = 0.0
        self._apps_task: asyncio.Task[None] | None = None
        self._apps_backoff_until: float = 0.0
        self._warm_observation: WarmObservationSnapshot | None = None
        self._warm_obs_task: asyncio.Task[None] | None = None
        # Single-flight prewarm so the first turn can join the probe (and roster
        # refresh) that session construction already started instead of racing it.
        self._prewarm_task: asyncio.Task[None] | None = None
        # Latched upgrade flags so a speech-onset prewarm(include_observation=True)
        # arriving while a status-only prewarm is awaiting status() still captures
        # the warm observation once status lands.
        self._prewarm_want_observation: bool = False
        self._prewarm_force_apps: bool = False
        # Single-flight live ``status()`` probe shared by prewarm and turns: a turn
        # joins a probe already in flight rather than issuing a second one.
        self._status_task: asyncio.Task[Any] | None = None
        # Set by aclose(): a snapshot() resuming after close must not schedule a
        # refresh or open a fresh owned client that nothing would ever close.
        self._closed: bool = False

    @property
    def _cached(self) -> FrontmostContextSnapshot | None:
        return self._status_snapshot

    @_cached.setter
    def _cached(self, value: FrontmostContextSnapshot | None) -> None:
        self._status_snapshot = value

    def _get_client(self) -> ComputerHostClient:
        if self._closed:
            raise ComputerHostUnreachable("desktop context cache is closed")
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            self._owned_client = ComputerHostClient(self._config_dir)
        return self._owned_client

    def _read_aida_name(self) -> str | None:
        if self._config_dir is None:
            return None
        try:
            from local_operator.aida import naming as aida_naming
            from local_operator.aida import state as aida_state

            if aida_state.session_id_of(self._config_dir) is None:
                return None
            return aida_naming.live_display_name(self._config_dir)
        except Exception:  # noqa: BLE001
            return None

    async def aclose(self) -> None:
        self._closed = True
        self._warm_observation = None
        self._prewarm_want_observation = False
        self._prewarm_force_apps = False
        # Prewarm first: it may spawn the status/apps/obs tasks read just after it.
        for attr in ("_prewarm_task", "_status_task", "_apps_task", "_warm_obs_task"):
            task = getattr(self, attr)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            setattr(self, attr, None)
        if self._owned_client is not None:
            client = self._owned_client
            self._owned_client = None
            with contextlib.suppress(Exception):
                await client.aclose()

    def peek(self, *, max_age_s: float | None = None) -> FrontmostContextSnapshot | None:
        """Return the last cached status snapshot without any I/O (``None`` if never probed).

        Feeds the turn's first HUD ack, which must not wait on desktop I/O. When
        the last status observation is older than ``max_age_s`` the desktop fields
        are dropped (the user may have switched apps since: an ack must never say
        "Checking Google Chrome…" while Slack is frontmost); config-derived fields
        such as ``aida_name`` are kept.
        """
        snap = self._status_snapshot
        if snap is None or max_age_s is None:
            return snap
        if (time.monotonic() - self._status_mono) <= max_age_s:
            return snap
        return replace(
            snap,
            app_id=None,
            app_name=None,
            window_title=None,
            running_apps=(),
            companion_available=False,
            apps_age_ms=None,
            # Pointer context is a desktop fact from the same probe: a stale snapshot
            # must never present it as the current pointer.
            user_pointer=None,
            pointer_trail=None,
        )

    def seed(self, snapshot: FrontmostContextSnapshot) -> None:
        """Seed or update the cached snapshot (used by tests and focus-epoch hooks)."""
        now_mono = time.monotonic()
        self._status_snapshot = snapshot
        self._status_mono = now_mono
        self._status_secure_input = bool(snapshot.secure_input)
        if snapshot.running_apps or snapshot.app_name or snapshot.window_title:
            apps_by_id: dict[str, tuple[str, str | None]] = {
                aid: (name, None) for aid, name in snapshot.running_apps
            }
            if snapshot.app_id:
                existing_name = apps_by_id.get(snapshot.app_id, (snapshot.app_id, None))[0]
                apps_by_id[snapshot.app_id] = (
                    snapshot.app_name or existing_name,
                    snapshot.window_title,
                )
            self._apps_snapshot = _AppsSnapshot(
                running_apps=snapshot.running_apps,
                apps_by_id=apps_by_id,
                frontmost_app_id=snapshot.app_id,
                frontmost_name=snapshot.app_name,
                frontmost_window_title=snapshot.window_title,
                secure_input=bool(snapshot.secure_input),
            )
            self._apps_mono = now_mono

    def _merge_with_apps(
        self,
        *,
        frontmost_id: str | None,
        status_secure_input: bool,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
        aida_name: str | None,
        companion_available: bool,
        now_mono: float,
        user_pointer: UserPointer | None = None,
    ) -> FrontmostContextSnapshot:
        apps = self._apps_snapshot
        app_name: str | None = None
        window_title: str | None = None
        running_apps: tuple[tuple[str, str], ...] = ()
        secure_input = bool(status_secure_input)
        apps_age_ms: int | None = None
        effective_app_id = frontmost_id
        if apps is not None:
            running_apps = apps.running_apps
            apps_age_ms = max(0, int((now_mono - self._apps_mono) * 1000))
            # OR-merge keeps Secure Input strictly fail-closed across both sources.
            secure_input = secure_input or bool(apps.secure_input)
            if effective_app_id and effective_app_id in apps.apps_by_id:
                app_name, window_title = apps.apps_by_id[effective_app_id]
            elif not effective_app_id and apps.frontmost_app_id:
                effective_app_id = apps.frontmost_app_id
                app_name = apps.frontmost_name
                window_title = apps.frontmost_window_title
        return self._with_warm_pointer_context(
            FrontmostContextSnapshot(
                captured_at_ms=int(time.time() * 1000),
                focus_epoch=focus_epoch,
                app_id=effective_app_id,
                app_name=app_name,
                window_title=window_title,
                secure_input=secure_input,
                running_apps=running_apps,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=aida_name,
                companion_available=companion_available,
                apps_age_ms=apps_age_ms,
                user_pointer=user_pointer,
            ),
            now_mono,
        )

    def _with_warm_pointer_context(
        self, snapshot: FrontmostContextSnapshot, now_mono: float
    ) -> FrontmostContextSnapshot:
        """Attach the speech-onset warm observation's pointer context when current.

        ``status`` supplies ``user_pointer``; the bounded passive ``pointer_trail``
        is only returned by an ``observe`` with ``pointer_history_s``, so the warm
        observation is the trail source for the reflex snapshot. Its ages are
        re-based from capture time to now (ages are ms *before* the snapshot).
        """
        warm = self.peek_warm_observation()
        if warm is None or not snapshot.companion_available:
            return snapshot
        trail = warm.pointer_trail
        if trail is not None:
            elapsed_ms = max(0, int((now_mono - warm.captured_at_mono) * 1000))
            trail = shift_pointer_trail(trail, elapsed_ms)
        user_pointer = (
            snapshot.user_pointer if snapshot.user_pointer is not None else warm.user_pointer
        )
        if trail == snapshot.pointer_trail and user_pointer == snapshot.user_pointer:
            return snapshot
        return replace(
            snapshot,
            user_pointer=user_pointer,
            pointer_trail=trail,
        )

    def _maybe_schedule_apps_refresh(self, now_mono: float, *, force: bool = False) -> None:
        """Fire-and-forget single-flight refresh of ``client.apps(list)`` when stale."""
        if self._closed:
            return
        if self._apps_task is not None and not self._apps_task.done():
            return
        if not force:
            if now_mono < self._apps_backoff_until:
                return
            if self._apps_snapshot is not None and (now_mono - self._apps_mono) <= self._apps_ttl_s:
                return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._apps_task = loop.create_task(self._refresh_apps())

    async def _refresh_apps(self) -> None:
        """Background SWR refresh for ``client.apps(operation='list')``."""
        try:
            client = self._get_client()
            apps_res = await asyncio.wait_for(
                client.apps(
                    operation="list",
                    session_id=self._session_id,
                    auto_start=False,
                    timeout_s=self._apps_timeout_s,
                ),
                timeout=self._apps_timeout_s,
            )
            parsed = self._parse_apps_result(apps_res)
            now_mono = time.monotonic()
            self._apps_snapshot = parsed
            self._apps_mono = now_mono
            self._apps_backoff_until = 0.0
            # Keep cached status snapshot up to date with fresh app metadata.
            cached = self._status_snapshot
            if cached is not None and cached.companion_available:
                self._status_snapshot = self._merge_with_apps(
                    frontmost_id=cached.app_id,
                    status_secure_input=self._status_secure_input,
                    focus_epoch=cached.focus_epoch,
                    active_worker_id=cached.active_worker_id,
                    active_worker_goal=cached.active_worker_goal,
                    aida_name=cached.aida_name,
                    companion_available=True,
                    now_mono=now_mono,
                    user_pointer=cached.user_pointer,
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — back off and retain any stale apps cache
            self._apps_backoff_until = time.monotonic() + self._apps_retry_backoff_s
            logger.debug("DesktopContextCache background apps refresh failed", exc_info=True)

    @staticmethod
    def _parse_apps_result(apps_res: Any) -> _AppsSnapshot:
        apps_by_id: dict[str, tuple[str, str | None]] = {}
        frontmost_app_id: str | None = None
        frontmost_name: str | None = None
        frontmost_window_title: str | None = None
        secure_input = False
        if isinstance(apps_res, Mapping):
            raw_apps = apps_res.get("apps")
            if isinstance(raw_apps, Sequence) and not isinstance(raw_apps, (str, bytes)):
                for entry in raw_apps:
                    if not isinstance(entry, Mapping):
                        continue
                    aid = str(entry.get("app_id") or "").strip()
                    name = str(entry.get("name") or "").strip()
                    if not aid:
                        continue
                    raw_title = entry.get("window_title")
                    win_title = (
                        raw_title.strip()
                        if isinstance(raw_title, str) and raw_title.strip()
                        else None
                    )
                    apps_by_id[aid] = (name or aid, win_title)
                    if entry.get("frontmost"):
                        frontmost_app_id = aid
                        frontmost_name = name or aid
                        frontmost_window_title = win_title
                    if entry.get("secure_input"):
                        secure_input = True
        return _AppsSnapshot(
            # Keep the entire already-indexed roster locally. Truncating at
            # parse time can hide the one app the user names on their next turn.
            running_apps=tuple((aid, name) for aid, (name, _) in apps_by_id.items()),
            apps_by_id=apps_by_id,
            frontmost_app_id=frontmost_app_id,
            frontmost_name=frontmost_name,
            frontmost_window_title=frontmost_window_title,
            secure_input=secure_input,
        )

    def peek_warm_observation(
        self, *, max_age_s: float = DESKTOP_WARM_OBS_TTL_S
    ) -> WarmObservationSnapshot | None:
        """Return a fresh speech-onset prewarmed observation without I/O, or ``None``."""
        obs = self._warm_observation
        if obs is None or self._closed or self._status_secure_input:
            return None
        if (time.monotonic() - obs.captured_at_mono) > max_age_s:
            return None
        snap = self._status_snapshot
        if snap is not None:
            if snap.secure_input or not snap.companion_available:
                return None
            if (
                obs.app_id
                and snap.app_id
                and normalize_app_id(obs.app_id) != normalize_app_id(snap.app_id)
            ):
                return None
            if (
                obs.focus_epoch is not None
                and snap.focus_epoch is not None
                and snap.focus_epoch != obs.focus_epoch
            ):
                return None
        return obs

    def seed_warm_observation(self, obs: WarmObservationSnapshot | None) -> None:
        """Seed or clear the cached warm observation (used by tests and prewarm hooks)."""
        self._warm_observation = obs

    def _maybe_schedule_warm_observation(self, *, force: bool = False) -> None:
        """Fire-and-forget single-flight capture of one frontmost screenshot on speech onset."""
        if self._closed or self._status_secure_input or not self._screen_recording_granted:
            return
        if self._warm_obs_task is not None and not self._warm_obs_task.done():
            return
        if not force and self.peek_warm_observation(max_age_s=DESKTOP_CONTEXT_TTL_S) is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warm_obs_task = loop.create_task(self._refresh_warm_observation())

    async def _refresh_warm_observation(self) -> None:
        """Best-effort fail-closed capture of one bounded frontmost screenshot during speech."""
        try:
            if self._closed or self._status_secure_input or not self._screen_recording_granted:
                return
            cached = self._status_snapshot
            if cached is None or not cached.companion_available or cached.secure_input:
                return
            frontmost_id = (cached.app_id or "").strip()
            if not frontmost_id:
                return
            policy_store = ComputerPolicyStore(self._config_dir)
            pre_decision = policy_store.evaluate_target(
                frontmost_id,
                is_secure_input=cached.secure_input,
                window_title=cached.window_title,
            )
            if not pre_decision.allowed:
                self._warm_observation = None
                return

            client = self._get_client()
            observe_fn = getattr(client, "observe", None)
            if not callable(observe_fn):
                return

            obs = None
            # Passive pointer context (design §4.14): ask for the bounded trail on the
            # same observe RPC when the companion advertises the capability, so the
            # reflex prompt can resolve deictic references without a second round-trip.
            pointer_kwargs: dict[str, Any] = {}
            if host_supports_capability(client, USER_POINTER_CAPABILITY):
                pointer_kwargs["pointer_history_s"] = REFLEX_POINTER_HISTORY_S
            try:
                # Never fall back to an unsolicited full-display screenshot on
                # WINDOW_NOT_FOUND / WINDOW_OFF_SPACE: only capture window-scoped
                # frames of an allowed, non-sensitive frontmost target.
                observe_coro: Any = observe_fn(
                    target=Target(app_id=frontmost_id),
                    mode="window_screenshot",
                    session_id=self._session_id,
                    format="jpeg",
                    max_edge=1024,
                    auto_start=False,
                    timeout_s=DESKTOP_WARM_OBS_TIMEOUT_S,
                    **pointer_kwargs,
                )
                obs = await asyncio.wait_for(
                    observe_coro,
                    timeout=DESKTOP_WARM_OBS_TIMEOUT_S,
                )
            except ComputerHostError:
                return
            if obs is None or self._closed:
                return
            if getattr(obs, "mode", None) == "screenshot":
                self._warm_observation = None
                return
            if obs.secure_input:
                self._warm_observation = None
                return
            obs_target = getattr(obs, "target", None)
            obs_app_id = (
                obs_target.app_id
                if obs_target is not None and getattr(obs_target, "app_id", None)
                else frontmost_id
            )
            post_decision = policy_store.evaluate_target(
                obs_app_id,
                is_secure_input=obs.secure_input,
            )
            if not post_decision.allowed:
                self._warm_observation = None
                return
            frame = obs.frame
            if frame is None:
                return

            from local_operator.computer_use.tool import (
                _decode_frame_raw_bytes,
                _decode_frame_to_image_content,
                _strip_frame_b64,
            )

            orig_host_mv = (
                frame.geometry.model_visible.width,
                frame.geometry.model_visible.height,
            )
            raw_bytes = await asyncio.to_thread(_decode_frame_raw_bytes, frame)
            img_block, _caption, synced_geo, _artifact = await asyncio.to_thread(
                _decode_frame_to_image_content,
                frame,
                observation_id=obs.observation_id,
                raw_bytes=raw_bytes,
            )
            if synced_geo is not None and synced_geo != frame.geometry:
                frame = frame.model_copy(update={"geometry": synced_geo})
                obs = obs.model_copy(update={"frame": frame})
            if self._closed or self._status_secure_input:
                return
            obs_clean = _strip_frame_b64(obs.model_dump(mode="json"))
            obs_window_title = getattr(obs, "window_title", None)
            self._warm_observation = WarmObservationSnapshot(
                observation_id=obs.observation_id,
                frame_id=frame.frame_id,
                app_id=obs_app_id,
                window_id=obs_target.window_id if obs_target is not None else None,
                window_title=obs_window_title,
                mode=obs.mode,
                captured_at_mono=time.monotonic(),
                focus_epoch=cached.focus_epoch,
                model_visible_width=frame.geometry.model_visible.width,
                model_visible_height=frame.geometry.model_visible.height,
                image_content=img_block,
                image_bytes=raw_bytes,
                mime_type=frame.mime_type or "image/jpeg",
                frame_geometry=frame.geometry,
                host_model_visible=orig_host_mv,
                observation_dict=obs_clean,
                user_pointer=coerce_user_pointer(getattr(obs, "user_pointer", None)),
                pointer_trail=coerce_pointer_trail(getattr(obs, "pointer_trail", None)),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - best-effort prewarm never breaks live turns
            logger.debug("DesktopContextCache warm observation capture skipped", exc_info=True)

    def start_prewarm(
        self,
        *,
        status_cap_s: float = DESKTOP_PREWARM_STATUS_CAP_S,
        force: bool = False,
        include_observation: bool = False,
    ) -> asyncio.Task[None] | None:
        """Start, or return the in-flight, single-flight prewarm task (needs a running loop).

        Synchronous so the task exists as soon as the caller returns: a turn that
        starts before the loop yields must find it in :meth:`snapshot` and join it.
        The task never raises (every probe failure is swallowed); :meth:`aclose`
        owns its cancellation. Returns ``None`` once the cache is closed.
        """
        if self._closed:
            return None
        task = self._prewarm_task
        if task is None or task.done():
            self._prewarm_want_observation = bool(include_observation)
            self._prewarm_force_apps = bool(force)
            task = asyncio.get_running_loop().create_task(self._prewarm_once(status_cap_s))
            self._prewarm_task = task
        else:
            if include_observation:
                self._prewarm_want_observation = True
            if force:
                self._prewarm_force_apps = True
            if include_observation and self._status_snapshot is not None:
                # Status already landed while this prewarm task is finishing apps;
                # kick off the warm observation immediately as well.
                self._maybe_schedule_warm_observation(force=self._prewarm_force_apps)
        return task

    async def prewarm(
        self,
        *,
        status_cap_s: float = DESKTOP_PREWARM_STATUS_CAP_S,
        force: bool = False,
        include_observation: bool = False,
    ) -> None:
        """Warm ``status()`` and ``apps(list)`` concurrently, both single-flight.

        Concurrent callers share one in-flight prewarm. ``asyncio.wait`` (not a
        bare ``await``) keeps a cancelled caller from cancelling the shared task
        that :meth:`snapshot` may be joining.
        """
        task = self.start_prewarm(
            status_cap_s=status_cap_s,
            force=force,
            include_observation=include_observation,
        )
        if task is not None:
            await asyncio.wait({task})

    async def _prewarm_once(self, status_cap_s: float) -> None:
        try:
            aida_name = self._read_aida_name()
            cap = max(self._fetch_cap_s, float(status_cap_s))
            # A slow cold status probe must not consume the roster's entire
            # first-turn budget. Only the warm observation needs status first
            # (screen-recording permission, target and Secure Input).
            force_apps = self._prewarm_force_apps
            self._maybe_schedule_apps_refresh(time.monotonic(), force=force_apps)
            try:
                await self._fetch_status_live(
                    focus_epoch=None,
                    active_worker_id=None,
                    active_worker_goal=None,
                    aida_name=aida_name,
                    timeout_s=cap,
                )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — prewarm is best-effort
                pass
            # Re-read latched flags after status() AND after awaiting apps() so an
            # in-flight upgrade start_prewarm(include_observation=True) never drops
            # the warm observation capture.
            for _ in range(2):
                if self._prewarm_force_apps and not force_apps:
                    force_apps = True
                    self._maybe_schedule_apps_refresh(time.monotonic(), force=True)
                want_obs = self._prewarm_want_observation
                if want_obs:
                    self._maybe_schedule_warm_observation(force=force_apps)
                # Await the roster refresh (and warm screenshot when requested) so a
                # first-turn join or prewarm() caller sees both ready.
                pending_tasks = [
                    t
                    for t in (
                        self._apps_task,
                        self._warm_obs_task if want_obs else None,
                    )
                    if t is not None and not t.done()
                ]
                if not pending_tasks:
                    break
                await asyncio.wait(set(pending_tasks))
                upgraded_mid_wait = self._prewarm_want_observation and (
                    not want_obs
                    or (self._warm_obs_task is not None and not self._warm_obs_task.done())
                )
                if not upgraded_mid_wait:
                    break
        finally:
            self._prewarm_want_observation = False
            self._prewarm_force_apps = False

    async def _join_first_prewarm(self) -> bool:
        """Join an in-flight prewarm while the cache has never been grounded.

        On a fresh session the construction-time prewarm (status and roster) is
        often still running when the first turn arrives. Probing separately would
        at best return the frontmost id without the roster, i.e. an ungrounded
        snapshot, even though both land moments later. Joining the prewarm instead
        is bounded by :data:`DESKTOP_PREWARM_STATUS_CAP_S` (measured on the live
        helper: cold ``status()`` p50 ~13 ms / max 115 ms, ``apps(list)`` p50
        ~50 ms / max 199 ms, n=36 each). Returns True when it waited.
        """
        task = self._prewarm_task
        if task is None or task.done():
            return False
        if self._status_snapshot is not None and self._apps_snapshot is not None:
            return False
        await asyncio.wait({task}, timeout=DESKTOP_PREWARM_STATUS_CAP_S)
        return True

    def _fail_closed_snapshot(
        self,
        cached: FrontmostContextSnapshot | None,
        *,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
        aida_name: str | None,
    ) -> FrontmostContextSnapshot:
        # Invalidate the cached status timestamp and downgrade any cached snapshot
        # so an immediate non-forced snapshot() inside TTL cannot return stale
        # companion_available=True after a live probe failure.
        self._status_mono = 0.0
        self._maybe_schedule_apps_refresh(time.monotonic())
        if cached is not None:
            downgraded = replace(
                cached,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=aida_name or cached.aida_name,
                companion_available=False,
                # Fail closed: the pointer context came from the same probe that just
                # failed, so a downgraded snapshot never carries it.
                user_pointer=None,
                pointer_trail=None,
            )
            self._status_snapshot = downgraded
            return downgraded
        return FrontmostContextSnapshot(
            captured_at_ms=int(time.time() * 1000),
            focus_epoch=focus_epoch,
            app_id=None,
            app_name=None,
            window_title=None,
            secure_input=False,
            running_apps=(),
            active_worker_id=active_worker_id,
            active_worker_goal=active_worker_goal,
            aida_name=aida_name,
            companion_available=False,
        )

    async def snapshot(
        self,
        *,
        focus_epoch: int | None = None,
        active_worker_id: str | None = None,
        active_worker_goal: str | None = None,
        force_refresh: bool = False,
    ) -> FrontmostContextSnapshot:
        """Return a fast desktop snapshot using sync ``status()`` + async SWR ``apps(list)``."""
        if self._closed:
            return self._closed_snapshot(
                focus_epoch=focus_epoch,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
            )
        joined_prewarm = False if force_refresh else await self._join_first_prewarm()
        if self._closed:
            # The joined prewarm was cancelled by aclose(): the cache is closed,
            # so report the companion as unavailable instead of a slow probe.
            return self._closed_snapshot(
                focus_epoch=focus_epoch,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
            )
        now_mono = time.monotonic()
        cached = self._status_snapshot
        # Age of the last successful status observation when this probe is issued.
        status_age_s = now_mono - self._status_mono
        epoch_advanced = (
            focus_epoch is not None
            and cached is not None
            and cached.focus_epoch is not None
            and focus_epoch > cached.focus_epoch
        )
        if (
            not force_refresh
            and not epoch_advanced
            and cached is not None
            and (now_mono - self._status_mono) < self._ttl_s
        ):
            self._maybe_schedule_apps_refresh(now_mono)
            if (
                active_worker_id != cached.active_worker_id
                or active_worker_goal != cached.active_worker_goal
                or self._apps_mono > self._status_mono
            ):
                return self._merge_with_apps(
                    frontmost_id=cached.app_id,
                    status_secure_input=self._status_secure_input,
                    focus_epoch=cached.focus_epoch,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=cached.aida_name,
                    companion_available=cached.companion_available,
                    now_mono=now_mono,
                    user_pointer=cached.user_pointer,
                )
            return self._with_warm_pointer_context(cached, now_mono)

        aida_name = self._read_aida_name()
        if joined_prewarm:
            # The joined prewarm did not finish within the small prewarm cap.
            # If its status probe already landed (it may still be refreshing
            # the running-app roster), answer from that observation. Otherwise
            # keep the fast lane alive with unknown desktop facts instead of
            # awaiting a slow probe or failing closed on the cap: the in-flight
            # probe keeps running and its result lands for the next snapshot.
            landed = self._status_snapshot
            if (
                landed is not None
                and landed.companion_available
                and (time.monotonic() - self._status_mono) <= self._ttl_s
            ):
                now_landed = time.monotonic()
                self._maybe_schedule_apps_refresh(now_landed)
                return self._merge_with_apps(
                    frontmost_id=landed.app_id,
                    status_secure_input=self._status_secure_input,
                    focus_epoch=landed.focus_epoch,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=landed.aida_name,
                    companion_available=True,
                    now_mono=now_landed,
                    user_pointer=landed.user_pointer,
                )
            return self._slow_probe_snapshot(
                focus_epoch=focus_epoch,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=aida_name,
            )
        try:
            refreshed = await self._fetch_status_live(
                focus_epoch=focus_epoch,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=aida_name,
                timeout_s=self._fetch_cap_s,
            )
            self._maybe_schedule_apps_refresh(time.monotonic())
            return refreshed
        except Exception as exc:  # noqa: BLE001 — fail closed with companion_available=False
            if (
                _is_probe_timeout(exc)
                and cached is not None
                and cached.companion_available
                and status_age_s <= self._ttl_s
            ):
                # A slow answer is not an absent helper: a timeout right after a
                # successful observation (<= the status TTL) keeps that observation
                # grounded, so a loaded host does not turn a ~1 s System 1 answer
                # into a multi-second System 2 turn. Only a real probe failure
                # (connection error, closed cache) or a stale observation downgrades.
                now_after = time.monotonic()
                self._maybe_schedule_apps_refresh(now_after)
                return self._merge_with_apps(
                    frontmost_id=cached.app_id,
                    status_secure_input=self._status_secure_input,
                    focus_epoch=cached.focus_epoch,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=cached.aida_name,
                    companion_available=True,
                    now_mono=now_after,
                    user_pointer=cached.user_pointer,
                )
            if _is_probe_timeout(exc):
                # A slow probe is not an absent companion: keep the fast lane
                # working with unknown desktop facts instead of refusing every
                # action with ``companion_unavailable``.
                return self._slow_probe_snapshot(
                    focus_epoch=focus_epoch,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=aida_name,
                )
            return self._fail_closed_snapshot(
                cached,
                focus_epoch=focus_epoch,
                active_worker_id=active_worker_id,
                active_worker_goal=active_worker_goal,
                aida_name=aida_name,
            )

    def _closed_snapshot(
        self,
        *,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
    ) -> FrontmostContextSnapshot:
        """Fail-closed snapshot for a closed cache: never schedules or probes."""
        return self._fail_closed_snapshot(
            self._status_snapshot,
            focus_epoch=focus_epoch,
            active_worker_id=active_worker_id,
            active_worker_goal=active_worker_goal,
            aida_name=self._read_aida_name(),
        )

    def _slow_probe_snapshot(
        self,
        *,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
        aida_name: str | None,
    ) -> FrontmostContextSnapshot:
        """Snapshot for a timed-out status probe: companion alive, facts unknown.

        A slow answer must not read as an absent helper. ``companion_available``
        stays True so Lane 1 can still dispatch explicitly targeted actions
        (policy checks the named target app). During the very first prewarm
        the independent roster may already have landed. Keep those app IDs,
        never infer focus, title or pointer from them, and never resurrect
        a previous turn's roster after a stale status timeout.
        """
        self._status_mono = 0.0
        now = time.monotonic()
        self._maybe_schedule_apps_refresh(now)
        apps_age = now - self._apps_mono
        apps = (
            self._apps_snapshot
            if self._status_snapshot is None and apps_age <= self._ttl_s
            else None
        )
        snapshot = FrontmostContextSnapshot(
            captured_at_ms=int(time.time() * 1000),
            focus_epoch=focus_epoch,
            app_id=None,
            app_name=None,
            window_title=None,
            secure_input=self._status_secure_input or bool(apps and apps.secure_input),
            running_apps=apps.running_apps if apps else (),
            apps_age_ms=int(apps_age * 1000) if apps else None,
            active_worker_id=active_worker_id,
            active_worker_goal=active_worker_goal,
            aida_name=aida_name,
            companion_available=True,
        )
        self._status_snapshot = snapshot
        return snapshot

    async def _fetch_status_live(
        self,
        *,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
        aida_name: str | None,
        timeout_s: float,
    ) -> FrontmostContextSnapshot:
        task = self._status_task
        if task is None or task.done():
            task = asyncio.get_running_loop().create_task(self._probe_status(timeout_s))
            task.add_done_callback(_retrieve_task_exception)
            self._status_task = task
        # Join, never duplicate, an in-flight probe; ``asyncio.wait`` keeps a
        # cancelled joiner (steer, dispose) from cancelling the shared probe.
        await asyncio.wait({task})
        if task.cancelled():
            raise ComputerHostUnreachable("desktop status probe was cancelled")
        status_res = task.result()
        frontmost_id = getattr(status_res, "frontmost_app_id", None)
        status_secure_input = bool(getattr(status_res, "secure_input", False))
        status_epoch = getattr(status_res, "focus_epoch", None)
        perms = getattr(status_res, "permissions", None)
        self._screen_recording_granted = (
            getattr(perms, "screen_recording", None) == "granted" if perms is not None else False
        )
        effective_epoch = focus_epoch if focus_epoch is not None else status_epoch
        if status_secure_input:
            self._warm_observation = None
        elif self._warm_observation is not None:
            warm = self._warm_observation
            if (
                warm.app_id
                and frontmost_id
                and normalize_app_id(warm.app_id) != normalize_app_id(frontmost_id)
            ) or (
                warm.focus_epoch is not None
                and effective_epoch is not None
                and warm.focus_epoch != effective_epoch
            ):
                self._warm_observation = None

        now_mono = time.monotonic()
        self._status_secure_input = status_secure_input
        merged = self._merge_with_apps(
            frontmost_id=frontmost_id,
            status_secure_input=status_secure_input,
            focus_epoch=effective_epoch,
            active_worker_id=active_worker_id,
            active_worker_goal=active_worker_goal,
            aida_name=aida_name,
            companion_available=True,
            now_mono=now_mono,
            user_pointer=coerce_user_pointer(getattr(status_res, "user_pointer", None)),
        )
        self._status_snapshot = merged
        self._status_mono = now_mono
        return merged

    async def _probe_status(self, timeout_s: float) -> Any:
        client = self._get_client()
        return await asyncio.wait_for(
            client.status(session_id=self._session_id, timeout_s=timeout_s),
            timeout=timeout_s,
        )


def _is_probe_timeout(exc: BaseException) -> bool:
    """True for a status probe that was slow, as opposed to unreachable or failed."""
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, ComputerHostError) and exc.code == ErrorCode.TIMEOUT.value


def _retrieve_task_exception(task: asyncio.Task[Any]) -> None:
    # Joiners re-raise the probe's failure; if every joiner went away first,
    # retrieve it here so asyncio never logs "exception was never retrieved".
    if not task.cancelled():
        task.exception()


class TurnActionLedger:
    """Append-only receipt ledger shared between Lane 1 and Lane 2 for one turn."""

    def __init__(self, *, turn_id: str, generation: int, utterance: str) -> None:
        self.turn_id = turn_id
        self.generation = generation
        self.utterance = utterance
        self.navigation = NavigationTurn(" ".join(utterance.casefold().split()))
        self.receipts: list[ReflexActionReceipt] = []
        self._focus_start = 0
        self.steered_worker_ids: list[str] = []
        self.reflex_outcome: str = ""
        self.reflex_completed_alone: bool = False
        self.reflex_final_text: str = ""
        #: ``provider/model`` of the fast-tier candidate that served Lane 1.
        self.reflex_route: str | None = None

    def record(self, receipt: ReflexActionReceipt) -> ReflexActionReceipt:
        if receipt.served_by is None and self.reflex_route:
            receipt = replace(receipt, served_by=self.reflex_route)
        if receipt.status == "succeeded" and receipt.action_kind != "hud_answer":
            self.invalidate_focus()
        self.receipts.append(receipt)
        return receipt

    def invalidate_focus(self) -> None:
        """Keep audit history but retire focus claims before the latest mutation."""
        self._focus_start = len(self.receipts)

    def mark_planned_superseded(self) -> None:
        """Transition any pending ``planned`` receipts to ``superseded`` on user steer."""
        updated: list[ReflexActionReceipt] = []
        for item in self.receipts:
            if item.status == "planned":
                updated.append(replace(item, status="superseded"))
            else:
                updated.append(item)
        self.receipts = updated

    def active_reflex_worker_ids(self) -> list[str]:
        seen: list[str] = []
        for item in self.receipts:
            if (
                item.worker_id
                and item.status in ("executing", "succeeded")
                and item.worker_id not in seen
            ):
                seen.append(item.worker_id)
        return seen

    def find_overlapping_live_worker(
        self,
        *,
        app_id: str | None,
        app_ids: Sequence[str] | None,
        controller: Any,
    ) -> str | None:
        """Find a live non-terminal worker launched by Lane 1 with overlapping app scope."""
        if controller is None:
            return None
        requested_apps: set[str] = set()
        if app_id:
            requested_apps.add(normalize_app_id(app_id))
        if app_ids:
            for item in app_ids:
                if isinstance(item, str) and item.strip():
                    requested_apps.add(normalize_app_id(item))

        candidate_wids: list[str] = list(self.active_reflex_worker_ids())
        for wid in self.steered_worker_ids:
            if wid and wid not in candidate_wids:
                candidate_wids.append(wid)

        for wid in reversed(candidate_wids):
            try:
                snap = controller.status(wid, tail=1)
            except Exception:  # noqa: BLE001
                continue
            state = str(snap.get("state") or "")
            if state in ("completed", "failed", "cancelled", "interrupted"):
                continue
            worker_apps: set[str] = set()
            target_info = snap.get("target")
            if isinstance(target_info, Mapping) and target_info.get("app_id"):
                worker_apps.add(normalize_app_id(str(target_info["app_id"])))
            raw_worker_apps = snap.get("app_ids")
            if isinstance(raw_worker_apps, Sequence) and not isinstance(raw_worker_apps, str):
                for item in raw_worker_apps:
                    worker_apps.add(normalize_app_id(str(item)))
            # Overlap if either side is unrestricted or they intersect on an app_id.
            if not requested_apps or not worker_apps or (requested_apps & worker_apps):
                return wid
        return None

    def find_recent_duplicate_action(
        self,
        *,
        action_kind: str,
        target_app_id: str | None,
        target_label: str | None,
        now_ms: int | None = None,
        window_ms: int = DEDUP_ACTION_WINDOW_MS,
    ) -> ReflexActionReceipt | None:
        """Return a succeeded Lane-1 receipt matching ``(action_kind, app, label)`` within 5 s."""
        now = int(time.time() * 1000) if now_ms is None else now_ms
        norm_app = normalize_app_id(target_app_id) if target_app_id else None
        norm_label = (target_label or "").strip().lower() or None
        start = self._focus_start if action_kind in ("focus_app", "open_app") else 0
        for index in reversed(range(start, len(self.receipts))):
            item = self.receipts[index]
            if item.status != "succeeded":
                continue
            if item.generation != self.generation:
                continue
            if now - item.ts_ms > window_ms:
                continue
            if item.action_kind != action_kind:
                continue
            item_app = normalize_app_id(item.target_app_id) if item.target_app_id else None
            item_label = (item.target_label or "").strip().lower() or None
            if norm_app != item_app:
                continue
            # Require exact normalized label equality (None never wildcards non-None).
            if norm_label != item_label:
                continue
            return item
        return None

    def render_context_note(self, controller: Any = None) -> str | None:
        """Render a compact transient summary (<=400 tokens) for System-2 context injection."""
        lines: list[str] = []
        if self.steered_worker_ids:
            live_steered: list[str] = []
            for wid in self.steered_worker_ids:
                if not wid:
                    continue
                if controller is not None:
                    try:
                        detail = controller.status(wid, tail=1)
                        if str(detail.get("state") or "") in ("completed", "failed", "cancelled"):
                            continue
                    except Exception:  # noqa: BLE001
                        continue
                if wid not in live_steered:
                    live_steered.append(wid)
            if live_steered:
                ids_str = ", ".join(live_steered)
                lines.append(
                    f"[Active computer worker(s) {ids_str} already steered in-flight with this "
                    "instruction — do NOT stop them or spawn duplicate workers; coordinate or "
                    "summarize as they progress]"
                )
        if self.receipts:
            header = f"[Computer Dual-Process Ledger · turn={self.turn_id} gen={self.generation}"
            if self.reflex_route:
                header += f" reflex={self.reflex_route}"
            lines.append(header + "]")
            for item in self.receipts[-6:]:
                parts = [f"- {item.action_kind} ({item.status})"]
                if item.target_app_id:
                    parts.append(f"app={item.target_app_id}")
                if item.target_label:
                    parts.append(f"target={item.target_label!r}")
                if item.worker_id:
                    parts.append(f"worker_id={item.worker_id}")
                if item.error:
                    parts.append(f"reason={item.error}")
                if (
                    item.route == "native_app"
                    and item.status == "failed"
                    and item.action_kind in ("open_app", "focus_app")
                ):
                    parts.append(
                        "(direct launch did not focus the app; open it via Dock click, "
                        "Spotlight ⌘Space, or Finder)"
                    )
                lines.append(" ".join(parts))

        if controller is not None:
            list_fn = getattr(controller, "list_workers", None)
            raw_workers = list_fn() if callable(list_fn) else ()
            workers: Sequence[Any] = raw_workers if isinstance(raw_workers, Sequence) else ()
            active_rows = [
                w
                for w in workers
                if isinstance(w, Mapping)
                and str(w.get("state") or "") not in ("completed", "failed", "cancelled")
            ]
            for row in active_rows[:3]:
                wid = str(row.get("worker_id") or "")
                if not wid:
                    continue
                try:
                    detail = controller.status(wid, tail=3)
                except Exception:  # noqa: BLE001
                    continue
                lines.append(
                    f"[Active Worker {wid} · state={detail.get('state')} "
                    f"gen={detail.get('generation')} goal={str(detail.get('goal') or '')[:80]!r}]"
                )
                traj = detail.get("trajectory")
                entries = traj.get("entries") if isinstance(traj, Mapping) else None
                if isinstance(entries, Sequence):
                    for entry in entries[-3:]:
                        if isinstance(entry, Mapping):
                            summary = str(entry.get("summary") or "").strip()
                            if summary:
                                lines.append(f"  · {summary[:140]}")

        if not lines:
            return None
        rendered = "\n".join(lines)
        if len(rendered) > MAX_LEDGER_CONTEXT_CHARS:
            rendered = rendered[: MAX_LEDGER_CONTEXT_CHARS - 1] + "…"
        return rendered


def order_reflex_routes(
    candidates: tuple[TierTarget, ...], *, config_dir: Path, session_id: str
) -> tuple[TierTarget, ...]:
    """Prefer a proven fast route over repeated failures after a runtime restart.

    A metadata ranking can include models a particular subscription cannot
    serve. The in-memory bench below forgets those failures after a minute.
    Use only this session's recent reflex outcomes to *reorder* the resolver's
    currently eligible candidates. No request data, new routes, paid probes or
    persistent health state. An explicit effort selection keeps priority.
    """
    if not session_id or len(candidates) < 2:
        return candidates
    try:
        # Restrict scans BEFORE filtering on purpose. A dormant Computer session
        # may have thousands of unrelated calls in a multi-GB ledger. Never
        # create a missing store or wait for a writer on the input path.
        uri = (config_dir / "analytics.db").resolve().as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0)) as conn:
            now = time.time_ns() // 1_000_000
            rows = conn.execute(
                "SELECT provider, model_id, outcome, duration_ms FROM ("
                " SELECT id, ts_ms, purpose, provider, model_id, outcome, duration_ms"
                " FROM calls INDEXED BY idx_calls_session WHERE session_id = ?"
                " ORDER BY id DESC LIMIT 64"
                ") WHERE purpose = 'computer_reflex' AND ts_ms BETWEEN ? AND ? ORDER BY id DESC",
                (session_id, now - 7 * 86_400_000, now),
            ).fetchall()
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        return candidates

    history: dict[tuple[str, str], list[bool]] = {}
    for provider, model_id, outcome, duration in rows:
        if not isinstance(duration, (int, float)) or duration < 0:
            continue
        if outcome == "stop" and duration < REFLEX_OUTER_TIMEOUT_S * 1000:
            delivered = True
        elif outcome == "ProviderError" or (
            outcome == "CancelledError" and duration >= REFLEX_OUTER_TIMEOUT_S * 1000
        ):
            # Cancellation can be a Stop or steer, not a provider fault. Only
            # a call that consumed the whole reflex budget lost the race.
            delivered = False
        else:
            continue
        history.setdefault((provider, model_id), []).append(delivered)

    # Preserve untried routes, policy ordering and recovery opportunities.
    # Only swap repeatedly unsuccessful slots with repeatedly successful ones.
    slots: list[int] = []
    hits: list[TierTarget] = []
    misses: list[TierTarget] = []
    for index, target in enumerate(candidates):
        if target.source == "effort_tier_override":
            continue
        recent = history.get((target.provider, target.model_id), [])[:2]
        if recent == [False, False]:
            misses.append(target)
        elif recent == [True, True]:
            hits.append(target)
        else:
            continue
        slots.append(index)
    ordered = list(candidates)
    for slot, target in zip(slots, hits + misses, strict=True):
        ordered[slot] = target
    return tuple(ordered)


class ReflexRouteBench:
    """Local per-session 60 s bench for failing Lane 1 ``mini`` targets."""

    def __init__(self, *, cooldown_s: float = REFLEX_BENCH_COOLDOWN_S) -> None:
        self._cooldown_s = max(1.0, float(cooldown_s))
        self._benched_until: dict[tuple[str, str], float] = {}

    def is_benched(self, target: TierTarget) -> bool:
        key = (target.provider, target.model_id)
        until = self._benched_until.get(key)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._benched_until.pop(key, None)
            return False
        return True

    def bench(self, target: TierTarget) -> None:
        self._benched_until[(target.provider, target.model_id)] = (
            time.monotonic() + self._cooldown_s
        )


def compact_app_roster(
    snapshot: FrontmostContextSnapshot, utterance: str
) -> tuple[tuple[str, str], ...]:
    """Fit the observed apps in the prompt, prioritizing names and IDs in this turn.

    This only ranks context. Mentioning an app is never evidence of intent to
    switch to it. The model still decides whether to act, answer, or hand off.
    """
    apps = snapshot.running_apps
    if len(apps) <= 8:
        return apps
    text = utterance.casefold()

    def priority(app: tuple[str, str]) -> int:
        app_id, name = app
        # Prefer the more specific match when names overlap. Python's stable
        # sort retains the companion order for the remaining slots.
        if app_id and app_id.casefold() in text:
            return -len(app_id)
        return -len(name) if name and name.casefold() in text else 0

    return tuple(sorted(apps, key=priority)[:8])


def build_reflex_user_prompt(
    utterance: str,
    snapshot: FrontmostContextSnapshot,
    *,
    directive: TurnEvent | None = None,
) -> str:
    """Build compact (~250 tok) user prompt for Lane 1 ``mini`` classification.

    Unobserved desktop facts are rendered as explicitly *unknown*. The previous
    ``Frontmost app: unknown (none)`` / ``Running apps: none`` rendering of an
    empty snapshot read as fact, and System 1 confidently answered "no app is
    open" while Chrome was frontmost.
    """
    grounding = snapshot_grounding(snapshot)
    parts = [f"Utterance: {utterance.strip()}"]
    directive_text = ""
    if directive is not None and directive.kind == "directive":
        directive_text = " ".join(directive.text().split())
        if directive_text:
            parts.append(
                "Current directive from the background session (authoritative next step): "
                f"{directive_text[:240]}"
            )
    if grounding["frontmost"]:
        app_id = (snapshot.app_id or "").strip()
        name = (snapshot.app_name or "").strip()
        parts.append(f"Frontmost app: {name} ({app_id})" if name else f"Frontmost app: {app_id}")
        if snapshot.window_title:
            parts.append(f"Window: {snapshot.window_title[:80]}")
    else:
        parts.append(
            "Desktop context: not observed yet. Do not state what is open or running; "
            "set needs_system2=true for answers that depend on those facts."
        )
    parts.append(f"SecureInput: {'true' if snapshot.secure_input else 'false'}")
    # Passive user-pointer context (design §4.14): the pointer position + element
    # under it and the recent bounded trail let the fast model resolve deictic
    # references ("this", "here", "the one I'm circling"). Gated on the same
    # grounding as the desktop facts: a fail-closed or stale snapshot says "not
    # observed yet" and must not present a cached pointer/trail (whose ages are
    # relative to the capture instant) as current. Never invented.
    if grounding["frontmost"]:
        if snapshot.user_pointer is not None:
            parts.append(f"User pointer: {format_user_pointer(snapshot.user_pointer)}")
        if snapshot.pointer_trail is not None:
            trail_summary = summarize_pointer_trail(
                snapshot.pointer_trail,
                max_points=REFLEX_TRAIL_SUMMARY_POINTS,
                max_age_ms=POINTER_TRAIL_WINDOW_MS,
            )
            if trail_summary["point_count"] or trail_summary["click_count"]:
                parts.append(
                    f"Pointer trail (last {trail_summary['span_s']}s; ages ms before now, "
                    "oldest→newest; bbox x,y,width,height; waypoints/clicks/dwells are "
                    "[x,y,age_ms] / [x,y,start_ms,end_ms,duration_ms]): "
                    + json.dumps(trail_summary, separators=(",", ":"), ensure_ascii=False)
                )
    if grounding["roster"]:
        shown = compact_app_roster(snapshot, directive_text or utterance)
        running = ", ".join(f"{name}({aid})" for aid, name in shown)
        # A truncated list read as complete: live, System 1 answered "8 apps
        # running" while 12 ran. Mark it partial so it is never counted.
        if len(snapshot.running_apps) > len(shown):
            parts.append(f"Running apps (partial, first {len(shown)}; do not count): {running}")
        else:
            parts.append(f"Running apps: {running}")
    else:
        parts.append("Running apps: not loaded yet")
    if snapshot.active_worker_id:
        parts.append(
            f"Active worker: {snapshot.active_worker_id} "
            f"goal={(snapshot.active_worker_goal or '')[:80]!r}"
        )
    if snapshot.aida_name:
        parts.append(f"Chief of Staff name: {snapshot.aida_name}")
    return "\n".join(parts)


async def invoke_reflex_model(
    stream_fn: Any,
    *,
    tier: TierTarget,
    utterance: str,
    snapshot: FrontmostContextSnapshot,
    abort: AbortSignal,
    timeout_s: float = REFLEX_OUTER_TIMEOUT_S,
    directive: TurnEvent | None = None,
    dispatched: asyncio.Future[None] | None = None,
) -> ReflexDecision | None:
    """Run one isolated ``purpose='computer_reflex'`` call on ``tier``.

    ``ChatRequest(..., isolated=True, purpose='computer_reflex')`` guarantees
    zero interference with System 2's active ``AccountRequestBoundary``,
    sticky failover ``route_state``, or ``prompt_cache_key``.
    """

    async def _collect() -> str:
        # Include synchronous metadata resolution in this candidate's deadline.
        # A cache miss may take seconds. The thread can finish warming the
        # catalogue, but a timed-out or superseded turn must never send a call.
        build = getattr(tier, "to_reflex_model_spec", None) or tier.to_model_spec
        model_spec = await asyncio.to_thread(build)
        if abort.aborted:
            return ""
        request = ChatRequest(
            model=model_spec,
            system_blocks=[REFLEX_SYSTEM_PROMPT],
            messages=[
                Message.user(build_reflex_user_prompt(utterance, snapshot, directive=directive))
            ],
            tools=[],
            max_tokens=384,
            temperature=None,
            tool_choice="none",
            isolated=True,
            purpose="computer_reflex",
        )
        if dispatched is not None and not dispatched.done():
            from local_operator.model.configure import SessionStreamFn
            from local_operator.providers.failover import isolated_dispatch

            if isinstance(stream_fn, SessionStreamFn):
                token = isolated_dispatch.set((abort, dispatched))
                try:
                    return await _consume(request)
                finally:
                    isolated_dispatch.reset(token)
            # A custom stream is its own adapter. No failover signal exists.
            dispatched.set_result(None)
        return await _consume(request)

    async def _consume(request: ChatRequest) -> str:
        stream = stream_fn(request, abort)
        if asyncio.iscoroutine(stream):
            stream = await stream
        chunks: list[str] = []
        async for event in stream:
            if abort.aborted:
                break
            if isinstance(event, StreamTextDelta):
                chunks.append(event.delta)
            elif getattr(event, "type", None) == "text_delta":
                delta = getattr(event, "delta", "")
                if isinstance(delta, str):
                    chunks.append(delta)
            elif getattr(event, "type", None) == "error":
                err = getattr(event, "error", None)
                raise RuntimeError(str(err or "reflex stream error"))
        return "".join(chunks)

    raw = await asyncio.wait_for(_collect(), timeout=timeout_s)
    if abort.aborted:
        return None
    return parse_reflex_decision(raw)


async def resolve_reflex_decision(
    stream_fn: Any,
    *,
    candidates: Sequence[Any],
    bench: ReflexRouteBench,
    utterance: str,
    snapshot: FrontmostContextSnapshot,
    abort: Any,
    timeout_s: float = REFLEX_OUTER_TIMEOUT_S,
    ledger: Any | None = None,
    still_current: Callable[[], bool] | None = None,
) -> ReflexDecision | None:
    """Serve one reflex turn across ``candidates`` (``mini`` + ``mini_fallbacks``).

    A candidate that raises (quota, 429, transport) is benched on ``bench`` and
    the next candidate serves the same request; the first non-None decision
    wins.  An unparsable (None) decision benches the candidate and moves on,
    unless ``abort`` fired or ``still_current`` reports the turn was superseded
    (the session's generation fence) — then the lane stops without benching.
    Extracted from ``ComputerSession._run_reflex_lane`` so the benchmark
    harness exercises the same candidate loop the session runs.
    """
    for cand in candidates:
        if bench.is_benched(cand):
            continue
        try:
            decision = await invoke_reflex_model(
                stream_fn,
                tier=cand,
                utterance=utterance,
                snapshot=snapshot,
                abort=abort,
                timeout_s=timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — bench the failing candidate and try the fallback
            bench.bench(cand)
            continue
        if decision is not None:
            if ledger is not None:
                # Surface which provider/model served the reflex loop (§4.12).
                ledger.reflex_route = f"{cand.provider}/{cand.model_id}"
            return decision
        # Unparsable output: stop if the turn was aborted or superseded by a
        # newer generation, otherwise bench this candidate and try the next one.
        if getattr(abort, "aborted", False):
            return None
        if still_current is not None and not still_current():
            return None
        bench.bench(cand)
    return None


async def execute_safe_reflex_action(
    decision: ReflexDecision,
    *,
    normalized_app_id: str | None,
    controller: Any,
    dispatch: Callable[[dict[str, Any]], Awaitable[ToolResult]],
    mid_tier: TierTarget | None = None,
) -> tuple[bool, str | None, str | None]:
    """Execute one already-vetted Lane 1 action via ``controller``.

    Returns ``(ok, worker_id, error)``. Must ONLY be called after
    :func:`evaluate_reflex_safety` returned ``allowed=True``.
    """
    if decision.action_kind == "worker_start":
        assert normalized_app_id is not None and decision.worker_goal is not None
        record = await controller.start(
            goal=decision.worker_goal,
            target=Target(app_id=normalized_app_id),
            app_ids=(normalized_app_id,),
            tier_target=mid_tier,
        )
        return True, record.worker_id, None

    # Use the same scoped tool as System 2. A raw client.apps/act call misses
    # the guard, cursor label, and mandatory foreground input lease. Policy
    # compares normalized IDs; NSRunningApplication requires the original case.
    app_id = decision.target_app_id or normalized_app_id
    if not app_id or normalize_app_id(app_id) != normalized_app_id:
        return False, None, "missing_target_app_id"
    if decision.action_kind == "command_goal":
        # Hand the goal to the SAME System-1 multi-step planner ``op='command'``
        # exposes to the background loop: one tool call runs several planned
        # steps (its own window screenshots, shared act/batch policy) instead of
        # one action per directive.
        goal = (decision.goal or "").strip()
        if not goal:
            return False, None, "missing_command_goal"
        command_args: dict[str, Any] = {
            "op": "command",
            "command": goal,
            "app_id": app_id,
            "cursor_scope": "desktop",
        }
        result = await dispatch(command_args)
        details = result.details or {}
        if result.is_error:
            raw_code = details.get("code")
            if isinstance(raw_code, str) and raw_code.strip():
                norm_code = raw_code.strip().lower()
                if norm_code in ("invalid_params", "invalid_arguments", "bad_request"):
                    return False, None, ErrorCode.INVALID_REQUEST.value
                try:
                    return False, None, ErrorCode(norm_code).value
                except ValueError:
                    return False, None, ErrorCode.ACTION_FAILED.value
            return False, None, "tool_refused"
        if details.get("ok") is not True:
            return False, None, "action_failed"
        return True, None, None
    # Dedicated Computer reflexes are visible foreground requests. This is a
    # presentation hint, not permission to act outside the vetted target.
    args: dict[str, Any] = {"op": "act", "app_id": app_id, "cursor_scope": "desktop"}
    binding: dict[str, Any] = {}
    if decision.observation_id:
        binding["observation_id"] = decision.observation_id
    frame_binding: dict[str, Any] = {}
    if decision.frame_id:
        frame_binding["frame_id"] = decision.frame_id
    try:
        if decision.action_kind in ("focus_app", "open_app"):
            args.update(
                op="apps", operation="focus" if decision.action_kind == "focus_app" else "launch"
            )
        elif decision.action_kind == "scroll":
            if decision.x is None or decision.y is None:
                return False, None, "missing_action_coordinates"
            action = ScrollAction(
                **binding,
                **frame_binding,
                x=decision.x,
                y=decision.y,
                delta_x=decision.scroll_dx,
                delta_y=decision.scroll_dy,
            )
            args["action"] = action.model_dump(mode="json", exclude_none=True)
            args["settle"] = "none"
        elif decision.action_kind in (
            "click",
            "double_click",
            "triple_click",
            "hover",
            "mouse_down",
            "mouse_up",
        ):
            if decision.x is None or decision.y is None:
                return False, None, "missing_action_coordinates"
            pointer_cls: dict[str, Any] = {
                "click": ClickAction,
                "double_click": DoubleClickAction,
                "triple_click": TripleClickAction,
                "hover": HoverAction,
                "mouse_down": MouseDownAction,
                "mouse_up": MouseUpAction,
            }
            action = pointer_cls[decision.action_kind](
                **binding, **frame_binding, x=decision.x, y=decision.y
            )
            args["action"] = action.model_dump(mode="json", exclude_none=True)
        elif decision.action_kind == "drag":
            if (
                decision.start_x is None
                or decision.start_y is None
                or decision.end_x is None
                or decision.end_y is None
            ):
                return False, None, "missing_action_coordinates"
            drag_action = DragAction(
                **binding,
                **frame_binding,
                start_x=decision.start_x,
                start_y=decision.start_y,
                end_x=decision.end_x,
                end_y=decision.end_y,
            )
            args["action"] = drag_action.model_dump(mode="json", exclude_none=True)
        elif decision.action_kind == "type":
            if not decision.text_to_type:
                return False, None, "missing_text"
            type_action = TypeAction(**binding, text=decision.text_to_type)
            args["action"] = type_action.model_dump(mode="json", exclude_none=True)
        elif decision.action_kind == "key":
            if not decision.keys:
                return False, None, "missing_keys"
            key_action = KeyAction(**binding, keys=tuple(decision.keys))
            args["action"] = key_action.model_dump(mode="json", exclude_none=True)
            args["settle"] = "change"
        elif decision.action_kind == "click_ax":
            if not decision.observation_id or not decision.ax_ref:
                return False, None, "missing_ax_observation_ref"
            args["action"] = AxAction(
                observation_id=decision.observation_id, ref=decision.ax_ref, ax_op="press"
            ).model_dump(mode="json", exclude_none=True)
            args["settle"] = "change"
        else:
            return False, None, "unsupported_reflex_action"
    except ValidationError:
        return False, None, "invalid_reflex_action"

    result = await dispatch(args)
    details = result.details or {}
    if result.is_error:
        # Never copy arbitrary host messages or diagnostics into the ledger.
        # Preserve harness-level refusals (guardrail block, approval denial,
        # disabled tool -> no host error code) as "tool_refused", while mapping
        # companion error codes (including legacy/JSON-RPC aliases like
        # "invalid_params") to structured ErrorCode values so operational
        # launch misses are never misclassified as policy/tool refusals.
        raw_code = details.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            norm_code = raw_code.strip().lower()
            if norm_code in ("invalid_params", "invalid_arguments", "bad_request"):
                return False, None, ErrorCode.INVALID_REQUEST.value
            try:
                return False, None, ErrorCode(norm_code).value
            except ValueError:
                return False, None, ErrorCode.ACTION_FAILED.value
        return False, None, "tool_refused"
    if args["op"] == "apps":
        # A successful launch/activation RPC isn't proof of the visible outcome.
        # A newly launched app may have no window, so verify the app, not a title.
        front = [
            row.get("app_id")
            for row in details.get("apps", ())
            if isinstance(row, Mapping) and row.get("frontmost") is True
        ]
        if front != [app_id]:
            return False, None, "frontmost_unverified"
    elif details.get("ok") is not True:
        return False, None, "action_failed"
    return True, None, None


def mint_receipt_id() -> str:
    return f"rx-{uuid.uuid4().hex[:10]}"


__all__ = [
    "DEDUP_ACTION_WINDOW_MS",
    "DESKTOP_APPS_RETRY_BACKOFF_S",
    "DESKTOP_APPS_TIMEOUT_S",
    "DESKTOP_APPS_TTL_S",
    "DESKTOP_CONTEXT_FETCH_CAP_S",
    "DESKTOP_CONTEXT_TTL_S",
    "DESKTOP_PREWARM_STATUS_CAP_S",
    "DESKTOP_STATUS_CAP_S",
    "DESKTOP_WARM_OBS_TIMEOUT_S",
    "DESKTOP_WARM_OBS_TTL_S",
    "DesktopContextCache",
    "FrontmostContextSnapshot",
    "HEAD_START_CAP_S",
    "IntentClass",
    "LaunchTrack",
    "REFLEX_OUTER_TIMEOUT_S",
    "REFLEX_DESKTOP_ACTIONS",
    "REFLEX_SYSTEM_PROMPT",
    "ReceiptStatus",
    "ReflexActionKind",
    "ReflexActionReceipt",
    "ReflexDecision",
    "ReflexHandoff",
    "ReflexRouteBench",
    "SafetyVerdict",
    "SnapshotGrounding",
    "TurnActionLedger",
    "WarmObservationSnapshot",
    "build_reflex_user_prompt",
    "classify_launch_track",
    "compact_app_roster",
    "decision_from_directive",
    "decision_from_goal_directive",
    "deterministic_ack_step",
    "evaluate_reflex_safety",
    "execute_safe_reflex_action",
    "initial_ack_step",
    "invoke_reflex_model",
    "mint_receipt_id",
    "parse_reflex_decision",
    "reflex_handoff",
    "resolve_reflex_decision",
    "snapshot_grounding",
]
