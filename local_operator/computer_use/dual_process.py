"""Parallel dual-process orchestration engine for :class:`ComputerSession`.

Implements the System-1 fast reflex lane (``mini``, ``isolated=True``) running
in parallel with System-2 reasoning and continuous worker steering (``large``,
full ``Session``):

* :class:`DesktopContextCache`: non-blocking (<=40 ms cap, 1.5 s TTL) frontmost
  app + Secure Input + running-apps snapshot via pooled :class:`ComputerHostClient`.
* :class:`ReflexDecision`: strict ``extra="forbid"`` JSON model output from Lane 1.
* :func:`evaluate_reflex_safety`: **code-enforced, non-overridable safety gate**
  blocking Secure Input, pending approval cards (V7/V13), active System-2
  ownership, hard-denied/user-blocked apps (fail-closed on corrupt policy), text
  entry, destructive buttons/keys, external/billing/delegation tokens, and every
  action outside :data:`REFLEX_SAFE_ACTIONS`.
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
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.computer_use.backend import ComputerHostClient
from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    is_hard_denied_app,
    normalize_app_id,
    validate_app_id,
)
from local_operator.computer_use.protocol import AxAction, ScrollAction, Target
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    ModelSpec,
    StreamTextDelta,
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

#: Strict allow-list of reversible actions that Lane 1 may ever execute.
#: Media keys are intentionally excluded (not in ``KeyAction`` key vocabulary)
#: and route cleanly to System 2 / AX actions.
REFLEX_SAFE_ACTIONS: frozenset[str] = frozenset(
    {
        "hud_answer",
        "focus_app",
        "open_app",
        "scroll",
        "click_ax",
        "worker_start",
    }
)

#: Only these non-mutating navigational AX roles may be clicked by Lane 1.
SAFE_AX_ROLES: frozenset[str] = frozenset(
    {
        "AXTab",
        "AXRadioButton",
        "AXDisclosureTriangle",
        "AXButton",
    }
)

#: Timing and confidence invariants (from arch spec §6).
DESKTOP_CONTEXT_TTL_S: float = 1.5
DESKTOP_CONTEXT_FETCH_CAP_S: float = 0.040
HEAD_START_CAP_S: float = 0.220
HEAD_START_MAX_CHARS: int = 60
REFLEX_OUTER_TIMEOUT_S: float = 2.0
REFLEX_MIN_ACTION_CONFIDENCE: float = 0.85
REFLEX_SKIP_S2_CONFIDENCE: float = 0.90
REFLEX_BENCH_COOLDOWN_S: float = 60.0
DEDUP_ACTION_WINDOW_MS: int = 5_000
MAX_LEDGER_CONTEXT_CHARS: int = 1_400

#: Destructive, external-effect, auth, billing, or delegation cues that
#: unconditionally coerce Lane 1 into ``delegate_or_plan`` -> System 2.
_UNSAFE_UTTERANCE_RE = re.compile(
    r"\b("
    r"delete|remove|trash|erase|send|submit|email|message|pay|purchase|transfer|"
    r"approve|allow|grant|permission|password|keychain|quit|uninstall|reset|"
    r"format|drop|push|deploy|merge|publish|sign\s*out|signout|log\s*out|logout|"
    r"buy|checkout|confirm|overwrite|destroy|wipe|revoke|kill|terminate|sudo|rm|"
    r"chief\s+of\s+staff|type|enter|paste|write|edit|reply|post|tweet|slack"
    r")\b",
    re.IGNORECASE,
)

#: Button/element labels that Lane 1's ``click_ax`` must NEVER click.
_DESTRUCTIVE_AX_LABEL_RE = re.compile(
    r"\b("
    r"delete|remove|trash|erase|send|submit|pay|purchase|transfer|approve|allow|"
    r"grant|confirm|ok|buy|checkout|quit|close|sign\s*out|log\s*out|reset|"
    r"format|overwrite|uninstall|revoke|place\s+order|cancel\s+subscription|"
    r"publish|merge|deploy|push|destroy|wipe"
    r")\b",
    re.IGNORECASE,
)

#: Multi-step, code, contextual, or history cues that launch Lane 1 || Lane 2 at t=0.
_COMPLEX_OR_HISTORY_CUE_RE = re.compile(
    r"\b("
    r"and\s+then|after\s+that|also|while|check|find|search|compare|summarize|"
    r"explain|analyze|analyse|review|fix|debug|build|refactor|commit|yesterday|"
    r"earlier|previous|that\s+file|this\s+repo|pull\s+request|branch|code|"
    r"research|draft|schedule|book|coordinate|delegate|aida|chief\s+of\s+staff"
    r")\b",
    re.IGNORECASE,
)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

REFLEX_SYSTEM_PROMPT = (
    "You are Local Operator Computer's ultra-fast System-1 reflex router. "
    "Return ONLY a single compact JSON object matching this exact schema (no markdown, no prose):\n"
    "{\n"
    '  "intent_class": "instant_answer" | "safe_immediate_action" | "delegate_or_plan",\n'
    '  "action_kind": "hud_answer" | "focus_app" | "open_app" | "scroll" '
    '| "click_ax" | "worker_start",\n'
    '  "confidence": 0.0..1.0,\n'
    '  "needs_system2": true | false,\n'
    '  "hud_step": "2-5 word progress label",\n'
    '  "hud_text": "1 short line for Skydive HUD",\n'
    '  "speak": false,\n'
    '  "target_app_id": null | "bundle.id",\n'
    '  "target_label": null | "element label",\n'
    '  "ax_role": null | "AXTab" | "AXRadioButton" | "AXDisclosureTriangle" | "AXButton",\n'
    '  "scroll_dx": 0,\n'
    '  "scroll_dy": 0,\n'
    '  "worker_goal": null | "bounded safe UI goal"\n'
    "}\n"
    "Rules:\n"
    "- NEVER attempt typing, sending messages, deleting, approving, billing, shell, or file edits; "
    'set intent_class="delegate_or_plan", action_kind="hud_answer", needs_system2=true.\n'
    "- For trivial reversible UI commands (focus/open app, scroll) or trivial instant "
    "answers with high certainty, emit a crisp hud_step/hud_text.\n"
    "- For anything contextual, multi-step, or delegating to Chief of Staff, emit ONLY a calm "
    'ack (e.g. hud_step="Checking with Aida…") with needs_system2=true.'
)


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
    ax_ref: str | None = Field(default=None, max_length=128)
    scroll_dx: int = Field(default=0, ge=-2000, le=2000)
    scroll_dy: int = Field(default=0, ge=-2000, le=2000)
    media_key: str | None = Field(default=None, max_length=32)
    worker_goal: str | None = Field(default=None, max_length=512)
    # Parsed solely so any model attempt to inject typed text is explicitly
    # caught and audited as refused_safety by the code gate.
    text_to_type: str | None = Field(default=None, max_length=2000)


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


@dataclass(frozen=True)
class SafetyVerdict:
    """Result of the code-enforced Lane 1 safety gate."""

    allowed: bool
    reason: str = ""
    normalized_app_id: str | None = None


def has_unsafe_utterance_tokens(utterance: str, *, aida_name: str | None = None) -> bool:
    """Return True if ``utterance`` carries destructive, external, billing, or delegation cues."""
    clean = utterance.strip()
    if not clean:
        return False
    if _UNSAFE_UTTERANCE_RE.search(clean) is not None:
        return True
    folded = clean.lower()
    if re.search(r"\b(tell|ask)\s+aida\b", folded):
        return True
    if aida_name:
        escaped = re.escape(aida_name.strip().lower())
        if escaped and re.search(rf"\b(tell|ask|message|ping)\s+{escaped}\b", folded):
            return True
    return False


def deterministic_ack_step(utterance: str, aida_name: str | None = None) -> str:
    """Produce a calm 0 ms HUD progress label when no ``mini`` tier is available."""
    folded = utterance.strip().lower()
    display = (aida_name or "Aida").strip() or "Aida"
    if (
        "chief of staff" in folded
        or "aida" in folded
        or (display.lower() != "aida" and display.lower() in folded)
    ):
        return f"Checking with {display}…"
    return "Thinking…"


def classify_launch_track(
    utterance: str,
    *,
    has_mini: bool,
    aida_name: str | None = None,
) -> tuple[LaunchTrack, str | None]:
    """Deterministic <1 ms pre-router selecting the dual-process launch track."""
    if not has_mini:
        return "no_mini_ack", deterministic_ack_step(utterance, aida_name)
    clean = " ".join(utterance.strip().split())
    if not clean or len(clean) > HEAD_START_MAX_CHARS:
        return "parallel_t0", None
    if any(sep in utterance for sep in ("\n", ";", "?", "—", " -- ")):
        # Multi-clause or complex questions benefit from System 2 starting at t=0
        # unless it is a very short self-contained question without complex cues.
        if "\n" in utterance or ";" in utterance:
            return "parallel_t0", None
    if has_unsafe_utterance_tokens(clean, aida_name=aida_name):
        return "parallel_t0", None
    if _COMPLEX_OR_HISTORY_CUE_RE.search(clean) is not None:
        return "parallel_t0", None
    if aida_name:
        lower_aida = aida_name.strip().lower()
        if lower_aida and re.search(rf"\b{re.escape(lower_aida)}\b", clean.lower()):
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


async def evaluate_reflex_safety(
    decision: ReflexDecision,
    *,
    utterance: str,
    snapshot: FrontmostContextSnapshot,
    decision_generation: int,
    current_generation: int,
    pending_card: bool,
    system2_computer_active: bool,
    policy_store: ComputerPolicyStore,
    vet_action_fn: Callable[..., Awaitable[Any]] | None = None,
) -> SafetyVerdict:
    """Code-enforced, non-overridable safety gate for Lane 1 reflex actions.

    Every safety check runs in Python code — never trusted to the prompt.
    Fail-closed on Secure Input, pending approval cards (V7/V13), System-2
    ownership, corrupt policy stores, hard-denied/user-blocked apps, text
    entry, destructive buttons/keys, and unsafe/delegation utterances.
    """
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
    if decision.text_to_type is not None:
        return SafetyVerdict(False, "text_entry_forbidden")
    if decision.action_kind not in REFLEX_SAFE_ACTIONS or decision.action_kind == "hud_answer":
        return SafetyVerdict(False, f"action_not_allowed:{decision.action_kind}")
    if has_unsafe_utterance_tokens(utterance, aida_name=snapshot.aida_name):
        return SafetyVerdict(False, "unsafe_utterance_token")
    if decision.confidence < REFLEX_MIN_ACTION_CONFIDENCE:
        return SafetyVerdict(False, "low_confidence")

    # Always verify policy store integrity unconditionally (fail closed on corrupt policy).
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

    raw_app_id = decision.target_app_id or snapshot.app_id
    normalized_app: str | None = None
    if decision.action_kind in ("focus_app", "open_app", "worker_start"):
        if not raw_app_id or not raw_app_id.strip():
            return SafetyVerdict(False, "missing_target_app_id")
    if raw_app_id and raw_app_id.strip():
        try:
            normalized_app = validate_app_id(raw_app_id)
        except PolicyError:
            return SafetyVerdict(False, "invalid_app_id")
        if is_hard_denied_app(normalized_app):
            return SafetyVerdict(False, f"hard_denied_app:{normalized_app}")
        try:
            verdict = policy_store.evaluate_target(
                normalized_app,
                is_secure_input=snapshot.secure_input,
                window_title=snapshot.window_title,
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
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind in ("focus_app", "open_app"):
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "click_ax":
        if decision.ax_role not in SAFE_AX_ROLES:
            return SafetyVerdict(False, f"unsafe_ax_role:{decision.ax_role}")
        label = (decision.target_label or "").strip()
        if not label:
            return SafetyVerdict(False, "missing_ax_label")
        if _DESTRUCTIVE_AX_LABEL_RE.search(label) is not None:
            return SafetyVerdict(False, f"destructive_ax_label:{label}")
        # Fail closed: click_ax MUST be vetted by System1VisualAdapter.vet_action
        # (non-blocklisted labels like "Proceed" or "Save" are never clicked unvetted).
        if vet_action_fn is None:
            return SafetyVerdict(False, "vet_action_unavailable")
        screen_ctx_parts = [f"app={normalized_app or frontmost_raw or 'unknown'}"]
        if snapshot.window_title:
            screen_ctx_parts.append(f"window={snapshot.window_title}")
        try:
            verdict = await vet_action_fn(
                f"Click {decision.ax_role} '{label}'",
                screen_context=" ".join(screen_ctx_parts),
            )
        except Exception:  # noqa: BLE001 — vetting failure fails closed
            return SafetyVerdict(False, "vet_action_error")
        allow_auto = bool(getattr(verdict, "allow_auto", False))
        action_kind_vet = str(getattr(verdict, "action_kind", "destructive"))
        if not allow_auto or action_kind_vet == "destructive":
            return SafetyVerdict(False, f"vet_action_refused:{action_kind_vet}")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    if decision.action_kind == "worker_start":
        goal = (decision.worker_goal or "").strip()
        if not goal:
            return SafetyVerdict(False, "missing_worker_goal")
        if has_unsafe_utterance_tokens(goal, aida_name=snapshot.aida_name):
            return SafetyVerdict(False, "unsafe_worker_goal")
        return SafetyVerdict(True, "ok", normalized_app_id=normalized_app)

    return SafetyVerdict(False, "unhandled_action")


class DesktopContextCache:
    """Lightweight, non-blocking cached desktop context snapshot (<=40 ms cap, 1.5 s TTL)."""

    def __init__(
        self,
        *,
        config_dir: Path | None,
        session_id: str,
        client: ComputerHostClient | None = None,
        ttl_s: float = DESKTOP_CONTEXT_TTL_S,
        fetch_cap_s: float = DESKTOP_CONTEXT_FETCH_CAP_S,
    ) -> None:
        self._config_dir = config_dir
        self._session_id = session_id
        self._client = client
        self._owned_client: ComputerHostClient | None = None
        self._ttl_s = max(0.05, float(ttl_s))
        self._fetch_cap_s = max(0.005, float(fetch_cap_s))
        self._cached: FrontmostContextSnapshot | None = None
        self._cached_mono: float = 0.0

    def _get_client(self) -> ComputerHostClient:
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
        if self._owned_client is not None:
            client = self._owned_client
            self._owned_client = None
            with contextlib.suppress(Exception):
                await client.aclose()

    def seed(self, snapshot: FrontmostContextSnapshot) -> None:
        """Seed or update the cached snapshot (used by tests and focus-epoch hooks)."""
        self._cached = snapshot
        self._cached_mono = time.monotonic()

    async def snapshot(
        self,
        *,
        focus_epoch: int | None = None,
        active_worker_id: str | None = None,
        active_worker_goal: str | None = None,
        force_refresh: bool = False,
    ) -> FrontmostContextSnapshot:
        """Return a fresh or cached desktop snapshot, never blocking > ``fetch_cap_s``."""
        now_mono = time.monotonic()
        cached = self._cached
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
            and (now_mono - self._cached_mono) < self._ttl_s
        ):
            if (
                active_worker_id != cached.active_worker_id
                or active_worker_goal != cached.active_worker_goal
            ):
                return replace(
                    cached,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                )
            return cached

        aida_name = self._read_aida_name()
        try:
            refreshed = await asyncio.wait_for(
                self._fetch_live(
                    focus_epoch=focus_epoch,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=aida_name,
                ),
                timeout=self._fetch_cap_s,
            )
            self._cached = refreshed
            self._cached_mono = time.monotonic()
            return refreshed
        except Exception:  # noqa: BLE001 — fail gracefully with cached or offline snapshot
            if cached is not None:
                return replace(
                    cached,
                    active_worker_id=active_worker_id,
                    active_worker_goal=active_worker_goal,
                    aida_name=aida_name or cached.aida_name,
                )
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

    async def _fetch_live(
        self,
        *,
        focus_epoch: int | None,
        active_worker_id: str | None,
        active_worker_goal: str | None,
        aida_name: str | None,
    ) -> FrontmostContextSnapshot:
        client = self._get_client()
        status_res, apps_res = await asyncio.gather(
            client.status(session_id=self._session_id, timeout_s=self._fetch_cap_s),
            client.apps(
                operation="list",
                session_id=self._session_id,
                auto_start=False,
                timeout_s=self._fetch_cap_s,
            ),
            return_exceptions=True,
        )
        if isinstance(status_res, BaseException):
            raise status_res

        frontmost_id = getattr(status_res, "frontmost_app_id", None)
        secure_input = bool(getattr(status_res, "secure_input", False))
        # Also inspect extra fields on HostStatusResult if companion reports them.
        extra_fields = getattr(status_res, "model_extra", None)
        if isinstance(extra_fields, Mapping):
            if "secure_input" in extra_fields:
                secure_input = bool(extra_fields["secure_input"])
            if focus_epoch is None and isinstance(extra_fields.get("focus_epoch"), int):
                focus_epoch = int(extra_fields["focus_epoch"])

        running_pairs: list[tuple[str, str]] = []
        app_name: str | None = None
        window_title: str | None = None
        if isinstance(apps_res, Mapping):
            raw_apps = apps_res.get("apps")
            if isinstance(raw_apps, Sequence):
                for entry in raw_apps:
                    if not isinstance(entry, Mapping):
                        continue
                    aid = str(entry.get("app_id") or "").strip()
                    name = str(entry.get("name") or "").strip()
                    if not aid:
                        continue
                    if len(running_pairs) < 12:
                        running_pairs.append((aid, name or aid))
                    if entry.get("frontmost") or (frontmost_id and aid == frontmost_id):
                        if not frontmost_id:
                            frontmost_id = aid
                        app_name = name or app_name
                        raw_title = entry.get("window_title")
                        if isinstance(raw_title, str) and raw_title.strip():
                            window_title = raw_title.strip()
                    if entry.get("secure_input"):
                        secure_input = True

        return FrontmostContextSnapshot(
            captured_at_ms=int(time.time() * 1000),
            focus_epoch=focus_epoch,
            app_id=frontmost_id,
            app_name=app_name,
            window_title=window_title,
            secure_input=secure_input,
            running_apps=tuple(running_pairs),
            active_worker_id=active_worker_id,
            active_worker_goal=active_worker_goal,
            aida_name=aida_name,
            companion_available=True,
        )


class TurnActionLedger:
    """Append-only receipt ledger shared between Lane 1 and Lane 2 for one turn."""

    def __init__(self, *, turn_id: str, generation: int, utterance: str) -> None:
        self.turn_id = turn_id
        self.generation = generation
        self.utterance = utterance
        self.receipts: list[ReflexActionReceipt] = []
        self.reflex_outcome: str = ""
        self.reflex_completed_alone: bool = False
        self.reflex_final_text: str = ""

    def record(self, receipt: ReflexActionReceipt) -> ReflexActionReceipt:
        self.receipts.append(receipt)
        return receipt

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

        for wid in reversed(self.active_reflex_worker_ids()):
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
        for item in reversed(self.receipts):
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
        if self.receipts:
            lines.append(
                f"[Computer Dual-Process Ledger · turn={self.turn_id} gen={self.generation}]"
            )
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


def build_reflex_user_prompt(utterance: str, snapshot: FrontmostContextSnapshot) -> str:
    """Build compact (~250 tok) user prompt for Lane 1 ``mini`` classification."""
    running = ", ".join(f"{name}({aid})" for aid, name in snapshot.running_apps[:8]) or "none"
    parts = [
        f"Utterance: {utterance.strip()}",
        f"Frontmost app: {snapshot.app_name or 'unknown'} ({snapshot.app_id or 'none'})",
    ]
    if snapshot.window_title:
        parts.append(f"Window: {snapshot.window_title[:80]}")
    parts.append(f"SecureInput: {'true' if snapshot.secure_input else 'false'}")
    parts.append(f"Running apps: {running}")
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
) -> ReflexDecision | None:
    """Run one isolated ``purpose='computer_reflex'`` call on ``tier``.

    ``ChatRequest(..., isolated=True, purpose='computer_reflex')`` guarantees
    zero interference with System 2's active ``AccountRequestBoundary``,
    sticky failover ``route_state``, or ``prompt_cache_key``.
    """
    request = ChatRequest(
        model=ModelSpec(
            provider=tier.provider,
            model_id=tier.model_id,
            reasoning_effort=tier.reasoning_effort,
        ),
        system_blocks=[REFLEX_SYSTEM_PROMPT],
        messages=[Message.user(build_reflex_user_prompt(utterance, snapshot))],
        tools=[],
        max_tokens=256,
        temperature=0.0,
        tool_choice="none",
        isolated=True,
        purpose="computer_reflex",
    )

    async def _collect() -> str:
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


async def execute_safe_reflex_action(
    decision: ReflexDecision,
    *,
    normalized_app_id: str | None,
    session_id: str,
    turn_id: str,
    controller: Any,
    mid_tier: TierTarget | None = None,
) -> tuple[bool, str | None, str | None]:
    """Execute one already-vetted reversible Lane 1 action via ``controller``.

    Returns ``(ok, worker_id, error)``. Must ONLY be called after
    :func:`evaluate_reflex_safety` returned ``allowed=True``.
    """
    client = getattr(controller, "client", None)
    if decision.action_kind == "worker_start":
        assert normalized_app_id is not None and decision.worker_goal is not None
        record = await controller.start(
            goal=decision.worker_goal,
            target=Target(app_id=normalized_app_id),
            app_ids=(normalized_app_id,),
            tier_target=mid_tier,
        )
        return True, record.worker_id, None

    if client is None:
        return False, None, "computer_host_client_unavailable"

    target = Target(app_id=normalized_app_id) if normalized_app_id else None

    if decision.action_kind == "focus_app":
        assert target is not None
        await client.apps(
            operation="focus",
            session_id=session_id,
            target=target,
            turn_id=turn_id,
            auto_start=False,
            timeout_s=2.0,
        )
        return True, None, None

    if decision.action_kind == "open_app":
        assert target is not None
        await client.apps(
            operation="launch",
            session_id=session_id,
            target=target,
            turn_id=turn_id,
            auto_start=False,
            timeout_s=2.0,
        )
        return True, None, None

    if decision.action_kind == "scroll":
        await client.act(
            action=ScrollAction(
                observation_id=decision.observation_id or "obs_reflex",
                frame_id="frame_reflex",
                x=0,
                y=0,
                delta_x=decision.scroll_dx,
                delta_y=decision.scroll_dy,
            ),
            session_id=session_id,
            target=target,
            settle="none",
            turn_id=turn_id,
            auto_start=False,
            timeout_s=2.0,
        )
        return True, None, None

    if decision.action_kind == "click_ax":
        if not decision.observation_id or not decision.ax_ref:
            return False, None, "missing_ax_observation_ref"
        await client.act(
            action=AxAction(
                observation_id=decision.observation_id,
                ref=decision.ax_ref,
                ax_op="press",
            ),
            session_id=session_id,
            target=target,
            settle="change",
            turn_id=turn_id,
            auto_start=False,
            timeout_s=2.0,
        )
        return True, None, None

    return False, None, f"unsupported_reflex_action:{decision.action_kind}"


def mint_receipt_id() -> str:
    return f"rx-{uuid.uuid4().hex[:10]}"


__all__ = [
    "DEDUP_ACTION_WINDOW_MS",
    "DESKTOP_CONTEXT_FETCH_CAP_S",
    "DESKTOP_CONTEXT_TTL_S",
    "DesktopContextCache",
    "FrontmostContextSnapshot",
    "HEAD_START_CAP_S",
    "HEAD_START_MAX_CHARS",
    "IntentClass",
    "LaunchTrack",
    "REFLEX_MIN_ACTION_CONFIDENCE",
    "REFLEX_OUTER_TIMEOUT_S",
    "REFLEX_SAFE_ACTIONS",
    "REFLEX_SKIP_S2_CONFIDENCE",
    "REFLEX_SYSTEM_PROMPT",
    "ReceiptStatus",
    "ReflexActionKind",
    "ReflexActionReceipt",
    "ReflexDecision",
    "ReflexRouteBench",
    "SAFE_AX_ROLES",
    "SafetyVerdict",
    "TurnActionLedger",
    "build_reflex_user_prompt",
    "classify_launch_track",
    "deterministic_ack_step",
    "evaluate_reflex_safety",
    "execute_safe_reflex_action",
    "has_unsafe_utterance_tokens",
    "invoke_reflex_model",
    "mint_receipt_id",
    "parse_reflex_decision",
]
