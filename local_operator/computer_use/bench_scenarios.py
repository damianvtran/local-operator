"""Computer v2 end-to-end benchmark scenarios (design §4.13).

Scenario *definitions* only.  Each scenario drives the real ``computer`` tool
(or the real reflex / desktop-voice ingress) through a :class:`ScenarioEnv`
supplied by a driver and asserts on what came back.  The driver in this tree is
``scripts/bench_computer_v2.py``: isolated config root, fake ``proto: 1``
companion, fake reflex/failover model, real voice router over ASGI.  A live
real-machine driver can implement the same :class:`ScenarioEnv` protocol
(``CAP_REAL_HOST``) without touching the scenario definitions.

A scenario declares the capabilities it needs (``requires_any``); a driver
advertises what it can actually host through ``env.capabilities``.  When none of
the required capabilities is available — no deterministic fixture for it, or a
product feature that does not exist yet — the scenario is reported ``skipped``
with the missing capabilities named.  It is never faked as a pass.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    runtime_checkable,
)

#: Stage names recorded per tool/reflex call.  ``hotkey_to_mic`` is only
#: observable on a real host (the fake driver records it as absent).
STAGE_HOTKEY_TO_MIC = "hotkey_to_mic"
STAGE_SPEECH_END_TO_TRANSCRIPT = "speech_end_to_transcript"
STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK = "transcript_to_first_feedback"
STAGE_AX_OBSERVE = "ax_observe"
STAGE_ACTION = "action"
STAGES: tuple[str, ...] = (
    STAGE_HOTKEY_TO_MIC,
    STAGE_SPEECH_END_TO_TRANSCRIPT,
    STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK,
    STAGE_AX_OBSERVE,
    STAGE_ACTION,
)

#: Fixture app bundle ids the deterministic companion serves.  A real-host
#: driver maps these to scripted real apps (or skips the scenario).
APP_NOTES = "com.example.Notes"
APP_MAIL = "com.example.Mail"
APP_SHEET = "com.example.Sheet"
#: Chrome-like tab bar fixture for structure-aware small-target clicks.
APP_TABS = "com.example.Tabs"

#: Capability names a driver advertises through ``env.capabilities``.
CAP_FAKE_COMPANION = "fake_companion"
CAP_REAL_HOST = "real_host"
CAP_VOICE_INGRESS = "desktop_voice_ingress"
CAP_PROVIDER_FAILOVER = "provider_failover"
CAP_HUMAN_INTERFERENCE = "human_interference"
CAP_SHEET_WINDOW = "sheet_window"
CAP_COVERED_WINDOW = "covered_window"
CAP_HUNG_APP = "hung_app"
CAP_MISSING_PERMISSION = "missing_permission"
CAP_USER_POINTER = "user_pointer"
#: The audio door accepts a synthesized WAV and the real STT cascade hears it
#: (``scripts/bench_computer_live.py``); the fake driver cannot host it.
CAP_AUDIO_STT = "desktop_voice_audio"
#: A real Local Operator Computer companion serves the host (headless).
CAP_LIVE_COMPANION = "live_companion"
#: A declared real app fixture (e.g. a scratch-root TextEdit document) can be
#: arranged and observed.
CAP_APP_FIXTURE = "app_fixture"
#: Filesystem/AX/screenshot probes against live state (evidence, not fakes).
CAP_EVIDENCE = "evidence_probe"
#: Secure Event Input can be switched on for a fault-injection window.
CAP_SECURE_INPUT = "secure_event_input"


class ScenarioFailed(AssertionError):
    """A scenario assertion failed against observed behaviour."""


def expect(condition: Any, message: str) -> None:
    """Fail the running scenario with ``message`` when ``condition`` is falsy."""
    if not condition:
        raise ScenarioFailed(message)


def stage_for_tool_call(params: Mapping[str, Any]) -> str | None:
    """Map a ``computer`` tool call onto the stage it measures (if any)."""
    op = params.get("op")
    if op == "observe":
        return STAGE_AX_OBSERVE
    if op in ("act", "batch", "command"):
        return STAGE_ACTION
    return None


@dataclass(frozen=True)
class ToolCallOutcome:
    """What one real ``computer`` tool call returned, and how long it took."""

    is_error: bool
    code: str | None
    text: str
    details: Mapping[str, Any]
    elapsed_ms: float

    def summary(self) -> str:
        return f"code={self.code!r} text={self.text[:200]!r}"


@dataclass(frozen=True)
class ReflexOutcome:
    """One fast-tier reflex turn (``invoke_reflex_model`` on the fake or real model)."""

    decision: Mapping[str, Any] | None
    prompt_text: str
    elapsed_ms: float
    error: str | None = None


@dataclass(frozen=True)
class AudioClip:
    """One synthesized utterance on disk, with the text it is expected to yield."""

    text: str
    path: str
    sha256: str = ""
    duration_ms: float = 0.0
    mime: str = "audio/wav"


@dataclass(frozen=True)
class ProbeResult:
    """One named probe against live state (file, AX tree, screenshot diff)."""

    name: str
    ok: bool
    value: Any = None
    details: Mapping[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class ArrangeResult:
    """One fixture arrangement (or reset) performed before a scenario."""

    name: str
    ok: bool
    details: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class VoiceTurnOutcome:
    """One turn through the real ``/v1/desktop/voice`` ingress."""

    accepted: bool
    status_code: int
    text: str
    admission: Mapping[str, Any] = field(default_factory=dict)
    #: ``None`` when the door skips STT (the text door) — never a fabricated 0.
    speech_end_to_transcript_ms: float | None = None
    transcript_to_first_feedback_ms: float | None = None
    error: str | None = None
    #: What the door transcribed; ``None`` on the text door (it heard nothing).
    transcript: str | None = None
    #: SHA-256 of the audio bytes the door actually received (audio door only).
    audio_sha256: str | None = None
    #: The text the driver synthesized the clip from (audio door only).
    expected_text: str | None = None


@dataclass(frozen=True)
class FailoverOutcome:
    """Both loops served after the primary provider answers 429 / quota."""

    reflex_decision: Mapping[str, Any] | None
    reflex_served_by: str | None
    background_text: str
    background_served_by: str | None
    primary_attempts: int
    secondary_attempts: int
    route_after: str | None
    secondary_label: str = ""
    error: str | None = None


@runtime_checkable
class ScenarioEnv(Protocol):
    """What a scenario may do; implemented by the fake and real-host drivers."""

    @property
    def capabilities(self) -> frozenset[str]: ...

    @property
    def steps(self) -> int: ...

    async def call(
        self, params: Mapping[str, Any], *, stage: str | None = None
    ) -> ToolCallOutcome: ...

    def fresh(self, label: str) -> "ScenarioEnv": ...

    def sibling(self, session_id: str) -> "ScenarioEnv": ...

    def wire(self, path: str) -> Sequence[Mapping[str, Any]]: ...

    async def reflex(
        self, utterance: str, *, scripted: Mapping[str, Any] | None = None
    ) -> ReflexOutcome: ...

    async def voice_turn(self, text: str) -> VoiceTurnOutcome: ...

    async def failover_both_loops(self) -> FailoverOutcome: ...

    def inject_user_input(self) -> None: ...

    def set_permissions(self, permissions: Mapping[str, str] | None) -> None: ...

    def script_command(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        """Queue the fake fast vision model's per-step ``op='command'`` replies."""
        ...

    # -- live-host additions (bench_computer_live.py) -------------------------

    async def voice_audio_turn(self, clip: AudioClip) -> VoiceTurnOutcome:
        """POST one synthesized clip through the audio door; real STT hears it."""
        ...

    async def probe(self, name: str, spec: Mapping[str, Any]) -> ProbeResult:
        """Run one named probe (``file.text``, ``ax.node_present``, ...)."""
        ...

    async def arrange(self, fixture: Mapping[str, Any]) -> ArrangeResult:
        """Prepare (or reset) one declared fixture in the scratch root."""
        ...

    async def inject(self, fault: str, spec: Mapping[str, Any]) -> None:
        """Switch a host fault on/off for a scenario window (e.g. SEI)."""
        ...

    def host_facts(self) -> Mapping[str, Any]:
        """Host identity facts recorded in the receipt (OS, companion, TCC)."""
        ...


@dataclass(frozen=True)
class ScenarioOutcome:
    """Scenario verdict beyond its steps (timings live on the env meter)."""

    status: Literal["passed", "failed", "skipped"] = "passed"
    notes: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)
    skip_reason: str | None = None


@dataclass(frozen=True)
class Scenario:
    """One benchmark scenario definition."""

    name: str
    summary: str
    run: Callable[[ScenarioEnv], Awaitable[ScenarioOutcome]]
    smoke: bool = True
    requires_any: tuple[str, ...] = (CAP_FAKE_COMPANION, CAP_REAL_HOST)


@dataclass
class ScenarioReceipt:
    """Per-scenario receipt row."""

    name: str
    status: Literal["passed", "failed", "skipped"]
    summary: str
    smoke: bool
    steps: int
    elapsed_ms: float
    notes: str = ""
    skip_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    requires_any: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelCallRecord:
    tier: str
    purpose: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    served_by: str


@dataclass
class ModelCallMeter:
    """Counts model calls and cost per tier/purpose for one benchmark run."""

    cost_basis: str = "fixture_rates"
    records: list[ModelCallRecord] = field(default_factory=list)

    def record(
        self,
        *,
        tier: str,
        purpose: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        served_by: str = "",
    ) -> None:
        self.records.append(
            ModelCallRecord(
                tier=tier,
                purpose=purpose,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                cost_usd=float(cost_usd),
                served_by=served_by,
            )
        )

    def summary(self) -> dict[str, Any]:
        def _bucket(selector: Callable[[ModelCallRecord], str]) -> dict[str, Any]:
            out: dict[str, dict[str, Any]] = {}
            for rec in self.records:
                row = out.setdefault(
                    selector(rec),
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                row["calls"] += 1
                row["prompt_tokens"] += rec.prompt_tokens
                row["completion_tokens"] += rec.completion_tokens
                row["cost_usd"] = round(row["cost_usd"] + rec.cost_usd, 6)
            return out

        by_tier = _bucket(lambda r: r.tier)
        by_purpose = _bucket(lambda r: r.purpose)
        return {
            "cost_basis": self.cost_basis,
            "calls": len(self.records),
            "cost_usd": round(sum(r.cost_usd for r in self.records), 6),
            "by_tier": by_tier,
            "by_purpose": by_purpose,
        }


class StageMeter:
    """Collects per-stage latency samples for one benchmark run."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = {name: [] for name in STAGES}

    def record(self, stage: str, elapsed_ms: float) -> None:
        self._samples.setdefault(stage, []).append(round(float(elapsed_ms), 3))

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for stage, values in self._samples.items():
            if not values:
                out[stage] = {"n": 0}
                continue
            out[stage] = {
                "n": len(values),
                "p50_ms": round(statistics.median(values), 3),
                "max_ms": round(max(values), 3),
            }
        return out


# -- scenarios -----------------------------------------------------------------


async def _open_app_and_type(env: ScenarioEnv) -> ScenarioOutcome:
    apps = await env.call({"op": "apps", "operation": "list"})
    expect(not apps.is_error, f"apps list failed: {apps.summary()}")
    expect(
        APP_NOTES in json.dumps(apps.details, default=str),
        "fixture app missing from the apps list",
    )
    obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not obs.is_error, f"ax observe failed: {obs.summary()}")
    obs_id = obs.details.get("observation_id")
    expect(bool(obs_id), "observe returned no observation_id")
    text = "Hello from the Computer v2 benchmark"
    act = await env.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {"kind": "type", "text": text, "observation_id": obs_id},
            "settle": "none",
        }
    )
    expect(not act.is_error, f"type act failed: {act.summary()}")
    typed = [
        (frame.get("action") or {}).get("text")
        for frame in env.wire("/act")
        if (frame.get("action") or {}).get("kind") == "type"
    ]
    expect(text in typed, f"typed text never reached the companion (saw {typed!r})")
    return ScenarioOutcome(notes="apps -> ax observe -> type delivered to the companion")


async def _cross_app_sequence(env: ScenarioEnv) -> ScenarioOutcome:
    lease = await env.call(
        {
            "op": "lease_acquire",
            "lease_mode": "input",
            "app_id": APP_NOTES,
            "cursor_scope": "desktop",
        }
    )
    expect(not lease.is_error, f"desktop lease acquire failed: {lease.summary()}")
    obs_a = await env.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not obs_a.is_error, f"observe A failed: {obs_a.summary()}")
    act_a = await env.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {"kind": "type", "text": "note body"},
            "settle": "none",
        }
    )
    expect(not act_a.is_error, f"type in app A failed: {act_a.summary()}")
    obs_b = await env.call({"op": "observe", "mode": "ax", "app_id": APP_MAIL})
    expect(not obs_b.is_error, f"observe B failed: {obs_b.summary()}")
    act_b = await env.call(
        {
            "op": "act",
            "app_id": APP_MAIL,
            "action": {"kind": "type", "text": "mail body"},
            "settle": "none",
        }
    )
    expect(not act_b.is_error, f"type in app B failed: {act_b.summary()}")
    release = await env.call({"op": "lease_release"})
    expect(not release.is_error, f"lease release failed: {release.summary()}")
    targets = {
        str((frame.get("target") or {}).get("app_id"))
        for frame in env.wire("/act")
        if (frame.get("action") or {}).get("kind") == "type"
    }
    expect(
        {APP_NOTES, APP_MAIL} <= targets,
        f"cross-app types did not both reach the companion (targets={sorted(targets)})",
    )
    return ScenarioOutcome(notes="one desktop lease, types landed in two apps, lease released")


async def _locate_and_click(env: ScenarioEnv) -> ScenarioOutcome:
    obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not obs.is_error, f"ax observe failed: {obs.summary()}")
    obs_id = str(obs.details.get("observation_id") or "")
    tree = obs.details.get("tree") or {}
    nodes = tree.get("nodes") if isinstance(tree, Mapping) else None
    expect(isinstance(nodes, list) and bool(nodes), "ax observe returned no tree nodes")
    save = next(
        (
            node
            for node in nodes or []
            if isinstance(node, Mapping)
            and node.get("role") == "AXButton"
            and node.get("name") == "Save"
        ),
        None,
    )
    if save is None:  # narrows for type checkers; expect() below carries the message
        raise ScenarioFailed("AX tree did not expose the Save button")
    press = await env.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {
                "kind": "ax_action",
                "observation_id": obs_id,
                "ref": save.get("ref"),
                "ax_op": "press",
            },
            "settle": "none",
        }
    )
    expect(not press.is_error, f"ax_action press failed: {press.summary()}")
    shot = await env.call({"op": "observe", "mode": "window_screenshot", "app_id": APP_NOTES})
    expect(not shot.is_error, f"window screenshot failed: {shot.summary()}")
    frame = shot.details.get("frame") or {}
    frame_id = frame.get("frame_id") if isinstance(frame, Mapping) else None
    expect(bool(frame_id), "window screenshot returned no frame_id")
    click = await env.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {
                "kind": "click",
                "observation_id": shot.details.get("observation_id"),
                "frame_id": frame_id,
                "x": 40,
                "y": 30,
            },
            "settle": "none",
        }
    )
    expect(not click.is_error, f"coordinate click failed: {click.summary()}")
    return ScenarioOutcome(notes="AX ref press + framed coordinate click both landed")


async def _command_sequence(env: ScenarioEnv) -> ScenarioOutcome:
    """ONE ``command`` call: the fast vision tier plans >=2 sequential steps."""
    env.script_command(
        [
            {
                "done": False,
                "actions": [
                    {"kind": "click", "x": 0.5, "y": 0.5},
                    {"kind": "type", "text": "Bench command"},
                ],
                "note": "focus the note body and type",
            },
            {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
            {"done": True, "actions": [], "note": "saved"},
        ]
    )
    call = await env.call(
        {
            "op": "command",
            "command": "Click the note body, type Bench command, then save",
            "app_id": APP_NOTES,
            "max_steps": 6,
        }
    )
    expect(not call.is_error, f"command call failed: {call.summary()}")
    expect(
        call.details.get("stop_reason") == "done",
        f"command stop_reason={call.details.get('stop_reason')!r}",
    )
    steps = call.details.get("steps") or []
    expect(
        [row.get("outcome") for row in steps if isinstance(row, Mapping)] == ["ok", "ok", "done"],
        f"unexpected command steps: {steps!r}",
    )
    batches = env.wire("/batch")
    expect(len(batches) == 2, f"expected 2 batch dispatches in one call, saw {len(batches)}")
    executed = [
        action.get("kind")
        for batch in batches
        for action in (batch.get("actions") or [])
        if isinstance(action, Mapping)
    ]
    expect(
        executed == ["click", "type", "key"],
        f"one command call did not run the planned sequence: {executed!r}",
    )
    typed = [
        action.get("text")
        for batch in batches
        for action in (batch.get("actions") or [])
        if isinstance(action, Mapping) and action.get("kind") == "type"
    ]
    expect("Bench command" in typed, f"typed text never reached the companion: {typed!r}")
    shots = [
        params
        for params in env.wire("/observe")
        if isinstance(params, Mapping) and params.get("mode") == "window_screenshot"
    ]
    expect(len(shots) >= 3, f"expected one screenshot per decision round, saw {len(shots)}")
    return ScenarioOutcome(
        notes=(
            f"one command call ran {len(executed)} actions in {len(batches)} batches "
            f"across {len(shots)} screenshots"
        )
    )


async def _command_small_target_click(env: ScenarioEnv) -> ScenarioOutcome:
    """A 115x41 tab is hit by structure (element ref + AX snap), not by a pixel guess.

    The fake companion only switches its active tab when a click lands inside
    that tab's AX frame, so the landing point decides the verdict: the first
    command aims by element ref from the AX element directory, the second by a
    vision point near the tab's edge (snapped to the tab centre).  Both step
    receipts must record where the click went and which element it hit.
    """

    def _tabs_from(obs: ToolCallOutcome) -> dict[str, Mapping[str, Any]]:
        tree = obs.details.get("tree") or {}
        nodes = tree.get("nodes") if isinstance(tree, Mapping) else None
        return {
            str(node.get("name")): node
            for node in (nodes or [])
            if isinstance(node, Mapping) and node.get("role") == "AXRadioButton"
        }

    def _active_tab(obs: ToolCallOutcome) -> str | None:
        active = [name for name, node in _tabs_from(obs).items() if node.get("value") == "true"]
        return active[0] if len(active) == 1 else None

    def _new_batch_clicks(before: int) -> list[Mapping[str, Any]]:
        batches = env.wire("/batch")[before:]
        return [
            action
            for batch in batches
            for action in (batch.get("actions") or [])
            if isinstance(action, Mapping) and action.get("kind") in ("click", "double_click")
        ]

    obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_TABS})
    expect(not obs.is_error, f"tabs observe failed: {obs.summary()}")
    tabs = _tabs_from(obs)

    def _landed_point(action: Mapping[str, Any]) -> tuple[float, float]:
        """Logical point a fixture click lands on (no capture_bounds: pixel p -> p + 0.5)."""
        raw_x, raw_y = action.get("x"), action.get("y")
        if isinstance(raw_x, bool) or not isinstance(raw_x, (int, float)):
            raise ScenarioFailed(f"click action has no numeric x: {action!r}")
        if isinstance(raw_y, bool) or not isinstance(raw_y, (int, float)):
            raise ScenarioFailed(f"click action has no numeric y: {action!r}")
        return float(raw_x) + 0.5, float(raw_y) + 0.5

    minerva = tabs.get("Minerva | Account")
    costs = tabs.get("Costs · Helix")
    if minerva is None or costs is None:
        raise ScenarioFailed(f"tab fixture missing: {sorted(tabs)}")
    minerva_bounds = minerva.get("bounds")
    if not isinstance(minerva_bounds, Mapping):
        raise ScenarioFailed(f"Minerva tab exposes no AX bounds: {minerva!r}")
    costs_bounds = costs.get("bounds")
    if not isinstance(costs_bounds, Mapping):
        raise ScenarioFailed(f"Costs tab exposes no AX bounds: {costs!r}")
    tab_w = float(minerva_bounds["width"])
    tab_h = float(minerva_bounds["height"])
    if (tab_w, tab_h) != (115.0, 41.0):
        raise ScenarioFailed(f"fixture tab is not the 115x41 small target: {minerva_bounds!r}")

    # 1) Element ref: the planner chooses the tab from the AX element directory.
    before = len(env.wire("/batch"))
    env.script_command(
        [
            {
                "done": False,
                "actions": [{"kind": "click", "ref": str(minerva.get("ref"))}],
                "note": "select the tab",
            },
            {"done": True, "actions": [], "note": "tab selected"},
        ]
    )
    ref_call = await env.call(
        {
            "op": "command",
            "command": "Click the Minerva | Account tab in the tab bar",
            "app_id": APP_TABS,
            "max_steps": 4,
        }
    )
    expect(not ref_call.is_error, f"ref command failed: {ref_call.summary()}")
    expect(
        ref_call.details.get("stop_reason") == "done",
        f"ref command stopped with {ref_call.details.get('stop_reason')!r}",
    )
    ref_steps = ref_call.details.get("steps") or []
    expect(
        [row.get("outcome") for row in ref_steps if isinstance(row, Mapping)] == ["ok", "done"],
        f"unexpected ref command steps: {ref_steps!r}",
    )
    ref_row = ref_steps[0]
    expect(ref_row.get("changed") is True, f"tab switch never changed the screen: {ref_row!r}")
    ref_clicks = _new_batch_clicks(before)
    expect(len(ref_clicks) == 1, f"expected exactly one host click, saw {ref_clicks!r}")
    landed_x, landed_y = _landed_point(ref_clicks[0])
    expect(
        float(minerva_bounds["x"]) <= landed_x <= float(minerva_bounds["x"]) + tab_w
        and float(minerva_bounds["y"]) <= landed_y <= float(minerva_bounds["y"]) + tab_h,
        f"ref click landed at ({landed_x}, {landed_y}) outside tab bounds {dict(minerva_bounds)}",
    )
    ref_record = (ref_row.get("clicks") or [{}])[0]
    ref_element = ref_record.get("element") or {}
    expect(ref_record.get("source") == "element_ref", f"ref click receipt: {ref_record!r}")
    expect(
        ref_element.get("ref") == minerva.get("ref")
        and ref_element.get("name") == "Minerva | Account",
        f"receipt lost the AX element under the click: {ref_record!r}",
    )
    after_ref = await env.call({"op": "observe", "mode": "ax", "app_id": APP_TABS})
    expect(
        _active_tab(after_ref) == "Minerva | Account",
        f"Minerva tab is not active: {_active_tab(after_ref)!r}",
    )

    # 2) Vision point: 2 pt above the Costs tab's top edge — outside every
    #    control, inside the 4 pt near slop — snaps to the tab centre, so the
    #    click still lands on the tab.  (A point *inside* an element is never
    #    relocated; it already hits the element.)
    shot = await env.call({"op": "observe", "mode": "window_screenshot", "app_id": APP_TABS})
    expect(not shot.is_error, f"tab screenshot failed: {shot.summary()}")
    frame = shot.details.get("frame") or {}
    geometry = frame.get("geometry") if isinstance(frame, Mapping) else None
    visible = (geometry or {}).get("model_visible") or {} if isinstance(geometry, Mapping) else {}
    mv_w = int(visible.get("width") or 800)
    mv_h = int(visible.get("height") or 500)
    aim_x = float(costs_bounds["x"]) + float(costs_bounds["width"]) / 2.0
    aim_y = float(costs_bounds["y"]) - 2.0
    aim_px = int(round(aim_x - 0.5))
    aim_py = int(round(aim_y - 0.5))
    before = len(env.wire("/batch"))
    env.script_command(
        [
            {
                "done": False,
                "actions": [{"kind": "click", "x": aim_px / (mv_w - 1), "y": aim_py / (mv_h - 1)}],
                "note": "click the tab",
            },
            {"done": True, "actions": [], "note": "tab selected"},
        ]
    )
    snap_call = await env.call(
        {
            "op": "command",
            "command": "Click the Costs · Helix tab in the tab bar",
            "app_id": APP_TABS,
            "max_steps": 4,
        }
    )
    expect(not snap_call.is_error, f"snap command failed: {snap_call.summary()}")
    expect(
        snap_call.details.get("stop_reason") == "done",
        f"snap command stopped with {snap_call.details.get('stop_reason')!r}",
    )
    snap_steps = snap_call.details.get("steps") or []
    expect(
        [row.get("outcome") for row in snap_steps if isinstance(row, Mapping)] == ["ok", "done"],
        f"unexpected snap command steps: {snap_steps!r}",
    )
    snap_row = snap_steps[0]
    snap_clicks = _new_batch_clicks(before)
    expect(len(snap_clicks) == 1, f"expected exactly one host click, saw {snap_clicks!r}")
    snapped_x, snapped_y = _landed_point(snap_clicks[0])
    centre_x = float(costs_bounds["x"]) + float(costs_bounds["width"]) / 2.0
    centre_y = float(costs_bounds["y"]) + float(costs_bounds["height"]) / 2.0
    expect(
        abs(snapped_x - centre_x) <= 1.0 and abs(snapped_y - centre_y) <= 1.0,
        f"snapped click landed at ({snapped_x}, {snapped_y}), not ({centre_x}, {centre_y})",
    )
    snap_record = (snap_row.get("clicks") or [{}])[0]
    expect(snap_record.get("source") == "ax_snap", f"vision point was not snapped: {snap_record!r}")
    expect(
        snap_record.get("planned_frame_point") == [aim_px, aim_py],
        f"receipt lost the planned point: {snap_record!r}",
    )
    expect(
        (snap_record.get("element") or {}).get("name") == "Costs · Helix",
        f"receipt lost the snapped element: {snap_record!r}",
    )
    after_snap = await env.call({"op": "observe", "mode": "ax", "app_id": APP_TABS})
    expect(
        _active_tab(after_snap) == "Costs · Helix",
        f"Costs tab is not active: {_active_tab(after_snap)!r}",
    )
    return ScenarioOutcome(
        notes=(
            f"115x41 tab hit twice: ref click landed ({landed_x:g},{landed_y:g}) "
            f"in the Minerva tab; near-edge point ({aim_px},{aim_py}) snapped to the Costs "
            f"centre ({snapped_x:g},{snapped_y:g})"
        )
    )


#: One background-model round trip, in seconds — the measured median for the
#: evidence session (b78fd6119b59, 22:46:08-22:49:44Z, v0.133.2): 23 assistant
#: tool-call rounds = 25 tool calls (20 ``computer``, 2 ``computer_hud``,
#: 2 ``browser``, 1 ``web_search``) over a ~200 s span (201.0 s between the
#: first and last ``computer`` call completions, usage.at_ms). For the 20
#: ``computer`` calls, the tool-result row → next assistant row gap is n=20,
#: total 173.7 s, median 8.86 s, min 4.64 s, max 13.62 s (transcript row
#: timestamps); tool execution is 20 calls, 28.8 s from the assistant
#: ``usage.at_ms`` to the tool row (median 0.65 s). Used ONLY for the round-trip
#: portion the scenario reports — the scenario itself measures tool calls
#: (round trips) and its own tool wall time, and NEVER measures System-1 vision
#: plan time (a scripted, instant fake here).
ON_SCREEN_ROUND_TRIP_MEDIAN_S = 8.86


async def _multi_step_goal_round_trips(env: ScenarioEnv) -> ScenarioOutcome:
    """A 7-action OpenTable-like flow: one ``command`` hand-off vs observe/act steps.

    The on-screen loop pays one background-model round trip per ``computer`` tool
    call; the measured median gap is 8.86 s for the 20 ``computer`` calls of the
    evidence session. The ``command`` op hands the whole goal to the fast vision
    planner, which lands several actions inside ONE call. This runs BOTH shapes on
    the same fake companion and counts the tool calls (round trips).

    What it reports honestly: the ROUND-TRIP reduction (14 → 1) and the tool wall
    time it measured. The projected numbers are ``tool calls × round trip + tool
    wall`` ONLY: the command path's System-1 vision plan rounds are an instant
    scripted fake here, so its real wall time is the round trip PLUS that plan
    time (the dominant cost of the command path) — never read the projection as
    total wall time.
    """
    flow: tuple[dict[str, Any], ...] = (
        {"kind": "click", "fx": 0.40, "fy": 0.08},
        {"kind": "type", "text": "Hwaro"},
        {"kind": "key", "keys": ["enter"]},
        {"kind": "click", "fx": 0.30, "fy": 0.60},
        {"kind": "click", "fx": 0.62, "fy": 0.52},
        {"kind": "click", "fx": 0.70, "fy": 0.74},
        {"kind": "key", "keys": ["enter"]},
    )
    expected_kinds = [step["kind"] for step in flow]

    # The stepped path (what the on-screen loop did before): observe + act per
    # action, one background-model round trip per tool call.
    stepped = env.fresh("goal-stepped")
    stepped_calls = 0
    stepped_started = time.perf_counter()
    for step in flow:
        shot = await stepped.call(
            {"op": "observe", "mode": "window_screenshot", "app_id": APP_NOTES}
        )
        stepped_calls += 1
        expect(not shot.is_error, f"stepped observe failed: {shot.summary()}")
        frame = shot.details.get("frame") or {}
        geometry = (frame.get("geometry") or {}).get("model_visible") or {}
        width = float(geometry.get("width") or 800)
        height = float(geometry.get("height") or 500)
        action: dict[str, Any] = {
            "kind": step["kind"],
            "observation_id": shot.details.get("observation_id"),
        }
        if step["kind"] == "click":
            # Only the pointer action family takes a frame binding.
            action["frame_id"] = frame.get("frame_id")
            action["x"] = int(round(width * float(step["fx"])))
            action["y"] = int(round(height * float(step["fy"])))
        elif step["kind"] == "type":
            action["text"] = step["text"]
        elif step["kind"] == "key":
            action["keys"] = list(step["keys"])
        acted = await stepped.call(
            {"op": "act", "app_id": APP_NOTES, "action": action, "settle": "none"}
        )
        stepped_calls += 1
        expect(not acted.is_error, f"stepped {step['kind']} failed: {acted.summary()}")
    stepped_ms = (time.perf_counter() - stepped_started) * 1000.0

    # The command path (the on-screen default): the whole goal in ONE tool call.
    command_env = env.fresh("goal-command")
    command_env.script_command(
        [
            {
                "done": False,
                "actions": [
                    {"kind": "click", "x": 0.40, "y": 0.08},
                    {"kind": "type", "text": "Hwaro"},
                    {"kind": "key", "keys": ["enter"]},
                ],
                "note": "search OpenTable for the restaurant",
            },
            {
                "done": False,
                "actions": [
                    {"kind": "click", "x": 0.30, "y": 0.60},
                    {"kind": "click", "x": 0.62, "y": 0.52},
                ],
                "note": "open the first result and pick the 7pm slot",
            },
            {
                "done": False,
                "actions": [
                    {"kind": "click", "x": 0.70, "y": 0.74},
                    {"kind": "key", "keys": ["enter"]},
                ],
                "note": "confirm the reservation",
            },
            {"done": True, "actions": [], "note": "reservation confirmed"},
        ]
    )
    wire_before = len(command_env.wire("/batch"))
    command_started = time.perf_counter()
    call = await command_env.call(
        {
            "op": "command",
            "command": (
                "In OpenTable, search Hwaro for 2 guests at 7pm, open the first "
                "result, pick the 7pm slot and confirm"
            ),
            "app_id": APP_NOTES,
            "max_steps": 8,
        }
    )
    command_ms = (time.perf_counter() - command_started) * 1000.0
    expect(not call.is_error, f"command call failed: {call.summary()}")
    expect(
        call.details.get("stop_reason") == "done",
        f"command stop_reason={call.details.get('stop_reason')!r}",
    )
    # The fake companion's wire log spans the whole run: slice this call's batches.
    batches = command_env.wire("/batch")[wire_before:]
    executed = [
        action.get("kind")
        for batch in batches
        for action in (batch.get("actions") or [])
        if isinstance(action, Mapping)
    ]
    expect(
        executed == expected_kinds,
        f"one command call did not run the {len(flow)}-action flow: {executed!r}",
    )
    command_plan_rounds = len(
        [row for row in (call.details.get("steps") or []) if isinstance(row, Mapping)]
    )
    command_calls = 1
    # One call covers 7 actions: at least a 3x round-trip cut against the
    # observe+act-per-action shape (14 tool calls).
    expect(
        command_calls * 3 <= stepped_calls,
        f"command cut only {stepped_calls}/{command_calls} round trips",
    )
    round_trip_stepped_s = round(
        stepped_calls * ON_SCREEN_ROUND_TRIP_MEDIAN_S + stepped_ms / 1000.0, 2
    )
    round_trip_command_s = round(
        command_calls * ON_SCREEN_ROUND_TRIP_MEDIAN_S + command_ms / 1000.0, 2
    )
    return ScenarioOutcome(
        notes=(
            f"{len(expected_kinds)} actions: stepped={stepped_calls} round trips vs "
            f"command={command_calls} call ({round(stepped_calls / command_calls, 1)}x fewer); "
            f"round-trip time ~{round_trip_stepped_s}s vs ~{round_trip_command_s}s "
            f"(command excludes {command_plan_rounds} System-1 vision plan rounds)"
        ),
        metrics={
            "actions": len(expected_kinds),
            "stepped_tool_calls": stepped_calls,
            "command_tool_calls": command_calls,
            "command_plan_rounds": command_plan_rounds,
            "round_trip_reduction": round(stepped_calls / command_calls, 1),
            "stepped_wall_ms": round(stepped_ms, 1),
            "command_wall_ms": round(command_ms, 1),
            "projected_round_trip_stepped_s": round_trip_stepped_s,
            "projected_round_trip_command_s": round_trip_command_s,
        },
    )


async def _screen_question_reflex(env: ScenarioEnv) -> ScenarioOutcome:
    scripted = {
        "intent_class": "instant_answer",
        "action_kind": "hud_answer",
        "confidence": 0.92,
        "needs_system2": False,
        "hud_step": "Answering",
        "hud_text": "Notes is frontmost with one untitled document open.",
        "speak": True,
    }
    out = await env.reflex("What's on my screen?", scripted=scripted)
    expect(out.error is None, f"reflex call failed: {out.error}")
    expect(out.decision is not None, "reflex model returned no parsable decision")
    decision = out.decision or {}
    expect(
        decision.get("intent_class") == "instant_answer",
        f"expected an instant_answer decision, got {decision.get('intent_class')!r}",
    )
    expect(
        decision.get("hud_text") == scripted["hud_text"],
        f"reflex answer text drifted: {decision.get('hud_text')!r}",
    )
    return ScenarioOutcome(
        notes="fast-tier reflex answered the screen question",
        metrics={"transcript_to_first_feedback_ms": round(out.elapsed_ms, 3)},
    )


async def _background_handoff(env: ScenarioEnv) -> ScenarioOutcome:
    start = await env.call(
        {
            "op": "worker_start",
            "goal": "Rename the open document to Bench Notes and save it",
            "app_id": APP_NOTES,
            "max_steps": 4,
        }
    )
    expect(not start.is_error, f"worker_start failed: {start.summary()}")
    worker_id = start.details.get("worker_id") or start.details.get("id")
    expect(bool(worker_id), "worker_start returned no worker_id")
    # wait_status returns on the first step progress, so poll until the worker
    # reaches a terminal state (bounded).
    status: ToolCallOutcome | None = None
    state = ""
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        status = await env.call(
            {"op": "worker_status", "worker_id": worker_id, "wait_s": 1.0, "tail": 20}
        )
        expect(not status.is_error, f"worker_status failed: {status.summary()}")
        state = str(status.details.get("state") or "")
        if state in ("completed", "failed", "cancelled", "interrupted"):
            break
    expect(
        state == "completed",
        f"background worker ended in state {state!r}: "
        f"{status.text[:200] if status is not None else ''}",
    )
    stop = await env.call({"op": "worker_stop", "worker_id": worker_id})
    expect(not stop.is_error, f"worker_stop failed: {stop.summary()}")
    return ScenarioOutcome(notes="worker_start -> completed -> stopped")


async def _voice_turn_ingress(env: ScenarioEnv) -> ScenarioOutcome:
    turn = await env.voice_turn("what is on my screen")
    expect(turn.accepted, f"voice ingress refused the turn: {turn.error or turn.text[:200]}")
    expect(
        turn.admission.get("status") == "admitted",
        f"utterance was not admitted: {dict(turn.admission)!r}",
    )
    metrics: dict[str, Any] = {}
    if turn.transcript_to_first_feedback_ms is not None:
        metrics["transcript_to_first_feedback_ms"] = round(turn.transcript_to_first_feedback_ms, 3)
    if turn.speech_end_to_transcript_ms is not None:
        metrics["speech_end_to_transcript_ms"] = round(turn.speech_end_to_transcript_ms, 3)
    return ScenarioOutcome(
        notes="real /v1/desktop/voice ingress admitted the dictated turn", metrics=metrics
    )


async def _lease_contention(env: ScenarioEnv) -> ScenarioOutcome:
    """Background leases coexist; conflicting acquires are refused, never preempted.

    Native ``LeaseInfo.conflicts(with:)``: background (per-app/per-window) leases
    coexist across distinct apps/windows, while any non-background (``input`` /
    ``stream``) lease conflicts with everything.  A conflicting acquire fails
    with retryable 409 ``desktop_busy`` + ``details.expires_in_s``; nothing is
    preempted, so release/expiry and retry is the path.
    """
    other = env.sibling("bench-contention-b")
    lease_a = await env.call(
        {
            "op": "lease_acquire",
            "lease_mode": "background",
            "app_id": APP_NOTES,
            "window_id": "w1",
        }
    )
    expect(not lease_a.is_error, f"session A background lease failed: {lease_a.summary()}")
    lease_b = await other.call(
        {
            "op": "lease_acquire",
            "lease_mode": "background",
            "app_id": APP_MAIL,
            "window_id": "w2",
        }
    )
    expect(not lease_b.is_error, f"session B background lease failed: {lease_b.summary()}")
    held_a = str(lease_a.details.get("lease_id") or "")
    held_b = str(lease_b.details.get("lease_id") or "")
    expect(bool(held_a) and bool(held_b), "background leases returned no lease_id")

    # A desktop (device) lease conflicts with everything: refused, not preempted.
    desktop_holder = env.sibling("bench-contention-desktop")
    desktop = await desktop_holder.call(
        {
            "op": "lease_acquire",
            "lease_mode": "input",
            "app_id": APP_NOTES,
            "cursor_scope": "desktop",
        }
    )
    expect(
        desktop.is_error and desktop.code == "desktop_busy",
        f"desktop acquire was not refused desktop_busy: {desktop.summary()}",
    )
    refusal_details = desktop.details.get("details")
    expires_in = (
        refusal_details.get("expires_in_s") if isinstance(refusal_details, Mapping) else None
    )
    expect(
        isinstance(expires_in, (int, float))
        and not isinstance(expires_in, bool)
        and 0 < float(expires_in) <= 300,
        f"desktop_busy refusal lacked a bounded expires_in_s: {desktop.details!r}",
    )

    # No preemption: both background leases stay valid and renewable.
    renewed_a = await env.call({"op": "lease_update", "lease_action": "renew", "lease_id": held_a})
    expect(
        not renewed_a.is_error,
        f"session A's lease did not survive the refusal: {renewed_a.summary()}",
    )
    renewed_b = await other.call(
        {"op": "lease_update", "lease_action": "renew", "lease_id": held_b}
    )
    expect(
        not renewed_b.is_error,
        f"session B's lease did not survive the refusal: {renewed_b.summary()}",
    )
    status_a = await env.call({"op": "status"})
    expect(not status_a.is_error, f"status failed: {status_a.summary()}")
    active_a = status_a.details.get("active_lease") or {}
    expect(
        isinstance(active_a, Mapping) and active_a.get("lease_id") == held_a,
        f"session A's lease is no longer its active lease: {active_a!r}",
    )

    # A second claim on the same app/window is refused too (same app conflicts).
    duplicate = await desktop_holder.call(
        {
            "op": "lease_acquire",
            "lease_mode": "background",
            "app_id": APP_NOTES,
            "window_id": "w1",
        }
    )
    expect(
        duplicate.is_error and duplicate.code == "desktop_busy",
        f"second claim on the same app/window was not refused: {duplicate.summary()}",
    )

    # Release frees the desktop: waiting/retrying after release (or expiry) works.
    release_a = await env.call({"op": "lease_release", "lease_id": held_a})
    expect(not release_a.is_error, f"session A lease release failed: {release_a.summary()}")
    release_b = await other.call({"op": "lease_release", "lease_id": held_b})
    expect(not release_b.is_error, f"session B lease release failed: {release_b.summary()}")
    desktop_ok = await desktop_holder.call(
        {
            "op": "lease_acquire",
            "lease_mode": "input",
            "app_id": APP_NOTES,
            "cursor_scope": "desktop",
        }
    )
    expect(not desktop_ok.is_error, f"desktop acquire after release failed: {desktop_ok.summary()}")
    desktop_id = str(desktop_ok.details.get("lease_id") or "")
    expect(bool(desktop_id), "desktop lease returned no lease_id")
    status = await desktop_holder.call({"op": "status"})
    expect(not status.is_error, f"status failed: {status.summary()}")
    active = status.details.get("active_lease") or {}
    expect(
        isinstance(active, Mapping) and active.get("lease_id") == desktop_id,
        f"desktop lease is not the active lease: {active!r}",
    )
    release_desktop = await desktop_holder.call({"op": "lease_release", "lease_id": desktop_id})
    expect(
        not release_desktop.is_error,
        f"desktop lease release failed: {release_desktop.summary()}",
    )
    return ScenarioOutcome(
        notes=(
            "two background leases coexisted; desktop and same-app claims were "
            "refused desktop_busy with expires_in_s; desktop acquired after release"
        )
    )


async def _human_interference(env: ScenarioEnv) -> ScenarioOutcome:
    session = env.sibling("bench-human-interference")
    obs = await session.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not obs.is_error, f"ax observe failed: {obs.summary()}")
    env.inject_user_input()
    interrupted = await session.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {"kind": "type", "text": "during interference"},
            "settle": "none",
        }
    )
    expect(
        interrupted.is_error and interrupted.code == "user_interrupted",
        f"physical input did not pause the session: {interrupted.summary()}",
    )
    paused = await session.call({"op": "lease_acquire", "lease_mode": "input", "app_id": APP_NOTES})
    expect(
        paused.is_error and paused.code == "user_interrupted",
        f"paused session did not wait for a fresh instruction: {paused.summary()}",
    )
    # A fresh user instruction is a new session controller (the paused one stays paused).
    fresh = env.sibling("bench-human-interference-resume")
    resumed_obs = await fresh.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not resumed_obs.is_error, f"observe after interference failed: {resumed_obs.summary()}")
    resumed = await fresh.call(
        {
            "op": "act",
            "app_id": APP_NOTES,
            "action": {"kind": "type", "text": "after the quiet period"},
            "settle": "none",
        }
    )
    expect(
        not resumed.is_error, f"session did not resume after the quiet period: {resumed.summary()}"
    )
    return ScenarioOutcome(
        notes="physical input paused the session; a fresh instruction resumed work"
    )


async def _edge_sheet_window(env: ScenarioEnv) -> ScenarioOutcome:
    obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_SHEET})
    expect(not obs.is_error, f"observe on the sheet app failed: {obs.summary()}")
    roles = _node_roles(obs.details)
    expect(
        any(role == "AXSheet" for role in roles),
        f"sheet window not surfaced in the AX tree (roles={sorted(roles)})",
    )
    return ScenarioOutcome(notes="sheet window observed with its AXSheet node")


async def _edge_covered_window(env: ScenarioEnv) -> ScenarioOutcome:
    act = await env.call(
        {
            "op": "act",
            "app_id": "com.example.Covered",
            "action": {"kind": "click", "x": 10, "y": 10},
            "settle": "none",
        }
    )
    expect(act.is_error, "act on a covered window unexpectedly succeeded")
    blob = f"{act.text} {json.dumps(act.details, default=str)}".lower()
    expect("occlud" in blob, f"covered-window refusal did not name the occluder: {act.summary()}")
    return ScenarioOutcome(
        notes="covered window refused with the occluding window named",
        metrics={"error_code": act.code},
    )


async def _edge_hung_app(env: ScenarioEnv) -> ScenarioOutcome:
    act = await env.call(
        {
            "op": "act",
            "app_id": "com.example.Hung",
            "action": {"kind": "click", "x": 10, "y": 10},
            "settle": "none",
        }
    )
    expect(act.is_error, "act on a hung app unexpectedly succeeded")
    expect(
        act.code == "timeout",
        f"hung app did not surface as a timeout: {act.summary()}",
    )
    return ScenarioOutcome(notes="hung app surfaced as a timeout", metrics={"error_code": act.code})


async def _edge_missing_permission(env: ScenarioEnv) -> ScenarioOutcome:
    env.set_permissions(
        {
            "accessibility": "denied",
            "screen_recording": "granted",
            "microphone": "granted",
            "input": "granted",
        }
    )
    try:
        status = await env.call({"op": "status"})
        expect(not status.is_error, f"status failed: {status.summary()}")
        blob = json.dumps(status.details, default=str)
        expect("denied" in blob, "status did not report the denied permission")
        obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
        expect(
            obs.is_error and obs.code == "permission_denied",
            f"observe under a denied permission was not refused: {obs.summary()}",
        )
        guide = await env.call({"op": "permissions_guide", "permission": "accessibility"})
        expect(not guide.is_error, f"permissions_guide failed: {guide.summary()}")
    finally:
        env.set_permissions(None)
    return ScenarioOutcome(notes="missing accessibility permission refused with a guide handoff")


async def _provider_failover(env: ScenarioEnv) -> ScenarioOutcome:
    out = await env.failover_both_loops()
    expect(out.error is None, f"failover run failed: {out.error}")
    expect(out.primary_attempts >= 1, "the primary provider was never tried")
    expect(out.reflex_decision is not None, "the reflex loop got no decision after failover")
    expect(
        out.reflex_served_by == out.secondary_label,
        f"reflex loop served by {out.reflex_served_by!r}, expected the secondary",
    )
    expect(
        out.background_served_by == out.secondary_label,
        f"background loop served by {out.background_served_by!r}, expected the secondary",
    )
    expect(bool(out.background_text.strip()), "the background loop returned no text")
    return ScenarioOutcome(
        notes="primary answered 429/quota; secondary served both loops",
        metrics={
            "primary_attempts": out.primary_attempts,
            "secondary_attempts": out.secondary_attempts,
            "reflex_served_by": out.reflex_served_by,
            "background_served_by": out.background_served_by,
            "route_after": out.route_after,
        },
    )


async def _pointer_resolves_element(env: ScenarioEnv) -> ScenarioOutcome:
    obs = await env.call({"op": "observe", "mode": "ax", "app_id": APP_NOTES})
    expect(not obs.is_error, f"observe failed: {obs.summary()}")
    pointer = obs.details.get("user_pointer")
    expect(
        isinstance(pointer, Mapping) and bool(pointer),
        "observe result carries no user_pointer",
    )
    element = pointer.get("element") if isinstance(pointer, Mapping) else None
    expect(bool(element), f"user_pointer carries no resolved element: {pointer!r}")
    return ScenarioOutcome(notes="user_pointer resolved to the element under the pointer")


async def _pointer_trail_in_reflex_context(env: ScenarioEnv) -> ScenarioOutcome:
    out = await env.reflex("switch this one", scripted=None)
    expect(out.error is None, f"reflex call failed: {out.error}")
    prompt = out.prompt_text.lower()
    expect(
        "trail" in prompt or "waypoint" in prompt,
        "reflex context does not carry the pointer trail",
    )
    return ScenarioOutcome(notes="reflex prompt carries the pointer trail window")


async def _pointer_history_on_demand(env: ScenarioEnv) -> ScenarioOutcome:
    obs = await env.call(
        {"op": "observe", "mode": "ax", "app_id": APP_NOTES, "pointer_history_s": 10}
    )
    expect(not obs.is_error, f"observe with pointer_history_s failed: {obs.summary()}")
    expect(
        "pointer_trail" in json.dumps(obs.details, default=str),
        "observe(pointer_history_s) returned no pointer trail",
    )
    return ScenarioOutcome(notes="on-demand pointer history returned with the observation")


# -- live-host scenarios (need a real host: scripts/bench_computer_live.py) --

#: Per-stage latency budgets in milliseconds for ``latency_budget``.  A budget is
#: a ceiling a regression would cross, not a target: set at roughly 3x the live
#: p50 measured on a quiet M-series Mac in the run recorded in
#: ``~/.local-operator/bench/receipts`` (speech->transcript 0.26-1.26 s,
#: transcript->feedback ~0.5 s, action ~0.23 s), floored so a cold cache or a
#: slow CI runner does not fail on noise.
LATENCY_BUDGET_MS: Mapping[str, float] = {
    STAGE_SPEECH_END_TO_TRANSCRIPT: 4000.0,
    STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK: 2000.0,
    STAGE_AX_OBSERVE: 4000.0,
    STAGE_ACTION: 4000.0,
}


def _audio_clip(result: ArrangeResult) -> AudioClip:
    """Build the :class:`AudioClip` a ``speech_clip`` arrangement produced."""
    expect(result.ok, f"speech clip arrangement failed: {result.error or result.details!r}")
    raw = result.details.get("clip")
    if not isinstance(raw, Mapping):
        raise ScenarioFailed(f"speech clip arrangement carried no clip: {result.details!r}")
    return AudioClip(
        text=str(raw.get("text") or ""),
        path=str(raw.get("path") or ""),
        sha256=str(raw.get("sha256") or ""),
        duration_ms=float(raw.get("duration_ms") or 0.0),
        mime=str(raw.get("mime") or "audio/wav"),
    )


def _norm_transcript(text: str) -> str:
    """Casefold and collapse punctuation/whitespace for transcript comparison."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.casefold().replace("\u2019", "'")).split())


async def _audio_voice_turn_admitted(env: ScenarioEnv) -> ScenarioOutcome:
    """A synthesized utterance crosses the audio door and is heard, then admitted."""
    said = "bench live check, one two three"
    clip = _audio_clip(await env.arrange({"kind": "speech_clip", "text": said}))
    expect(clip.sha256 and clip.duration_ms > 0, f"synthesized clip is not real audio: {clip!r}")
    turn = await env.voice_audio_turn(clip)
    expect(turn.accepted, f"audio door refused the clip: {turn.error or turn.text[:200]}")
    expect(
        turn.admission.get("status") == "admitted",
        f"utterance was not admitted: {dict(turn.admission)!r}",
    )
    expect(turn.transcript is not None, "audio door returned no transcript at all")
    expect(
        _norm_transcript(turn.transcript or "") == _norm_transcript(clip.text),
        f"transcript {turn.transcript!r} does not match the synthesized {clip.text!r}",
    )
    speech_ms = turn.speech_end_to_transcript_ms
    if speech_ms is None:
        raise ScenarioFailed(
            "audio door must report speech_end_to_transcript_ms (the text door never does)"
        )
    expect(
        turn.audio_sha256 == clip.sha256,
        "STT saw different bytes than the synthesized clip: "
        f"{turn.audio_sha256!r} != {clip.sha256!r}",
    )
    metrics: dict[str, Any] = {
        "clip_duration_ms": round(clip.duration_ms, 3),
        "speech_end_to_transcript_ms": round(float(speech_ms), 3),
        "transcript_matches": True,
    }
    if turn.transcript_to_first_feedback_ms is not None:
        metrics["transcript_to_first_feedback_ms"] = round(
            float(turn.transcript_to_first_feedback_ms), 3
        )
    return ScenarioOutcome(
        notes="synthesized speech -> audio door -> real STT -> admitted", metrics=metrics
    )


async def _audio_voice_command_reaches_app(env: ScenarioEnv) -> ScenarioOutcome:
    """A spoken command drives the scripted model, the computer step, and lands in TextEdit."""
    # Capitalised first letter: macOS smart capitalisation in a real editor
    # rewrites a lowercase sentence start, and the marker must be exact.
    sentence = "Bench live voice typing check 4217"
    doc = await env.arrange({"kind": "textedit_document", "name": "bench-live-voice.txt"})
    expect(doc.ok, f"textedit document arrangement failed: {doc.error or doc.details!r}")
    app_id = str(doc.details.get("app_id") or "")
    path = str(doc.details.get("path") or "")
    expect(app_id and path, f"document arrangement named no app/path: {doc.details!r}")
    clip = _audio_clip(
        await env.arrange({"kind": "speech_clip", "text": f"type into the document: {sentence}"})
    )
    env.script_command(
        [
            {
                "tool": "computer",
                "arguments": {
                    "op": "apps",
                    "operation": "focus",
                    "app_id": app_id,
                },
            },
            {
                "tool": "computer",
                "arguments": {
                    "op": "act",
                    "app_id": app_id,
                    "action": {"kind": "type", "text": sentence},
                    "settle": "none",
                },
            },
            {
                "tool": "computer",
                "arguments": {
                    "op": "act",
                    "app_id": app_id,
                    "action": {"kind": "key", "keys": ["meta", "s"]},
                    "settle": "none",
                },
            },
            {"text": "Typed it into the document."},
        ]
    )
    turn = await env.voice_audio_turn(clip)
    expect(turn.accepted, f"audio door refused the clip: {turn.error or turn.text[:200]}")
    expect(
        turn.transcript is not None
        and _norm_transcript(turn.transcript) == _norm_transcript(clip.text),
        f"transcript {turn.transcript!r} != synthesized {clip.text!r}",
    )
    # The turn runs asynchronously after admission: wait until the scripted model
    # has driven its computer steps and the file shows them.
    landed = await env.probe(
        "file.text",
        {
            "path": path,
            "contains": sentence,
            "timeout_s": 45.0,
        },
    )
    expect(
        landed.ok,
        f"the typed sentence never reached {path}: {landed.error or landed.details!r}",
    )
    return ScenarioOutcome(
        notes="spoken command -> scripted model -> computer step -> TextEdit document contains it",
        metrics={
            "transcript": turn.transcript,
            "file": path,
            "file_bytes": landed.details.get("bytes"),
        },
    )


async def _secure_event_input_refusal(env: ScenarioEnv) -> ScenarioOutcome:
    """Typing while Secure Event Input is on either borrows focus or refuses cleanly.

    The fix semantics: activation is never refused under SEI; a typing step
    either completes (the host borrows focus back) or returns an immediate
    structured error naming SEI, and in that case nothing partial is typed.
    """
    doc = await env.arrange({"kind": "textedit_document", "name": "bench-live-sei.txt"})
    expect(doc.ok, f"textedit document arrangement failed: {doc.error or doc.details!r}")
    app_id = str(doc.details.get("app_id") or "")
    path = str(doc.details.get("path") or "")
    await env.arrange({"kind": "focus", "app_id": app_id, "path": path})
    marker = "Bench secure input probe 9001"
    await env.inject("secure_event_input", {"on": True})
    try:
        act = await env.call(
            {
                "op": "act",
                "app_id": app_id,
                "action": {"kind": "type", "text": marker},
                "settle": "none",
            }
        )
    finally:
        await env.inject("secure_event_input", {"on": False})
    blob = f"{act.text} {json.dumps(act.details, default=str)}".lower()
    if not act.is_error:
        # The sibling scenario's save step: TextEdit holds typed text in memory
        # until it saves, so without the key the file probe could never pass.
        save = await env.call(
            {
                "op": "act",
                "app_id": app_id,
                "action": {"kind": "key", "keys": ["meta", "s"]},
                "settle": "none",
            }
        )
        expect(
            not save.is_error,
            f"saving the document after a borrowed-focus type failed: {save.summary()}",
        )
        landed = await env.probe("file.text", {"path": path, "contains": marker, "timeout_s": 15.0})
        expect(
            landed.ok,
            "typing reported success under Secure Event Input but the text never landed",
        )
        return ScenarioOutcome(
            notes="typing under Secure Event Input completed (focus borrowed; text landed)",
            metrics={"refused": False},
        )
    expect(
        "secure event input" in blob or "secure_event_input" in blob or "secureeventinput" in blob,
        f"refusal did not name Secure Event Input: {act.summary()}",
    )
    probe = await env.probe("file.text", {"path": path, "not_contains": marker, "timeout_s": 5.0})
    expect(
        probe.ok,
        f"a refused typing step still typed partially: {probe.error or probe.details!r}",
    )
    return ScenarioOutcome(
        notes=(
            "typing under Secure Event Input refused with an immediate "
            "SEI-naming error; nothing typed"
        ),
        metrics={"refused": True, "code": act.code},
    )


async def _latency_budget(env: ScenarioEnv) -> ScenarioOutcome:
    """The stage table against the declared per-stage budgets (p50 and max)."""
    clip = _audio_clip(await env.arrange({"kind": "speech_clip", "text": "bench latency probe"}))
    env.script_command([{"text": "Latency probe acknowledged."}])
    turn = await env.voice_audio_turn(clip)
    expect(turn.accepted, f"audio door refused the clip: {turn.error or turn.text[:200]}")
    stages = await env.probe("latency.stages", {})
    expect(stages.ok, f"stage meter read failed: {stages.error or stages.details!r}")
    table = stages.value if isinstance(stages.value, Mapping) else stages.details.get("stages")
    if not isinstance(table, Mapping):
        raise ScenarioFailed(f"stage table malformed: {stages.details!r}")
    over: list[str] = []
    measured: dict[str, Any] = {}
    for stage, budget in LATENCY_BUDGET_MS.items():
        row = table.get(stage) or {}
        n = int(row.get("n") or 0)
        measured[stage] = {
            "n": n,
            "p50_ms": row.get("p50_ms"),
            "max_ms": row.get("max_ms"),
            "budget_ms": budget,
        }
        if n and float(row.get("max_ms") or 0.0) > budget:
            over.append(f"{stage} max {row.get('max_ms')} ms > budget {budget} ms")
    expect(not over, "stage latency over budget: " + "; ".join(over))
    return ScenarioOutcome(
        notes="every measured stage sits inside its declared budget",
        metrics={"stages": measured, "budgets_ms": dict(LATENCY_BUDGET_MS)},
    )


def _node_roles(details: Mapping[str, Any]) -> set[str]:
    tree = details.get("tree")
    if not isinstance(tree, Mapping):
        return set()
    nodes = tree.get("nodes")
    if not isinstance(nodes, list):
        return set()
    return {str(n.get("role")) for n in nodes if isinstance(n, Mapping) and n.get("role")}


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="open_app_and_type",
        summary="apps -> ax observe -> type into the frontmost document",
        run=_open_app_and_type,
    ),
    Scenario(
        name="cross_app_sequence",
        summary="one desktop lease, two apps typed in sequence",
        run=_cross_app_sequence,
    ),
    Scenario(
        name="locate_and_click",
        summary="AX-ref press of a located control plus a framed coordinate click",
        run=_locate_and_click,
    ),
    Scenario(
        name="command_sequence",
        summary="one NL command call plans and runs >=2 sequential actions",
        run=_command_sequence,
    ),
    Scenario(
        name="command_small_target_click",
        summary="115x41 tab clicked by AX element ref and by edge point snapped to the tab centre",
        run=_command_small_target_click,
    ),
    Scenario(
        name="multi_step_goal_round_trips",
        summary=(
            "7-action goal: one command call (the on-screen default) vs observe+act per "
            "action — round trips and projected wall time"
        ),
        run=_multi_step_goal_round_trips,
    ),
    Scenario(
        name="screen_question_reflex",
        summary="screen question answered by the fast-tier reflex (fake model)",
        run=_screen_question_reflex,
    ),
    Scenario(
        name="background_handoff",
        summary="multi-step task handed to a background worker session",
        run=_background_handoff,
    ),
    Scenario(
        name="voice_turn_ingress",
        summary="voice turn admitted through the real /v1/desktop/voice ingress",
        run=_voice_turn_ingress,
        requires_any=(CAP_VOICE_INGRESS, CAP_REAL_HOST),
    ),
    Scenario(
        name="lease_contention",
        summary=(
            "background leases coexist; conflicting desktop/same-app claims are refused "
            "desktop_busy until released"
        ),
        run=_lease_contention,
    ),
    Scenario(
        name="human_interference",
        summary="physical input pauses the session and it resumes after the quiet period",
        run=_human_interference,
        requires_any=(CAP_HUMAN_INTERFERENCE, CAP_REAL_HOST),
    ),
    Scenario(
        name="edge_sheet_window",
        summary="sheet window is surfaced in the AX tree",
        run=_edge_sheet_window,
        requires_any=(CAP_SHEET_WINDOW, CAP_REAL_HOST),
    ),
    Scenario(
        name="edge_covered_window",
        summary="covered window refusal names the occluder",
        run=_edge_covered_window,
        requires_any=(CAP_COVERED_WINDOW, CAP_REAL_HOST),
    ),
    Scenario(
        name="edge_hung_app",
        summary="hung app surfaces as a bounded timeout",
        run=_edge_hung_app,
        requires_any=(CAP_HUNG_APP, CAP_REAL_HOST),
    ),
    Scenario(
        name="edge_missing_permission",
        summary="missing accessibility permission refused with the guide handoff",
        run=_edge_missing_permission,
        requires_any=(CAP_MISSING_PERMISSION, CAP_REAL_HOST),
    ),
    Scenario(
        name="provider_failover",
        summary="primary 429/quota: secondary serves the reflex and background loops",
        run=_provider_failover,
        requires_any=(CAP_PROVIDER_FAILOVER, CAP_REAL_HOST),
    ),
    Scenario(
        name="pointer_resolves_element",
        summary="user_pointer resolves to the element under the pointer",
        run=_pointer_resolves_element,
        smoke=False,
        requires_any=(CAP_USER_POINTER,),
    ),
    Scenario(
        name="pointer_trail_in_reflex_context",
        summary="reflex prompt carries the pointer trail window",
        run=_pointer_trail_in_reflex_context,
        smoke=False,
        requires_any=(CAP_USER_POINTER,),
    ),
    Scenario(
        name="pointer_history_on_demand",
        summary="observe(pointer_history_s) returns the pointer trail and crop",
        run=_pointer_history_on_demand,
        smoke=False,
        requires_any=(CAP_USER_POINTER,),
    ),
    Scenario(
        name="audio_voice_turn_admitted",
        summary="synthesized speech -> audio door -> real STT -> transcript matches, admitted",
        run=_audio_voice_turn_admitted,
        smoke=False,
        requires_any=(CAP_AUDIO_STT,),
    ),
    Scenario(
        name="audio_voice_command_reaches_app",
        summary="spoken command -> scripted model -> computer step -> TextEdit doc holds it",
        run=_audio_voice_command_reaches_app,
        smoke=False,
        requires_any=(CAP_AUDIO_STT, CAP_APP_FIXTURE, CAP_EVIDENCE, CAP_LIVE_COMPANION),
    ),
    Scenario(
        name="secure_event_input_refusal",
        summary="typing under Secure Event Input borrows focus or refuses naming SEI",
        run=_secure_event_input_refusal,
        smoke=False,
        requires_any=(CAP_SECURE_INPUT, CAP_APP_FIXTURE, CAP_EVIDENCE, CAP_LIVE_COMPANION),
    ),
    Scenario(
        name="latency_budget",
        summary="live stage table (p50/max) inside the declared per-stage budgets",
        run=_latency_budget,
        smoke=False,
        requires_any=(CAP_AUDIO_STT, CAP_EVIDENCE),
    ),
)

SCENARIOS_BY_NAME: dict[str, Scenario] = {sc.name: sc for sc in SCENARIOS}


def select_scenarios(*, smoke: bool = False, names: Sequence[str] | None = None) -> list[Scenario]:
    """Pick the scenarios to run: explicit ``names`` win, else the tier."""
    if names:
        missing = [name for name in names if name not in SCENARIOS_BY_NAME]
        if missing:
            raise KeyError(f"unknown scenario(s): {', '.join(missing)}")
        return [SCENARIOS_BY_NAME[name] for name in names]
    return [sc for sc in SCENARIOS if sc.smoke or not smoke]


async def run_scenarios(env: ScenarioEnv, scenarios: Sequence[Scenario]) -> list[ScenarioReceipt]:
    """Run ``scenarios`` against ``env`` and return one receipt row per scenario."""
    receipts: list[ScenarioReceipt] = []
    for sc in scenarios:
        missing = [cap for cap in sc.requires_any if cap not in env.capabilities]
        if sc.requires_any and len(missing) == len(sc.requires_any):
            receipts.append(
                ScenarioReceipt(
                    name=sc.name,
                    status="skipped",
                    summary=sc.summary,
                    smoke=sc.smoke,
                    steps=0,
                    elapsed_ms=0.0,
                    skip_reason="missing capability: " + ", ".join(missing),
                    requires_any=list(sc.requires_any),
                )
            )
            continue
        # Each scenario gets its own session (fresh controller + tool) on the
        # same machine so a lease or pause left by one never leaks into the next.
        scenario_env = env.fresh(sc.name)
        steps_before = scenario_env.steps
        started = time.perf_counter()
        try:
            outcome = await sc.run(scenario_env)
        except ScenarioFailed as exc:
            outcome = ScenarioOutcome(status="failed", notes=str(exc))
        except Exception as exc:  # noqa: BLE001 - a crashing scenario is a failed scenario
            outcome = ScenarioOutcome(status="failed", notes=f"{type(exc).__name__}: {exc}")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        receipts.append(
            ScenarioReceipt(
                name=sc.name,
                status=outcome.status,
                summary=sc.summary,
                smoke=sc.smoke,
                steps=scenario_env.steps - steps_before,
                elapsed_ms=round(elapsed_ms, 3),
                notes=outcome.notes,
                skip_reason=outcome.skip_reason,
                metrics=dict(outcome.metrics),
                requires_any=list(sc.requires_any),
            )
        )
    return receipts


# -- receipts ------------------------------------------------------------------

RECEIPT_SCHEMA = "computer_v2_bench/1"


def build_receipt(
    *,
    tier: str,
    driver: Mapping[str, Any],
    receipts: Sequence[ScenarioReceipt],
    stages: StageMeter,
    meter: ModelCallMeter,
    elapsed_ms: float,
) -> dict[str, Any]:
    """Assemble the JSON receipt for one benchmark run."""
    passed = [r for r in receipts if r.status == "passed"]
    failed = [r for r in receipts if r.status == "failed"]
    skipped = [r for r in receipts if r.status == "skipped"]
    return {
        "schema": RECEIPT_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tier": tier,
        "driver": dict(driver),
        "scenarios": [
            {
                "name": r.name,
                "status": r.status,
                "summary": r.summary,
                "smoke": r.smoke,
                "steps": r.steps,
                "elapsed_ms": r.elapsed_ms,
                "notes": r.notes,
                "skip_reason": r.skip_reason,
                "metrics": r.metrics,
                "requires_any": r.requires_any,
            }
            for r in receipts
        ],
        "totals": {
            "scenarios": len(receipts),
            "passed": len(passed),
            "failed": len(failed),
            "skipped": len(skipped),
            "steps": sum(r.steps for r in receipts),
            "elapsed_ms": round(elapsed_ms, 3),
        },
        "timings_ms": stages.summary(),
        "model_calls": meter.summary(),
    }


def render_markdown(receipt: Mapping[str, Any]) -> str:
    """Render a receipt as a compact Markdown summary table."""
    totals = receipt.get("totals") or {}
    lines = [
        "# Computer v2 benchmark receipt",
        "",
        f"- schema: `{receipt.get('schema')}`",
        f"- generated: {receipt.get('generated_at')}",
        f"- tier: {receipt.get('tier')}",
        f"- driver: {json.dumps(receipt.get('driver') or {}, sort_keys=True)}",
        f"- totals: {totals.get('passed', 0)} passed, {totals.get('failed', 0)} failed, "
        f"{totals.get('skipped', 0)} skipped, {totals.get('steps', 0)} steps, "
        f"{totals.get('elapsed_ms', 0)} ms",
        "",
        "| scenario | status | steps | elapsed ms | notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in receipt.get("scenarios") or []:
        note = row.get("notes") or row.get("skip_reason") or ""
        note = str(note).replace("|", "/").replace("\n", " ")[:140]
        lines.append(
            f"| {row.get('name')} | {row.get('status')} | {row.get('steps')} | "
            f"{row.get('elapsed_ms')} | {note} |"
        )
    timings = receipt.get("timings_ms") or {}
    lines += [
        "",
        "## Stage timings (ms)",
        "",
        "| stage | n | p50 | max |",
        "| --- | --- | --- | --- |",
    ]
    for stage, row in timings.items():
        if not row or not row.get("n"):
            lines.append(f"| {stage} | 0 | - | - |")
        else:
            lines.append(
                f"| {stage} | {row.get('n')} | {row.get('p50_ms')} | {row.get('max_ms')} |"
            )
    calls = receipt.get("model_calls") or {}
    lines += [
        "",
        "## Model calls",
        "",
        f"- cost basis: {calls.get('cost_basis')}",
        f"- total calls: {calls.get('calls', 0)}, cost: ${calls.get('cost_usd', 0.0)}",
        "",
        "| tier | calls | prompt tokens | completion tokens | cost usd |",
        "| --- | --- | --- | --- | --- |",
    ]
    for tier_name, row in sorted((calls.get("by_tier") or {}).items()):
        lines.append(
            f"| {tier_name} | {row.get('calls')} | {row.get('prompt_tokens')} | "
            f"{row.get('completion_tokens')} | {row.get('cost_usd')} |"
        )
    return "\n".join(lines) + "\n"


def compare_receipts(baseline: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    """Diff a new receipt against a stored baseline.

    A regression is a scenario that passed in the baseline and no longer passes
    (failed or skipped — a capability regression counts as much as a failure).
    """
    base_rows = {str(r.get("name")): r for r in baseline.get("scenarios") or []}
    cur_rows = {str(r.get("name")): r for r in current.get("scenarios") or []}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    new: list[dict[str, Any]] = []
    missing: list[str] = []
    for name, cur in cur_rows.items():
        base = base_rows.get(name)
        if base is None:
            new.append({"name": name, "current": cur.get("status")})
            continue
        was = base.get("status")
        now = cur.get("status")
        if was == "passed" and now != "passed":
            regressions.append(
                {
                    "name": name,
                    "baseline": was,
                    "current": now,
                    "detail": cur.get("skip_reason") or cur.get("notes") or "",
                }
            )
        elif was != "passed" and now == "passed":
            improvements.append({"name": name, "baseline": was, "current": now})
    for name in base_rows:
        if name not in cur_rows:
            missing.append(name)
    return {
        "ok": not regressions,
        "regressions": regressions,
        "improvements": improvements,
        "new": new,
        "missing": missing,
    }
