"""Live-ring additions to the bench scenario protocol (P0).

The live driver (``scripts/bench_computer_live.py``) implements the same
``ScenarioEnv`` protocol as the deterministic ring (``bench_computer_v2.py``).
These cells pin the protocol additions and the four P0 scenario definitions
against stub environments — the real host run is the driver's own receipt.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence, cast

import pytest

from local_operator.computer_use import bench_scenarios
from local_operator.computer_use.bench_scenarios import (
    CAP_APP_FIXTURE,
    CAP_AUDIO_STT,
    CAP_EVIDENCE,
    CAP_LIVE_COMPANION,
    CAP_SECURE_INPUT,
    LATENCY_BUDGET_MS,
    ArrangeResult,
    AudioClip,
    ProbeResult,
    ScenarioEnv,
    StageMeter,
    ToolCallOutcome,
    VoiceTurnOutcome,
    _norm_transcript,
    run_scenarios,
    select_scenarios,
)

V2_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "bench_computer_v2.py"
LIVE_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "bench_computer_live.py"

P0 = (
    "audio_voice_turn_admitted",
    "audio_voice_command_reaches_app",
    "secure_event_input_refusal",
    "latency_budget",
)


def _load(path: Path, name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class _StubEnv:
    """Minimal live-capable ScenarioEnv double: only what the scenarios read."""

    capabilities: frozenset[str] = frozenset(
        {CAP_AUDIO_STT, CAP_LIVE_COMPANION, CAP_APP_FIXTURE, CAP_EVIDENCE, CAP_SECURE_INPUT}
    )
    steps: int = 0
    transcript: str | None = None  # None = echo the synthesized clip text
    turn_accepted: bool = True
    admission: Mapping[str, Any] = field(default_factory=lambda: {"status": "admitted"})
    speech_ms: float | None = 264.0
    audio_sha: str = "sha-clip"
    staged_text: str = "bench live voice typing check 4217"
    landed: bool = True
    refused: bool = True
    refusal_text: str = (
        "computer error (secure_input_active): Input refused because macOS Secure "
        "Event Input is active (password or secure field focused)."
    )
    refusal_code: str = "secure_input_active"
    stages: dict[str, dict[str, float]] = field(default_factory=dict)
    injections: list[tuple[str, bool]] = field(default_factory=list)
    scripted: list[Mapping[str, Any]] = field(default_factory=list)
    calls: list[Mapping[str, Any]] = field(default_factory=list)

    @property
    def clip_sha(self) -> str:
        return self._clip_sha

    _clip_sha: str = "sha-clip"

    def fresh(self, label: str) -> "_StubEnv":
        del label
        return self

    async def arrange(self, fixture: Mapping[str, Any]) -> ArrangeResult:
        kind = fixture.get("kind")
        if kind == "speech_clip":
            self._clip_sha = f"sha:{fixture.get('text')}"
            return ArrangeResult(
                name="speech_clip",
                ok=True,
                details={
                    "clip": {
                        "text": fixture.get("text"),
                        "path": "/tmp/clip.wav",
                        "sha256": self._clip_sha,
                        "duration_ms": 1200.0,
                    }
                },
            )
        if kind == "textedit_document":
            return ArrangeResult(
                name="textedit_document",
                ok=True,
                details={"app_id": "com.apple.TextEdit", "path": "/tmp/doc.txt"},
            )
        if kind == "focus":
            return ArrangeResult(name="focus", ok=True, details={"app_id": fixture.get("app_id")})
        return ArrangeResult(name=str(kind), ok=False, error="unknown")

    async def voice_audio_turn(self, clip: AudioClip) -> VoiceTurnOutcome:
        if not self.turn_accepted:
            return VoiceTurnOutcome(
                accepted=False, status_code=409, text="", error="refused", expected_text=clip.text
            )
        heard = self.transcript if self.transcript is not None else clip.text
        return VoiceTurnOutcome(
            accepted=True,
            status_code=200,
            text=heard,
            admission=self.admission,
            speech_end_to_transcript_ms=self.speech_ms,
            transcript_to_first_feedback_ms=12.0,
            transcript=heard,
            audio_sha256=clip.sha256,
            expected_text=clip.text,
        )

    async def probe(self, name: str, spec: Mapping[str, Any]) -> ProbeResult:
        if name == "file.text":
            if "not_contains" in spec:
                return ProbeResult(
                    name=name,
                    ok=(not self.landed),
                    value=None,
                    error=None if not self.landed else "marker present",
                )
            return ProbeResult(
                name=name,
                ok=self.landed,
                value=self.landed,
                details={"bytes": 34 if self.landed else 0},
                error=None if self.landed else "missing",
            )
        if name == "latency.stages":
            return ProbeResult(name=name, ok=True, value=self.stages)
        return ProbeResult(name=name, ok=False, error="unknown probe")

    async def call(self, params: Mapping[str, Any], *, stage: str | None = None) -> ToolCallOutcome:
        del stage
        self.calls.append(params)
        if self.refused:
            return ToolCallOutcome(
                is_error=True,
                code=self.refusal_code,
                text=self.refusal_text,
                details={},
                elapsed_ms=1.0,
            )
        return ToolCallOutcome(is_error=False, code=None, text="ok", details={}, elapsed_ms=1.0)

    async def inject(self, fault: str, spec: Mapping[str, Any]) -> None:
        self.injections.append((fault, bool(spec.get("on"))))

    def script_command(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        self.scripted.extend(decisions)

    def inject_user_input(self) -> None:  # pragma: no cover - protocol filler
        return None

    def set_permissions(self, permissions: Mapping[str, str] | None) -> None:  # pragma: no cover
        del permissions

    def wire(self, path: str) -> Sequence[Mapping[str, Any]]:  # pragma: no cover
        del path
        return ()

    def host_facts(self) -> Mapping[str, Any]:
        return {"host": "stub"}


async def _run(name: str, env: _StubEnv) -> Any:
    scenario = select_scenarios(names=[name])[0]
    receipts = await run_scenarios(cast(ScenarioEnv, env), [scenario])
    return receipts[0]


def test_p0_scenarios_are_declared_live_only() -> None:
    smoke = {sc.name for sc in select_scenarios(smoke=True)}
    for name in P0:
        scenario = select_scenarios(names=[name])[0]
        assert name not in smoke, f"{name} must never run on the fake CI ring"
        assert scenario.requires_any, f"{name} must declare the capabilities it needs"
    assert set(select_scenarios(names=["audio_voice_turn_admitted"])[0].requires_any) == {
        CAP_AUDIO_STT
    }
    assert {CAP_AUDIO_STT, CAP_LIVE_COMPANION, CAP_APP_FIXTURE, CAP_EVIDENCE} <= set(
        select_scenarios(names=["audio_voice_command_reaches_app"])[0].requires_any
    )
    assert {CAP_SECURE_INPUT, CAP_EVIDENCE} <= set(
        select_scenarios(names=["secure_event_input_refusal"])[0].requires_any
    )
    assert set(LATENCY_BUDGET_MS) >= {
        bench_scenarios.STAGE_SPEECH_END_TO_TRANSCRIPT,
        bench_scenarios.STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK,
    }


def test_voice_outcome_carries_optional_audio_fields_without_faking_them() -> None:
    plain = VoiceTurnOutcome(accepted=True, status_code=200, text="hello")
    assert plain.transcript is None
    assert plain.audio_sha256 is None
    assert plain.expected_text is None
    assert plain.speech_end_to_transcript_ms is None


def test_transcript_normalisation_ignores_case_and_punctuation() -> None:
    assert _norm_transcript("Bench live check, one two three.") == _norm_transcript(
        "bench live check one two three"
    )
    assert _norm_transcript("a  b") != _norm_transcript("a b c")


@pytest.mark.asyncio
async def test_audio_turn_admitted_passes_on_matching_transcript() -> None:
    env = _StubEnv()
    receipt = await _run("audio_voice_turn_admitted", env)
    assert receipt.status == "passed", receipt.notes
    assert receipt.metrics["transcript_matches"] is True
    assert receipt.metrics["speech_end_to_transcript_ms"] == 264.0


@pytest.mark.asyncio
async def test_audio_turn_admitted_fails_when_the_transcript_disagrees() -> None:
    env = _StubEnv(transcript="something else entirely")
    receipt = await _run("audio_voice_turn_admitted", env)
    assert receipt.status == "failed"
    assert "does not match the synthesized" in receipt.notes


@pytest.mark.asyncio
async def test_audio_turn_admitted_requires_a_real_stt_timing() -> None:
    env = _StubEnv(speech_ms=None)
    receipt = await _run("audio_voice_turn_admitted", env)
    assert receipt.status == "failed"
    assert "speech_end_to_transcript_ms" in receipt.notes


@pytest.mark.asyncio
async def test_voice_command_reaches_app_scripts_and_waits_for_the_file() -> None:
    env = _StubEnv()
    receipt = await _run("audio_voice_command_reaches_app", env)
    assert receipt.status == "passed", receipt.notes
    tools = [d for d in env.scripted if d.get("tool") == "computer"]
    assert len(tools) >= 2
    assert any(d["arguments"].get("action", {}).get("kind") == "type" for d in tools)
    assert any(d["arguments"].get("action", {}).get("kind") == "key" for d in tools)


@pytest.mark.asyncio
async def test_voice_command_reaches_app_fails_when_the_document_stays_empty() -> None:
    env = _StubEnv(landed=False)
    receipt = await _run("audio_voice_command_reaches_app", env)
    assert receipt.status == "failed"
    assert "never reached" in receipt.notes


@pytest.mark.asyncio
async def test_sei_refusal_passes_naming_secure_event_input_and_nothing_typed() -> None:
    env = _StubEnv(landed=False)
    receipt = await _run("secure_event_input_refusal", env)
    assert receipt.status == "passed", receipt.notes
    assert receipt.metrics == {"refused": True, "code": "secure_input_active"}
    assert env.injections == [("secure_event_input", True), ("secure_event_input", False)]


@pytest.mark.asyncio
async def test_sei_refusal_fails_when_the_error_does_not_name_it() -> None:
    env = _StubEnv(
        refusal_text="computer error (denied): nope", refusal_code="denied", landed=False
    )
    receipt = await _run("secure_event_input_refusal", env)
    assert receipt.status == "failed"
    assert "did not name Secure Event Input" in receipt.notes


@pytest.mark.asyncio
async def test_sei_borrowed_focus_path_requires_the_text_to_have_landed() -> None:
    passed = await _run("secure_event_input_refusal", _StubEnv(refused=False, landed=True))
    assert passed.status == "passed"
    assert passed.metrics == {"refused": False}
    failed = await _run("secure_event_input_refusal", _StubEnv(refused=False, landed=False))
    assert failed.status == "failed"
    assert "never landed" in failed.notes


@pytest.mark.asyncio
async def test_latency_budget_fails_when_a_stage_is_over_budget() -> None:
    stages = {
        bench_scenarios.STAGE_SPEECH_END_TO_TRANSCRIPT: {"n": 1, "p50_ms": 10.0, "max_ms": 10.0},
        bench_scenarios.STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK: {
            "n": 1,
            "p50_ms": 10.0,
            "max_ms": LATENCY_BUDGET_MS[bench_scenarios.STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK] + 1,
        },
    }
    receipt = await _run("latency_budget", _StubEnv(stages=stages))
    assert receipt.status == "failed"
    assert "over budget" in receipt.notes


@pytest.mark.asyncio
async def test_latency_budget_passes_inside_the_budgets() -> None:
    stages = {stage: {"n": 1, "p50_ms": 10.0, "max_ms": 10.0} for stage in LATENCY_BUDGET_MS}
    receipt = await _run("latency_budget", _StubEnv(stages=stages))
    assert receipt.status == "passed", receipt.notes


def test_stage_meter_keeps_unknown_stage_names() -> None:
    meter = StageMeter()
    meter.record("live_custom_stage", 12.5)
    summary = meter.summary()
    assert summary["live_custom_stage"] == {"n": 1, "p50_ms": 12.5, "max_ms": 12.5}


@pytest.mark.asyncio
async def test_fake_driver_reports_the_live_scenarios_skipped_not_faked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _load(V2_SCRIPT, "bench_computer_v2_live_protocol_test")
    saved = {k: __import__("os").environ.get(k) for k in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR")}
    try:
        run = await bench.run_bench(
            scenarios=["audio_voice_turn_admitted", "latency_budget"],
            workdir=tmp_path / "home",
            receipts_dir=tmp_path / "receipts",
        )
    finally:
        import os

        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    for row in run.receipt["scenarios"]:
        assert row["status"] == "skipped"
        assert row["skip_reason"].startswith("missing capability: ")
        assert row["steps"] == 0


def test_live_driver_exposes_the_same_protocol_surface() -> None:
    live = _load(LIVE_SCRIPT, "bench_computer_live_protocol_test")
    env_cls = live.LiveBenchEnv
    for method in (
        "voice_audio_turn",
        "probe",
        "arrange",
        "inject",
        "host_facts",
        "call",
        "fresh",
        "sibling",
        "script_command",
    ):
        assert callable(getattr(env_cls, method)), method
    assert {"file.text", "file.exists", "file.sha", "ax.node_present", "ax.value"} <= set(
        live._PROBE_REGISTRY
    )
    assert live.P0_SCENARIOS == P0
    assert "com.apple.TextEdit" in live.FIXTURE_APP_IDS
