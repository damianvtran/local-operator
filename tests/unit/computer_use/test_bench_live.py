"""Live-ring additions to the bench scenario protocol (P0).

The live driver (``scripts/bench_computer_live.py``) implements the same
``ScenarioEnv`` protocol as the deterministic ring (``bench_computer_v2.py``).
These cells pin the protocol additions and the four P0 scenario definitions
against stub environments — the real host run is the driver's own receipt.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence, cast

import httpx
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
    ScenarioFailed,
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
    tmp_path: Path,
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


# -- live-driver isolation helpers -------------------------------------------


def _live_module() -> ModuleType:
    return _load(LIVE_SCRIPT, "bench_computer_live_isolation_test")


def _scratch_env(root: Path) -> Any:
    """Just enough of LiveBenchEnv for the path-confinement guards."""

    from types import SimpleNamespace

    return SimpleNamespace(_roots=SimpleNamespace(root=root))


@pytest.mark.asyncio
async def test_file_probes_refuse_paths_outside_the_scratch_root(tmp_path: Path) -> None:
    live = _live_module()
    root = tmp_path / "scratch"
    root.mkdir()
    outside = tmp_path / "operator-document.txt"
    outside.write_text("operator data", encoding="utf-8")
    inside = root / "doc.txt"
    inside.write_text("bench text", encoding="utf-8")
    env = _scratch_env(root)

    for probe in (live._probe_file_text, live._probe_file_exists, live._probe_file_sha):
        ok, value, details, error = await probe(env, {"path": str(outside), "contains": "operator"})
        assert ok is False
        assert value is None
        assert details == {}
        assert error is not None and "outside the scratch root" in error

    # A relative path is refused too (it would resolve against the process cwd).
    ok, _, _, error = await live._probe_file_text(env, {"path": "relative.txt"})
    assert ok is False and error is not None and "outside the scratch root" in error

    # Inside the scratch root the same probes read the file.
    ok, value, details, error = await live._probe_file_text(
        env, {"path": str(inside), "contains": "bench"}
    )
    assert ok is True and error is None and value == "bench text"
    assert details["bytes"] == len("bench text")
    assert (await live._probe_file_exists(env, {"path": str(inside)}))[0] is True
    assert (await live._probe_file_sha(env, {"path": str(inside)}))[0] is True


def test_assert_fixture_app_refuses_undeclared_apps() -> None:
    live = _live_module()
    env = live.LiveBenchEnv.__new__(live.LiveBenchEnv)
    # Declared fixture apps pass, whether named flat or inside a target map.
    env._assert_fixture_app({"app_id": "com.apple.TextEdit"})
    env._assert_fixture_app({"target": {"app_id": "com.apple.TextEdit"}})
    env._assert_fixture_app({"op": "status"})
    for bad in (
        {"app_id": "com.apple.Safari"},
        {"target": {"app_id": "com.tinyspeck.slackmacgap"}},
        {"app_id": "com.apple.TextEdit2"},
    ):
        with pytest.raises(ScenarioFailed, match="undeclared app fixture"):
            env._assert_fixture_app(bad)


def test_multipart_file_part_extracts_only_the_file_part() -> None:
    live = _live_module()
    boundary = b"----benchboundary"
    body = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="session_id"\r\n\r\nsess-1\r\n'
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="utt.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n"
        b"RIFF-audio-bytes\r\n"
        b"--" + boundary + b"--\r\n"
    )
    content_type = "multipart/form-data; boundary=" + boundary.decode()
    assert live._multipart_file_part(content_type, body) == b"RIFF-audio-bytes"
    # No boundary header, no file part, or a text-only form: nothing is invented.
    assert live._multipart_file_part("application/json", body) is None
    assert live._multipart_file_part(content_type, b"--" + boundary + b"--\r\n") is None
    text_only = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="text"\r\n\r\nhello\r\n'
        b"--" + boundary + b"--\r\n"
    )
    assert live._multipart_file_part(content_type, text_only) is None


def test_with_scratch_window_addresses_only_the_bench_window() -> None:
    live = _live_module()
    env = live.LiveBenchEnv.__new__(live.LiveBenchEnv)
    env._shared = {"scratch_windows": [{"app_id": "com.apple.TextEdit", "window_id": "w-42"}]}
    addressed = env._with_scratch_window({"op": "act", "app_id": "com.apple.TextEdit"})
    assert addressed["window_id"] == "w-42"
    # An explicit window_id wins; undeclared apps and other ops are untouched.
    assert (
        env._with_scratch_window({"op": "act", "app_id": "com.apple.TextEdit", "window_id": "w-7"})[
            "window_id"
        ]
        == "w-7"
    )
    assert "window_id" not in env._with_scratch_window({"op": "apps", "app_id": "com.apple.Safari"})
    assert "window_id" not in env._with_scratch_window({"op": "status"})


def test_scripted_stt_rung_refuses_audio_that_is_not_the_synthesized_clip() -> None:
    """The provider boundary answers the Radient STT rung only for the exact clip."""
    live = _live_module()
    provider = live.ScriptedProvider()
    port = provider.start()
    try:
        clip = b"RIFF-synthesized-clip-bytes"
        provider.expect_transcript("bench live check", hashlib.sha256(clip).hexdigest(), 1200.0)
        url = f"http://127.0.0.1:{port}/v1/tools/transcriptions"
        matched = httpx.post(
            url, files={"file": ("utt.wav", clip, "audio/wav")}, data={"model": "stt"}, timeout=10
        )
        assert matched.status_code == 200, matched.text
        assert matched.json()["result"]["text"] == "bench live check"
        assert provider.transcriptions[-1]["matched_synthesized_clip"] is True
        assert len(provider.transcription_times) == 1

        # Different bytes: NO transcript, a refusal instead (never the expected text).
        other = httpx.post(
            url,
            files={"file": ("utt.wav", b"RIFF-other-audio", "audio/wav")},
            data={"model": "stt"},
            timeout=10,
        )
        assert other.status_code == 422
        assert other.json()["result"] is None
        assert provider.transcriptions[-1]["matched_synthesized_clip"] is False
        assert len(provider.transcription_times) == 1
    finally:
        provider.stop()


def test_refused_preflight_writes_a_refusal_receipt_and_cleans_the_scratch_root(
    tmp_path: Path,
) -> None:
    """A refused run is evidence too, and leaks neither a receipt gap nor its root."""
    live = _live_module()
    quiet = live._HostQuiet(
        ok=False,
        reasons=["Secure Event Input is ON on the live host"],
        facts={"live_secure_input": True},
    )

    async def _refuse(_roots: Any) -> Any:
        return quiet

    original = getattr(live, "_host_preflight")
    saved = {key: os.environ.get(key) for key in ("HOME", "LOCAL_OPERATOR_CONFIG_DIR")}
    before = set(Path(tempfile.gettempdir()).glob("lop-bench-live-*"))
    setattr(live, "_host_preflight", _refuse)
    try:
        with pytest.raises(RuntimeError, match="host is not quiet"):
            asyncio.run(live.run_live_bench(receipts_dir=tmp_path / "receipts"))
    finally:
        setattr(live, "_host_preflight", original)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    receipt = json.loads((tmp_path / "receipts" / "live-latest.json").read_text(encoding="utf-8"))
    assert receipt["tier"] == "live-p0-refused"
    assert receipt["refused"] is True
    assert receipt["refusal_reasons"] == ["Secure Event Input is ON on the live host"]
    assert receipt["host"]["host_quiet"]["ok"] is False
    assert receipt["totals"]["scenarios"] == 0
    assert (tmp_path / "receipts" / "live-latest.md").exists()
    after = set(Path(tempfile.gettempdir()).glob("lop-bench-live-*"))
    assert after <= before, "the scratch root of a refused run must be removed"
