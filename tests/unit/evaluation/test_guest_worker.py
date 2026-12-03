"""Unit tests for ``local_operator.evaluation.guest_worker``."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Sequence

import pytest
from PIL import Image
from pydantic import ValidationError

from local_operator.evaluation.desktop_mcp import SERVER_NAME as DESKTOP_SERVER_NAME
from local_operator.evaluation.guest_worker import (
    GUEST_WORKER_NATIVE_TOOLS,
    GuestWorkerConfig,
    UsdSpendAdmission,
    build_kickoff_prompt,
    declare_desktop_mcp_server,
    guest_worker_tool_surface,
    load_config,
    run_guest_worker,
)
from local_operator.harness.request_admission import RequestAdmissionRefused
from local_operator.harness.types import (
    AgentEndEvent,
    ImageContent,
    Message,
    MessageEndEvent,
    TextContent,
    Usage,
)
from local_operator.harness.verifier import VerifierLimits, VerifierVerdict
from local_operator.harness.verifier_evidence import VerifierEvidence
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec
from local_operator.tools.registry import TOOL_BUILDERS


def _png_bytes(
    width: int = 1280, height: int = 720, color: tuple[int, int, int] = (15, 25, 35)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeSession:
    """In-memory stand-in for ``Session`` covering events, requests, admission, and verifier."""

    def __init__(
        self,
        *,
        on_prompt: Callable[["FakeSession", str, Sequence[ImageContent] | None], Any],
        on_verify: Callable[..., Any] | None = None,
    ) -> None:
        self._on_prompt = on_prompt
        self._on_verify = on_verify
        self._event_handlers: list[Callable[[Any], Any]] = []
        self._request_handlers: list[Callable[[RequestFinalObservation], Any]] = []
        self._admission: Callable[[str], Any] | None = None
        self.prompts: list[tuple[str, Sequence[ImageContent] | None]] = []
        self.verify_calls: list[dict[str, Any]] = []
        self.aborted_reason: str | None = None
        self.shutdown_called = False

    def subscribe(self, handler: Callable[[Any], Any]) -> Callable[[], None]:
        self._event_handlers.append(handler)
        return lambda: (
            self._event_handlers.remove(handler) if handler in self._event_handlers else None
        )

    def subscribe_requests(
        self, handler: Callable[[RequestFinalObservation], Any]
    ) -> Callable[[], None]:
        self._request_handlers.append(handler)
        return lambda: (
            self._request_handlers.remove(handler) if handler in self._request_handlers else None
        )

    def install_request_admission(self, policy: Callable[[str], Any]) -> Callable[[], None]:
        self._admission = policy

        def _uninstall() -> None:
            self._admission = None

        return _uninstall

    def emit_event(self, event: Any) -> None:
        for handler in list(self._event_handlers):
            handler(event)

    def emit_request(self, obs: RequestFinalObservation) -> None:
        cleanup = None
        if self._admission is not None:
            cleanup = self._admission(obs.request_id)
        for handler in list(self._request_handlers):
            handler(obs)
        if cleanup is not None:
            cleanup()

    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        self.prompts.append((text, images))
        result = self._on_prompt(self, text, images)
        if asyncio.iscoroutine(result):
            await result

    async def verify_completion(
        self,
        *,
        request: str,
        claim: str,
        observation: str | None = None,
        typed_evidence: VerifierEvidence | None = None,
        limits: VerifierLimits | None = None,
        **kwargs: Any,
    ) -> VerifierVerdict:
        self.verify_calls.append(
            {
                "request": request,
                "claim": claim,
                "observation": observation,
                "typed_evidence": typed_evidence,
                "limits": limits,
                **kwargs,
            }
        )
        assert self._on_verify is not None
        result = self._on_verify(
            request=request,
            claim=claim,
            observation=observation,
            typed_evidence=typed_evidence,
            limits=limits,
        )
        if asyncio.iscoroutine(result):
            return await result
        return result

    def abort(self, reason: str = "") -> None:
        self.aborted_reason = reason

    async def shutdown_owned_work(self, reason: str, *, timeout_s: float = 10.0) -> Any:
        del reason, timeout_s
        self.shutdown_called = True
        return None


def _base_config(tmp_path: Path, **overrides: Any) -> GuestWorkerConfig:
    data: dict[str, Any] = {
        "instruction": "Create a summary file in ~/Documents/report.txt",
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "reasoning_effort": "high",
        "cwd": str(tmp_path),
        "output_dir": str(tmp_path / "out"),
        "config_dir": str(tmp_path / "cfg"),
        "wall_s": 600.0,
        "verifier_rounds": 2,
        "verifier_max_commands": 15,
        "verifier_wall_s": 120.0,
    }
    data.update(overrides)
    return GuestWorkerConfig.model_validate(data)


class TestConfigAndSurface:
    def test_config_validation_and_json_loading(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "worker.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out"),
                    "config_dir": str(tmp_path / "cfg"),
                    "api_key_env": "OPENAI_API_KEY",
                    "max_usd": 2.5,
                    "verifier_rounds": 2,
                }
            ),
            encoding="utf-8",
        )
        loaded = load_config(cfg_file)
        assert loaded.provider == "openai"
        assert loaded.model == "gpt-5.4"
        assert loaded.max_usd == 2.5

        with pytest.raises(ValidationError):
            GuestWorkerConfig.model_validate(
                {
                    "instruction": "x",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": "/tmp/o",
                    "config_dir": "/tmp/c",
                    "unknown_field": 1,
                }
            )

        with pytest.raises(ValidationError):
            _base_config(tmp_path, api_key_env="123-BAD-ENV")

        with pytest.raises(ValidationError):
            _base_config(tmp_path, verifier_rounds=3)

        with pytest.raises(ValidationError):
            _base_config(tmp_path, max_usd=0.0)

    def test_native_tool_names_exist_in_registry_and_exclude_host_tools(self) -> None:
        for tool_name in GUEST_WORKER_NATIVE_TOOLS:
            assert tool_name in TOOL_BUILDERS, f"{tool_name!r} missing from TOOL_BUILDERS"

        surface_no_ask = set(guest_worker_tool_surface(ask_enabled=False))
        surface_with_ask = set(guest_worker_tool_surface(ask_enabled=True))
        assert "mcp__desktop_actions" in surface_no_ask
        assert "mcp__desktop_inspect_region" in surface_no_ask
        assert "mcp__desktop_ui_tree" in surface_no_ask
        assert "mcp__desktop_start_service" in surface_no_ask
        assert "mcp__desktop_ask_user" not in surface_no_ask
        assert "mcp__desktop_ask_user" in surface_with_ask

        excluded = {
            "web_search",
            "web_fetch",
            "browser",
            "bridge",
            "network",
            "sessions",
            "send",
            "wake",
            "monitor",
            "notify",
            "ask",
            "ask_withdraw",
        }
        assert not (surface_with_ask & excluded)

    def test_mcp_json_declaration_preserves_existing_servers_and_gates_ask_dir(
        self, tmp_path: Path
    ) -> None:
        cfg_dir = tmp_path / "cfg"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "mcp.json").write_text(
            json.dumps({"mcpServers": {"other": {"type": "stdio", "command": "true"}}}),
            encoding="utf-8",
        )

        cfg = _base_config(
            tmp_path,
            config_dir=str(cfg_dir),
            screenshot_url="http://127.0.0.1:5000/screenshot",
            a11y_url="http://127.0.0.1:5000/accessibility",
            ask_dir=str(tmp_path / "ask"),
            service_prefix="guest-svc",
            settle_s=0.25,
        )
        decl = declare_desktop_mcp_server(cfg)
        doc = json.loads(decl.config_path.read_text(encoding="utf-8"))
        assert "other" in doc["mcpServers"]
        entry = doc["mcpServers"][DESKTOP_SERVER_NAME]
        assert entry["preloadTools"] is True
        assert entry["ownTurnOnly"] is False
        assert "ask_user" in entry["enabledTools"]
        assert "--screenshot-url" in entry["args"]
        assert "--a11y-url" in entry["args"]
        assert "--ask-dir" in entry["args"]
        assert "mcp__desktop_ask_user" in decl.session_tool_names

        # Without ask_dir: ask_user omitted.
        cfg_no_ask = _base_config(tmp_path, config_dir=str(cfg_dir), ask_dir=None)
        decl_no_ask = declare_desktop_mcp_server(cfg_no_ask)
        entry_no_ask = json.loads(decl_no_ask.config_path.read_text(encoding="utf-8"))[
            "mcpServers"
        ][DESKTOP_SERVER_NAME]
        assert "ask_user" not in entry_no_ask["enabledTools"]
        assert "--ask-dir" not in entry_no_ask["args"]

    def test_kickoff_prompt_is_benchmark_agnostic(self, tmp_path: Path) -> None:
        cfg = _base_config(
            tmp_path,
            instruction="Sort rows in data.csv",
            current_date="2026-12-02",
            ask_dir=str(tmp_path / "ask"),
        )
        prompt = build_kickoff_prompt(cfg)
        assert "osworld" not in prompt.lower()
        assert "mcp__desktop_actions" in prompt
        assert "mcp__desktop_inspect_region" in prompt
        assert "mcp__desktop_ui_tree" in prompt
        assert "mcp__desktop_start_service" in prompt
        assert "mcp__desktop_ask_user" in prompt
        assert "Current date: 2026-12-02" in prompt
        assert "Sort rows in data.csv" in prompt


class TestGuestWorkerExecution:
    @pytest.mark.asyncio
    async def test_pass_on_round_1_telemetry_artifacts_and_secret_scrubbing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret_value = "sk-test-super-secret-canary-9876543210"
        monkeypatch.setenv("CUSTOM_INFERENCE_KEY", secret_value)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        # Pre-seed a fake verifier transcript containing the secret canary to verify scrubbing.
        v_dir = tmp_path / "verifier_src"
        v_dir.mkdir()
        (v_dir / "transcript.jsonl").write_text(
            json.dumps({"text": f"saw key {secret_value}"}) + "\n", encoding="utf-8"
        )

        captured_specs: list[tuple[SessionSpec, SessionRoots]] = []

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            # Verify the provider standard env var was bridged during the session!
            assert os.environ.get("ANTHROPIC_API_KEY") == secret_value
            assert images is not None and len(images) == 1
            msg = Message(
                role="assistant",
                content=[TextContent(text=f"Done! Debug token={secret_value}")],
                stop_reason="stop",
            )
            sess.emit_request(
                RequestFinalObservation(
                    request_id="req-1",
                    requested_provider="anthropic",
                    requested_model_id="claude-sonnet-4-6",
                    served_provider="anthropic",
                    served_model_id="claude-sonnet-4-6",
                    usage=Usage(
                        input_tokens=1000,
                        output_tokens=200,
                        cache_read_tokens=500,
                        cache_write_tokens=100,
                        reasoning_tokens=50,
                        usd_cost=0.0125,
                    ),
                    usage_reported=True,
                )
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        def on_verify(
            *,
            request: str,
            claim: str,
            observation: str | None,
            typed_evidence: VerifierEvidence | None,
            limits: VerifierLimits | None,
        ) -> VerifierVerdict:
            assert request == "Create a summary file in ~/Documents/report.txt"
            assert typed_evidence is not None
            assert typed_evidence.required_modalities == frozenset({"image"})
            assert len(typed_evidence.images) == 1
            assert limits is not None and limits.max_commands == 15
            return VerifierVerdict(
                status="PASS",
                findings=f"Verified file and screen ({secret_value})",
                ended_by="verdict",
                job_id="ver-job-1",
                requests=1,
                commands=2,
                wall_s=3.2,
                transcript_dir=str(v_dir),
            )

        fake = FakeSession(on_prompt=on_prompt, on_verify=on_verify)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            assert mode == "own"
            captured_specs.append((spec, roots))
            # Drop a sensitive file in config_dir to verify finally removes it.
            (roots.config_path / "credentials.env").write_text("SECRET=1\n", encoding="utf-8")
            yield fake

        cfg = _base_config(
            tmp_path,
            api_key_env="CUSTOM_INFERENCE_KEY",
            extra_system_note="Keep files tidy.",
            max_usd=1.0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(1920, 1080),
        )

        # Bridged env var restored & sensitive file removed in finally!
        assert "ANTHROPIC_API_KEY" not in os.environ
        assert not (Path(cfg.config_dir) / "credentials.env").exists()
        assert (Path(cfg.config_dir) / "system_prompt.md").read_text(encoding="utf-8").strip() == (
            "Keep files tidy."
        )

        spec, roots = captured_specs[0]
        assert spec.hosting == "anthropic"
        assert spec.model == "claude-sonnet-4-6"
        assert spec.birth_effort == "high"
        assert spec.approvals == ApprovalPolicy.auto()
        assert spec.tools == guest_worker_tool_surface(ask_enabled=False)
        assert roots.cwd_path == tmp_path.resolve()

        assert fake.shutdown_called is True
        assert len(fake.prompts) == 1
        assert len(fake.verify_calls) == 1

        assert outcome["status"] == "completed"
        assert outcome["requests"] == 1
        assert outcome["input_tokens"] == 1000
        assert outcome["output_tokens"] == 200
        assert outcome["cache_read_tokens"] == 500
        assert outcome["cache_write_tokens"] == 100
        assert outcome["reasoning_tokens"] == 50
        assert outcome["estimated_usd_cost"] == pytest.approx(0.0125)
        assert outcome["verifier_verdicts"][0]["status"] == "PASS"
        assert outcome["final_screen"] == "final_screen.png"
        assert (Path(cfg.output_dir) / "final_screen.png").is_file()

        # Secret canary must NEVER appear in outcome, events.jsonl.gz, or verifier transcript.
        outcome_raw = (Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8")
        assert secret_value not in outcome_raw
        assert secret_value not in json.dumps(outcome)

        with gzip.open(Path(cfg.output_dir) / "events.jsonl.gz", "rt", encoding="utf-8") as fh:
            events_raw = fh.read()
        assert events_raw.strip()
        assert secret_value not in events_raw

        copied_transcript = Path(cfg.output_dir) / "verifier" / "ver-job-1.jsonl"
        assert copied_transcript.is_file()
        assert secret_value not in copied_transcript.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_fail_then_challenge_then_pass_on_round_2(self, tmp_path: Path) -> None:
        verify_round = {"n": 0}

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            reply = "First attempt done." if len(sess.prompts) == 1 else "Fixed missing footer."
            msg = Message(role="assistant", content=[TextContent(text=reply)], stop_reason="stop")
            sess.emit_request(
                RequestFinalObservation(
                    request_id=f"req-{len(sess.prompts)}",
                    requested_provider="anthropic",
                    requested_model_id="claude-sonnet-4-6",
                    usage=Usage(input_tokens=500, output_tokens=100, usd_cost=0.005),
                    usage_reported=True,
                )
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        def on_verify(**kwargs: Any) -> VerifierVerdict:
            del kwargs
            verify_round["n"] += 1
            if verify_round["n"] == 1:
                return VerifierVerdict(
                    status="FAIL",
                    findings="UNMET: Footer line is missing from report.txt",
                    ended_by="verdict",
                    job_id="v1",
                )
            return VerifierVerdict(
                status="PASS",
                findings="Footer line verified present.",
                ended_by="verdict",
                job_id="v2",
            )

        fake = FakeSession(on_prompt=on_prompt, on_verify=on_verify)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, verifier_rounds=2)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(1280, 720),
        )

        assert outcome["status"] == "completed"
        assert len(fake.prompts) == 2
        # Second prompt must carry the structured verdict challenge naming the UNMET item.
        assert "Footer line is missing" in fake.prompts[1][0]
        assert "Unmet requirements to address" in fake.prompts[1][0]
        assert len(fake.verify_calls) == 2
        assert [v["status"] for v in outcome["verifier_verdicts"]] == ["FAIL", "PASS"]
        assert outcome["final_text"] == "Fixed missing footer."
        assert outcome["requests"] == 2

    @pytest.mark.asyncio
    async def test_wall_bound_aborts_turn_and_skips_verifier(self, tmp_path: Path) -> None:
        async def on_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            for _ in range(100):
                if sess.aborted_reason is not None:
                    msg = Message(
                        role="assistant",
                        content=[TextContent(text="partial")],
                        stop_reason="aborted",
                    )
                    sess.emit_event(AgentEndEvent(messages=[msg]))
                    return
                await asyncio.sleep(0.01)

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail("verifier must not run after wall timeout"),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, wall_s=0.08, verifier_rounds=2)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        assert fake.aborted_reason == "guest worker wall budget"
        assert outcome["status"] == "wall_timeout"
        assert outcome["terminal_reason"] == "wall-timeout"
        assert outcome["verifier_verdicts"] == []

    @pytest.mark.asyncio
    async def test_usd_spend_cap_refuses_further_requests(self, tmp_path: Path) -> None:
        admission = UsdSpendAdmission(0.01, model_label="anthropic/claude-sonnet-4-6")
        assert admission.allowance.resource == "provider_usd_micros"
        assert admission.cap_micros == 10_000

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            # First request spends $0.015 > cap $0.01.
            sess.emit_request(
                RequestFinalObservation(
                    request_id="r1",
                    usage=Usage(input_tokens=100, output_tokens=50, usd_cost=0.015),
                    usage_reported=True,
                )
            )
            # Second request must be refused by RequestAdmission!
            sess.emit_request(
                RequestFinalObservation(
                    request_id="r2",
                    usage=Usage(input_tokens=100, output_tokens=50, usd_cost=0.01),
                    usage_reported=True,
                )
            )

        fake = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, max_usd=0.01, verifier_rounds=2)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        assert outcome["status"] == "budget_cap"
        assert outcome["terminal_reason"] == "budget-cap"
        assert outcome["requests"] == 1
        assert outcome["verifier_verdicts"] == []

        # Direct unit check of UsdSpendAdmission refusal exception.
        finish = admission.admit("direct-1")
        admission.settle(
            RequestFinalObservation(
                request_id="direct-1",
                usage=Usage(input_tokens=10, output_tokens=10, usd_cost=0.01),
                usage_reported=True,
            )
        )
        finish()
        with pytest.raises(RequestAdmissionRefused, match="budget-cap"):
            admission.admit("direct-2")
