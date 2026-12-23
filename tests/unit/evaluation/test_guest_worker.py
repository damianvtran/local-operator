"""Unit tests for ``local_operator.evaluation.guest_worker``."""

from __future__ import annotations

import asyncio
import errno
import gzip
import io
import json
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Sequence

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from local_operator.atomic_files import unique_temp
from local_operator.evaluation.desktop_mcp import SERVER_NAME as DESKTOP_SERVER_NAME
from local_operator.evaluation.guest_worker import (
    _CONVERGENCE_STEER_PROMPT,
    CONVERGENCE_STEER_LEAD_S,
    GUEST_WORKER_NATIVE_TOOLS,
    MAX_ARTIFACT_ERROR_MESSAGE_CHARS,
    MAX_RECOVERABLE_ERROR_RETRIES,
    GuestWorkerConfig,
    UsdSpendAdmission,
    _is_context_recoverable_error,
    _is_permanent_error,
    _is_transient_upstream_error,
    _seed_config_dir,
    _write_events_gzip,
    _write_outcome_json,
    build_kickoff_prompt,
    build_local_verifier_inspector,
    build_parser,
    declare_desktop_mcp_server,
    guest_worker_tool_surface,
    load_config,
    main,
    run_guest_worker,
)
from local_operator.harness.request_admission import RequestAdmissionRefused
from local_operator.harness.types import (
    AgentEndEvent,
    CompactionEndEvent,
    ImageContent,
    Message,
    MessageEndEvent,
    TextContent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolResult,
    Usage,
)
from local_operator.harness.verifier import (
    NOT_DISPATCHED_DETAIL,
    VerifierLimits,
    VerifierVerdict,
    counted_host_tools,
)
from local_operator.harness.verifier_evidence import (
    VerifierEvidence,
    VerifierEvidenceItem,
    assess_completion,
)
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec
from local_operator.tools.registry import TOOL_BUILDERS
from local_operator.tools.shell_env import (
    MODE_ALLOWLIST,
    child_environment,
    load_policy,
    reset_policy_cache,
)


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
        self._scoped_budgets: list[Any] = []
        self.prompts: list[tuple[str, Sequence[ImageContent] | None]] = []
        self.steers: list[tuple[str, dict[str, Any]]] = []
        self.verify_calls: list[dict[str, Any]] = []
        self.aborted_reason: str | None = None
        self.shutdown_called = False
        self._wire_budget_override: int | None = None
        self._images_rejected: bool = False
        self._subagent_max_requests: int | None = None
        self.subagent_max_requests_calls: list[int | None] = []

    def set_subagent_max_requests(self, max_requests: int | None) -> None:
        self.subagent_max_requests_calls.append(max_requests)
        self._subagent_max_requests = max_requests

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

    def install_scoped_request_budget(self, budget: Any) -> Callable[[], None]:
        self._scoped_budgets.append(budget)

        def _uninstall() -> None:
            idx = next((i for i, item in enumerate(self._scoped_budgets) if item is budget), None)
            if idx is not None:
                self._scoped_budgets.pop(idx)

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
        host_tools: Sequence[Any] = (),
        limits: VerifierLimits | None = None,
        **kwargs: Any,
    ) -> VerifierVerdict:
        self.verify_calls.append(
            {
                "request": request,
                "claim": claim,
                "observation": observation,
                "typed_evidence": typed_evidence,
                "host_tools": list(host_tools),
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
            host_tools=host_tools,
            limits=limits,
        )
        if asyncio.iscoroutine(result):
            return await result
        return result

    def abort(self, reason: str = "") -> None:
        self.aborted_reason = reason

    def steer(
        self,
        text: str,
        images: Sequence[ImageContent] | None = None,
        **kwargs: Any,
    ) -> None:
        del images
        self.steers.append((text, dict(kwargs)))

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
        assert loaded.verifier_wall_s == 135.0
        assert loaded.verifier_max_commands == 5
        assert loaded.verifier_challenge_on_inconclusive is False
        assert loaded.verifier_reasoning_effort == "adaptive"
        assert loaded.verifier_rounds == 2
        assert loaded.warm_audit_rounds == 0
        # Explicit verifier_rounds > 0 without explicit completion_verification
        # disables core completion_verification to avoid double verification.
        assert loaded.completion_verification == "off"
        assert loaded.verifier_repair_max_requests == 18
        assert loaded.subagent_max_requests == 20
        assert loaded.compaction_threshold_tokens is None
        assert MAX_RECOVERABLE_ERROR_RETRIES == 4

        cfg_inc = tmp_path / "worker-with-inconclusive.json"
        cfg_inc.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out2"),
                    "config_dir": str(tmp_path / "cfg2"),
                    "verifier_challenge_on_inconclusive": True,
                }
            ),
            encoding="utf-8",
        )
        loaded_inc = load_config(cfg_inc)
        assert loaded_inc.verifier_rounds == 0
        assert loaded_inc.warm_audit_rounds == 0
        assert loaded_inc.completion_verification == "auto"
        assert loaded_inc.verifier_challenge_on_inconclusive is True

        with_threshold = _base_config(tmp_path, compaction_threshold_tokens=150_000)
        assert with_threshold.compaction_threshold_tokens == 150_000

        for bad_threshold in (0, -1, -50_000, True, False, 12.5):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, compaction_threshold_tokens=bad_threshold)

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
        assert GUEST_WORKER_NATIVE_TOOLS == (
            "read",
            "write",
            "edit",
            "glob",
            "grep",
            "bash",
            "eval",
        )
        assert "todo" not in GUEST_WORKER_NATIVE_TOOLS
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
            "task",
            "jobs",
            "wait",
            "agent",
            "hub",
            "team",
            "todo",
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
        assert "task, jobs, wait" not in prompt
        assert "todo" not in prompt.lower()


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
            host_tools: Sequence[Any] = (),
            limits: VerifierLimits | None,
        ) -> VerifierVerdict:
            assert request == "Create a summary file in ~/Documents/report.txt"
            assert typed_evidence is not None
            assert typed_evidence.required_modalities == frozenset()
            assert len(typed_evidence.images) == 1
            assert [tool.name for tool in host_tools] == ["inspect_target"]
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
        assert roots.allow_ambient is True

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
    async def test_verifier_inconclusive_challenge_toggle(self, tmp_path: Path) -> None:
        async def on_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del images
            reply = "Retried after challenge." if len(sess.prompts) > 1 else "Initial completion."
            msg = Message(role="assistant", content=[TextContent(text=reply)], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        # Case 1: Explicit verifier_challenge_on_inconclusive=True challenges on INCONCLUSIVE.
        inc_round = {"n": 0}

        def on_verify_inc_then_pass(**kwargs: Any) -> VerifierVerdict:
            del kwargs
            inc_round["n"] += 1
            if inc_round["n"] == 1:
                return VerifierVerdict(
                    status="INCONCLUSIVE",
                    findings="UNVERIFIED: External service is stopped.",
                    ended_by="verdict",
                    job_id="v-inc-1",
                )
            return VerifierVerdict(
                status="PASS",
                findings="All reachable checks verified.",
                ended_by="verdict",
                job_id="v-inc-2",
            )

        fake_inc_true = FakeSession(on_prompt=on_prompt, on_verify=on_verify_inc_then_pass)

        @asynccontextmanager
        async def opener_inc_true(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_inc_true

        cfg_inc_true = _base_config(
            tmp_path / "explicit_true",
            verifier_rounds=2,
            verifier_challenge_on_inconclusive=True,
        )
        assert cfg_inc_true.verifier_challenge_on_inconclusive is True
        outcome_inc_true = await run_guest_worker(
            cfg_inc_true,
            session_opener=opener_inc_true,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome_inc_true["status"] == "completed"
        assert len(fake_inc_true.prompts) == 2
        assert len(fake_inc_true.verify_calls) == 2
        assert [v["status"] for v in outcome_inc_true["verifier_verdicts"]] == [
            "INCONCLUSIVE",
            "PASS",
        ]

        # Case 2: Default (verifier_challenge_on_inconclusive=False) stops cleanly on
        # INCONCLUSIVE without issuing a challenge prompt or a redundant second round.
        fake_no_inc = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="INCONCLUSIVE",
                findings="UNVERIFIED: External service is stopped.",
                ended_by="verdict",
                job_id="v-no-inc-1",
            ),
        )

        @asynccontextmanager
        async def opener_no_inc(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_no_inc

        cfg_no_inc = _base_config(
            tmp_path / "default_false",
            verifier_rounds=2,
        )
        assert cfg_no_inc.verifier_challenge_on_inconclusive is False
        outcome_no_inc = await run_guest_worker(
            cfg_no_inc,
            session_opener=opener_no_inc,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome_no_inc["status"] == "completed"
        assert len(fake_no_inc.prompts) == 1
        assert len(fake_no_inc.verify_calls) == 1
        assert [v["status"] for v in outcome_no_inc["verifier_verdicts"]] == ["INCONCLUSIVE"]
        assert outcome_no_inc["final_text"] == "Initial completion."

        # Case 3: verifier_challenge_on_inconclusive=False STILL challenges on FAIL.
        fail_round = {"n": 0}

        def on_verify_fail_then_pass(**kwargs: Any) -> VerifierVerdict:
            del kwargs
            fail_round["n"] += 1
            if fail_round["n"] == 1:
                return VerifierVerdict(
                    status="FAIL",
                    findings="UNMET: Output file missing required header.",
                    ended_by="verdict",
                    job_id="v-fail-1",
                )
            return VerifierVerdict(
                status="PASS",
                findings="Required header verified present.",
                ended_by="verdict",
                job_id="v-fail-2",
            )

        fake_fail = FakeSession(on_prompt=on_prompt, on_verify=on_verify_fail_then_pass)

        @asynccontextmanager
        async def opener_fail(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_fail

        cfg_fail = _base_config(
            tmp_path / "disabled_fail",
            verifier_rounds=2,
            verifier_challenge_on_inconclusive=False,
        )
        outcome_fail = await run_guest_worker(
            cfg_fail,
            session_opener=opener_fail,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome_fail["status"] == "completed"
        assert len(fake_fail.prompts) == 2
        assert len(fake_fail.verify_calls) == 2
        assert [v["status"] for v in outcome_fail["verifier_verdicts"]] == ["FAIL", "PASS"]

    def test_cli_verifier_challenge_on_inconclusive_flag_and_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import local_operator.evaluation.guest_worker as gw_mod

        parser = build_parser()
        assert parser.parse_args(["--config", "c.json"]).verifier_challenge_on_inconclusive is None
        assert (
            parser.parse_args(
                ["--config", "c.json", "--no-verifier-challenge-on-inconclusive"]
            ).verifier_challenge_on_inconclusive
            is False
        )
        assert (
            parser.parse_args(
                ["--config", "c.json", "--verifier-challenge-on-inconclusive"]
            ).verifier_challenge_on_inconclusive
            is True
        )

        seen_configs: list[GuestWorkerConfig] = []

        async def fake_run(config: GuestWorkerConfig) -> dict[str, Any]:
            seen_configs.append(config)
            return {"status": "completed"}

        monkeypatch.setattr(gw_mod, "_run_with_sigterm", fake_run)

        cfg_default_path = tmp_path / "cfg_default.json"
        cfg_default_path.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out_default"),
                    "config_dir": str(tmp_path / "cfg_default"),
                }
            ),
            encoding="utf-8",
        )
        cfg_true_path = tmp_path / "cfg_true.json"
        cfg_true_path.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out_true"),
                    "config_dir": str(tmp_path / "cfg_true"),
                    "verifier_challenge_on_inconclusive": True,
                }
            ),
            encoding="utf-8",
        )

        # Default JSON (omitted -> False), CLI omitted -> False
        assert main(["--config", str(cfg_default_path)]) == 0
        # Default JSON (False), CLI --verifier-challenge-on-inconclusive -> overrides to True
        assert (
            main(["--config", str(cfg_default_path), "--verifier-challenge-on-inconclusive"]) == 0
        )
        # JSON explicit true, CLI omitted -> preserves True
        assert main(["--config", str(cfg_true_path)]) == 0
        # JSON explicit true, CLI --no-verifier-challenge-on-inconclusive -> overrides to False
        assert (
            main(["--config", str(cfg_true_path), "--no-verifier-challenge-on-inconclusive"]) == 0
        )

        assert [c.verifier_challenge_on_inconclusive for c in seen_configs] == [
            False,
            True,
            True,
            False,
        ]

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

    def test_mcp_declaration_forwards_desktop_env_and_never_api_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # B1: declare_desktop_mcp_server forwards desktop/runtime env vars only.
        monkeypatch.setenv("DISPLAY", ":99")
        monkeypatch.setenv("XAUTHORITY", "/home/user/.Xauthority")
        monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
        monkeypatch.setenv("LANG", "en_US.UTF-8")
        monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
        monkeypatch.setenv("PYTHONPATH", "/opt/lop-checkout")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-forward")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-never-forward")
        monkeypatch.setenv("CUSTOM_INFERENCE_KEY", "sk-custom-never-forward")

        cfg = _base_config(tmp_path, api_key_env="CUSTOM_INFERENCE_KEY")
        decl = declare_desktop_mcp_server(cfg, config_dir=Path(cfg.config_dir))
        parsed = json.loads(decl.config_path.read_text(encoding="utf-8"))
        env = parsed["mcpServers"][DESKTOP_SERVER_NAME]["env"]

        assert env == {
            "DISPLAY": ":99",
            "XAUTHORITY": "/home/user/.Xauthority",
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "x11",
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "PYTHONPATH": "/opt/lop-checkout",
        }
        for forbidden in ("ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "CUSTOM_INFERENCE_KEY"):
            assert forbidden not in env

    def test_seeded_config_enforces_shell_environment_allowlist_and_excludes_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # M1: seeded config.yml puts bash/eval in allowlist mode, keeping desktop
        # vars while stripping all provider API keys and config.api_key_env.
        monkeypatch.setenv("DISPLAY", ":99")
        monkeypatch.setenv("XAUTHORITY", "/home/user/.Xauthority")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-leak-guard")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-leak-guard")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-leak-guard")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-leak-guard")
        monkeypatch.setenv("CUSTOM_PROVIDER_KEY", "sk-custom-leak-guard")

        cfg = _base_config(tmp_path, api_key_env="CUSTOM_PROVIDER_KEY")
        cfg_dir = Path(cfg.config_dir)
        _seed_config_dir(cfg, cfg_dir)

        raw_cfg = yaml.safe_load((cfg_dir / "config.yml").read_text(encoding="utf-8"))
        shell_cfg = raw_cfg["values"]["shell_environment"]
        assert shell_cfg["mode"] == MODE_ALLOWLIST
        assert "DISPLAY" in shell_cfg["inherit"]
        assert "XAUTHORITY" in shell_cfg["inherit"]
        assert "CUSTOM_PROVIDER_KEY" in shell_cfg["exclude"]
        assert "ANTHROPIC_API_KEY" in shell_cfg["exclude"]

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
        reset_policy_cache()
        try:
            policy = load_policy()
            child = child_environment(policy, parent=dict(os.environ))
        finally:
            reset_policy_cache()

        assert child.get("DISPLAY") == ":99"
        assert child.get("XAUTHORITY") == "/home/user/.Xauthority"
        for secret_key in (
            "ANTHROPIC_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "CUSTOM_PROVIDER_KEY",
        ):
            assert secret_key not in child

    @pytest.mark.asyncio
    async def test_verifier_local_inspector_enforces_budget_and_passes_text_and_visual(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # B3: inspect_target works with counted_host_tools + VerifierEvidence so
        # text-only, visual-only, and mixed visual+text requirements all return PASS,
        # command budget is enforced, writes are refused without charging budget,
        # and provider credentials never leak into inspect commands.
        (tmp_path / "report.txt").write_text("Total sum: 42\n", encoding="utf-8")
        chart_path = tmp_path / "chart.png"
        chart_path.write_bytes(_png_bytes(640, 480, color=(40, 120, 200)))

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-inspector-secret")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-inspector-secret")

        screen_img = ImageContent(
            data=__import__("base64").b64encode(_png_bytes(640, 480)).decode("ascii"),
            mime_type="image/png",
        )
        typed_evidence = VerifierEvidence(
            items=(VerifierEvidenceItem("frame:final_screen", screen_img),),
            required_modalities=frozenset(),
        )
        inspector = build_local_verifier_inspector(
            cwd=tmp_path,
            excluded_env_names=frozenset({"ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"}),
            secrets=("sk-ant-inspector-secret", "sk-ds-inspector-secret"),
        )
        exhausted = {"hit": False}
        wrapped, count_fn = counted_host_tools(
            [inspector],
            limit=2,
            on_call=lambda _c: None,
            on_exhausted=lambda: exhausted.__setitem__("hit", True),
            on_result=typed_evidence.record_result,
        )
        tool = wrapped[0]
        ctx = ToolContext(cwd=str(tmp_path))

        # 1) Write attempt refused without charging the command budget.
        write_res = await tool.execute(
            "c0", {"command": "echo hacked > report.txt"}, None, None, ctx
        )
        assert write_res.is_error is True
        assert write_res.details and write_res.details.get(NOT_DISPATCHED_DETAIL) is True
        assert count_fn() == 0

        # 2) Read-only shell command stamps inspection-1 (text) and hides API keys.
        read_res = await tool.execute(
            "c1",
            {"command": "cat report.txt; printf 'KEY=%s' \"${ANTHROPIC_API_KEY:-CLEAN}\""},
            None,
            None,
            ctx,
        )
        assert read_res.is_error is False
        assert count_fn() == 1
        assert "inspection-1" in typed_evidence.registry
        assert typed_evidence.registry["inspection-1"].modality == "text"
        joined = "\n".join(getattr(b, "text", "") for b in read_res.content)
        assert "Total sum: 42" in joined
        assert "KEY=CLEAN" in joined
        assert "sk-ant-inspector-secret" not in joined

        # 3) Local image inspection stamps inspection-2 (image) via bound_screen_frame.
        img_res = await tool.execute("c2", {"image_path": "chart.png"}, None, None, ctx)
        assert img_res.is_error is False
        assert count_fn() == 2
        assert "inspection-2" in typed_evidence.registry
        assert typed_evidence.registry["inspection-2"].modality == "image"

        # 4) Third call hits max_commands=2 cap and is refused cleanly.
        cap_res = await tool.execute("c3", {"command": "ls"}, None, None, ctx)
        assert cap_res.is_error is True
        assert exhausted["hit"] is True

        # 5) Text-only assessment PASSes cleanly.
        text_only_json = json.dumps(
            {
                "requirements": [
                    {
                        "requirement": "report.txt records total 42",
                        "status": "MET",
                        "modality": "text",
                        "evidence_ids": ["inspection-1"],
                        "findings": "Observed 'Total sum: 42' in report.txt.",
                    }
                ]
            }
        )
        status_text, findings_text = assess_completion(text_only_json, typed_evidence)
        assert status_text == "PASS", findings_text

        # 6) Mixed visual + text assessment PASSes cleanly.
        mixed_json = json.dumps(
            {
                "requirements": [
                    {
                        "requirement": "Desktop displays app window",
                        "status": "MET",
                        "modality": "image",
                        "evidence_ids": ["frame:final_screen", "inspection-2"],
                        "findings": "Verified screen and generated chart.",
                    },
                    {
                        "requirement": "report.txt records total 42",
                        "status": "MET",
                        "modality": "text",
                        "evidence_ids": ["inspection-1"],
                        "findings": "Observed 'Total sum: 42' in report.txt.",
                    },
                ]
            }
        )
        status_mixed, findings_mixed = assess_completion(mixed_json, typed_evidence)
        assert status_mixed == "PASS", findings_mixed

        # 7) Mismatched modality (text claim citing only image ID) still fails closed!
        mismatch_json = json.dumps(
            {
                "requirements": [
                    {
                        "requirement": "report.txt records total 42",
                        "status": "MET",
                        "modality": "text",
                        "evidence_ids": ["frame:final_screen"],
                        "findings": "Claimed from screenshot only.",
                    }
                ]
            }
        )
        status_bad, findings_bad = assess_completion(mismatch_json, typed_evidence)
        assert status_bad == "INCONCLUSIVE"
        assert "cites no text evidence" in findings_bad

    @pytest.mark.asyncio
    async def test_cancellation_records_cancelled_status_and_cleans_up_even_on_io_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # M3 + m4: cancellation writes status="cancelled" (never "completed"),
        # explicit api_key_env overrides pre-existing ANTHROPIC_API_KEY and restores it,
        # and cleanup runs even if artifact persistence raises OSError.
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-preexisting-ambient")
        monkeypatch.setenv("OVERRIDE_KEY", "sk-override-secret-value")

        started = asyncio.Event()
        seen_env_during_prompt: dict[str, str | None] = {}

        async def on_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            seen_env_during_prompt["ANTHROPIC_API_KEY"] = os.environ.get("ANTHROPIC_API_KEY")
            started.set()
            await asyncio.sleep(30.0)

        fake = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path,
            api_key_env="OVERRIDE_KEY",
            allow_ambient=False,
            verifier_rounds=0,
        )
        cfg_dir = Path(cfg.config_dir)
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "credentials.env").write_text("SECRET=1\n", encoding="utf-8")

        task = asyncio.create_task(
            run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )
        )
        await started.wait()
        assert seen_env_during_prompt["ANTHROPIC_API_KEY"] == "sk-override-secret-value"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Outcome persisted as cancelled, never completed!
        persisted = json.loads((Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["terminal_reason"] == "CancelledError"
        # Sensitive file removed and pre-existing ANTHROPIC_API_KEY restored!
        assert not (cfg_dir / "credentials.env").exists()
        assert os.environ.get("ANTHROPIC_API_KEY") == "sk-preexisting-ambient"

        # Cleanup still runs even when _write_outcome_json raises OSError!
        (cfg_dir / "auth.json").write_text('{"token":"x"}\n', encoding="utf-8")

        def ok_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="done")], stop_reason="stop")
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake2 = FakeSession(on_prompt=ok_prompt)

        @asynccontextmanager
        async def opener2(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake2

        with pytest.raises(OSError, match="disk full"):
            monkeypatch.setattr(
                "local_operator.evaluation.guest_worker._write_outcome_json",
                lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
            )
            await run_guest_worker(
                cfg,
                session_opener=opener2,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )
        assert not (cfg_dir / "auth.json").exists()
        assert os.environ.get("ANTHROPIC_API_KEY") == "sk-preexisting-ambient"

    @pytest.mark.asyncio
    async def test_archive_aware_verifier_transcript_copy_and_config_validators(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # B4: compressed verifier transcript (transcript.jsonl.gz) is read via
        # compression.iter_lines and scrubbed into output_dir/verifier/<job_id>.jsonl.
        secret_value = "sk-ant-archive-canary-987654"
        monkeypatch.setenv("ARCHIVE_SECRET_KEY", secret_value)

        verifier_dir = tmp_path / "ver-compressed-session"
        verifier_dir.mkdir()
        with gzip.open(verifier_dir / "transcript.jsonl.gz", "wt", encoding="utf-8") as gz:
            gz.write(json.dumps({"role": "assistant", "text": f"saw {secret_value}"}) + "\n")

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="Done")], stop_reason="stop")
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS",
                findings="ok",
                ended_by="verdict",
                job_id="ver-gz-1",
                transcript_dir=str(verifier_dir),
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, api_key_env="ARCHIVE_SECRET_KEY", verifier_rounds=1)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        copied = Path(cfg.output_dir) / "verifier" / "ver-gz-1.jsonl"
        assert copied.is_file()
        content = copied.read_text(encoding="utf-8")
        assert "saw " in content
        assert secret_value not in content
        assert outcome["verifier_transcripts"] == {"ver-gz-1": "verifier/ver-gz-1.jsonl"}

        # m2 + m3: service_prefix and endpoint URL scheme validation on config.
        with pytest.raises(ValidationError):
            _base_config(tmp_path, service_prefix="--bad-prefix")
        with pytest.raises(ValidationError):
            _base_config(tmp_path, screenshot_url="file:///etc/passwd")
        with pytest.raises(ValidationError):
            _base_config(tmp_path, a11y_url="ftp://127.0.0.1/a11y")

    @pytest.mark.asyncio
    async def test_sigterm_handler_cancels_guest_worker_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # M3: _run_with_sigterm translates POSIX SIGTERM into task cancellation
        # so finally writes status="cancelled" and runs cleanup.
        import signal

        from local_operator.evaluation.guest_worker import _run_with_sigterm

        started = asyncio.Event()

        async def blocking_worker(cfg: GuestWorkerConfig) -> dict[str, Any]:
            del cfg
            started.set()
            await asyncio.sleep(30.0)
            return {"status": "completed"}

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.run_guest_worker", blocking_worker
        )
        cfg = _base_config(tmp_path, verifier_rounds=0)

        task = asyncio.create_task(_run_with_sigterm(cfg))
        await started.wait()
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(asyncio.CancelledError):
            await task

    def test_usd_spend_admission_ignores_aborted_and_zero_token_requests(self) -> None:
        admission = UsdSpendAdmission(1.0, model_label="unknown-provider/unknown-model-xyz")

        # 1) Unsettled finish() (cancelled verifier subagent / aborted stream) must NOT poison cost.
        finish_aborted = admission.admit("aborted-1")
        finish_aborted()
        assert "aborted-1" not in admission.pending
        assert admission.stop is None

        # 2) Settled with usage=None must NOT poison cost.
        finish_none = admission.admit("none-usage-1")
        admission.settle(RequestFinalObservation(request_id="none-usage-1", usage=None))
        finish_none()
        assert "none-usage-1" not in admission.pending

        # 3) Settled with zero-token usage on an unpriced model must NOT poison cost.
        finish_zero = admission.admit("zero-tokens-1")
        admission.settle(
            RequestFinalObservation(
                request_id="zero-tokens-1",
                usage=Usage(
                    input_tokens=0,
                    output_tokens=0,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                ),
            )
        )
        finish_zero()
        assert "zero-tokens-1" not in admission.pending

        # Subsequent request is still admitted cleanly.
        finish_billed = admission.admit("billed-known-1")
        admission.settle(
            RequestFinalObservation(
                request_id="billed-known-1",
                usage=Usage(input_tokens=100, output_tokens=50, usd_cost=0.25),
                usage_reported=True,
            )
        )
        finish_billed()

        # 4) Positive-token settled response with unknown price STILL refuses as cost-unreported.
        finish_unpriced = admission.admit("unpriced-positive-1")
        admission.settle(
            RequestFinalObservation(
                request_id="unpriced-positive-1",
                requested_provider="unknown-provider",
                requested_model_id="unknown-model-xyz",
                usage=Usage(input_tokens=500, output_tokens=100),
                usage_reported=True,
            )
        )
        finish_unpriced()
        with pytest.raises(RequestAdmissionRefused, match="cost-unreported"):
            admission.admit("after-unpriced")
        assert admission.stop is not None
        assert admission.stop.reason == "cost-unreported"

    def test_seeded_config_exclude_only_lists_defined_credential_vars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from local_operator.tools.shell_env import provider_credential_names

        for cred in provider_credential_names():
            monkeypatch.delenv(cred, raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-defined-only")
        monkeypatch.delenv("UNSET_CUSTOM_API_KEY", raising=False)

        cfg = _base_config(
            tmp_path,
            provider="openrouter",
            model="anthropic/claude-sonnet-4-6",
            api_key_env="UNSET_CUSTOM_API_KEY",
        )
        cfg_dir = Path(cfg.config_dir)
        _seed_config_dir(cfg, cfg_dir)

        raw_cfg = yaml.safe_load((cfg_dir / "config.yml").read_text(encoding="utf-8"))
        shell_cfg = raw_cfg["values"]["shell_environment"]
        assert shell_cfg["mode"] == MODE_ALLOWLIST
        assert "OPENROUTER_API_KEY" in shell_cfg["exclude"]
        assert "UNSET_CUSTOM_API_KEY" not in shell_cfg["exclude"]
        # Every listed exclude variable must currently exist in os.environ.
        assert all(name in os.environ for name in shell_cfg["exclude"])

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
        reset_policy_cache()
        try:
            with caplog.at_level("WARNING", logger="local_operator.tools.shell_env"):
                policy = load_policy()
                child = child_environment(policy)
        finally:
            reset_policy_cache()

        assert "OPENROUTER_API_KEY" not in child
        assert not [
            rec for rec in caplog.records if "shell_environment.exclude names" in rec.getMessage()
        ]

    @pytest.mark.asyncio
    async def test_recoverable_context_and_wire_budget_error_retries_and_completes(
        self, tmp_path: Path
    ) -> None:
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            attempt = len(sess.prompts)
            if attempt == 1:
                assert images is not None and len(images) == 1
                # Simulate Session._recover_if_request_too_large tightening wire budget.
                sess._wire_budget_override = 12_000_000
                sess.emit_event(
                    AgentEndEvent(
                        messages=[],
                        error=(
                            "invalid request (HTTP 404): No endpoints found. Every candidate "
                            "endpoint was removed during routing: Filter by Image Support "
                            "removed 1 endpoint; Filter by Context Length removed all"
                        ),
                    )
                )
                return
            assert images is None
            assert "automatically trimmed" in text
            msg = Message(
                role="assistant",
                content=[TextContent(text="Recovered and finished!")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS", findings="ok", ended_by="verdict", job_id="v1"
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, verifier_rounds=1, recoverable_retry_backoff_s=0.0)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert outcome["final_text"] == "Recovered and finished!"
        assert len(fake.prompts) == 2
        assert len(fake.verify_calls) == 1

    @pytest.mark.asyncio
    async def test_recoverable_error_retries_capped_and_non_recoverable_does_not_retry(
        self, tmp_path: Path
    ) -> None:
        # 1) Repeated recoverable compactions are strictly capped at MAX_RECOVERABLE_ERROR_RETRIES.
        def always_compacting_error(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            sess.emit_event(AgentEndEvent(messages=[], error="invalid request (HTTP 413): too big"))
            sess.emit_event(CompactionEndEvent(reason="context-window", success=True))

        fake_capped = FakeSession(
            on_prompt=always_compacting_error,
            on_verify=lambda **_: pytest.fail("verifier must not run on failed episode"),
        )

        @asynccontextmanager
        async def opener_capped(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_capped

        cfg_capped = _base_config(
            tmp_path / "capped", verifier_rounds=1, recoverable_retry_backoff_s=0.0
        )
        outcome_capped = await run_guest_worker(
            cfg_capped,
            session_opener=opener_capped,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome_capped["status"] == "failed"
        assert len(fake_capped.prompts) == 1 + MAX_RECOVERABLE_ERROR_RETRIES

        # 2) Non-recoverable error (no compaction/wire/image/transient) does NOT retry.
        def non_recoverable(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            sess.emit_event(
                AgentEndEvent(messages=[], error="authentication failed (HTTP 401): bad key")
            )
            sess.emit_event(CompactionEndEvent(reason="context-window", success=False))

        fake_no_retry = FakeSession(
            on_prompt=non_recoverable,
            on_verify=lambda **_: pytest.fail("verifier must not run on non-recoverable failure"),
        )

        @asynccontextmanager
        async def opener_no_retry(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_no_retry

        cfg_no_retry = _base_config(
            tmp_path / "noretry", verifier_rounds=1, recoverable_retry_backoff_s=0.0
        )
        outcome_no_retry = await run_guest_worker(
            cfg_no_retry,
            session_opener=opener_no_retry,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome_no_retry["status"] == "failed"
        assert len(fake_no_retry.prompts) == 1

    @pytest.mark.asyncio
    async def test_transient_429_retries_after_backoff_and_completes(self, tmp_path: Path) -> None:
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            if len(sess.prompts) == 1:
                sess.emit_event(
                    AgentEndEvent(
                        messages=[],
                        error=(
                            "rate limit or quota exceeded (HTTP 429): "
                            "temporarily rate-limited upstream"
                        ),
                    )
                )
                return
            assert "transient upstream error" in text
            msg = Message(
                role="assistant",
                content=[TextContent(text="Completed after 429 retry")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS", findings="verified", ended_by="verdict", job_id="v-429"
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path, verifier_rounds=1, recoverable_retry_backoff_s=0.0)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert outcome["final_text"] == "Completed after 429 retry"
        assert len(fake.prompts) == 2
        assert len(fake.verify_calls) == 1

    @pytest.mark.asyncio
    async def test_permanent_errors_never_retry_even_after_compaction(self, tmp_path: Path) -> None:
        """MAJOR-1: Permanent errors (401/402/403/invalid-key/billing/refusal) must
        NEVER retry even when compaction succeeds during or after the failing turn."""
        from local_operator.providers.failover import ProviderError

        permanent_errors = [
            str(ProviderError(401, "Invalid API key")),
            str(ProviderError(402, "Insufficient credits")),
            str(ProviderError(403, "Key limit exceeded / quota exceeded")),
            str(ProviderError(400, "Input text data may contain inappropriate content")),
        ]
        for idx, err_text in enumerate(permanent_errors):

            def on_prompt(
                sess: FakeSession,
                text: str,
                images: Sequence[ImageContent] | None,
                *,
                _err: str = err_text,
            ) -> None:
                del text, images
                # Mid-turn compaction + post-error compaction + wire change still must not retry.
                sess.emit_event(CompactionEndEvent(reason="mid-turn", success=True))
                sess._wire_budget_override = 10_000_000
                sess.emit_event(AgentEndEvent(messages=[], error=_err))
                sess.emit_event(CompactionEndEvent(reason="context-window", success=True))

            fake = FakeSession(
                on_prompt=on_prompt,
                on_verify=lambda **_: pytest.fail("verifier must not run on permanent error"),
            )

            @asynccontextmanager
            async def opener(
                spec: SessionSpec,
                *,
                roots: SessionRoots,
                mode: str = "own",
                _fake: FakeSession = fake,
            ):
                del spec, roots, mode
                yield _fake

            cfg = _base_config(
                tmp_path / f"perm-{idx}", verifier_rounds=1, recoverable_retry_backoff_s=0.0
            )
            outcome = await run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )
            assert outcome["status"] == "failed", err_text
            assert len(fake.prompts) == 1, f"permanent error retried: {err_text}"

    @pytest.mark.asyncio
    async def test_mid_turn_compaction_before_context_error_does_not_retry_without_post_recovery(
        self, tmp_path: Path
    ) -> None:
        """MAJOR-1: A mid-turn compaction BEFORE a failing AgentEndEvent does not
        count as post-error recovery when nothing shrank after the error."""

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            sess.emit_event(CompactionEndEvent(reason="mid-turn", success=True))
            sess.emit_event(
                AgentEndEvent(
                    messages=[],
                    error="invalid request (HTTP 400): maximum context length is 128000",
                )
            )
            sess.emit_event(CompactionEndEvent(reason="context-window", success=False))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail("verifier must not run on unrecovered overflow"),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "midturn", verifier_rounds=1, recoverable_retry_backoff_s=0.0)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "failed"
        assert len(fake.prompts) == 1

    def test_transient_and_permanent_error_classifiers_reject_permanent_4xx(self) -> None:
        """MAJOR-2: Rendered permanent HTTP 400/401/402/403/404 errors (including
        ProviderError(403, quota) rendered as 'rate limit or quota exceeded (HTTP 403)')
        must NEVER match _is_transient_upstream_error."""
        from local_operator.providers.failover import ProviderError

        non_transient = [
            str(ProviderError(403, "Key limit exceeded / quota exceeded")),
            str(ProviderError(403, "Quota exceeded for project", retry_after_ms=5000)),
            str(ProviderError(401, "Invalid API key for rate_limit tier")),
            str(ProviderError(402, "Insufficient credits")),
            str(ProviderError(400, "Insufficient quota on account")),
            str(ProviderError(400, "Unknown parameter: rate_limit")),
            str(ProviderError(404, "No endpoints found for rate_limit model")),
            str(ProviderError(429, "Insufficient quota — check your plan and billing details")),
            "No progress: bash returned the same errors for 6 unchanged tool batches.",
        ]
        for err_text in non_transient:
            assert not _is_transient_upstream_error(err_text), err_text
            assert not _is_transient_upstream_error(
                AgentEndEvent(messages=[], error=err_text)
            ), err_text

        assert _is_permanent_error(str(ProviderError(403, "Key limit exceeded / quota exceeded")))
        assert _is_permanent_error(str(ProviderError(401, "Invalid API key")))
        assert _is_permanent_error(str(ProviderError(402, "Insufficient credits")))
        assert not _is_context_recoverable_error(str(ProviderError(401, "Invalid API key")))
        assert not _is_context_recoverable_error(
            str(ProviderError(403, "Key limit exceeded / quota exceeded"))
        )
        assert _is_context_recoverable_error(
            str(ProviderError(400, "maximum context length is 128000"))
        )
        assert _is_context_recoverable_error(str(ProviderError(413, "too big")))
        assert _is_context_recoverable_error(str(ProviderError(400, "Could not process image")))

        transient = [
            str(ProviderError(429, "temporarily rate-limited upstream")),
            str(ProviderError(429, "Too many requests", retry_after_ms=3000)),
            str(ProviderError(500, "Internal server error")),
            str(ProviderError(502, "Bad gateway")),
            str(ProviderError(503, "Service unavailable")),
            str(ProviderError(504, "Gateway timeout")),
            str(ProviderError(529, "Overloaded")),
            str(ProviderError(None, "ReadTimeout", kind="timeout")),
            str(ProviderError(None, "RemoteProtocolError: peer closed", kind="transient")),
        ]
        for err_text in transient:
            assert _is_transient_upstream_error(err_text), err_text
            assert _is_transient_upstream_error(
                AgentEndEvent(messages=[], error=err_text)
            ), err_text

    @pytest.mark.asyncio
    async def test_exhausted_spend_admission_skips_retry_backoff_and_continuation(
        self, tmp_path: Path
    ) -> None:
        """MINOR-1: When spend is already exhausted at the end of a failing turn,
        _prompt_with_recovery must bail immediately with zero backoff sleep and
        zero continuation prompt."""
        import time

        admission = UsdSpendAdmission(0.50, model_label="anthropic/claude-sonnet-4-6")
        assert not admission.is_exhausted()
        finish = admission.admit("r-cap")
        admission.settle(
            RequestFinalObservation(
                request_id="r-cap",
                usage=Usage(input_tokens=100, output_tokens=50, usd_cost=0.50),
                usage_reported=True,
            )
        )
        finish()
        assert admission.is_exhausted()

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            sess.emit_request(
                RequestFinalObservation(
                    request_id="r1",
                    usage=Usage(input_tokens=100, output_tokens=50, usd_cost=1.00),
                    usage_reported=True,
                )
            )
            sess.emit_event(
                AgentEndEvent(
                    messages=[],
                    error="rate limit or quota exceeded (HTTP 429): temporarily rate-limited",
                )
            )

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail("verifier must not run when budget is exhausted"),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "exhausted",
            max_usd=0.50,
            verifier_rounds=1,
            recoverable_retry_backoff_s=15.0,
        )
        started = time.monotonic()
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        elapsed = time.monotonic() - started
        assert elapsed < 2.0, f"slept retry backoff despite exhausted budget: {elapsed:.2f}s"
        assert len(fake.prompts) == 1
        assert outcome["status"] == "budget_cap"
        assert outcome["terminal_reason"] == "budget-cap"

    def test_seed_config_dir_writes_and_merges_compaction_threshold_tokens(
        self, tmp_path: Path
    ) -> None:
        from local_operator.config import ConfigManager
        from local_operator.session_factory import coerce_compaction_settings

        # 1) Default None omits compaction section on fresh config.yml.
        cfg_default = _base_config(tmp_path / "default")
        cfg_default_dir = Path(cfg_default.config_dir)
        _seed_config_dir(cfg_default, cfg_default_dir)
        raw_default = yaml.safe_load((cfg_default_dir / "config.yml").read_text(encoding="utf-8"))
        assert "compaction" not in raw_default["values"]

        # 2) Positive compaction_threshold_tokens writes values.compaction.threshold_tokens
        #    on fresh config.yml and is read back by ConfigManager + coerce_compaction_settings.
        cfg_fresh = _base_config(tmp_path / "fresh", compaction_threshold_tokens=120_000)
        cfg_fresh_dir = Path(cfg_fresh.config_dir)
        _seed_config_dir(cfg_fresh, cfg_fresh_dir)
        raw_fresh = yaml.safe_load((cfg_fresh_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_fresh["values"]["compaction"] == {"threshold_tokens": 120_000}

        cm = ConfigManager(cfg_fresh_dir)
        compaction_settings = coerce_compaction_settings(cm.get_config_value("compaction", None))
        assert compaction_settings is not None
        assert compaction_settings.threshold_tokens == 120_000

        # 3) Updating an existing config.yml merges into values.compaction without
        #    clobbering sibling compaction keys or unrelated values.
        cfg_existing = _base_config(tmp_path / "existing", compaction_threshold_tokens=180_000)
        cfg_existing_dir = Path(cfg_existing.config_dir)
        cfg_existing_dir.mkdir(parents=True, exist_ok=True)
        (cfg_existing_dir / "config.yml").write_text(
            yaml.safe_dump(
                {
                    "values": {
                        "hosting": "anthropic",
                        "model_name": "claude-sonnet-4-6",
                        "shell_environment": {"mode": MODE_ALLOWLIST, "inherit": ["PATH"]},
                        "compaction": {
                            "strategy": "text",
                            "keep_recent_tokens": 12_000,
                            "threshold_tokens": 400_000,
                        },
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        _seed_config_dir(cfg_existing, cfg_existing_dir)
        raw_existing = yaml.safe_load((cfg_existing_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_existing["values"]["compaction"] == {
            "strategy": "text",
            "keep_recent_tokens": 12_000,
            "threshold_tokens": 180_000,
        }
        assert raw_existing["values"]["shell_environment"] == {
            "mode": MODE_ALLOWLIST,
            "inherit": ["PATH"],
        }

    @pytest.mark.asyncio
    async def test_mis_tagged_http_400_upload_timeout_is_transient_and_retries(
        self, tmp_path: Path
    ) -> None:
        from local_operator.providers.failover import ProviderError

        transient_400s = [
            "provider timeout (HTTP 400): Timed out receiving request body",
            "provider timeout (HTTP 400, retry in 5s): Timed out receiving request body",
            "provider timeout (HTTP 400): upstream read timed out",
            "invalid request (HTTP 400): Timed out receiving request body",
            str(ProviderError(400, "Timed out receiving request body")),
        ]
        for err_text in transient_400s:
            assert _is_transient_upstream_error(err_text), err_text
            assert _is_transient_upstream_error(
                AgentEndEvent(messages=[], error=err_text)
            ), err_text

        rejected = [
            "invalid request (HTTP 400): malformed JSON in request body",
            "invalid request (HTTP 400): Unknown parameter 'temperature_foo'",
            "invalid request (HTTP 400): schema validation failed",
            "invalid request (HTTP 400): maximum context length is 128000",
            "invalid request (HTTP 400): prompt contained 'provider timeout (HTTP 400)'",
            "provider timeout (HTTP 400): Invalid API key",
            "provider timeout (HTTP 400): Insufficient credits",
            "authentication failed (HTTP 401): Timed out receiving request body",
            "provider timeout (HTTP 403): Timed out receiving request body",
            "invalid request (HTTP 404): Timed out receiving request body",
            "aborted: Timed out receiving request body",
        ]
        for err_text in rejected:
            assert not _is_transient_upstream_error(err_text), err_text
            assert not _is_transient_upstream_error(
                AgentEndEvent(messages=[], error=err_text)
            ), err_text

        # End-to-end retry via run_guest_worker confirms continuation and completion.
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            if len(sess.prompts) == 1:
                sess.emit_event(
                    AgentEndEvent(
                        messages=[],
                        error="provider timeout (HTTP 400): Timed out receiving request body",
                    )
                )
                return
            assert "transient upstream error" in text
            msg = Message(
                role="assistant",
                content=[TextContent(text="Recovered after HTTP 400 upload timeout")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS", findings="ok", ended_by="verdict", job_id="v-400-timeout"
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "timeout400", verifier_rounds=1, recoverable_retry_backoff_s=0.0
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert outcome["final_text"] == "Recovered after HTTP 400 upload timeout"
        assert len(fake.prompts) == 2


@pytest.fixture
def archive_io_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., tuple[GuestWorkerConfig, Any, str]]:
    """Build isolated guest-worker runs with billed usage and a secret canary."""
    secret_canary = "canary-archive-secret-value-987654"
    monkeypatch.setenv("ARCHIVE_IO_TEST_KEY", secret_canary)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    case_counter = 0

    def _build(
        *,
        on_prompt: Callable[[FakeSession, str, Sequence[ImageContent] | None], Any] | None = None,
        with_usage: bool = True,
    ) -> tuple[GuestWorkerConfig, Any, str]:
        nonlocal case_counter
        case_counter += 1
        case_dir = tmp_path / f"archive_io_case_{case_counter}"
        cfg = _base_config(
            case_dir,
            api_key_env="ARCHIVE_IO_TEST_KEY",
            allow_ambient=False,
            verifier_rounds=0,
        )
        cfg_dir = Path(cfg.config_dir)
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "credentials.env").write_text("SECRET=1\n", encoding="utf-8")

        def _default_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            if with_usage:
                sess.emit_request(
                    RequestFinalObservation(
                        request_id=f"req-archive-{case_counter}",
                        requested_provider="anthropic",
                        requested_model_id="claude-sonnet-4-6",
                        served_provider="anthropic",
                        served_model_id="claude-sonnet-4-6",
                        usage=Usage(
                            input_tokens=1200,
                            output_tokens=300,
                            cache_read_tokens=400,
                            cache_write_tokens=80,
                            reasoning_tokens=40,
                            usd_cost=0.025,
                        ),
                        usage_reported=True,
                    )
                )
            msg = Message(
                role="assistant",
                content=[TextContent(text=f"Task complete (canary={secret_canary})")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(on_prompt=on_prompt or _default_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        return cfg, opener, secret_canary

    return _build


class TestGuestWorkerArchiveDurability:
    @pytest.mark.asyncio
    async def test_auxiliary_archive_io_error_preserves_outcome_usage_scrubbing_and_cleans_own_temp(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Control run: normal archive succeeds and leaves artifact_errors empty.
        control_cfg, control_opener, secret_canary = archive_io_harness()
        control_outcome = await run_guest_worker(
            control_cfg,
            session_opener=control_opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        control_out_dir = Path(control_cfg.output_dir)
        assert (control_out_dir / "outcome.json").is_file()
        assert (control_out_dir / "events.jsonl.gz").is_file()
        assert control_outcome["status"] == "completed"
        assert control_outcome["terminal_reason"] == "completed"
        assert control_outcome["events_file"] == "events.jsonl.gz"
        assert control_outcome["artifact_errors"] == {}
        assert control_outcome["requests"] == 1
        assert control_outcome["estimated_usd_cost"] == pytest.approx(0.025)
        assert secret_canary not in (control_out_dir / "outcome.json").read_text(encoding="utf-8")

        # Fault run: real staging file is created via O_EXCL and fails mid-write with ENOSPC.
        fail_cfg, fail_opener, secret_canary = archive_io_harness()
        fail_out_dir = Path(fail_cfg.output_dir)
        fail_out_dir.mkdir(parents=True, exist_ok=True)
        unrelated_tmp = fail_out_dir / ".unrelated-keep.tmp"
        unrelated_tmp.write_text("keep-me\n", encoding="utf-8")

        real_unique_temp = unique_temp
        real_text_wrapper = io.TextIOWrapper
        seen_staging_paths: list[Path] = []

        def _tracking_unique_temp(target: Any, *args: Any, **kwargs: Any) -> Path:
            path = real_unique_temp(target, *args, **kwargs)
            if Path(target).name == "events.jsonl.gz":
                seen_staging_paths.append(path)
            return path

        class _FailingTextWrapper:
            def __init__(self, inner: io.TextIOWrapper) -> None:
                self._inner = inner

            def __enter__(self) -> _FailingTextWrapper:
                self._inner.__enter__()
                return self

            def write(self, data: str) -> int:
                # Write a prefix so the staging file exists with bytes on disk before failing.
                self._inner.write(data[:8])
                self._inner.flush()
                assert seen_staging_paths and seen_staging_paths[-1].is_file()
                raise OSError(
                    errno.ENOSPC,
                    f"No space left on device while archiving token={secret_canary}",
                )

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return self._inner.__exit__(exc_type, exc, tb)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.unique_temp", _tracking_unique_temp
        )
        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.io.TextIOWrapper",
            lambda *args, **kwargs: _FailingTextWrapper(real_text_wrapper(*args, **kwargs)),
        )

        outcome = await run_guest_worker(
            fail_cfg,
            session_opener=fail_opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        # Primary receipt persisted and authoritative for session outcome + spend.
        outcome_path = fail_out_dir / "outcome.json"
        assert outcome_path.is_file()
        raw_outcome = outcome_path.read_text(encoding="utf-8")
        persisted = json.loads(raw_outcome)
        assert persisted == outcome

        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "completed"
        assert outcome["error"] is None
        assert outcome["requests"] == 1
        assert outcome["input_tokens"] == 1200
        assert outcome["output_tokens"] == 300
        assert outcome["cache_read_tokens"] == 400
        assert outcome["cache_write_tokens"] == 80
        assert outcome["reasoning_tokens"] == 40
        assert outcome["estimated_usd_cost"] == pytest.approx(0.025)
        assert outcome["recorded_usd_cost"] == pytest.approx(0.025)

        # Failed auxiliary archive never points to a missing file and records diagnostics.
        assert outcome["events_file"] is None
        assert not (fail_out_dir / "events.jsonl.gz").exists()
        events_err = outcome["artifact_errors"]["events_file"]
        assert events_err["error_type"] == "OSError"
        assert events_err["errno"] == errno.ENOSPC
        assert events_err["errno_name"] == "ENOSPC"
        assert "No space left on device" in events_err["message"]

        # Secret canary scrubbed from both persisted outcome.json and returned artifact_errors.
        assert secret_canary not in raw_outcome
        assert secret_canary not in json.dumps(outcome)

        # Only this call's own failed staging temp was removed; unrelated temp stays untouched.
        assert len(seen_staging_paths) == 1
        assert not seen_staging_paths[0].exists()
        assert list(fail_out_dir.glob(".events.jsonl.gz.*.tmp")) == []
        assert unrelated_tmp.is_file()
        assert unrelated_tmp.read_text(encoding="utf-8") == "keep-me\n"

        # Sensitive files cleaned up and provider env restored.
        assert not (Path(fail_cfg.config_dir) / "credentials.env").exists()
        assert "ANTHROPIC_API_KEY" not in os.environ

    @pytest.mark.asyncio
    async def test_auxiliary_archive_io_error_preserves_session_failure_classification_and_usage(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        secret_holder: list[str] = []

        def failing_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            sess.emit_request(
                RequestFinalObservation(
                    request_id="req-fail-then-archive-err",
                    requested_provider="anthropic",
                    requested_model_id="claude-sonnet-4-6",
                    served_provider="anthropic",
                    served_model_id="claude-sonnet-4-6",
                    usage=Usage(
                        input_tokens=600,
                        output_tokens=150,
                        cache_read_tokens=0,
                        cache_write_tokens=0,
                        reasoning_tokens=10,
                        usd_cost=0.011,
                    ),
                    usage_reported=True,
                )
            )
            raise RuntimeError(f"session boom key={secret_holder[0]}")

        cfg, opener, secret_canary = archive_io_harness(on_prompt=failing_prompt)
        secret_holder.append(secret_canary)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._write_events_gzip",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                PermissionError(errno.EACCES, f"Permission denied secret={secret_canary}")
            ),
        )

        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        out_dir = Path(cfg.output_dir)
        raw_outcome = (out_dir / "outcome.json").read_text(encoding="utf-8")
        persisted = json.loads(raw_outcome)
        assert persisted == outcome

        # Session failure classification and billed spend remain authoritative.
        assert outcome["status"] == "failed"
        assert outcome["terminal_reason"] == "RuntimeError"
        assert outcome["error"] is not None
        assert "RuntimeError: session boom" in outcome["error"]
        assert outcome["requests"] == 1
        assert outcome["input_tokens"] == 600
        assert outcome["output_tokens"] == 150
        assert outcome["reasoning_tokens"] == 10
        assert outcome["estimated_usd_cost"] == pytest.approx(0.011)

        # Archive failure recorded distinctly and scrubbed.
        assert outcome["events_file"] is None
        assert not (out_dir / "events.jsonl.gz").exists()
        events_err = outcome["artifact_errors"]["events_file"]
        assert events_err["error_type"] == "PermissionError"
        assert events_err["errno"] == errno.EACCES
        assert events_err["errno_name"] == "EACCES"
        assert secret_canary not in raw_outcome
        assert secret_canary not in json.dumps(outcome)

    @pytest.mark.asyncio
    async def test_primary_receipt_io_error_is_not_swallowed_and_cleans_own_temp(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg, opener, _ = archive_io_harness()
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        unrelated_tmp = out_dir / ".unrelated-keep.tmp"
        unrelated_tmp.write_text("keep-me\n", encoding="utf-8")

        real_replace = os.replace
        failed_outcome_temps: list[Path] = []

        def _fail_outcome_replace(src: Any, dst: Any) -> None:
            if Path(dst).name == "outcome.json":
                failed_outcome_temps.append(Path(src))
                raise OSError(errno.EIO, "primary receipt I/O failure")
            real_replace(src, dst)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.os.replace", _fail_outcome_replace
        )

        with pytest.raises(OSError, match="primary receipt I/O failure"):
            await run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )

        assert not (out_dir / "outcome.json").exists()
        assert len(failed_outcome_temps) == 1
        assert not failed_outcome_temps[0].exists()
        assert list(out_dir.glob(".outcome.json.*.tmp")) == []
        assert unrelated_tmp.is_file()
        assert not (Path(cfg.config_dir) / "credentials.env").exists()
        assert "ANTHROPIC_API_KEY" not in os.environ

    @pytest.mark.asyncio
    async def test_cancellation_not_masked_by_auxiliary_archive_io_error_or_archive_cancel(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Control 1: episode cancelled in-flight + auxiliary archive OSError ->
        # CancelledError still propagates unmasked AND cancelled outcome.json persists.
        started = asyncio.Event()

        async def blocking_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            sess.emit_request(
                RequestFinalObservation(
                    request_id="req-cancelled-with-archive-err",
                    requested_provider="anthropic",
                    requested_model_id="claude-sonnet-4-6",
                    served_provider="anthropic",
                    served_model_id="claude-sonnet-4-6",
                    usage=Usage(input_tokens=500, output_tokens=50, usd_cost=0.004),
                    usage_reported=True,
                )
            )
            started.set()
            await asyncio.sleep(30.0)

        cfg, opener, _ = archive_io_harness(on_prompt=blocking_prompt)
        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._write_events_gzip",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EIO, "archive disk error")),
        )

        task = asyncio.create_task(
            run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        persisted = json.loads((Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["terminal_reason"] == "CancelledError"
        assert persisted["requests"] == 1
        assert persisted["input_tokens"] == 500
        assert persisted["estimated_usd_cost"] == pytest.approx(0.004)
        assert persisted["events_file"] is None
        assert persisted["artifact_errors"]["events_file"]["errno_name"] == "EIO"
        assert not (Path(cfg.config_dir) / "credentials.env").exists()
        assert "ANTHROPIC_API_KEY" not in os.environ

        # Control 2: CancelledError raised during _write_events_gzip is never swallowed.
        cfg2, opener2, _ = archive_io_harness()
        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._write_events_gzip",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                asyncio.CancelledError("cancelled during archive")
            ),
        )
        with pytest.raises(asyncio.CancelledError):
            await run_guest_worker(
                cfg2,
                session_opener=opener2,
                capture_screen_fn=lambda: _png_bytes(640, 480),
            )
        assert not (Path(cfg2.config_dir) / "credentials.env").exists()
        assert "ANTHROPIC_API_KEY" not in os.environ

    def test_write_temp_ownership_preserves_preexisting_on_preopen_errors_and_cleans_midwrite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out_dir = tmp_path / "ownership"
        out_dir.mkdir()
        preexisting = out_dir / ".preexisting-staging.tmp"
        preexisting.write_text("do-not-delete\n", encoding="utf-8")

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.unique_temp",
            lambda *_a, **_kw: preexisting,
        )

        # 1) FileExistsError collision never unlinks preexisting file in either writer.
        with pytest.raises(FileExistsError):
            _write_events_gzip(out_dir, [{"ts": 1.0, "event": {"type": "test"}}], [])
        assert preexisting.is_file()
        assert preexisting.read_text(encoding="utf-8") == "do-not-delete\n"

        with pytest.raises(FileExistsError):
            _write_outcome_json(out_dir, {"status": "completed"}, [])
        assert preexisting.is_file()
        assert preexisting.read_text(encoding="utf-8") == "do-not-delete\n"

        # 2) Pre-open CancelledError in _write_events_gzip never unlinks preexisting file.
        def _raise_cancelled(*_a: Any, **_kw: Any) -> int:
            raise asyncio.CancelledError("cancelled before open")

        monkeypatch.setattr("local_operator.evaluation.guest_worker.os.open", _raise_cancelled)
        with pytest.raises(asyncio.CancelledError):
            _write_events_gzip(out_dir, [{"ts": 1.0, "event": {"type": "test"}}], [])
        assert preexisting.is_file()
        assert preexisting.read_text(encoding="utf-8") == "do-not-delete\n"

        # 3) Pre-open PermissionError in _write_outcome_json never unlinks preexisting file.
        def _raise_perm(*_a: Any, **_kw: Any) -> int:
            raise PermissionError(errno.EACCES, "cannot open")

        monkeypatch.setattr("local_operator.evaluation.guest_worker.os.open", _raise_perm)
        with pytest.raises(PermissionError):
            _write_outcome_json(out_dir, {"status": "completed"}, [])
        assert preexisting.is_file()
        assert preexisting.read_text(encoding="utf-8") == "do-not-delete\n"

        # 4) Post-open gzip-header ENOSPC in _write_events_gzip cleans up this call's own temp.
        monkeypatch.undo()
        real_fdopen = os.fdopen

        class _HeaderEnospcRawFile:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> _HeaderEnospcRawFile:
                self._inner.__enter__()
                return self

            def write(self, data: bytes) -> int:
                del data
                raise OSError(errno.ENOSPC, "No space left on device during gzip header")

            def flush(self) -> None:
                self._inner.flush()

            def close(self) -> None:
                self._inner.close()

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return self._inner.__exit__(exc_type, exc, tb)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.os.fdopen",
            lambda fd, *args, **kwargs: _HeaderEnospcRawFile(real_fdopen(fd, *args, **kwargs)),
        )
        with pytest.raises(OSError, match="during gzip header"):
            _write_events_gzip(out_dir, [{"ts": 1.0, "event": {"type": "test"}}], [])
        assert not (out_dir / "events.jsonl.gz").exists()
        assert list(out_dir.glob(".events.jsonl.gz.*.tmp")) == []
        assert preexisting.is_file()

        # 5) Post-open mid-write ENOSPC in _write_outcome_json cleans up this call's own temp.
        class _OutcomeEnospcFile:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> _OutcomeEnospcFile:
                self._inner.__enter__()
                return self

            def write(self, data: str) -> int:
                del data
                raise OSError(errno.ENOSPC, "No space left on device during outcome write")

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return self._inner.__exit__(exc_type, exc, tb)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker.os.fdopen",
            lambda fd, *args, **kwargs: _OutcomeEnospcFile(real_fdopen(fd, *args, **kwargs)),
        )
        with pytest.raises(OSError, match="during outcome write"):
            _write_outcome_json(out_dir, {"status": "completed"}, [])
        assert not (out_dir / "outcome.json").exists()
        assert list(out_dir.glob(".outcome.json.*.tmp")) == []
        assert preexisting.is_file()

    @pytest.mark.asyncio
    async def test_artifact_error_record_bounds_oversized_secret_and_handles_lone_surrogates(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1) 200 KB ValueError with a secret straddling the 512-char truncation boundary
        #    must be scrubbed BEFORE truncation and bounded to <= MAX_ARTIFACT_ERROR_MESSAGE_CHARS.
        cfg1, opener1, secret_canary = archive_io_harness()
        shape_secret = "-".join(("sk", "ant", "api03", "boundarysecret99887766554433221100aabbcc"))
        # "ValueError: " is 12 chars; placing secret_canary at offset 478 makes it straddle 497/512.
        oversized_msg = ("a" * 478) + secret_canary + " " + shape_secret + " " + ("b" * 200_000)
        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._write_events_gzip",
            lambda *_a, **_kw: (_ for _ in ()).throw(ValueError(oversized_msg)),
        )
        outcome1 = await run_guest_worker(
            cfg1,
            session_opener=opener1,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        raw_outcome1 = (Path(cfg1.output_dir) / "outcome.json").read_text(encoding="utf-8")
        assert len(raw_outcome1) < 8192
        err_msg1 = outcome1["artifact_errors"]["events_file"]["message"]
        assert len(err_msg1) <= MAX_ARTIFACT_ERROR_MESSAGE_CHARS
        assert err_msg1.endswith("... [truncated]")
        # Neither the full secrets nor sliced prefixes near the boundary survive.
        assert secret_canary not in raw_outcome1
        assert secret_canary[:12] not in raw_outcome1
        assert shape_secret not in raw_outcome1
        assert "boundarysecret" not in raw_outcome1

        # 2) OSError carrying a lone surrogate (\udcff, e.g. Linux surrogateescape) must
        #    persist outcome.json cleanly as valid UTF-8 instead of raising UnicodeEncodeError.
        cfg2, opener2, _ = archive_io_harness()
        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._write_events_gzip",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                OSError(errno.EIO, "corrupt\udcffpath\udc80error")
            ),
        )
        outcome2 = await run_guest_worker(
            cfg2,
            session_opener=opener2,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        raw_bytes2 = (Path(cfg2.output_dir) / "outcome.json").read_bytes()
        decoded2 = raw_bytes2.decode("utf-8")
        persisted2 = json.loads(decoded2)
        assert persisted2 == outcome2
        assert outcome2["events_file"] is None
        err2 = outcome2["artifact_errors"]["events_file"]
        assert err2["error_type"] == "OSError"
        assert err2["errno"] == errno.EIO
        assert err2["errno_name"] == "EIO"
        assert "\\udcff" in err2["message"]

    @pytest.mark.asyncio
    async def test_final_screen_midwrite_enospc_leaves_no_partial_file_and_persists_outcome(
        self,
        archive_io_harness: Callable[..., tuple[GuestWorkerConfig, Any, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg, opener, secret_canary = archive_io_harness()
        out_dir = Path(cfg.output_dir)

        real_open = os.open
        real_fdopen = os.fdopen
        screen_fds: set[int] = set()

        def _tracking_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            if (
                not kwargs.get("dir_fd")
                and isinstance(path, (str, os.PathLike))
                and Path(path).name.startswith(".final_screen.png.")
            ):
                screen_fds.add(fd)
            return fd

        class _PartialEnospcBytesHandle:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> _PartialEnospcBytesHandle:
                self._inner.__enter__()
                return self

            def fileno(self) -> int:
                return int(self._inner.fileno())

            def write(self, data: bytes) -> int:
                self._inner.write(data[:16])
                self._inner.flush()
                raise OSError(
                    errno.ENOSPC,
                    f"No space left on device writing final_screen token={secret_canary}",
                )

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return self._inner.__exit__(exc_type, exc, tb)

        def _failing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
            handle = real_fdopen(fd, *args, **kwargs)
            if fd in screen_fds:
                screen_fds.discard(fd)
                return _PartialEnospcBytesHandle(handle)
            return handle

        monkeypatch.setattr("local_operator.atomic_files.os.open", _tracking_open)
        monkeypatch.setattr("local_operator.atomic_files.os.fdopen", _failing_fdopen)

        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        # No partial/corrupt final_screen.png or staging temp left on disk.
        assert not (out_dir / "final_screen.png").exists()
        assert list(out_dir.glob(".final_screen.png.*.tmp")) == []
        # Outcome receipt still persists cleanly with final_screen=None and scrubbed diagnostic.
        raw_outcome = (out_dir / "outcome.json").read_text(encoding="utf-8")
        assert json.loads(raw_outcome) == outcome
        assert outcome["status"] == "completed"
        assert outcome["final_screen"] is None
        assert outcome["events_file"] == "events.jsonl.gz"
        screen_err = outcome["artifact_errors"]["final_screen"]
        assert screen_err["error_type"] == "OSError"
        assert screen_err["errno"] == errno.ENOSPC
        assert screen_err["errno_name"] == "ENOSPC"
        assert secret_canary not in raw_outcome

    @pytest.mark.asyncio
    async def test_verifier_transcript_copy_is_atomic_and_records_artifact_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        secret_canary = "canary-verifier-secret-11223344"
        monkeypatch.setenv("VERIFIER_ERR_TEST_KEY", secret_canary)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        # Case 1: mid-write ENOSPC while copying verifier transcript leaves no partial file
        # and records a scrubbed, surrogate-safe, bounded error under artifact_errors.
        ver_dir_ok_src = tmp_path / "ver-src-enospc"
        ver_dir_ok_src.mkdir()
        (ver_dir_ok_src / "transcript.jsonl").write_text(
            json.dumps({"role": "assistant", "text": f"saw {secret_canary}"}) + "\n",
            encoding="utf-8",
        )

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="Done")], stop_reason="stop")
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake1 = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS",
                findings="ok",
                ended_by="verdict",
                job_id="vjob-enospc",
                transcript_dir=str(ver_dir_ok_src),
            ),
        )

        @asynccontextmanager
        async def opener1(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake1

        real_open = os.open
        real_fdopen = os.fdopen
        verifier_fds: set[int] = set()

        def _tracking_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            if (
                not kwargs.get("dir_fd")
                and isinstance(path, (str, os.PathLike))
                and Path(path).name.startswith(".vjob-enospc.jsonl.")
            ):
                verifier_fds.add(fd)
            return fd

        class _PartialVerifierEnospcHandle:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> _PartialVerifierEnospcHandle:
                self._inner.__enter__()
                return self

            def fileno(self) -> int:
                return int(self._inner.fileno())

            def write(self, data: bytes) -> int:
                self._inner.write(data[:12])
                self._inner.flush()
                raise OSError(
                    errno.ENOSPC,
                    f"verifier disk full token={secret_canary}\udcff",
                )

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return self._inner.__exit__(exc_type, exc, tb)

        def _failing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
            handle = real_fdopen(fd, *args, **kwargs)
            if fd in verifier_fds:
                verifier_fds.discard(fd)
                return _PartialVerifierEnospcHandle(handle)
            return handle

        monkeypatch.setattr("local_operator.atomic_files.os.open", _tracking_open)
        monkeypatch.setattr("local_operator.atomic_files.os.fdopen", _failing_fdopen)

        cfg1 = _base_config(
            tmp_path / "ver_enospc_case",
            api_key_env="VERIFIER_ERR_TEST_KEY",
            allow_ambient=False,
            verifier_rounds=1,
        )
        outcome1 = await run_guest_worker(
            cfg1,
            session_opener=opener1,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        out_dir1 = Path(cfg1.output_dir)
        assert not (out_dir1 / "verifier" / "vjob-enospc.jsonl").exists()
        assert list((out_dir1 / "verifier").glob(".vjob-enospc.jsonl.*.tmp")) == []
        assert outcome1["verifier_transcripts"] == {}
        ver_err1 = outcome1["artifact_errors"]["verifier:vjob-enospc"]
        assert ver_err1["error_type"] == "OSError"
        assert ver_err1["errno"] == errno.ENOSPC
        assert ver_err1["errno_name"] == "ENOSPC"
        assert "\\udcff" in ver_err1["message"]
        assert len(ver_err1["message"]) <= MAX_ARTIFACT_ERROR_MESSAGE_CHARS
        raw1 = (out_dir1 / "outcome.json").read_text(encoding="utf-8")
        assert json.loads(raw1) == outcome1
        assert secret_canary not in raw1

        # Case 2: corrupted compressed verifier transcript raises ArchiveError, which is
        # recorded under artifact_errors["verifier:<job_id>"] without losing outcome.json.
        monkeypatch.undo()
        monkeypatch.setenv("VERIFIER_ERR_TEST_KEY", secret_canary)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        ver_dir_corrupt = tmp_path / "ver-src-corrupt"
        ver_dir_corrupt.mkdir()
        (ver_dir_corrupt / "transcript.jsonl.gz").write_bytes(b"not-valid-gzip-bytes")

        fake2 = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="PASS",
                findings="ok",
                ended_by="verdict",
                job_id="vjob-corrupt",
                transcript_dir=str(ver_dir_corrupt),
            ),
        )

        @asynccontextmanager
        async def opener2(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake2

        cfg2 = _base_config(
            tmp_path / "ver_corrupt_case",
            api_key_env="VERIFIER_ERR_TEST_KEY",
            allow_ambient=False,
            verifier_rounds=1,
        )
        outcome2 = await run_guest_worker(
            cfg2,
            session_opener=opener2,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        out_dir2 = Path(cfg2.output_dir)
        assert not (out_dir2 / "verifier" / "vjob-corrupt.jsonl").exists()
        assert outcome2["verifier_transcripts"] == {}
        ver_err2 = outcome2["artifact_errors"]["verifier:vjob-corrupt"]
        assert ver_err2["error_type"] == "ArchiveCorrupt"
        assert ver_err2["errno"] is None
        assert ver_err2["errno_name"] is None
        assert (out_dir2 / "outcome.json").is_file()


class TestMatchedEvaluationHooks:
    def test_mcp_only_surface_and_raw_instruction_only(self, tmp_path: Path) -> None:
        mcp_only_no_ask = guest_worker_tool_surface(ask_enabled=False, mode="mcp_only")
        assert len(mcp_only_no_ask) > 0
        assert all(name.startswith("mcp__desktop_") for name in mcp_only_no_ask)
        assert not (set(mcp_only_no_ask) & set(GUEST_WORKER_NATIVE_TOOLS))

        mcp_only_with_ask = guest_worker_tool_surface(ask_enabled=True, mode="mcp_only")
        assert "mcp__desktop_ask_user" in mcp_only_with_ask
        assert not (set(mcp_only_with_ask) & set(GUEST_WORKER_NATIVE_TOOLS))

        raw_cfg = _base_config(
            tmp_path,
            instruction="EXACT UPSTREAM TASK BYTES",
            tool_surface_mode="mcp_only",
            raw_instruction_only=True,
        )
        assert build_kickoff_prompt(raw_cfg) == "EXACT UPSTREAM TASK BYTES"

        stock_cfg = _base_config(tmp_path, instruction="EXACT UPSTREAM TASK BYTES")
        assert stock_cfg.tool_surface_mode == "stock"
        assert stock_cfg.raw_instruction_only is False
        assert stock_cfg.base_url is None
        assert stock_cfg.openai_api is None
        assert build_kickoff_prompt(stock_cfg) != "EXACT UPSTREAM TASK BYTES"

        for bad_url in (
            "file:///etc/passwd",
            "http://:8080",
            "http://127.0.0.1:notaport",
            "http://127.0.0.1:0",
            "http://user@127.0.0.1:8080",
            "http://127.0.0.1:8080?q=1",
            "http://127.0.0.1:8080#frag",
            "http://[::1",
        ):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, base_url=bad_url)
        with pytest.raises(ValidationError):
            _base_config(tmp_path, tool_surface_mode="invalid")

    @pytest.mark.asyncio
    async def test_base_url_bridging_openai_responses_seeding_and_env_restore(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://previous.example/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-1234567890")
        captured: dict[str, Any] = {}

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            captured["prompt_text"] = text
            captured["env_during_session"] = os.environ.get("OPENAI_BASE_URL")
            msg = Message(
                role="assistant",
                content=[TextContent(text="ok")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del mode
            captured["spec"] = spec
            captured["roots"] = roots
            yield fake

        cfg = _base_config(
            tmp_path,
            provider="openai",
            model="gpt-6.2-sol",
            instruction="Run exact prompt",
            tool_surface_mode="mcp_only",
            raw_instruction_only=True,
            base_url="http://127.0.0.1:41234/v1/",
            verifier_rounds=0,
            allow_ambient=False,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert captured["prompt_text"] == "Run exact prompt"
        assert captured["env_during_session"] == "http://127.0.0.1:41234/v1"
        assert all(t.startswith("mcp__desktop_") for t in captured["spec"].tools)
        assert not (set(captured["spec"].tools) & set(GUEST_WORKER_NATIVE_TOOLS))

        # Previous OPENAI_BASE_URL is restored in finally.
        assert os.environ.get("OPENAI_BASE_URL") == "https://previous.example/v1"

        # Seeded config.yml sets providers.openai.api = responses and excludes OPENAI_BASE_URL
        # from untrusted child shells.
        seeded = yaml.safe_load((Path(cfg.config_dir) / "config.yml").read_text(encoding="utf-8"))
        assert seeded["values"]["providers"]["openai"]["api"] == "responses"
        assert "OPENAI_BASE_URL" in seeded["values"]["shell_environment"]["exclude"]

    @pytest.mark.asyncio
    async def test_anthropic_base_url_bridging_and_restore_on_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        seen_url: list[str | None] = []

        @asynccontextmanager
        async def failing_opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            seen_url.append(os.environ.get("ANTHROPIC_BASE_URL"))
            raise RuntimeError("boom during open")
            yield  # pragma: no cover

        cfg = _base_config(
            tmp_path,
            provider="anthropic",
            model="claude-sonnet-5-5",
            base_url="http://127.0.0.1:45555/",
            verifier_rounds=0,
            allow_ambient=False,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=failing_opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "failed"
        assert seen_url == ["http://127.0.0.1:45555"]
        assert "ANTHROPIC_BASE_URL" not in os.environ

    def test_seed_config_dir_explicit_openai_api_mode_and_existing_config(
        self, tmp_path: Path
    ) -> None:
        cfg_dir = tmp_path / "cfg_existing"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "config.yml").write_text(
            yaml.safe_dump({"values": {"hosting": "openai", "providers": {"openai": {"x": 1}}}}),
            encoding="utf-8",
        )
        cfg = _base_config(
            tmp_path,
            config_dir=str(cfg_dir),
            provider="openai",
            model="gpt-6.2-sol",
            openai_api="responses",
        )
        _seed_config_dir(cfg, cfg_dir)
        doc = yaml.safe_load((cfg_dir / "config.yml").read_text(encoding="utf-8"))
        assert doc["values"]["providers"]["openai"] == {"x": 1, "api": "responses"}

    @pytest.mark.asyncio
    async def test_openrouter_base_url_bridging_and_real_config_to_client_wiring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx

        from local_operator.config import ConfigManager
        from local_operator.evaluation.guest_worker import (
            _bridge_provider_base_url,
            _provider_base_url_env,
            _restore_bridged_env,
        )
        from local_operator.model.configure import SessionStreamFn, build_model_spec
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.clients import OpenAICompatClient

        monkeypatch.setenv("OPENROUTER_BASE_URL", "https://prior-openrouter.example/v1")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-1234567890")
        assert _provider_base_url_env("openrouter") == "OPENROUTER_BASE_URL"

        async with httpx.AsyncClient() as http_client:
            # Case 1: Explicit openai_api="responses" opts OpenRouter into /v1/responses
            # end-to-end through ConfigManager -> build_model_spec -> SessionStreamFn ->
            # client_for_spec without polluting providers.openai, and excludes
            # OPENROUTER_BASE_URL from child shells.
            cfg_resp = _base_config(
                tmp_path / "or_resp",
                provider="openrouter",
                model="openai/gpt-6.2-sol",
                base_url="http://127.0.0.1:43211/v1/",
                openai_api="responses",
                verifier_rounds=0,
                allow_ambient=False,
            )
            env_name, prev = _bridge_provider_base_url(cfg_resp)
            try:
                assert env_name == "OPENROUTER_BASE_URL"
                assert os.environ.get("OPENROUTER_BASE_URL") == "http://127.0.0.1:43211/v1"
                _seed_config_dir(cfg_resp, Path(cfg_resp.config_dir))
                seeded = yaml.safe_load(
                    (Path(cfg_resp.config_dir) / "config.yml").read_text(encoding="utf-8")
                )
                assert seeded["values"]["providers"]["openrouter"] == {"api": "responses"}
                assert "openai" not in seeded["values"]["providers"]
                assert "OPENROUTER_BASE_URL" in seeded["values"]["shell_environment"]["exclude"]

                cm = ConfigManager(Path(cfg_resp.config_dir))
                spec = build_model_spec("openrouter", "openai/gpt-6.2-sol")
                assert spec.base_url == "http://127.0.0.1:43211/v1"
                stream = SessionStreamFn(
                    AuthStore(tmp_path / "auth_resp.json"),
                    dict(cm.config.values),
                    "or-resp-1",
                    http_client=http_client,
                )
                client = stream._client_for(spec)
                assert isinstance(client, OpenAICompatClient)
                assert client._base_url == "http://127.0.0.1:43211/v1"
                assert client._openai_api == "responses"
                assert client._provider == "openrouter"
            finally:
                _restore_bridged_env(env_name, prev)
            assert os.environ.get("OPENROUTER_BASE_URL") == "https://prior-openrouter.example/v1"

            # Case 2: Default OpenRouter (openai_api=None) keeps chat_completions and
            # does not write providers.openrouter.api, while still honoring base_url.
            cfg_default = _base_config(
                tmp_path / "or_default",
                provider="openrouter",
                model="openai/gpt-6.2-sol",
                base_url="http://127.0.0.1:43212/v1",
                openai_api=None,
                verifier_rounds=0,
                allow_ambient=False,
            )
            env_name2, prev2 = _bridge_provider_base_url(cfg_default)
            try:
                _seed_config_dir(cfg_default, Path(cfg_default.config_dir))
                seeded2 = yaml.safe_load(
                    (Path(cfg_default.config_dir) / "config.yml").read_text(encoding="utf-8")
                )
                assert "openrouter" not in seeded2["values"]["providers"]
                cm2 = ConfigManager(Path(cfg_default.config_dir))
                spec2 = build_model_spec("openrouter", "openai/gpt-6.2-sol")
                assert spec2.base_url == "http://127.0.0.1:43212/v1"
                stream2 = SessionStreamFn(
                    AuthStore(tmp_path / "auth_def.json"),
                    dict(cm2.config.values),
                    "or-def-1",
                    http_client=http_client,
                )
                client2 = stream2._client_for(spec2)
                assert isinstance(client2, OpenAICompatClient)
                assert client2._base_url == "http://127.0.0.1:43212/v1"
                assert client2._openai_api == "chat_completions"
            finally:
                _restore_bridged_env(env_name2, prev2)

        # Case 3: Existing config.yml preserves sibling keys under providers.openrouter.
        cfg_dir3 = tmp_path / "or_existing"
        cfg_dir3.mkdir(parents=True)
        (cfg_dir3 / "config.yml").write_text(
            yaml.safe_dump(
                {
                    "values": {
                        "hosting": "openrouter",
                        "providers": {"openrouter": {"provider_affinity": True}},
                    }
                }
            ),
            encoding="utf-8",
        )
        cfg3 = _base_config(
            tmp_path / "or_existing_run",
            config_dir=str(cfg_dir3),
            provider="openrouter",
            model="openai/gpt-6.2-sol",
            openai_api="responses",
        )
        _seed_config_dir(cfg3, cfg_dir3)
        doc3 = yaml.safe_load((cfg_dir3 / "config.yml").read_text(encoding="utf-8"))
        assert doc3["values"]["providers"]["openrouter"] == {
            "provider_affinity": True,
            "api": "responses",
        }
        assert "openai" not in doc3["values"]["providers"]

    @pytest.mark.asyncio
    async def test_verifier_rounds_1_allows_single_bounded_repair_without_reinspection(
        self, tmp_path: Path
    ) -> None:
        """Default verifier_rounds=1 runs ONE inspection, permits ONE bounded repair
        pass on concrete UNMET FAIL findings, does NOT run a second verifier
        inspection, and records Round-1 FAIL honestly with repair_attempted=True."""
        seen_specs: list[SessionSpec] = []

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            reply = "Repaired missing footer." if len(sess.prompts) == 2 else "Initial answer."
            msg = Message(role="assistant", content=[TextContent(text=reply)], stop_reason="stop")
            sess.emit_request(
                RequestFinalObservation(
                    request_id=f"req-{len(sess.prompts)}",
                    usage=Usage(input_tokens=100, output_tokens=20, usd_cost=0.01),
                    usage_reported=True,
                )
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="FAIL",
                findings="UNMET: Footer line missing from report.txt",
                ended_by="verdict",
                job_id="v-r1",
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del roots, mode
            seen_specs.append(spec)
            yield fake

        # Explicit outer verifier_rounds=1 disables core completion_verification
        # automatically so legacy ablation runs never double-verify.
        cfg = GuestWorkerConfig.model_validate(
            {
                "instruction": "Create report.txt with required footer",
                "provider": "anthropic",
                "model": "claude-sonnet-4-6",
                "reasoning_effort": "high",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out"),
                "config_dir": str(tmp_path / "cfg"),
                "wall_s": 600.0,
                "verifier_rounds": 1,
                "verifier_reasoning_effort": "inherit",
            }
        )
        assert cfg.verifier_rounds == 1
        assert cfg.completion_verification == "off"
        assert cfg.verifier_max_commands == 5
        assert cfg.verifier_challenge_on_inconclusive is False
        assert cfg.verifier_reasoning_effort is None
        assert cfg.verifier_repair_max_requests == 18
        assert cfg.subagent_max_requests == 20

        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert len(seen_specs) == 1
        assert seen_specs[0].respect_tool_deferral is True
        assert seen_specs[0].include_tool_intent is False
        assert seen_specs[0].include_resources_catalog is False
        assert fake.subagent_max_requests_calls == [20]
        assert fake._subagent_max_requests == 20
        assert len(fake.verify_calls) == 1
        call = fake.verify_calls[0]
        assert call["limits"].max_commands == 5
        assert call["limits"].local_tool_allowance == 0
        assert call["limits"].max_requests == 7
        assert call["limits"].wall_s == 135.0
        assert call["reasoning_effort"] is None
        # ONE repair pass ran, NO second verifier inspection, Round-1 FAIL retained honestly.
        assert len(fake.prompts) == 2
        assert "Footer line missing" in fake.prompts[1][0]
        assert len(outcome["verifier_verdicts"]) == 1
        v0 = outcome["verifier_verdicts"][0]
        assert v0["status"] == "FAIL"
        assert "UNMET: Footer line missing" in v0["findings"]
        assert v0["repair_attempted"] is True
        assert v0["repair_requests"] == 1
        assert v0["repair_budget_hit"] is False
        assert outcome["final_text"] == "Repaired missing footer."

    @pytest.mark.asyncio
    async def test_verifier_rounds_0_and_fail_without_unmet_lines_skip_repair(
        self, tmp_path: Path
    ) -> None:
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        # Case 1: verifier_rounds=0 -> neither inspection nor repair.
        fake0 = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail("verifier_rounds=0 must not inspect"),
        )

        @asynccontextmanager
        async def opener0(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake0

        cfg0 = _base_config(tmp_path / "r0", verifier_rounds=0)
        out0 = await run_guest_worker(
            cfg0, session_opener=opener0, capture_screen_fn=lambda: _png_bytes(640, 480)
        )
        assert out0["status"] == "completed"
        assert len(fake0.prompts) == 1
        assert len(fake0.verify_calls) == 0

        # Case 2: FAIL verdict lacking concrete UNMET lines does NOT trigger repair.
        fake_no_unmet = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="FAIL",
                findings="Looks incomplete without concrete unmet items.",
                ended_by="verdict",
                job_id="v-no-unmet",
            ),
        )

        @asynccontextmanager
        async def opener_nu(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_no_unmet

        cfg_nu = _base_config(tmp_path / "nu", verifier_rounds=1)
        out_nu = await run_guest_worker(
            cfg_nu, session_opener=opener_nu, capture_screen_fn=lambda: _png_bytes(640, 480)
        )
        assert out_nu["status"] == "completed"
        assert len(fake_no_unmet.prompts) == 1
        assert len(fake_no_unmet.verify_calls) == 1
        assert "repair_attempted" not in out_nu["verifier_verdicts"][0]

    @pytest.mark.asyncio
    async def test_verifier_repair_max_requests_bounds_repair_including_descendants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real Session + forkable stream during run_guest_worker: repair budget
        enforces verifier_repair_max_requests across parent + forked descendant
        without installing a second root admission policy, stops cleanly without
        entering error recovery or launching a 2nd verifier round."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
            ToolResult,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "live_cfg"))

        async def noop_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del args, signal, on_update, context
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text="content")],
            )

        read_tool = AgentTool(name="read", description="read", execute=noop_read)
        call_num = {"n": 0}

        def respond(request: ChatRequest) -> list[Any]:
            call_num["n"] += 1
            if call_num["n"] == 1:
                return [
                    StreamTextDelta(delta="Initial work complete."),
                    StreamEndEvent(stop_reason="stop"),
                ]
            # During repair: keep asking for tools so the hard repair budget fires!
            return [
                StreamTextDelta(delta=f"Repair step {call_num['n']}."),
                StreamToolCallDelta(
                    index=0,
                    id=f"rep-{call_num['n']}",
                    name="read",
                    argument_delta=json.dumps({"path": str(tmp_path / "f.txt")}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=[read_tool],
            transcript=Transcript(tmp_path / "real_sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        verify_calls: list[dict[str, Any]] = []

        async def fake_verify(**kwargs: Any) -> VerifierVerdict:
            verify_calls.append(kwargs)
            return VerifierVerdict(
                status="FAIL",
                findings="UNMET: Header missing.",
                ended_by="verdict",
                job_id="v-real-1",
            )

        monkeypatch.setattr(real_session, "verify_completion", fake_verify)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        # verifier_rounds=2 + max_usd=5.0 (root admission active!) + repair cap=2.
        cfg = _base_config(
            tmp_path / "bounded_repair",
            max_usd=5.0,
            verifier_rounds=2,
            verifier_repair_max_requests=2,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        # 1 initial turn + 2 bounded repair requests = 3 total provider calls!
        assert len(stream.requests) == 3
        assert real_session._subagent_max_requests == 20
        # Root spend admission remained active and ran FIRST on all 4 attempts
        # (3 dispatched + 1 declined by scoped budget before dispatch, with root
        # cleanup executed).
        assert len(stream.root_admission_calls) == 4
        # Repair hit budget -> stopped cleanly without triggering Round 2 inspection!
        assert len(verify_calls) == 1
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "repair-request-budget"
        v0 = outcome["verifier_verdicts"][0]
        assert v0["status"] == "FAIL"
        assert v0["repair_attempted"] is True
        assert v0["repair_requests"] == 2
        assert v0["repair_budget_hit"] is True
        # Scoped budget cleaned up after repair exited.
        assert stream._scoped_request_budgets == []

    def test_new_budget_and_effort_config_validators(self, tmp_path: Path) -> None:
        for bad in (0, -1, True, False):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, verifier_repair_max_requests=bad)
            with pytest.raises(ValidationError):
                _base_config(tmp_path, subagent_max_requests=bad)
        cfg_blank = _base_config(tmp_path, verifier_reasoning_effort="   ")
        assert cfg_blank.verifier_reasoning_effort is None
        cfg_inherit = _base_config(tmp_path, verifier_reasoning_effort="INHERIT")
        assert cfg_inherit.verifier_reasoning_effort is None
        cfg_medium = _base_config(tmp_path, verifier_reasoning_effort="medium")
        assert cfg_medium.verifier_reasoning_effort == "medium"
        cfg_adaptive = _base_config(tmp_path, verifier_reasoning_effort=" ADAPTIVE ")
        assert cfg_adaptive.verifier_reasoning_effort == "adaptive"
        kickoff = build_kickoff_prompt(cfg_inherit)
        assert "hub, jobs" not in kickoff
        assert "agent, team" not in kickoff
        cfg_none = _base_config(
            tmp_path, verifier_repair_max_requests=None, subagent_max_requests=None
        )
        assert cfg_none.verifier_repair_max_requests is None
        assert cfg_none.subagent_max_requests is None

    @pytest.mark.asyncio
    async def test_repair_budget_zero_remaining_skips_backoff_and_continuation_on_transient_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R1-m2: when the final allowed repair request fails with a transient
        upstream error (``remaining == 0``, ``exhausted == False``),
        ``_prompt_with_recovery`` must NOT sleep backoff or append a futile
        continuation prompt."""
        import local_operator.evaluation.guest_worker as gw_mod

        sleep_calls: list[float] = []
        orig_sleep = gw_mod.asyncio.sleep

        async def tracked_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
            sleep_calls.append(delay)
            return await orig_sleep(0.0, *args, **kwargs)

        monkeypatch.setattr(gw_mod.asyncio, "sleep", tracked_sleep)

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del images
            if len(sess.prompts) == 1:
                sess.emit_request(
                    RequestFinalObservation(
                        request_id="req-init",
                        usage=Usage(input_tokens=100, output_tokens=20, usd_cost=0.01),
                        usage_reported=True,
                    )
                )
                msg = Message(
                    role="assistant",
                    content=[TextContent(text="Initial done.")],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))
                return
            # Repair turn: admit against active repair_budget (uses the single
            # allowed request so remaining == 0 while exhausted is still False),
            # then fail with a transient 503 upstream error.
            assert "Footer missing" in text
            for budget in list(sess._scoped_budgets):
                finish, _rollback = budget.admit("req-repair-1")
                finish()
            sess.emit_request(
                RequestFinalObservation(
                    request_id="req-repair-1",
                    usage=Usage(input_tokens=100, output_tokens=0, usd_cost=0.01),
                    usage_reported=True,
                )
            )
            err_msg = Message(
                role="assistant",
                content=[],
                stop_reason="error",
            )
            sess.emit_event(MessageEndEvent(message=err_msg))
            sess.emit_event(AgentEndEvent(messages=[err_msg], error="HTTP 503 Service Unavailable"))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: VerifierVerdict(
                status="FAIL",
                findings="UNMET: Footer missing.",
                ended_by="verdict",
                job_id="v-transient",
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "transient_budget_zero",
            verifier_rounds=1,
            verifier_repair_max_requests=1,
            recoverable_retry_backoff_s=30.0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        assert sleep_calls == [], f"unexpected transient backoff sleep: {sleep_calls}"
        # Only kickoff + repair challenge (no futile continuation prompt appended).
        assert len(fake.prompts) == 2
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "repair-request-budget"
        v0 = outcome["verifier_verdicts"][0]
        assert v0["repair_attempted"] is True
        assert v0["repair_requests"] == 1
        assert v0["repair_budget_hit"] is True

    @pytest.mark.asyncio
    async def test_guest_worker_configures_subagent_max_requests_on_session_and_skips_when_none(
        self, tmp_path: Path
    ) -> None:
        """``run_guest_worker`` applies ``subagent_max_requests`` via
        ``session.set_subagent_max_requests`` before the first prompt when
        non-None, and leaves the session untouched when ``None``."""
        seen_in_prompt: list[int | None] = []

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            seen_in_prompt.append(sess._subagent_max_requests)
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake_capped = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener_capped(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_capped

        cfg_capped = _base_config(
            tmp_path / "subagent_capped",
            verifier_rounds=0,
            subagent_max_requests=12,
        )
        out_capped = await run_guest_worker(
            cfg_capped,
            session_opener=opener_capped,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_capped["status"] == "completed"
        assert fake_capped.subagent_max_requests_calls == [12]
        assert fake_capped._subagent_max_requests == 12
        assert seen_in_prompt == [12]

        seen_in_prompt.clear()
        fake_unbounded = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener_unbounded(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_unbounded

        cfg_unbounded = _base_config(
            tmp_path / "subagent_unbounded",
            verifier_rounds=0,
            subagent_max_requests=None,
        )
        out_unbounded = await run_guest_worker(
            cfg_unbounded,
            session_opener=opener_unbounded,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_unbounded["status"] == "completed"
        assert fake_unbounded.subagent_max_requests_calls == []
        assert fake_unbounded._subagent_max_requests is None
        assert seen_in_prompt == [None]

    def test_seed_config_dir_sets_dedicated_vm_memory_physical_cap_without_clobbering(
        self, tmp_path: Path
    ) -> None:
        cfg_fresh = _base_config(tmp_path / "fresh")
        fresh_dir = Path(cfg_fresh.config_dir)
        _seed_config_dir(cfg_fresh, fresh_dir)
        raw_fresh = yaml.safe_load((fresh_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_fresh["values"]["bash"]["memory"]["physical_cap_fraction"] == 0.75

        # Pre-existing explicit caller value is preserved verbatim.
        cfg_existing = _base_config(tmp_path / "existing")
        existing_dir = Path(cfg_existing.config_dir)
        existing_dir.mkdir(parents=True, exist_ok=True)
        (existing_dir / "config.yml").write_text(
            yaml.safe_dump({"values": {"bash": {"memory": {"physical_cap_fraction": 0.5}}}}),
            encoding="utf-8",
        )
        _seed_config_dir(cfg_existing, existing_dir)
        raw_existing = yaml.safe_load((existing_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_existing["values"]["bash"]["memory"]["physical_cap_fraction"] == 0.5

    def test_seed_config_dir_disables_anthropic_1h_cache_without_clobbering(
        self, tmp_path: Path
    ) -> None:
        from local_operator.config import ConfigManager

        cfg_fresh = _base_config(tmp_path / "fresh_ttl")
        fresh_dir = Path(cfg_fresh.config_dir)
        _seed_config_dir(cfg_fresh, fresh_dir)
        raw_fresh = yaml.safe_load((fresh_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_fresh["values"]["providers"]["anthropic"]["cache_ttl_1h_min_context_tokens"] == 0
        cm = ConfigManager(fresh_dir)
        providers_cfg = cm.get_config_value("providers", {})
        assert providers_cfg["anthropic"]["cache_ttl_1h_min_context_tokens"] == 0

        # Merges into pre-existing config.yml without clobbering sibling keys.
        cfg_merge = _base_config(tmp_path / "merge_ttl")
        merge_dir = Path(cfg_merge.config_dir)
        merge_dir.mkdir(parents=True, exist_ok=True)
        (merge_dir / "config.yml").write_text(
            yaml.safe_dump({"values": {"providers": {"anthropic": {"custom_flag": True}}}}),
            encoding="utf-8",
        )
        _seed_config_dir(cfg_merge, merge_dir)
        raw_merge = yaml.safe_load((merge_dir / "config.yml").read_text(encoding="utf-8"))
        assert raw_merge["values"]["providers"]["anthropic"] == {
            "custom_flag": True,
            "cache_ttl_1h_min_context_tokens": 0,
        }

        # Preserves explicit pre-existing cache_ttl_1h_min_context_tokens override.
        cfg_override = _base_config(tmp_path / "override_ttl")
        override_dir = Path(cfg_override.config_dir)
        override_dir.mkdir(parents=True, exist_ok=True)
        (override_dir / "config.yml").write_text(
            yaml.safe_dump(
                {
                    "values": {
                        "providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 200000}}
                    }
                }
            ),
            encoding="utf-8",
        )
        _seed_config_dir(cfg_override, override_dir)
        raw_override = yaml.safe_load((override_dir / "config.yml").read_text(encoding="utf-8"))
        assert (
            raw_override["values"]["providers"]["anthropic"]["cache_ttl_1h_min_context_tokens"]
            == 200000
        )

    def test_warm_audit_config_validation_and_cli_flag_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import local_operator.evaluation.guest_worker as gw_mod

        cfg_defaults = GuestWorkerConfig.model_validate(
            {
                "instruction": "Do the task",
                "provider": "anthropic",
                "model": "claude-sonnet-4-6",
                "output_dir": str(tmp_path / "out_def"),
                "config_dir": str(tmp_path / "cfg_def"),
            }
        )
        assert cfg_defaults.warm_audit_rounds == 0
        assert cfg_defaults.verifier_rounds == 0
        assert cfg_defaults.completion_verification == "auto"
        assert cfg_defaults.verifier_reasoning_effort == "adaptive"
        assert cfg_defaults.verifier_max_commands == 5
        assert cfg_defaults.verifier_wall_s == 135.0
        assert cfg_defaults.warm_audit_only_on_caveats is False
        assert cfg_defaults.warm_audit_require_tool_check is True
        assert cfg_defaults.warm_audit_max_requests == 14
        assert cfg_defaults.warm_audit_clean_max_requests == 10

        for bad_rounds in (-1, 3, True, False):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, warm_audit_rounds=bad_rounds)
        for bad_only_caveats in (1, 0, "true", "false"):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, warm_audit_only_on_caveats=bad_only_caveats)
        for bad_req_tool in (1, 0, "true", "false"):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, warm_audit_require_tool_check=bad_req_tool)
        for bad_max_req in (0, -1, 25, True, False):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, warm_audit_max_requests=bad_max_req)
        for bad_clean_req in (0, -1, 25, True, False):
            with pytest.raises(ValidationError):
                _base_config(tmp_path, warm_audit_clean_max_requests=bad_clean_req)

        parser = build_parser()
        assert parser.parse_args(["--config", "c.json"]).warm_audit_rounds is None
        assert parser.parse_args(["--config", "c.json"]).warm_audit_clean_max_requests is None
        assert parser.parse_args(["--config", "c.json"]).warm_audit_only_on_caveats is None
        assert (
            parser.parse_args(
                ["--config", "c.json", "--no-warm-audit-only-on-caveats"]
            ).warm_audit_only_on_caveats
            is False
        )
        assert (
            parser.parse_args(
                ["--config", "c.json", "--warm-audit-only-on-caveats"]
            ).warm_audit_only_on_caveats
            is True
        )
        assert (
            parser.parse_args(["--config", "c.json", "--warm-audit-rounds", "0"]).warm_audit_rounds
            == 0
        )
        assert (
            parser.parse_args(["--config", "c.json", "--warm-audit-rounds", "2"]).warm_audit_rounds
            == 2
        )
        assert (
            parser.parse_args(
                ["--config", "c.json", "--no-warm-audit-require-tool-check"]
            ).warm_audit_require_tool_check
            is False
        )
        assert (
            parser.parse_args(
                ["--config", "c.json", "--warm-audit-require-tool-check"]
            ).warm_audit_require_tool_check
            is True
        )
        assert (
            parser.parse_args(
                ["--config", "c.json", "--warm-audit-clean-max-requests", "4"]
            ).warm_audit_clean_max_requests
            == 4
        )

        seen_configs: list[GuestWorkerConfig] = []

        async def fake_run(config: GuestWorkerConfig) -> dict[str, Any]:
            seen_configs.append(config)
            return {"status": "completed"}

        monkeypatch.setattr(gw_mod, "_run_with_sigterm", fake_run)

        cfg_default_path = tmp_path / "warm_default.json"
        cfg_default_path.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out_wd"),
                    "config_dir": str(tmp_path / "cfg_wd"),
                }
            ),
            encoding="utf-8",
        )
        cfg_zero_path = tmp_path / "warm_zero.json"
        cfg_zero_path.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "output_dir": str(tmp_path / "out_wz"),
                    "config_dir": str(tmp_path / "cfg_wz"),
                    "warm_audit_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

        assert main(["--config", str(cfg_default_path)]) == 0
        assert main(["--config", str(cfg_default_path), "--warm-audit-rounds", "0"]) == 0
        assert main(["--config", str(cfg_zero_path)]) == 0
        assert (
            main(
                [
                    "--config",
                    str(cfg_zero_path),
                    "--warm-audit-rounds",
                    "2",
                    "--warm-audit-clean-max-requests",
                    "3",
                    "--warm-audit-only-on-caveats",
                    "--no-warm-audit-require-tool-check",
                ]
            )
            == 0
        )
        # Invalid CLI override fails cleanly with exit code 2 via Pydantic validation.
        assert (
            main(["--config", str(cfg_default_path), "--warm-audit-clean-max-requests", "99"]) == 2
        )
        assert [c.warm_audit_rounds for c in seen_configs] == [0, 0, 0, 2]
        assert [c.warm_audit_clean_max_requests for c in seen_configs] == [10, 10, 10, 3]
        assert [c.warm_audit_only_on_caveats for c in seen_configs] == [False, False, False, True]
        assert [c.warm_audit_require_tool_check for c in seen_configs] == [True, True, True, False]

    @pytest.mark.asyncio
    async def test_warm_completion_audit_runs_in_same_session_with_caveats(
        self, tmp_path: Path
    ) -> None:
        observed_budgets: list[int] = []

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            if len(sess.prompts) == 1:
                for idx in range(4):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                msg = Message(
                    role="assistant",
                    content=[
                        TextContent(
                            text=(
                                "Mostly done, though the chart still looks off and "
                                "I didn't verify the saved file."
                            )
                        )
                    ],
                    stop_reason="stop",
                )
            else:
                observed_budgets.append(len(sess._scoped_budgets))
                assert len(sess._scoped_budgets) == 1
                assert sess._scoped_budgets[0].max_requests == 7
                sess.emit_event(
                    ToolExecutionEndEvent(
                        tool_call_id="tc-audit-1",
                        tool_name="bash",
                        result=ToolResult(
                            tool_call_id="tc-audit-1",
                            tool_name="bash",
                            content=[TextContent(text="verified")],
                        ),
                    )
                )
                msg = Message(
                    role="assistant",
                    content=[
                        TextContent(
                            text="Fixed the chart alignment and verified the persisted file."
                        )
                    ],
                    stop_reason="stop",
                )
            sess.emit_request(
                RequestFinalObservation(
                    request_id=f"req-{len(sess.prompts)}",
                    usage=Usage(input_tokens=400, output_tokens=80, usd_cost=0.01),
                    usage_reported=True,
                )
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail("cold verifier must not run when verifier_rounds=0"),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "warm_audit_happy",
            verifier_rounds=0,
            warm_audit_rounds=1,
            warm_audit_max_requests=7,
            wall_s=600.0,
            max_usd=2.0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        assert outcome["status"] == "completed"
        assert len(fake.prompts) == 2
        assert fake.prompts[1][1] is None
        assert "unresolved defect(s)/unverified item(s)" in fake.prompts[1][0]
        assert "screenshot" in fake.prompts[1][0].lower()
        assert observed_budgets == [1]
        assert fake._scoped_budgets == []
        assert outcome["warm_audit_triggered"] is True
        assert outcome["warm_audit_rounds_completed"] == 1
        assert outcome["warm_audit_caveats_detected"] == ["still looks off", "didn't verify"]
        assert outcome["warm_audit_tool_nudge_triggered"] is False
        assert outcome["warm_audit_tool_calls"] == 1
        assert outcome["final_text"] == "Fixed the chart alignment and verified the persisted file."

    @pytest.mark.asyncio
    async def test_warm_completion_audit_skips_for_verifier_trivial_and_low_budget(
        self, tmp_path: Path
    ) -> None:
        def make_prompt_handler(*, tool_calls: int, usd_cost: float = 0.01) -> Callable[..., None]:
            def _on_prompt(
                sess: FakeSession, text: str, images: Sequence[ImageContent] | None
            ) -> None:
                del text, images
                for idx in range(tool_calls):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                sess.emit_request(
                    RequestFinalObservation(
                        request_id=f"req-{len(sess.prompts)}",
                        usage=Usage(input_tokens=300, output_tokens=50, usd_cost=usd_cost),
                        usage_reported=True,
                    )
                )
                msg = Message(
                    role="assistant",
                    content=[TextContent(text="Finished, though I didn't verify it.")],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))

            return _on_prompt

        # 1) verifier_rounds > 0 -> skips warm audit so both never double-fire.
        fake_ver = FakeSession(
            on_prompt=make_prompt_handler(tool_calls=5),
            on_verify=lambda **_: VerifierVerdict(
                status="PASS", findings="ok", ended_by="verdict", job_id="v-skip-warm"
            ),
        )

        @asynccontextmanager
        async def opener_ver(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_ver

        out_ver = await run_guest_worker(
            _base_config(tmp_path / "skip_ver", verifier_rounds=1, warm_audit_rounds=1),
            session_opener=opener_ver,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_ver["warm_audit_triggered"] is False
        assert out_ver["warm_audit_rounds_completed"] == 0
        assert len(fake_ver.prompts) == 1
        assert len(fake_ver.verify_calls) == 1

        # 2) Trivial task (2 tool calls < 3) -> skips warm audit.
        fake_trivial = FakeSession(on_prompt=make_prompt_handler(tool_calls=2))

        @asynccontextmanager
        async def opener_trivial(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_trivial

        out_trivial = await run_guest_worker(
            _base_config(tmp_path / "skip_trivial", verifier_rounds=0, warm_audit_rounds=1),
            session_opener=opener_trivial,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_trivial["warm_audit_triggered"] is False
        assert len(fake_trivial.prompts) == 1

        # 3) Low remaining USD ($0.20 < $0.35) -> skips warm audit.
        fake_usd = FakeSession(on_prompt=make_prompt_handler(tool_calls=5, usd_cost=0.30))

        @asynccontextmanager
        async def opener_usd(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_usd

        out_usd = await run_guest_worker(
            _base_config(
                tmp_path / "skip_usd",
                verifier_rounds=0,
                warm_audit_rounds=1,
                max_usd=0.50,
            ),
            session_opener=opener_usd,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_usd["warm_audit_triggered"] is False
        assert len(fake_usd.prompts) == 1

        # 4) Low remaining wall time (60 s < 90 s) -> skips warm audit.
        fake_wall = FakeSession(on_prompt=make_prompt_handler(tool_calls=5))

        @asynccontextmanager
        async def opener_wall(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_wall

        out_wall = await run_guest_worker(
            _base_config(
                tmp_path / "skip_wall",
                verifier_rounds=0,
                warm_audit_rounds=1,
                wall_s=60.0,
            ),
            session_opener=opener_wall,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert out_wall["warm_audit_triggered"] is False
        assert len(fake_wall.prompts) == 1

    @pytest.mark.asyncio
    async def test_warm_audit_runs_on_real_session_and_bounds_request_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real Session + ForkableBudgetStream: warm audit executes in the SAME
        session after >= 3 real tool calls and stops cleanly at warm_audit_max_requests."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "warm_real_cfg"))

        async def noop_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del args, signal, on_update, context
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text="ok")],
            )

        read_tool = AgentTool(name="read", description="read", execute=noop_read)
        call_num = {"n": 0}

        def respond(request: ChatRequest) -> list[Any]:
            del request
            call_num["n"] += 1
            if call_num["n"] == 1:
                # Emit 3 parallel read tool calls in turn 1 -> 3 executed tools.
                return [
                    StreamToolCallDelta(
                        index=idx,
                        id=f"init-{idx}",
                        name="read",
                        argument_delta=json.dumps({"path": str(tmp_path / f"f{idx}.txt")}),
                    )
                    for idx in range(3)
                ] + [StreamEndEvent(stop_reason="toolUse")]
            if call_num["n"] == 2:
                return [
                    StreamTextDelta(delta="Draft done, though I left it unfixed."),
                    StreamEndEvent(stop_reason="stop"),
                ]
            # During warm audit: keep calling tools so warm_audit_max_requests=2 fires.
            return [
                StreamTextDelta(delta=f"Audit step {call_num['n']}."),
                StreamToolCallDelta(
                    index=0,
                    id=f"aud-{call_num['n']}",
                    name="read",
                    argument_delta=json.dumps({"path": str(tmp_path / "check.txt")}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=[read_tool],
            transcript=Transcript(tmp_path / "warm_real_sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable", "env"],
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = _base_config(
            tmp_path / "warm_real",
            verifier_rounds=0,
            warm_audit_rounds=1,
            warm_audit_max_requests=2,
            wall_s=600.0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        # 2 initial requests (3 tool calls + draft answer) + 2 bounded warm-audit requests = 4.
        assert len(stream.requests) == 4
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "warm-audit-request-budget"
        assert outcome["warm_audit_triggered"] is True
        assert outcome["warm_audit_rounds_completed"] == 1
        assert outcome["warm_audit_caveats_detected"] == ["left it unfixed"]
        assert stream._scoped_request_budgets == []

    @pytest.mark.asyncio
    async def test_soft_wrapup_steer_fires_for_long_wall_and_skips_short_wall(
        self, tmp_path: Path
    ) -> None:
        # 1) Long wall (>= min_wall_for_wrapup_steer_s) steers live active turn.
        async def wait_for_steer(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            for _ in range(200):
                if sess.steers:
                    break
                await asyncio.sleep(0.01)
            msg = Message(
                role="assistant",
                content=[TextContent(text="Flushed and saved.")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake_long = FakeSession(on_prompt=wait_for_steer)

        @asynccontextmanager
        async def opener_long(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_long

        png_payload = _png_bytes(64, 64)
        cfg_long = _base_config(tmp_path / "wrapup_long", wall_s=3.0, verifier_rounds=0)
        out_long = await run_guest_worker(
            cfg_long,
            session_opener=opener_long,
            capture_screen_fn=lambda: png_payload,
            wrapup_steer_lead_s=2.75,
            min_wall_for_wrapup_steer_s=1.0,
        )
        assert out_long["status"] == "completed"
        assert len(fake_long.steers) == 1
        steer_text, steer_kwargs = fake_long.steers[0]
        assert "Approaching time limit (~3 min left)" in steer_text
        assert "save/flush all open deliverables to disk" in steer_text
        assert steer_kwargs == {
            "harness_injected": True,
            "owner_typed": False,
            "delivery": "queue",
        }

        # 2) Short wall (< min_wall_for_wrapup_steer_s) does NOT schedule wrap-up steer.
        async def short_turn(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            await asyncio.sleep(0.08)
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake_short = FakeSession(on_prompt=short_turn)

        @asynccontextmanager
        async def opener_short(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_short

        cfg_short = _base_config(tmp_path / "wrapup_short", wall_s=0.80, verifier_rounds=0)
        out_short = await run_guest_worker(
            cfg_short,
            session_opener=opener_short,
            capture_screen_fn=lambda: png_payload,
            wrapup_steer_lead_s=0.60,
            min_wall_for_wrapup_steer_s=1.0,
        )
        assert out_short["status"] == "completed"
        assert fake_short.steers == []

    @pytest.mark.asyncio
    async def test_bounded_wall_teardown_survives_hung_prompt_aexit_and_screenshot(
        self, tmp_path: Path
    ) -> None:
        """Negative control: even when session.prompt ignores session.abort(),
        context.__aexit__ hangs, AND final screenshot capture blocks forever,
        bounded timeouts guarantee a fast, clean wall_timeout exit with outcome.json."""
        import threading
        import time

        unblock_screenshot = threading.Event()
        screenshot_calls = {"n": 0}
        png_payload = _png_bytes(64, 64)

        def hanging_screenshot() -> bytes:
            screenshot_calls["n"] += 1
            if screenshot_calls["n"] == 1:
                return png_payload
            unblock_screenshot.wait(timeout=30.0)
            return png_payload

        hung_entered = asyncio.Event()

        async def hung_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            hung_entered.set()
            # Deliberately ignore sess.aborted_reason and hang until force-cancelled.
            await asyncio.sleep(60.0)

        fake = FakeSession(
            on_prompt=hung_prompt,
            on_verify=lambda **_: pytest.fail("verifier must not run after wall timeout"),
        )

        class HangingContext:
            async def __aenter__(self) -> FakeSession:
                return fake

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb
                await asyncio.sleep(60.0)

        cfg = _base_config(
            tmp_path / "hung_teardown",
            wall_s=0.15,
            verifier_rounds=1,
            max_usd=1.0,
        )
        cfg_dir = Path(cfg.config_dir)
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "credentials.env").write_text("SECRET=1\n", encoding="utf-8")

        started = time.monotonic()
        try:
            outcome = await run_guest_worker(
                cfg,
                session_opener=lambda spec, *, roots, mode="own": HangingContext(),
                capture_screen_fn=hanging_screenshot,
                wall_abort_grace_s=0.08,
                teardown_timeout_s=0.08,
            )
        finally:
            unblock_screenshot.set()

        elapsed = time.monotonic() - started
        assert hung_entered.is_set()
        assert elapsed < 2.0, f"bounded teardown took too long: {elapsed:.2f}s"
        assert fake.aborted_reason == "guest worker wall budget"
        assert outcome["status"] == "wall_timeout"
        assert outcome["terminal_reason"] == "wall-timeout"
        assert outcome["final_screen"] is None
        assert outcome["verifier_verdicts"] == []
        # Request & admission observers detached even after __aexit__ timeout.
        assert fake._request_handlers == []
        assert fake._admission is None
        # Sensitive files cleaned and authoritative outcome.json written cleanly.
        assert not (cfg_dir / "credentials.env").exists()
        persisted = json.loads((Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "wall_timeout"
        assert persisted["terminal_reason"] == "wall-timeout"

    @pytest.mark.asyncio
    async def test_cancel_during_initial_screenshot_cancels_wall_and_wrapup_timers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MAJOR-1 regression: cancelling while initial screenshot capture is
        still running must cancel both wall_timer and wrapup_timer cleanly."""
        import threading

        loop = asyncio.get_running_loop()
        orig_call_later = loop.call_later
        created_handles: list[asyncio.TimerHandle] = []

        def tracking_call_later(
            delay: float, callback: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> asyncio.TimerHandle:
            handle = orig_call_later(delay, callback, *args, **kwargs)
            if getattr(callback, "__name__", "") in {
                "_on_wall",
                "_on_convergence_steer",
                "_on_wrapup_steer",
            }:
                created_handles.append(handle)
            return handle

        monkeypatch.setattr(loop, "call_later", tracking_call_later)

        in_screenshot = threading.Event()
        release_screenshot = threading.Event()
        shot_calls = {"n": 0}

        def slow_initial_screenshot() -> bytes:
            shot_calls["n"] += 1
            if shot_calls["n"] == 1:
                in_screenshot.set()
                release_screenshot.wait(timeout=10.0)
            return _png_bytes(640, 480)

        fake = FakeSession(
            on_prompt=lambda *_a: pytest.fail("prompt must not start after pre-turn cancel")
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "cancel_init_shot", wall_s=1800.0, verifier_rounds=0)
        task = asyncio.create_task(
            run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=slow_initial_screenshot,
                teardown_timeout_s=0.1,
            )
        )
        try:
            for _ in range(200):
                if in_screenshot.is_set():
                    break
                await asyncio.sleep(0.01)
            assert in_screenshot.is_set()
            assert len(created_handles) == 3
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release_screenshot.set()

        assert all(handle.cancelled() for handle in created_handles), created_handles
        persisted = json.loads((Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["terminal_reason"] == "CancelledError"

    def test_synchronous_abort_cancel_of_prompt_task_records_wall_timeout_and_exit_zero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MAJOR-2a regression: when session.abort() synchronously cancels
        prompt_task on the same tick _on_wall() fires (so prompt_task is in
        done), guest_worker records status='wall_timeout' and CLI exits 0."""
        import local_operator.evaluation.guest_worker as gw_mod

        prompt_task_ref: dict[str, asyncio.Task[Any] | None] = {"task": None}

        async def blocking_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            prompt_task_ref["task"] = asyncio.current_task()
            await asyncio.sleep(30.0)

        class SyncAbortCancelSession(FakeSession):
            def abort(self, reason: str = "") -> None:
                super().abort(reason)
                task = prompt_task_ref["task"]
                if task is not None and not task.done():
                    task.cancel()

        fake = SyncAbortCancelSession(on_prompt=blocking_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        out_dir = tmp_path / "sync_abort_out"
        cfg_file = tmp_path / "sync_abort_cli.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "instruction": "Do the task",
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-6",
                    "output_dir": str(out_dir),
                    "config_dir": str(tmp_path / "sync_abort_cfg"),
                    "cwd": str(tmp_path),
                    "wall_s": 0.20,
                    "verifier_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

        png_payload = _png_bytes(64, 64)
        monkeypatch.setattr(gw_mod.sdk, "open_session", opener)
        monkeypatch.setattr(gw_mod, "capture_screen_local", lambda: png_payload)
        exit_code = main(["--config", str(cfg_file)])
        assert exit_code == 0
        assert prompt_task_ref["task"] is not None
        assert fake.aborted_reason == "guest worker wall budget"
        persisted = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "wall_timeout"
        assert persisted["terminal_reason"] == "wall-timeout"

    @pytest.mark.asyncio
    async def test_external_cancel_during_wall_cancel_drain_propagates_cancelled_error(
        self, tmp_path: Path
    ) -> None:
        """MAJOR-2b regression: external task cancellation (SIGTERM) arriving
        during the post-grace cancel_drain_s await must propagate CancelledError
        rather than being swallowed."""
        in_drain = asyncio.Event()
        release_drain = asyncio.Event()

        async def stubborn_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            try:
                # Ignore session.abort() until grace timeout triggers prompt_task.cancel().
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                in_drain.set()
                # Hold briefly inside cleanup so external cancel lands during cancel_drain_s.
                try:
                    await asyncio.wait_for(release_drain.wait(), timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
                raise

        fake = FakeSession(on_prompt=stubborn_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        png_payload = _png_bytes(64, 64)
        cfg = _base_config(tmp_path / "sigterm_drain", wall_s=0.25, verifier_rounds=0)
        worker_task = asyncio.create_task(
            run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: png_payload,
                wall_abort_grace_s=0.05,
                teardown_timeout_s=2.0,
            )
        )
        try:
            await asyncio.wait_for(in_drain.wait(), timeout=3.0)
            worker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker_task
        finally:
            release_drain.set()

        persisted = json.loads((Path(cfg.output_dir) / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["terminal_reason"] == "CancelledError"

    @pytest.mark.asyncio
    async def test_wrapup_steer_skips_when_session_is_not_streaming(self, tmp_path: Path) -> None:
        """MINOR-3 regression: _on_wrapup_steer checks session._is_streaming so
        a timer firing right at turn completion does not wake an idle session."""

        async def non_streaming_tail(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            # Simulate Session having cleared _is_streaming right before returning,
            # while remaining inside session.prompt past wrapup_delay (~0.15s).
            setattr(sess, "_is_streaming", False)
            await asyncio.sleep(0.35)
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(on_prompt=non_streaming_tail)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        png_payload = _png_bytes(64, 64)
        cfg = _base_config(tmp_path / "wrapup_idle", wall_s=3.0, verifier_rounds=0)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: png_payload,
            wrapup_steer_lead_s=2.85,
            min_wall_for_wrapup_steer_s=1.0,
        )
        assert outcome["status"] == "completed"
        assert fake.steers == []

    @pytest.mark.asyncio
    async def test_warm_audit_rounds_2_stops_after_clean_round_1_and_retries_only_on_caveats(
        self, tmp_path: Path
    ) -> None:
        """With warm_audit_rounds=2, a clean Round 1 (even after verification tool
        calls) stops immediately at 1 round, while a Round 1 that still admits a
        caveat triggers Round 2."""

        def _make_handler(round1_text: str) -> Callable[..., None]:
            def _on_prompt(
                sess: FakeSession, text: str, images: Sequence[ImageContent] | None
            ) -> None:
                del text, images
                turn = len(sess.prompts)
                n_tools = 4 if turn == 1 else 1
                for idx in range(n_tools):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-{turn}-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-{turn}-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                sess.emit_request(
                    RequestFinalObservation(
                        request_id=f"req-{turn}",
                        usage=Usage(input_tokens=300, output_tokens=50, usd_cost=0.01),
                        usage_reported=True,
                    )
                )
                if turn == 1:
                    reply = "Initial pass complete."
                elif turn == 2:
                    reply = round1_text
                else:
                    reply = "Fixed the remaining gap and verified all deliverables."
                msg = Message(
                    role="assistant", content=[TextContent(text=reply)], stop_reason="stop"
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))

            return _on_prompt

        # Case 0: Explicit caveat-only mode skips warm audit completely on a clean draft.
        fake_skip = FakeSession(
            on_prompt=_make_handler("Verified every persisted deliverable; all requirements pass.")
        )

        @asynccontextmanager
        async def opener_skip(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_skip

        out_skip = await run_guest_worker(
            _base_config(
                tmp_path / "warm_caveat_only_skip_clean",
                verifier_rounds=0,
                warm_audit_rounds=2,
                warm_audit_only_on_caveats=True,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_skip,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert out_skip["warm_audit_triggered"] is False
        assert out_skip["warm_audit_rounds_completed"] == 0
        assert len(fake_skip.prompts) == 1

        # Case A: Default (warm_audit_only_on_caveats=False) runs Round 1 and exits at 1 round.
        fake_clean = FakeSession(
            on_prompt=_make_handler("Verified every persisted deliverable; all requirements pass.")
        )

        @asynccontextmanager
        async def opener_clean(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_clean

        out_clean = await run_guest_worker(
            _base_config(
                tmp_path / "warm2_clean",
                verifier_rounds=0,
                warm_audit_rounds=2,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_clean,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert out_clean["warm_audit_triggered"] is True
        assert out_clean["warm_audit_rounds_completed"] == 1
        assert len(fake_clean.prompts) == 2

        # Case B: Round 1 still admits an unresolved caveat -> triggers Round 2.
        fake_cav = FakeSession(
            on_prompt=_make_handler("Checked outputs, though Slide 3's totals were not saved.")
        )

        @asynccontextmanager
        async def opener_cav(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_cav

        out_cav = await run_guest_worker(
            _base_config(
                tmp_path / "warm2_cav",
                verifier_rounds=0,
                warm_audit_rounds=2,
                warm_audit_only_on_caveats=False,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_cav,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert out_cav["warm_audit_triggered"] is True
        assert out_cav["warm_audit_rounds_completed"] == 2
        assert "were not saved" in out_cav["warm_audit_caveats_detected"]
        assert len(fake_cav.prompts) == 3

    @pytest.mark.asyncio
    async def test_warm_audit_uses_clean_request_cap_and_disables_economic_compaction(
        self, tmp_path: Path
    ) -> None:
        """Clean-draft warm audit uses min(warm_audit_max_requests, warm_audit_clean_max_requests),
        caveat-driven rounds keep full warm_audit_max_requests, and guest_worker disables
        discretionary turn-end economic compaction on the opened session."""
        observed_caps: list[int] = []
        economic_toggles: list[bool] = []

        class _TrackingSession(FakeSession):
            def set_economic_compaction_enabled(self, enabled: bool) -> None:
                economic_toggles.append(enabled)

            def install_scoped_request_budget(self, budget: Any) -> Callable[[], None]:
                observed_caps.append(int(budget.max_requests))
                return super().install_scoped_request_budget(budget)

        call_idx = 0

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            nonlocal call_idx
            del text, images
            call_idx += 1
            if call_idx == 1:
                for step in range(4):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-{step}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-{step}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                            is_error=False,
                        )
                    )
                msg = Message(
                    role="assistant",
                    content=[
                        TextContent(
                            text="Completed and saved cleanly with all requirements verified."
                        )
                    ],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))
            elif call_idx == 2:
                # Round 1 emits a caveat so Round 2 runs with the caveat cap.
                msg = Message(
                    role="assistant",
                    content=[
                        TextContent(
                            text="Checked deliverables, though Slide 3's totals were not saved."
                        )
                    ],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))
            else:
                sess.emit_event(
                    ToolExecutionEndEvent(
                        tool_call_id="tc-r2-fix",
                        tool_name="bash",
                        result=ToolResult(
                            tool_call_id="tc-r2-fix",
                            tool_name="bash",
                            content=[TextContent(text="ok")],
                        ),
                        is_error=False,
                    )
                )
                msg = Message(
                    role="assistant",
                    content=[TextContent(text="Fixed Slide 3 and re-verified everything.")],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = _TrackingSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        outcome = await run_guest_worker(
            _base_config(
                tmp_path / "warm_clean_vs_caveat",
                verifier_rounds=0,
                warm_audit_rounds=2,
                warm_audit_only_on_caveats=False,
                warm_audit_max_requests=10,
                warm_audit_clean_max_requests=4,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert outcome["warm_audit_triggered"] is True
        assert outcome["warm_audit_rounds_completed"] == 2
        assert economic_toggles == [False]
        # Round 1 had a clean draft -> cap=4; Round 2 had caveats -> full cap=10.
        assert observed_caps == [4, 10]

        # When warm_audit_max_requests < warm_audit_clean_max_requests, min() wins.
        observed_caps.clear()
        call_idx = 0
        fake_small = _TrackingSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener_small(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_small

        await run_guest_worker(
            _base_config(
                tmp_path / "warm_clean_min_cap",
                verifier_rounds=0,
                warm_audit_rounds=1,
                warm_audit_only_on_caveats=False,
                warm_audit_require_tool_check=False,
                warm_audit_max_requests=3,
                warm_audit_clean_max_requests=6,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_small,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert observed_caps == [3]

    def test_uninterruptible_prompt_shutdown_and_aexit_write_outcome_and_exit_fast(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Adversarial regression for Python asyncio.wait_for hang: even when
        session.prompt, session.shutdown_owned_work, AND context.__aexit__ all
        trap CancelledError in uninterruptible finally blocks, CLI shutdown stays
        hard-bounded, persists outcome.json + events.jsonl.gz, and exits 0."""
        import time

        from local_operator.evaluation import guest_worker as gw_mod

        async def _uninterruptible_hang() -> None:
            while True:
                try:
                    await asyncio.sleep(60.0)
                except asyncio.CancelledError:
                    # Simulate a wedged MCP/subprocess teardown that stalls on cancel.
                    continue

        async def wedged_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            await _uninterruptible_hang()

        class WedgedSession(FakeSession):
            async def shutdown_owned_work(self, reason: str, *, timeout_s: float = 10.0) -> None:
                del reason, timeout_s
                await _uninterruptible_hang()

        fake = WedgedSession(on_prompt=wedged_prompt)

        class WedgedContext:
            async def __aenter__(self) -> WedgedSession:
                return fake

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb
                await _uninterruptible_hang()

        out_dir = tmp_path / "wedged_out"
        cfg_dir = tmp_path / "wedged_cfg"
        cfg_file = tmp_path / "wedged_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "instruction": "Wait forever in wedged teardown.",
                    "provider": "openai",
                    "model": "gpt-6.2-sol",
                    "output_dir": str(out_dir),
                    "config_dir": str(cfg_dir),
                    "cwd": str(tmp_path),
                    "wall_s": 0.12,
                    "verifier_rounds": 0,
                    "warm_audit_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

        orig_run = gw_mod.run_guest_worker
        orig_loop_runner = gw_mod._run_cli_with_bounded_loop_shutdown

        async def fast_run(config: GuestWorkerConfig, **kwargs: Any) -> dict[str, Any]:
            kwargs.setdefault("wall_abort_grace_s", 0.06)
            kwargs.setdefault("teardown_timeout_s", 0.06)
            return await orig_run(config, **kwargs)

        def fast_loop_runner(
            config: GuestWorkerConfig, **kwargs: Any
        ) -> tuple[dict[str, Any] | None, int | None, bool]:
            kwargs.setdefault("loop_shutdown_timeout_s", 0.1)
            return orig_loop_runner(config, **kwargs)

        png_payload = _png_bytes(64, 64)
        monkeypatch.setattr(gw_mod.sdk, "open_session", lambda *_a, **_kw: WedgedContext())
        monkeypatch.setattr(gw_mod, "capture_screen_local", lambda: png_payload)
        monkeypatch.setattr(gw_mod, "run_guest_worker", fast_run)
        monkeypatch.setattr(gw_mod, "_run_cli_with_bounded_loop_shutdown", fast_loop_runner)

        started = time.monotonic()
        exit_code, had_wedged = gw_mod._main_with_wedged_status(["--config", str(cfg_file)])
        elapsed = time.monotonic() - started

        assert exit_code == 0
        assert had_wedged is True
        assert elapsed < 3.0, f"uninterruptible teardown hung for {elapsed:.2f}s"
        persisted = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "wall_timeout"
        assert persisted["terminal_reason"] == "wall-timeout"
        assert persisted["events_file"] == "events.jsonl.gz"
        assert (out_dir / "events.jsonl.gz").exists()

    def test_sigint_runs_full_bounded_teardown_and_persists_outcome_with_exit_130(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BLOCKER-1 regression: first SIGINT cancels main_task cleanly so
        run_guest_worker runs its full teardown (even when teardown exceeds
        loop_shutdown_timeout_s), writes outcome.json + events.jsonl.gz,
        returns (130, False), and restores default_int_handler."""
        import os
        import signal

        from local_operator.evaluation import guest_worker as gw_mod

        async def interruptible_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, lambda: os.kill(os.getpid(), signal.SIGINT))
            await asyncio.sleep(30.0)

        fake = FakeSession(on_prompt=interruptible_prompt)

        class SlowCleanContext:
            async def __aenter__(self) -> FakeSession:
                return fake

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb
                # Deliberately longer than loop_shutdown_timeout_s (0.05s) so
                # interrupting run_until_complete would drop outcome.json.
                await asyncio.sleep(0.25)

        out_dir = tmp_path / "sigint_out"
        cfg_dir = tmp_path / "sigint_cfg"
        cfg_file = tmp_path / "sigint_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "instruction": "Handle SIGINT cleanly.",
                    "provider": "openai",
                    "model": "gpt-6.2-sol",
                    "output_dir": str(out_dir),
                    "config_dir": str(cfg_dir),
                    "cwd": str(tmp_path),
                    "wall_s": 30.0,
                    "verifier_rounds": 0,
                    "warm_audit_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

        orig_run = gw_mod.run_guest_worker
        orig_loop_runner = gw_mod._run_cli_with_bounded_loop_shutdown

        async def fast_run(config: GuestWorkerConfig, **kwargs: Any) -> dict[str, Any]:
            kwargs.setdefault("teardown_timeout_s", 2.0)
            return await orig_run(config, **kwargs)

        def short_loop_runner(
            config: GuestWorkerConfig, **kwargs: Any
        ) -> tuple[dict[str, Any] | None, int | None, bool]:
            kwargs.setdefault("loop_shutdown_timeout_s", 0.05)
            return orig_loop_runner(config, **kwargs)

        png_payload = _png_bytes(64, 64)
        monkeypatch.setattr(gw_mod.sdk, "open_session", lambda *_a, **_kw: SlowCleanContext())
        monkeypatch.setattr(gw_mod, "capture_screen_local", lambda: png_payload)
        monkeypatch.setattr(gw_mod, "run_guest_worker", fast_run)
        monkeypatch.setattr(gw_mod, "_run_cli_with_bounded_loop_shutdown", short_loop_runner)

        exit_code, had_wedged = gw_mod._main_with_wedged_status(["--config", str(cfg_file)])
        assert exit_code == 130
        assert had_wedged is False
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        persisted = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["events_file"] == "events.jsonl.gz"
        assert (out_dir / "events.jsonl.gz").exists()

    def test_sigterm_on_wedged_run_preserves_had_wedged_tasks_with_exit_143(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MAJOR-2 regression: SIGTERM during a wedged uninterruptible teardown
        must return (143, True) so __main__ exits immediately instead of hanging
        on orphaned non-daemon threads, while still persisting outcome.json."""
        import os
        import signal
        import time

        from local_operator.evaluation import guest_worker as gw_mod

        async def _uninterruptible_hang() -> None:
            while True:
                try:
                    await asyncio.sleep(60.0)
                except asyncio.CancelledError:
                    continue

        async def wedged_prompt(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del sess, text, images
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, lambda: os.kill(os.getpid(), signal.SIGTERM))
            await _uninterruptible_hang()

        fake = FakeSession(on_prompt=wedged_prompt)

        class WedgedContext:
            async def __aenter__(self) -> FakeSession:
                return fake

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb
                await _uninterruptible_hang()

        out_dir = tmp_path / "sigterm_wedged_out"
        cfg_dir = tmp_path / "sigterm_wedged_cfg"
        cfg_file = tmp_path / "sigterm_wedged_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "instruction": "Handle SIGTERM during wedged teardown.",
                    "provider": "openai",
                    "model": "gpt-6.2-sol",
                    "output_dir": str(out_dir),
                    "config_dir": str(cfg_dir),
                    "cwd": str(tmp_path),
                    "wall_s": 30.0,
                    "verifier_rounds": 0,
                    "warm_audit_rounds": 0,
                }
            ),
            encoding="utf-8",
        )

        orig_run = gw_mod.run_guest_worker
        orig_loop_runner = gw_mod._run_cli_with_bounded_loop_shutdown

        async def fast_run(config: GuestWorkerConfig, **kwargs: Any) -> dict[str, Any]:
            kwargs.setdefault("wall_abort_grace_s", 0.06)
            kwargs.setdefault("teardown_timeout_s", 0.06)
            return await orig_run(config, **kwargs)

        def fast_loop_runner(
            config: GuestWorkerConfig, **kwargs: Any
        ) -> tuple[dict[str, Any] | None, int | None, bool]:
            kwargs.setdefault("loop_shutdown_timeout_s", 0.08)
            return orig_loop_runner(config, **kwargs)

        png_payload = _png_bytes(64, 64)
        monkeypatch.setattr(gw_mod.sdk, "open_session", lambda *_a, **_kw: WedgedContext())
        monkeypatch.setattr(gw_mod, "capture_screen_local", lambda: png_payload)
        monkeypatch.setattr(gw_mod, "run_guest_worker", fast_run)
        monkeypatch.setattr(gw_mod, "_run_cli_with_bounded_loop_shutdown", fast_loop_runner)

        started = time.monotonic()
        exit_code, had_wedged = gw_mod._main_with_wedged_status(["--config", str(cfg_file)])
        elapsed = time.monotonic() - started

        assert exit_code == 143
        assert had_wedged is True
        assert elapsed < 3.0, f"SIGTERM on wedged run hung for {elapsed:.2f}s"
        persisted = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))
        assert persisted["status"] == "cancelled"
        assert persisted["events_file"] == "events.jsonl.gz"
        assert (out_dir / "events.jsonl.gz").exists()

    def test_kickoff_prompt_keeps_lean_native_desktop_and_batching_guidance(
        self, tmp_path: Path
    ) -> None:
        assert CONVERGENCE_STEER_LEAD_S == 360.0
        assert (
            "stop open-ended search or parameter-tuning loops now" not in _CONVERGENCE_STEER_PROMPT
        )
        assert "~6 min left" in _CONVERGENCE_STEER_PROMPT
        assert len(GUEST_WORKER_NATIVE_TOOLS) == 7
        for excluded in ("task", "wait", "jobs", "todo"):
            assert excluded not in GUEST_WORKER_NATIVE_TOOLS

        cfg = _base_config(tmp_path / "kickoff_guidance")
        kickoff = build_kickoff_prompt(cfg)
        assert (
            "Prefer direct native file/shell/Python tools (`bash`, persistent `eval`, "
            "`read`, `edit`) whenever faster or more reliable than GUI driving"
        ) in kickoff
        assert "calling local app HTTP/CDP APIs" in kickoff
        assert "`pyautogui` click-loops inside `eval`" in kickoff
        assert "never proxy a local app onto another port" in kickoff
        assert "`visual=true`" in kickoff
        assert "`eval` `show_image`" in kickoff
        assert "update existing `.pptx`/`.xlsx`/`.docx`/`.tex` files in place" in kickoff
        assert (
            "preserving native charts, template layouts, filenames, and exact source precision"
            in (kickoff)
        )
        assert "visually verify physical adjacency on the rendered map" in kickoff
        assert "never assume consecutive seat numbers are adjacent" in kickoff
        assert "never clear slide `spTree`" in kickoff
        assert "Pre-finish cross-deliverable audit" in kickoff
        assert "run one concise verification pass (1 script/turn)" in kickoff
        assert "never re-verify items already confirmed clean" in kickoff
        assert "Isolated multi-item checks" in kickoff
        assert "respecting any task rule against programmatic/DOM bypasses" not in kickoff
        assert "todo" not in kickoff.lower()
        assert "Before irreversible commits" not in kickoff
        assert "converge early" not in kickoff
        assert "Avoid multi-minute brute-force" not in kickoff
        rule_bullets = [line for line in kickoff.splitlines() if line.startswith("- **")]
        assert len(rule_bullets) == 5
        total_words = sum(len(line.split()) for line in rule_bullets)
        assert 150 <= total_words <= 320

    @pytest.mark.asyncio
    async def test_verifier_observation_includes_scrubbed_touched_paths_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cold verifier receives a deterministic, secret-scrubbed manifest of
        written/edited paths in ``observation`` (excluding failed tool calls)
        so it knows where deliverables live even after trailing GUI steps."""
        monkeypatch.setenv("TOUCHED_SECRET_TOKEN", "s3cr3t-tok-999")

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            sess.emit_event(
                ToolExecutionEndEvent(
                    tool_call_id="w1",
                    tool_name="write",
                    result=ToolResult(
                        tool_call_id="w1",
                        tool_name="write",
                        content=[TextContent(text="Created report.csv")],
                        details={"path": "/home/user/report.csv"},
                    ),
                )
            )
            sess.emit_event(
                ToolExecutionEndEvent(
                    tool_call_id="e-err",
                    tool_name="edit",
                    result=ToolResult(
                        tool_call_id="e-err",
                        tool_name="edit",
                        content=[TextContent(text="failed")],
                        details={"path": "/home/user/errored_skip.txt"},
                        is_error=True,
                    ),
                )
            )
            sess.emit_event(
                ToolExecutionEndEvent(
                    tool_call_id="e2",
                    tool_name="edit",
                    result=ToolResult(
                        tool_call_id="e2",
                        tool_name="edit",
                        content=[TextContent(text="Edited")],
                        details={"path": "/home/user/s3cr3t-tok-999/out.docx"},
                    ),
                )
            )
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_kw: VerifierVerdict(
                status="PASS", findings="All good.", ended_by="verdict"
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "touched_manifest",
            verifier_rounds=1,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert outcome["status"] == "completed"
        assert len(fake.verify_calls) == 1
        obs = fake.verify_calls[0].get("observation") or ""
        assert "Modified/created paths (worker session):" in obs
        assert "- /home/user/report.csv" in obs
        assert "errored_skip.txt" not in obs
        assert "s3cr3t-tok-999" not in obs
        assert "/out.docx" in obs

    def test_collect_verifier_touched_paths_dedups_relative_keeps_newest_and_ignores_event_errors(
        self,
    ) -> None:
        """Regression for PR #5014 MAJOR-2: canonical ``details['path']`` wins
        over raw relative ``args['path']`` (zero duplicate bullets), recency cap
        keeps the newest ``max_paths`` deliverables (including late repair
        writes), and embedded newlines are collapsed onto one line."""
        from types import SimpleNamespace

        from local_operator.evaluation.guest_worker import (
            _collect_verifier_touched_paths,
        )
        from local_operator.harness.types import ToolCall

        messages: list[Message] = []
        # Relative write + relative edit resolving to the SAME canonical path.
        for idx, rel in enumerate(("rel_report.csv", "./rel_report.csv"), start=1):
            tc_id = f"tc-rel-{idx}"
            messages.append(
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[
                        ToolCall(
                            id=tc_id,
                            name="write" if idx == 1 else "edit",
                            arguments={"path": rel},
                        )
                    ],
                )
            )
            messages.append(
                Message(
                    role="tool",
                    tool_call_id=tc_id,
                    tool_name="write" if idx == 1 else "edit",
                    content=[TextContent(text="ok")],
                    provider_payload={"details": {"path": "/work/rel_report.csv"}},
                )
            )
        # 25 early scratch writes + 1 final repair deliverable past max_paths=24.
        for idx in range(25):
            tc_id = f"tc-s-{idx}"
            p = f"/work/scratch_{idx:02d}.txt"
            messages.append(
                Message(
                    role="assistant",
                    content=[],
                    tool_calls=[ToolCall(id=tc_id, name="write", arguments={"path": p})],
                )
            )
            messages.append(
                Message(
                    role="tool",
                    tool_call_id=tc_id,
                    tool_name="write",
                    content=[TextContent(text="ok")],
                    provider_payload={"details": {"path": p}},
                )
            )
        # Late repair write with embedded newline + fallback args-only write.
        messages.append(
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="tc-fallback",
                        name="write",
                        arguments={"path": "/work/fallback_only.txt"},
                    ),
                    ToolCall(
                        id="tc-final",
                        name="write",
                        arguments={"path": "/work/FINAL_REPAIR_DELIVERABLE.pdf"},
                    ),
                ],
            )
        )
        messages.append(
            Message(
                role="tool",
                tool_call_id="tc-fallback",
                tool_name="write",
                content=[TextContent(text="ok")],
            )
        )
        messages.append(
            Message(
                role="tool",
                tool_call_id="tc-final",
                tool_name="write",
                content=[TextContent(text="ok")],
                provider_payload={"details": {"path": "/work/FINAL_REPAIR\nDELIVERABLE.pdf"}},
            )
        )

        fake_sess = SimpleNamespace(_context=SimpleNamespace(messages=messages))
        collected = _collect_verifier_touched_paths(
            fake_sess,
            event_paths=["/work/rel_report.csv"],
            secrets=(),
            max_paths=24,
        )
        assert len(collected) == 24
        assert collected.count("/work/rel_report.csv") == 1
        assert "rel_report.csv" not in collected
        assert "./rel_report.csv" not in collected
        assert "/work/fallback_only.txt" in collected
        assert "/work/FINAL_REPAIR DELIVERABLE.pdf" in collected
        assert all("\n" not in item and "\r" not in item for item in collected)
        # Oldest scratch entry was evicted to make room for newer deliverables.
        assert "/work/scratch_00.txt" not in collected

    @pytest.mark.asyncio
    async def test_verifier_observation_skips_tool_event_marked_is_error_even_if_result_false(
        self, tmp_path: Path
    ) -> None:
        """``ToolExecutionEndEvent.is_error=True`` excludes a failed path even if
        ``result.is_error`` is False."""

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            ev = ToolExecutionEndEvent(
                tool_call_id="e-ev-err",
                tool_name="edit",
                result=ToolResult(
                    tool_call_id="e-ev-err",
                    tool_name="edit",
                    content=[TextContent(text="ok")],
                    details={"path": "/home/user/event_err_only.txt"},
                    is_error=False,
                ),
                is_error=True,
            )
            sess.emit_event(ev)
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_kw: VerifierVerdict(
                status="PASS", findings="All good.", ended_by="verdict"
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "ev_err", verifier_rounds=1, warm_audit_rounds=0)
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert outcome["status"] == "completed"
        obs = fake.verify_calls[0].get("observation") or ""
        assert "event_err_only.txt" not in obs

    @pytest.mark.asyncio
    async def test_events_archive_strips_inline_base64_images_to_prevent_bloat(
        self, tmp_path: Path
    ) -> None:
        """Regression for long visual runs: ToolExecutionEndEvent screenshots
        must strip raw base64 image payloads before storing in event_rows so
        events.jsonl.gz stays tiny and fast to write instead of swelling to
        ~80 MiB+ and stalling teardown."""
        import base64
        import gzip

        big_b64 = base64.b64encode(b"\x89PNG" + (b"A" * 120_000)).decode("ascii")

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            for idx in range(5):
                sess.emit_event(
                    ToolExecutionEndEvent(
                        tool_call_id=f"img-{idx}",
                        tool_name="mcp__desktop_actions",
                        result=ToolResult(
                            tool_call_id=f"img-{idx}",
                            tool_name="mcp__desktop_actions",
                            content=[
                                TextContent(text=f"step {idx}"),
                                ImageContent(data=big_b64, mime_type="image/png"),
                            ],
                        ),
                    )
                )
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "lean_events", verifier_rounds=0, warm_audit_rounds=0)
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert outcome["status"] == "completed"
        ev_path = Path(cfg.output_dir) / "events.jsonl.gz"
        assert ev_path.exists()
        # Stripped archive must be a few KiB, nowhere near 5 * 160 KiB of base64.
        assert ev_path.stat().st_size < 16_384
        rows = [json.loads(line) for line in gzip.open(ev_path, "rt", encoding="utf-8")]
        img_blocks = [
            block
            for row in rows
            if row["event"].get("type") == "tool_execution_end"
            for block in (row["event"].get("result") or {}).get("content") or []
            if isinstance(block, dict) and block.get("type") == "image"
        ]
        assert len(img_blocks) == 5
        for block in img_blocks:
            assert "data" not in block
            assert block["mime_type"] == "image/png"
            assert block["omitted_bytes"] == len(big_b64)

    def test_seed_config_dir_sets_sandbox_search_and_scratchpad_defaults_without_clobbering(
        self, tmp_path: Path
    ) -> None:
        fresh_dir = tmp_path / "fresh_cfg"
        cfg_fresh = _base_config(tmp_path / "fresh_run", config_dir=str(fresh_dir))
        _seed_config_dir(cfg_fresh, fresh_dir)
        fresh_doc = yaml.safe_load((fresh_dir / "config.yml").read_text(encoding="utf-8"))
        assert fresh_doc["values"]["tools"]["search_interception"]["block"] is False
        assert fresh_doc["values"]["session"]["scratchpad"]["max_bytes"] == 2 * 1024 * 1024 * 1024

        existing_dir = tmp_path / "existing_cfg"
        existing_dir.mkdir(parents=True)
        (existing_dir / "config.yml").write_text(
            yaml.safe_dump(
                {
                    "values": {
                        "tools": {"search_interception": {"block": True}},
                        "session": {"scratchpad": {"max_bytes": 128 * 1024 * 1024}},
                    }
                }
            ),
            encoding="utf-8",
        )
        cfg_existing = _base_config(tmp_path / "existing_run", config_dir=str(existing_dir))
        _seed_config_dir(cfg_existing, existing_dir)
        existing_doc = yaml.safe_load((existing_dir / "config.yml").read_text(encoding="utf-8"))
        assert existing_doc["values"]["tools"]["search_interception"]["block"] is True
        assert existing_doc["values"]["session"]["scratchpad"]["max_bytes"] == 128 * 1024 * 1024

    @pytest.mark.asyncio
    async def test_guest_worker_passes_sdk_surface_disables_inline_ui_and_enables_sandbox_deletes(
        self, tmp_path: Path
    ) -> None:
        prompt_kwargs_seen: list[dict[str, Any]] = []
        sandbox_delete_flags: list[bool] = []

        class SurfaceTrackingFake(FakeSession):
            def set_ephemeral_sandbox_deletes(self, enabled: bool) -> None:
                sandbox_delete_flags.append(enabled)

            async def prompt(
                self,
                text: str,
                images: Sequence[ImageContent] | None = None,
                **kwargs: Any,
            ) -> None:
                prompt_kwargs_seen.append(dict(kwargs))
                await super().prompt(text, images=images)

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = SurfaceTrackingFake(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "sdk_surface", verifier_rounds=0, warm_audit_rounds=0)
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert outcome["status"] == "completed"
        assert sandbox_delete_flags == [True]
        assert prompt_kwargs_seen == [{"input_surface": "sdk", "inline_ui": False}]

    @pytest.mark.asyncio
    async def test_verifier_skipped_when_remaining_usd_below_floor(self, tmp_path: Path) -> None:
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            sess.emit_request(
                RequestFinalObservation(
                    request_id="req-budget",
                    usage=Usage(input_tokens=100, output_tokens=20, usd_cost=0.80),
                    usage_reported=True,
                )
            )
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_kw: (_ for _ in ()).throw(AssertionError("should be skipped")),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "low_usd_skip",
            max_usd=1.0,
            verifier_rounds=1,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert outcome["status"] == "completed"
        assert len(fake.verify_calls) == 0
        assert outcome["verifier_verdicts"][0]["status"] == "SKIPPED"
        assert outcome["verifier_verdicts"][0]["reason"] == "insufficient-usd-budget"

    @pytest.mark.asyncio
    async def test_verifier_still_runs_on_small_fresh_budget(self, tmp_path: Path) -> None:
        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_kw: VerifierVerdict(
                status="PASS", findings="ok", ended_by="model", job_id="v1", commands=0
            ),
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "small_budget_ok",
            max_usd=0.30,
            verifier_rounds=1,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert outcome["status"] == "completed"
        assert len(fake.verify_calls) == 1
        assert outcome["verifier_verdicts"][0]["status"] == "PASS"

    @pytest.mark.asyncio
    async def test_guest_worker_does_not_swallow_internal_type_error_from_prompt(
        self, tmp_path: Path
    ) -> None:
        calls: list[tuple[str | None, bool | None]] = []

        class RaisingFake(FakeSession):
            async def prompt(
                self,
                text: str,
                images: Sequence[ImageContent] | None = None,
                *,
                input_surface: str | None = None,
                inline_ui: bool | None = None,
            ) -> None:
                del text, images
                calls.append((input_surface, inline_ui))
                raise TypeError("internal prompt bug")

        fake = RaisingFake(on_prompt=lambda *_a, **_k: None)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "prompt_type_error", verifier_rounds=0, warm_audit_rounds=0)
        outcome = await run_guest_worker(cfg, session_opener=opener, capture_screen_fn=lambda: b"")
        assert calls == [("sdk", False)]
        assert outcome["status"] == "failed"
        assert "internal prompt bug" in str(outcome.get("error", ""))

    @pytest.mark.asyncio
    async def test_convergence_steer_fires_before_wrapup_steer_on_long_episodes(
        self, tmp_path: Path
    ) -> None:
        class SlowSteerFake(FakeSession):
            async def prompt(
                self,
                text: str,
                images: Sequence[ImageContent] | None = None,
                **_kwargs: Any,
            ) -> None:
                del text, images
                self._is_streaming = True
                deadline = asyncio.get_running_loop().time() + 2.0
                while len(self.steers) < 2 and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                self._is_streaming = False
                msg = Message(
                    role="assistant", content=[TextContent(text="Done.")], stop_reason="stop"
                )
                self.emit_event(MessageEndEvent(message=msg))
                self.emit_event(AgentEndEvent(messages=[msg]))

        fake = SlowSteerFake(on_prompt=lambda *_a, **_k: None)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(
            tmp_path / "convergence_steer",
            wall_s=1.5,
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: b"",
            convergence_steer_lead_s=1.25,
            min_wall_for_convergence_steer_s=1.0,
            wrapup_steer_lead_s=1.10,
            min_wall_for_wrapup_steer_s=1.0,
        )
        assert outcome["status"] == "completed"
        assert len(fake.steers) == 2
        assert "Time check" in fake.steers[0][0]
        assert "Approaching time limit" in fake.steers[1][0]

    def test_kickoff_prompt_includes_ask_guidance_only_when_ask_dir_configured(
        self, tmp_path: Path
    ) -> None:
        without_ask = build_kickoff_prompt(_base_config(tmp_path / "no_ask"))
        with_ask = build_kickoff_prompt(
            _base_config(tmp_path / "with_ask", ask_dir=str(tmp_path / "ask_dir"))
        )
        assert "active user-clarification channel" not in without_ask
        assert "active user-clarification channel" in with_ask
        assert "via `mcp__desktop_ask_user` instead of guessing" in with_ask
        assert "do not abandon orders over best-effort preference notices" in with_ask
        assert "`visual=true`" in without_ask
        assert "in place" in without_ask

    @pytest.mark.asyncio
    async def test_warm_audit_tool_nudge_fires_once_when_round1_skips_tools(
        self, tmp_path: Path
    ) -> None:
        """If Round 1 rubber-stamps from memory with 0 tool calls, the harness issues
        exactly one warm-cache tool-check nudge; if Round 1 calls tools, no nudge fires."""

        def _make_handler(*, run_tool_on_turn: int) -> Callable[..., None]:
            def _on_prompt(
                sess: FakeSession, text: str, images: Sequence[ImageContent] | None
            ) -> None:
                del text, images
                turn = len(sess.prompts)
                if turn == 1:
                    for idx in range(4):
                        sess.emit_event(
                            ToolExecutionEndEvent(
                                tool_call_id=f"tc-init-{idx}",
                                tool_name="bash",
                                result=ToolResult(
                                    tool_call_id=f"tc-init-{idx}",
                                    tool_name="bash",
                                    content=[TextContent(text="ok")],
                                ),
                            )
                        )
                    reply = "Done with all edits."
                elif turn == run_tool_on_turn:
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-verify-{turn}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-verify-{turn}",
                                tool_name="bash",
                                content=[TextContent(text="verified ok")],
                            ),
                        )
                    )
                    reply = "Verified directly via command; every requirement passes."
                else:
                    reply = "Audit passed."
                sess.emit_request(
                    RequestFinalObservation(
                        request_id=f"req-{turn}",
                        usage=Usage(input_tokens=300, output_tokens=50, usd_cost=0.01),
                        usage_reported=True,
                    )
                )
                msg = Message(
                    role="assistant", content=[TextContent(text=reply)], stop_reason="stop"
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))

            return _on_prompt

        # Case 1: Round 1 (turn 2) skips tools -> nudge fires (turn 3) and runs 1 tool.
        fake_nudge = FakeSession(on_prompt=_make_handler(run_tool_on_turn=3))

        @asynccontextmanager
        async def opener_nudge(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_nudge

        out_nudge = await run_guest_worker(
            _base_config(
                tmp_path / "nudge_fires",
                verifier_rounds=0,
                warm_audit_rounds=1,
                warm_audit_require_tool_check=True,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_nudge,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert len(fake_nudge.prompts) == 3
        assert "No tool ran during your completion audit" in fake_nudge.prompts[2][0]
        assert out_nudge["warm_audit_triggered"] is True
        assert out_nudge["warm_audit_rounds_completed"] == 1
        assert out_nudge["warm_audit_tool_nudge_triggered"] is True
        assert out_nudge["warm_audit_tool_calls"] == 1

        # Case 2: Round 1 (turn 2) calls a tool -> no nudge fires (only 2 prompts).
        fake_no_nudge = FakeSession(on_prompt=_make_handler(run_tool_on_turn=2))

        @asynccontextmanager
        async def opener_no_nudge(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_no_nudge

        out_no_nudge = await run_guest_worker(
            _base_config(
                tmp_path / "nudge_skipped",
                verifier_rounds=0,
                warm_audit_rounds=1,
                warm_audit_require_tool_check=True,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_no_nudge,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert len(fake_no_nudge.prompts) == 2
        assert out_no_nudge["warm_audit_tool_nudge_triggered"] is False
        assert out_no_nudge["warm_audit_tool_calls"] == 1

        # Case 3: Even if the model ignores the nudge too, nudge fires AT MOST once.
        fake_once = FakeSession(on_prompt=_make_handler(run_tool_on_turn=99))

        @asynccontextmanager
        async def opener_once(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_once

        out_once = await run_guest_worker(
            _base_config(
                tmp_path / "nudge_at_most_once",
                verifier_rounds=0,
                warm_audit_rounds=2,
                warm_audit_require_tool_check=True,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_once,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert len(fake_once.prompts) == 3
        assert out_once["warm_audit_tool_nudge_triggered"] is True
        assert out_once["warm_audit_tool_calls"] == 0
        assert out_once["warm_audit_rounds_completed"] == 1

        # Case 4: warm_audit_rounds=2 where Round 1 emits a caveat with 0 tools and
        # Round 2 replies clean with 0 tools -> nudge STILL fires on Round 2 so
        # warm_audit_require_tool_check=True cannot be bypassed by a 2-round caveat path.
        def _two_round_zero_tool(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            turn = len(sess.prompts)
            if turn == 1:
                for idx in range(4):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-2r-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-2r-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                reply = "Initial pass complete."
            elif turn == 2:
                reply = "Checked summary, though Slide 3's totals were not saved."
            elif turn == 3:
                reply = "Slide 3 is now saved and verified."
            else:
                sess.emit_event(
                    ToolExecutionEndEvent(
                        tool_call_id="tc-2r-nudge",
                        tool_name="bash",
                        result=ToolResult(
                            tool_call_id="tc-2r-nudge",
                            tool_name="bash",
                            content=[TextContent(text="verified")],
                        ),
                    )
                )
                reply = "Directly verified Slide 3 on disk."
            sess.emit_request(
                RequestFinalObservation(
                    request_id=f"req-2r-{turn}",
                    usage=Usage(input_tokens=300, output_tokens=50, usd_cost=0.01),
                    usage_reported=True,
                )
            )
            msg = Message(role="assistant", content=[TextContent(text=reply)], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake_2r = FakeSession(on_prompt=_two_round_zero_tool)

        @asynccontextmanager
        async def opener_2r(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_2r

        out_2r = await run_guest_worker(
            _base_config(
                tmp_path / "nudge_round2",
                verifier_rounds=0,
                warm_audit_rounds=2,
                warm_audit_require_tool_check=True,
                wall_s=600.0,
                max_usd=2.0,
            ),
            session_opener=opener_2r,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert len(fake_2r.prompts) == 4
        assert "No tool ran during your completion audit" in fake_2r.prompts[3][0]
        assert out_2r["warm_audit_rounds_completed"] == 2
        assert out_2r["warm_audit_tool_nudge_triggered"] is True
        assert out_2r["warm_audit_tool_calls"] == 1

    @pytest.mark.asyncio
    async def test_warm_audit_nudge_shares_round_budget_on_real_session_and_counts_tools_on_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real Session + ForkableBudgetStream:
        1) Zero-tool Round 1 + nudge share a single ScopedRequestBudget(round_request_cap)
           and skip the nudge when remaining < 2 (cap=2 -> 1 used, 1 remaining -> skip).
        2) With cap=3, Round 1 (1 req) + nudge (tool call + reply = 2 reqs) stays <= 3.
        3) Mid-audit RequestAdmissionRefused still preserves warm_audit_tool_calls."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "nudge_real_cfg"))

        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )

        async def _run_case(
            name: str, *, clean_cap: int, max_usd: float | None = None
        ) -> tuple[dict[str, Any], int, list[str]]:
            call_num = {"n": 0}
            executed_tool_ids: list[str] = []

            async def tracking_read(tool_call_id, args, signal=None, on_update=None, context=None):
                del args, signal, on_update, context
                executed_tool_ids.append(tool_call_id)
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="read",
                    content=[TextContent(text="ok")],
                )

            case_read_tool = AgentTool(name="read", description="read", execute=tracking_read)

            def respond(request: ChatRequest) -> list[Any]:
                del request
                call_num["n"] += 1
                if call_num["n"] == 1:
                    return [
                        StreamToolCallDelta(
                            index=idx,
                            id=f"init-{idx}",
                            name="read",
                            argument_delta=json.dumps({"path": str(tmp_path / f"f{idx}.txt")}),
                        )
                        for idx in range(3)
                    ] + [StreamEndEvent(stop_reason="toolUse")]
                if call_num["n"] == 2:
                    return [
                        StreamTextDelta(delta="Completed all requested changes."),
                        StreamEndEvent(stop_reason="stop"),
                    ]
                if call_num["n"] == 3:
                    # Round 1 rubber-stamps with 0 tool calls.
                    return [
                        StreamTextDelta(delta="Audit passed."),
                        StreamEndEvent(stop_reason="stop"),
                    ]
                if call_num["n"] == 4:
                    # Nudge triggers 1 direct verification tool call.
                    return [
                        StreamToolCallDelta(
                            index=0,
                            id="nudge-read-1",
                            name="read",
                            argument_delta=json.dumps({"path": str(tmp_path / "verify.txt")}),
                        ),
                        StreamEndEvent(stop_reason="toolUse"),
                    ]
                return [
                    StreamTextDelta(delta="Verified directly from disk."),
                    StreamEndEvent(stop_reason="stop"),
                ]

            stream = ForkableBudgetStream(respond)
            real_session = Session(
                model=model,
                stream_fn=stream,
                tools=[case_read_tool],
                transcript=Transcript(tmp_path / f"sess_{name}"),
                cwd=str(tmp_path),
                system_blocks_provider=lambda: ["stable", "env"],
            )

            @asynccontextmanager
            async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
                del spec, roots, mode
                try:
                    yield real_session
                finally:
                    await real_session.dispose()

            cfg = _base_config(
                tmp_path / f"run_{name}",
                verifier_rounds=0,
                warm_audit_rounds=1,
                warm_audit_clean_max_requests=clean_cap,
                warm_audit_max_requests=max(clean_cap, 6),
                warm_audit_require_tool_check=True,
                wall_s=600.0,
                max_usd=max_usd,
            )
            outcome = await run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(64, 64),
            )
            return outcome, len(stream.requests), executed_tool_ids

        # cap=2: Round 1 uses 1 req -> only 1 remaining (< 2) -> nudge skipped cleanly.
        out_cap2, reqs_cap2, exec_cap2 = await _run_case("cap2", clean_cap=2)
        assert reqs_cap2 == 3  # 2 initial + 1 audit
        assert exec_cap2 == ["init-0", "init-1", "init-2"]
        assert out_cap2["warm_audit_tool_nudge_triggered"] is False
        assert out_cap2["warm_audit_tool_calls"] == 0

        # cap=3: Round 1 uses 1 req -> 2 remaining (>= 2) -> nudge installs
        # ScopedRequestBudget(2) so nudge-read-1 ACTUALLY executes and finishes
        # within total 3 audit requests (strictly <= round_request_cap=3).
        out_cap3, reqs_cap3, exec_cap3 = await _run_case("cap3", clean_cap=3)
        assert reqs_cap3 == 5  # 2 initial + 1 audit + 2 nudge (within cap=3!)
        assert exec_cap3 == ["init-0", "init-1", "init-2", "nudge-read-1"]
        assert out_cap3["warm_audit_tool_nudge_triggered"] is True
        assert out_cap3["warm_audit_tool_calls"] == 1
        assert out_cap3["status"] == "completed"

        # Mid-audit RequestAdmissionRefused preserves executed warm_audit_tool_calls.
        def _refuse_mid_audit(
            sess: FakeSession, text: str, images: Sequence[ImageContent] | None
        ) -> None:
            del text, images
            turn = len(sess.prompts)
            if turn == 1:
                for idx in range(3):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-ref-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-ref-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                msg = Message(
                    role="assistant", content=[TextContent(text="Done.")], stop_reason="stop"
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))
            else:
                for idx in range(2):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"tc-aud-ref-{idx}",
                            tool_name="bash",
                            result=ToolResult(
                                tool_call_id=f"tc-aud-ref-{idx}",
                                tool_name="bash",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                raise RequestAdmissionRefused("spend cap reached mid-audit")

        fake_ref = FakeSession(on_prompt=_refuse_mid_audit)

        @asynccontextmanager
        async def opener_ref(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_ref

        out_ref = await run_guest_worker(
            _base_config(
                tmp_path / "mid_audit_refused",
                verifier_rounds=0,
                warm_audit_rounds=1,
                wall_s=600.0,
            ),
            session_opener=opener_ref,
            capture_screen_fn=lambda: _png_bytes(64, 64),
        )
        assert out_ref["warm_audit_tool_calls"] == 2

    def test_gen9_completion_verification_cli_flags_and_double_verify_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gen 9 CLI flags override defaults cleanly and ``--verifier-rounds > 0``
        without explicit ``--completion-verification`` turns core verification off."""
        import local_operator.evaluation.guest_worker as gw_mod

        parser = build_parser()
        bare = parser.parse_args(["--config", "c.json"])
        assert bare.verifier_rounds is None
        assert bare.completion_verification is None
        assert bare.verifier_reasoning_effort is None

        parsed = parser.parse_args(
            [
                "--config",
                "c.json",
                "--verifier-rounds",
                "1",
                "--completion-verification",
                "on",
                "--verifier-reasoning-effort",
                "high",
            ]
        )
        assert parsed.verifier_rounds == 1
        assert parsed.completion_verification == "on"
        assert parsed.verifier_reasoning_effort == "high"

        seen_configs: list[GuestWorkerConfig] = []

        async def fake_run(config: GuestWorkerConfig) -> dict[str, Any]:
            seen_configs.append(config)
            return {"status": "completed"}

        monkeypatch.setattr(gw_mod, "_run_with_sigterm", fake_run)

        cfg_path = tmp_path / "gen9_defaults.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "instruction": "Build chart.png",
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "output_dir": str(tmp_path / "out_g9"),
                    "config_dir": str(tmp_path / "cfg_g9"),
                }
            ),
            encoding="utf-8",
        )

        # 1) Pure defaults: warm_audit=0, verifier_rounds=0, core=auto, effort=medium.
        assert main(["--config", str(cfg_path)]) == 0
        # 2) Explicit --verifier-rounds 1 without --completion-verification -> core="off".
        assert main(["--config", str(cfg_path), "--verifier-rounds", "1"]) == 0
        # 3) Explicit --verifier-rounds 1 WITH --completion-verification on -> honors "on".
        assert (
            main(
                [
                    "--config",
                    str(cfg_path),
                    "--verifier-rounds",
                    "1",
                    "--completion-verification",
                    "on",
                    "--verifier-reasoning-effort",
                    "high",
                ]
            )
            == 0
        )
        # 4) Explicit --completion-verification off + --verifier-reasoning-effort inherit.
        assert (
            main(
                [
                    "--config",
                    str(cfg_path),
                    "--completion-verification",
                    "off",
                    "--verifier-reasoning-effort",
                    "inherit",
                ]
            )
            == 0
        )
        # 5) Explicit --warm-audit-rounds 1 without --completion-verification disables core.
        assert main(["--config", str(cfg_path), "--warm-audit-rounds", "1"]) == 0
        # 6) Explicit --warm-audit-rounds 1 WITH --completion-verification on honors opt-in.
        assert (
            main(
                [
                    "--config",
                    str(cfg_path),
                    "--warm-audit-rounds",
                    "1",
                    "--completion-verification",
                    "on",
                ]
            )
            == 0
        )

        assert [c.verifier_rounds for c in seen_configs] == [0, 1, 1, 0, 0, 0]
        assert [c.warm_audit_rounds for c in seen_configs] == [0, 0, 0, 0, 1, 1]
        assert [c.completion_verification for c in seen_configs] == [
            "auto",
            "off",
            "on",
            "off",
            "off",
            "on",
        ]
        assert [c.verifier_reasoning_effort for c in seen_configs] == [
            "adaptive",
            "adaptive",
            "high",
            None,
            "adaptive",
            "adaptive",
        ]

        # Config-level model validator also guards warm_audit_rounds > 0 unless opted in.
        cfg_warm = _base_config(tmp_path / "warm_guard", verifier_rounds=0, warm_audit_rounds=1)
        assert cfg_warm.completion_verification == "off"
        cfg_warm_optin = _base_config(
            tmp_path / "warm_optin",
            verifier_rounds=0,
            warm_audit_rounds=1,
            completion_verification="on",
        )
        assert cfg_warm_optin.completion_verification == "on"

    @pytest.mark.asyncio
    async def test_warm_audit_rounds_disables_core_verification_on_real_session(
        self, tmp_path: Path
    ) -> None:
        """``GuestWorkerConfig(verifier_rounds=0, warm_audit_rounds=1)`` disables core
        completion verification automatically so a real ``Session`` never double-verifies."""
        from local_operator.harness.types import AgentTool
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_launch_subagent import MODEL
        from tests.unit.session.test_verify_completion import (
            is_verifier,
            text_turn,
            tool_turn,
        )

        workspace = tmp_path / "ws_warm_guard"
        workspace.mkdir()
        core_verify_calls = 0
        parent_step = 0

        async def write_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            target = workspace / str(args.get("path") or "a.txt")
            target.write_text(str(args.get("content") or ""), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="ok")],
                details={"path": str(target)},
            )

        ws_tool = AgentTool(
            name="write",
            label="Write",
            description="Write a file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
            approval_tier="read",
            execute=write_exec,
        )

        from tests.unit.session.test_completion_verification_wiring import (
            _ScopedTreeStream,
        )

        def reply(request: Any) -> list[Any]:
            nonlocal core_verify_calls, parent_step
            if is_verifier(request):
                core_verify_calls += 1
                return text_turn("Verdict: PASS")
            parent_step += 1
            if parent_step == 1:
                return tool_turn("write", {"path": "a.txt", "content": "1"})
            if parent_step == 2:
                return tool_turn("write", {"path": "b.txt", "content": "2"})
            if parent_step == 3:
                return tool_turn("write", {"path": "c.txt", "content": "3"})
            if parent_step == 4:
                return text_turn("Completed all three files.")
            return text_turn("Warm audit verified all three files.")

        stream = _ScopedTreeStream(reply)
        real_session = Session(
            model=MODEL,
            stream_fn=stream,
            tools=[ws_tool],
            transcript=Transcript(tmp_path / "sess_warm_guard"),
            cwd=str(workspace),
            system_blocks_provider=lambda: ["stable"],
        )
        seen_specs: list[SessionSpec] = []

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del roots, mode
            seen_specs.append(spec)
            real_session.set_completion_verification(
                spec.completion_verification,
                effort=spec.completion_verification_effort,
                screenshot_provider=spec.completion_screenshot_provider,
            )
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = GuestWorkerConfig.model_validate(
            {
                "instruction": "Create a.txt, b.txt, and c.txt.",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(workspace),
                "output_dir": str(tmp_path / "out_warm_guard"),
                "config_dir": str(tmp_path / "cfg_warm_guard"),
                "wall_s": 600.0,
                "verifier_rounds": 0,
                "warm_audit_rounds": 1,
            }
        )
        assert cfg.completion_verification == "off"
        outcome = await run_guest_worker(cfg, session_opener=opener)
        assert seen_specs[0].completion_verification == "off"
        assert core_verify_calls == 0
        assert outcome["completion_verification_mode"] == "off"
        assert outcome["completion_verification_triggered"] is False
        assert outcome["completion_verification_verdicts"] == []
        assert outcome["warm_audit_rounds_completed"] == 1

    @pytest.mark.asyncio
    async def test_gen9_defaults_wire_spec_screenshot_provider_and_outcome_telemetry(
        self, tmp_path: Path
    ) -> None:
        """Default ``run_guest_worker`` wires core completion verification into
        ``SessionSpec`` (auto + medium + lazy screenshot provider), shares wall/USD
        budget context with ``Session``, and writes structured telemetry to
        ``outcome.json``."""
        seen_specs: list[SessionSpec] = []
        captured_context: dict[str, Any] = {}
        screen_captures = 0

        def capture_screen() -> bytes:
            nonlocal screen_captures
            screen_captures += 1
            return _png_bytes(320, 240)

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            sess.emit_event(
                ToolExecutionEndEvent(
                    tool_call_id="tc-todo-1",
                    tool_name="todo",
                    result=ToolResult(
                        tool_call_id="tc-todo-1",
                        tool_name="todo",
                        content=[TextContent(text="ok")],
                    ),
                )
            )
            msg = Message(role="assistant", content=[TextContent(text="Done.")], stop_reason="stop")
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(
            on_prompt=on_prompt,
            on_verify=lambda **_: pytest.fail(
                "outer verifier loop must not fire when verifier_rounds=0"
            ),
        )
        fake.set_completion_verification_context = (  # type: ignore[attr-defined]
            lambda **kw: captured_context.update(kw)
        )
        fake.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "effort": "medium",
            "triggered": True,
            "verdicts": [
                {
                    "status": "FAIL",
                    "summary": "UNMET: Missing chart title",
                    "unmet_count": 1,
                    "met_count": 2,
                    "unverified_count": 0,
                    "requests": 3,
                    "commands": 2,
                    "wall_s": 14.2,
                    "repair_attempted": True,
                    "repair_cache_read_share": 0.9412,
                    "challenge_kind": "fail_repair",
                    "critic_effort_resolved": "inherit",
                    "unverified_check_attempted": False,
                    "unverified_check_requests": 0,
                    "ledger_mutation_count": 4,
                    "todo_calls": 2,
                }
            ],
            "repair_attempted": True,
            "repair_budget_hit": False,
            "repair_cache_read_share": 0.9412,
            "unverified_check_attempted": False,
            "unverified_check_budget_hit": False,
            "unverified_check_requests": 0,
            "challenge_kinds": ["fail_repair"],
            "critic_efforts": ["inherit"],
            "artifact_ledger_mutation_count": 4,
            "todo_calls": 2,
        }

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del roots, mode
            seen_specs.append(spec)
            yield fake

        cfg = GuestWorkerConfig.model_validate(
            {
                "instruction": "Create sales chart in chart.png",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_tel"),
                "config_dir": str(tmp_path / "cfg_tel"),
                "wall_s": 600.0,
                "max_usd": 5.0,
            }
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=capture_screen,
        )
        assert len(seen_specs) == 1
        spec = seen_specs[0]
        assert spec.completion_verification == "auto"
        assert spec.completion_verification_effort == "adaptive"
        assert callable(spec.completion_screenshot_provider)
        assert callable(captured_context.get("remaining_wall_s_provider"))
        assert callable(captured_context.get("remaining_usd_provider"))
        assert captured_context["remaining_wall_s_provider"]() > 500.0
        assert captured_context["remaining_usd_provider"]() == pytest.approx(5.0)
        # Invoking the provider lazily captures a bounded ImageContent screenshot.
        before_lazy = screen_captures
        lazy_shot = await spec.completion_screenshot_provider()  # type: ignore[misc]
        assert isinstance(lazy_shot, ImageContent)
        assert screen_captures == before_lazy + 1

        # Verify structured Gen 9 + Gen 10 telemetry persisted to outcome.json.
        persisted = json.loads((tmp_path / "out_tel" / "outcome.json").read_text(encoding="utf-8"))
        for target in (outcome, persisted):
            assert target["completion_verification_mode"] == "auto"
            assert target["completion_verification_triggered"] is True
            assert len(target["completion_verification_verdicts"]) == 1
            assert target["completion_verification_verdicts"][0]["status"] == "FAIL"
            assert target["completion_verification_repair_attempted"] is True
            assert target["completion_verification_repair_cache_read_share"] == pytest.approx(
                0.9412
            )
            assert target["completion_verification_unverified_check_attempted"] is False
            assert target["completion_verification_unverified_check_requests"] == 0
            assert target["completion_verification_unverified_check_cache_read_share"] is None
            assert target["completion_verification_challenge_kinds"] == ["fail_repair"]
            assert target["completion_verification_critic_efforts"] == ["inherit"]
            assert target["completion_verification_needs_visual_audit"] is False
            assert target["completion_verification_repair_attached_unmet_images"] == 0
            assert target["artifact_ledger_mutation_count"] == 4
            assert target["todo_calls"] == 2
            assert target["warm_audit_rounds_completed"] == 0
            assert target["verifier_verdicts"] == []

    @pytest.mark.asyncio
    async def test_gen10_unverified_check_telemetry_and_budget_hit_in_outcome(
        self, tmp_path: Path
    ) -> None:
        """Gen 10 unverified-check telemetry fields surface cleanly in ``outcome.json``
        and ``unverified_check_budget_hit`` yields ``status='completed'`` with
        ``terminal_reason='unverified-check-request-budget'``."""

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(
                role="assistant",
                content=[TextContent(text="Stopped at unverified check cap.")],
                stop_reason="budget_cap",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        fake = FakeSession(on_prompt=on_prompt)
        fake.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "effort": "adaptive",
            "triggered": True,
            "verdicts": [
                {
                    "round": 1,
                    "status": "INCONCLUSIVE",
                    "summary": "UNVERIFIED: Check Slack channel",
                    "challenge_kind": "inconclusive_verify",
                    "critic_effort_resolved": "medium",
                    "repair_attempted": False,
                    "unverified_check_attempted": True,
                    "unverified_check_requests": 8,
                    "unverified_check_budget_hit": True,
                    "unverified_check_cache_read_share": 0.9615,
                }
            ],
            "repair_attempted": False,
            "repair_budget_hit": False,
            "repair_cache_read_share": None,
            "unverified_check_attempted": True,
            "unverified_check_budget_hit": True,
            "unverified_check_requests": 8,
            "unverified_check_cache_read_share": 0.9615,
            "challenge_kinds": ["inconclusive_verify"],
            "critic_efforts": ["medium"],
            "artifact_ledger_mutation_count": 3,
            "todo_calls": 0,
        }

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = GuestWorkerConfig.model_validate(
            {
                "instruction": "Verify Slack post",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g10_unv"),
                "config_dir": str(tmp_path / "cfg_g10_unv"),
                "wall_s": 600.0,
            }
        )
        outcome = await run_guest_worker(cfg, session_opener=opener)
        persisted = json.loads(
            (tmp_path / "out_g10_unv" / "outcome.json").read_text(encoding="utf-8")
        )
        for target in (outcome, persisted):
            assert target["status"] == "completed"
            assert target["terminal_reason"] == "unverified-check-request-budget"
            assert target["completion_verification_repair_attempted"] is False
            assert target["completion_verification_repair_cache_read_share"] is None
            assert target["completion_verification_unverified_check_attempted"] is True
            assert target["completion_verification_unverified_check_requests"] == 8
            assert target["completion_verification_unverified_check_cache_read_share"] == (
                pytest.approx(0.9615)
            )
            assert target["completion_verification_challenge_kinds"] == ["inconclusive_verify"]
            assert target["completion_verification_critic_efforts"] == ["medium"]
            assert target["artifact_ledger_mutation_count"] == 3
            assert target["todo_calls"] == 0

    @pytest.mark.asyncio
    async def test_wave1_minor1_legacy_verifier_rounds_resolves_adaptive_effort(
        self, tmp_path: Path
    ) -> None:
        """Wave 1 MINOR-1 + Gen 10.1 regression: legacy ``verifier_rounds > 0``
        resolves ``verifier_reasoning_effort='adaptive'`` to ``'medium'`` on both
        simple and routine multi-step runs (high mutations/tool calls) and
        escalates to ``None`` (inherit) on anomaly/caveated runs instead of
        passing raw ``'adaptive'`` into ``session.verify_completion``."""
        seen_efforts: list[str | None] = []

        async def _run_case(
            name: str,
            final_reply: str,
            *,
            write_count: int = 0,
            read_count: int = 0,
        ) -> str | None:
            def on_prompt(
                sess: FakeSession, text: str, images: Sequence[ImageContent] | None
            ) -> None:
                del text, images
                for idx in range(write_count):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"w-{idx}",
                            tool_name="write",
                            result=ToolResult(
                                tool_call_id=f"w-{idx}",
                                tool_name="write",
                                content=[TextContent(text="ok")],
                                details={"path": str(tmp_path / f"{name}_{idx}.txt")},
                            ),
                        )
                    )
                for idx in range(read_count):
                    sess.emit_event(
                        ToolExecutionEndEvent(
                            tool_call_id=f"r-{idx}",
                            tool_name="read",
                            result=ToolResult(
                                tool_call_id=f"r-{idx}",
                                tool_name="read",
                                content=[TextContent(text="ok")],
                            ),
                        )
                    )
                msg = Message(
                    role="assistant",
                    content=[TextContent(text=final_reply)],
                    stop_reason="stop",
                )
                sess.emit_event(MessageEndEvent(message=msg))
                sess.emit_event(AgentEndEvent(messages=[msg]))

            def on_verify(**_kwargs: Any) -> VerifierVerdict:
                return VerifierVerdict(
                    status="PASS",
                    findings="MET: verified",
                    ended_by="verdict",
                    commands=1,
                )

            fake = FakeSession(on_prompt=on_prompt, on_verify=on_verify)

            @asynccontextmanager
            async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
                del spec, roots, mode
                yield fake

            cfg = GuestWorkerConfig.model_validate(
                {
                    "instruction": "Build report.txt",
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "cwd": str(tmp_path),
                    "output_dir": str(tmp_path / f"out_legacy_eff_{name}"),
                    "config_dir": str(tmp_path / f"cfg_legacy_eff_{name}"),
                    "wall_s": 600.0,
                    "verifier_rounds": 1,
                    "verifier_reasoning_effort": "adaptive",
                }
            )
            outcome = await run_guest_worker(
                cfg,
                session_opener=opener,
                capture_screen_fn=lambda: _png_bytes(64, 48),
            )
            assert outcome["status"] == "completed"
            assert len(fake.verify_calls) == 1
            effort = fake.verify_calls[0]["reasoning_effort"]
            seen_efforts.append(effort)
            return effort

        # Simple run -> resolved to "medium" (never raw "adaptive").
        assert await _run_case("simple", "Completed report.txt cleanly.") == "medium"
        # Routine multi-step run (10 mutations, 30 tool calls, no caveats) -> stays "medium".
        assert (
            await _run_case(
                "multistep",
                "Completed all 10 report sections cleanly.",
                write_count=10,
                read_count=20,
            )
            == "medium"
        )
        # Caveated run -> escalated to None (inherit parent effort).
        assert (
            await _run_case(
                "caveat",
                "Wrote report.txt, though I could not verify the rendered layout.",
            )
            is None
        )
        assert "adaptive" not in seen_efforts

    @pytest.mark.asyncio
    async def test_gen11_critic_v4_defaults_overrides_and_outcome_telemetry(
        self, tmp_path: Path
    ) -> None:
        """Gen 12 Critic v5 defaults (``DEFAULT_VERIFIER_MAX_COMMANDS=5``,
        ``DEFAULT_VERIFIER_WALL_S=135.0``), explicit overrides, and outcome
        summary telemetry (``needs_visual_audit``, ``repair_attached_unmet_images``,
        ``critic_efforts``) persist cleanly into ``outcome.json``."""
        from local_operator.evaluation.guest_worker import (
            DEFAULT_VERIFIER_MAX_COMMANDS,
            DEFAULT_VERIFIER_WALL_S,
        )

        assert DEFAULT_VERIFIER_MAX_COMMANDS == 5
        assert DEFAULT_VERIFIER_WALL_S == 135.0

        cfg_default = GuestWorkerConfig.model_validate(
            {
                "instruction": "Render report.pdf cleanly",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g11_def"),
                "config_dir": str(tmp_path / "cfg_g11_def"),
            }
        )
        assert cfg_default.verifier_max_commands == 5
        assert cfg_default.verifier_wall_s == 135.0
        assert cfg_default.verifier_reasoning_effort == "adaptive"
        assert cfg_default.completion_verification == "auto"
        assert cfg_default.warm_audit_rounds == 0
        assert cfg_default.verifier_rounds == 0

        # Explicit overrides remain honored.
        cfg_override = GuestWorkerConfig.model_validate(
            {
                "instruction": "Render report.pdf cleanly",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g11_ovr"),
                "config_dir": str(tmp_path / "cfg_g11_ovr"),
                "verifier_max_commands": 6,
                "verifier_wall_s": 180.0,
            }
        )
        assert cfg_override.verifier_max_commands == 6
        assert cfg_override.verifier_wall_s == 180.0

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            msg = Message(
                role="assistant",
                content=[TextContent(text="Rendered and repaired report.pdf.")],
                stop_reason="stop",
            )
            sess.emit_event(MessageEndEvent(message=msg))
            sess.emit_event(AgentEndEvent(messages=[msg]))

        # Omit top-level summary keys to also verify per-verdict fallback derivation.
        fake = FakeSession(on_prompt=on_prompt)
        fake.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "effort": "adaptive",
            "triggered": True,
            "verdicts": [
                {
                    "round": 1,
                    "status": "FAIL",
                    "summary": "UNMET: Page 1 chart overlaps header",
                    "challenge_kind": "fail_repair",
                    "critic_effort_resolved": "inherit",
                    "needs_visual_audit": True,
                    "repair_attempted": True,
                    "repair_attached_unmet_images": 2,
                },
                {
                    "round": 2,
                    "status": "PASS",
                    "summary": "MET: Page 1 chart fixed",
                    "challenge_kind": None,
                    "critic_effort_resolved": "medium",
                    "needs_visual_audit": True,
                    "repair_attempted": False,
                    "repair_attached_unmet_images": 0,
                },
            ],
            "repair_attempted": True,
            "repair_budget_hit": False,
            "repair_cache_read_share": 0.94,
            "artifact_ledger_mutation_count": 3,
            "todo_calls": 0,
        }

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        outcome = await run_guest_worker(cfg_default, session_opener=opener)
        persisted = json.loads(
            (tmp_path / "out_g11_def" / "outcome.json").read_text(encoding="utf-8")
        )
        for target in (outcome, persisted):
            assert target["completion_verification_needs_visual_audit"] is True
            assert target["completion_verification_repair_attached_unmet_images"] == 2
            assert target["completion_verification_critic_efforts"] == ["inherit", "medium"]
            assert target["completion_verification_verdicts"][0]["needs_visual_audit"] is True
            assert (
                target["completion_verification_verdicts"][0]["repair_attached_unmet_images"] == 2
            )

        # Wave 1 MINOR-2: explicit top-level ``needs_visual_audit: None`` falls
        # back to ``core_verdicts`` instead of coercing ``None`` to ``False``.
        fake_none = FakeSession(on_prompt=on_prompt)
        fake_none.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "effort": "adaptive",
            "triggered": True,
            "needs_visual_audit": None,
            "verdicts": [
                {
                    "round": 1,
                    "status": "PASS",
                    "needs_visual_audit": True,
                    "critic_effort_resolved": "inherit",
                    "repair_attached_unmet_images": 0,
                }
            ],
        }

        @asynccontextmanager
        async def opener_none(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake_none

        cfg_none = GuestWorkerConfig.model_validate(
            {
                "instruction": "Render report.pdf",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g11_none"),
                "config_dir": str(tmp_path / "cfg_g11_none"),
            }
        )
        outcome_none = await run_guest_worker(cfg_none, session_opener=opener_none)
        assert outcome_none["completion_verification_needs_visual_audit"] is True

    @pytest.mark.asyncio
    async def test_gen13_finisher_config_cli_flags_and_outcome_telemetry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gen 13/14: ``GuestWorkerConfig`` defaults to ``strategy='deterministic'``,
        CLI flags override strategy/limits (``deterministic``/``finisher``/``critic``),
        ``set_completion_verification`` receives them, and Finisher + deterministic
        gate telemetry + transcript dirs persist to ``outcome.json``."""
        cfg_default = GuestWorkerConfig.model_validate(
            {
                "instruction": "Verify spreadsheet totals.",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g13_def"),
                "config_dir": str(tmp_path / "cfg_g13_def"),
            }
        )
        assert cfg_default.completion_verification == "auto"
        assert cfg_default.completion_verification_strategy == "deterministic"
        assert cfg_default.finisher_max_requests == 12
        assert cfg_default.finisher_wall_s == 180.0

        cfg_finisher = GuestWorkerConfig.model_validate(
            {
                "instruction": "Verify spreadsheet totals.",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_g13_def"),
                "config_dir": str(tmp_path / "cfg_g13_def"),
                "completion_verification_strategy": "finisher",
            }
        )
        assert cfg_finisher.completion_verification_strategy == "finisher"

        # CLI flag parsing + override validation.
        parser = build_parser()
        bare = parser.parse_args(["--config", str(tmp_path / "c.json")])
        assert bare.completion_verification_strategy is None
        assert bare.finisher_max_requests is None
        assert bare.finisher_wall_s is None

        parsed_verified = parser.parse_args(
            [
                "--config",
                str(tmp_path / "c.json"),
                "--completion-verification-strategy",
                "verified",
            ]
        )
        assert parsed_verified.completion_verification_strategy == "verified"

        parsed_det = parser.parse_args(
            [
                "--config",
                str(tmp_path / "c.json"),
                "--completion-verification-strategy",
                "deterministic",
            ]
        )
        assert parsed_det.completion_verification_strategy == "deterministic"

        parsed = parser.parse_args(
            [
                "--config",
                str(tmp_path / "c.json"),
                "--completion-verification-strategy",
                "critic",
                "--finisher-max-requests",
                "8",
                "--finisher-wall-s",
                "120.5",
            ]
        )
        assert parsed.completion_verification_strategy == "critic"
        assert parsed.finisher_max_requests == 8
        assert parsed.finisher_wall_s == pytest.approx(120.5)

        cfg_path = tmp_path / "g13_cli_cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "instruction": "Do work.",
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "cwd": str(tmp_path),
                    "output_dir": str(tmp_path / "out_g13_cli"),
                    "config_dir": str(tmp_path / "cfg_g13_cli"),
                }
            ),
            encoding="utf-8",
        )
        seen_configs: list[GuestWorkerConfig] = []

        def fake_runner(cfg: GuestWorkerConfig, **_kw: Any) -> tuple[dict[str, Any], None, bool]:
            seen_configs.append(cfg)
            return ({"status": "completed"}, None, False)

        monkeypatch.setattr(
            "local_operator.evaluation.guest_worker._run_cli_with_bounded_loop_shutdown",
            fake_runner,
        )
        rc = main(
            [
                "--config",
                str(cfg_path),
                "--completion-verification-strategy",
                "critic",
                "--finisher-max-requests",
                "7",
                "--finisher-wall-s",
                "95.0",
            ]
        )
        assert rc == 0
        assert len(seen_configs) == 1
        assert seen_configs[0].completion_verification_strategy == "critic"
        assert seen_configs[0].finisher_max_requests == 7
        assert seen_configs[0].finisher_wall_s == pytest.approx(95.0)

        # Verify run_guest_worker forwards strategy/limits into session.set_completion_verification
        # and persists Finisher telemetry + transcript copy into outcome.json.
        finisher_tdir = tmp_path / "finisher_transcript_src"
        finisher_tdir.mkdir()
        (finisher_tdir / "transcript.jsonl").write_text(
            '{"role":"assistant","text":"fixed"}\n', encoding="utf-8"
        )
        cv_calls: list[dict[str, Any]] = []

        async def on_prompt(
            _s: FakeSession, _text: str, _images: Sequence[ImageContent] | None = None
        ) -> None:
            return None

        fake = FakeSession(on_prompt=on_prompt)

        def record_set_cv(mode: str, **kwargs: Any) -> None:
            cv_calls.append({"mode": mode, **kwargs})

        fake.set_completion_verification = record_set_cv  # type: ignore[attr-defined]
        fake.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "strategy": "finisher",
            "effort": "adaptive",
            "triggered": True,
            "verdicts": [],
            "finisher_runs": [
                {
                    "outcome": "fixed",
                    "mode": "verify_and_fix",
                    "checks_run": ["Verified sheet totals"],
                    "defects_fixed": ["Fixed cell B12 formula"],
                    "unfixed_risks": [],
                    "updated_final_response": "Corrected B12 formula.",
                    "mutated": True,
                    "ended_by": "finish_qa",
                    "requests": 4,
                    "tool_calls": 3,
                    "mutating_tool_calls": 1,
                    "saw_image": False,
                    "effort": "medium",
                    "wall_s": 12.5,
                    "cost_usd": 0.042,
                    "usage": None,
                    "job_id": "fin-job-1",
                    "transcript_dir": str(finisher_tdir),
                    "model": "anthropic/claude-sonnet-5-5",
                    "needs_visual_audit": False,
                }
            ],
            "finisher_outcome": "fixed",
            "finisher_mode": "verify_and_fix",
            "finisher_mutated": True,
            "finisher_defects_fixed": ["Fixed cell B12 formula"],
            "finisher_unfixed_risks": [],
            "finisher_effort": "medium",
            "finisher_requests": 4,
            "finisher_tool_calls": 3,
            "finisher_mutating_tool_calls": 1,
            "finisher_cost_usd": 0.042,
            "finisher_ended_by": "finish_qa",
            "critic_efforts": ["medium"],
            "needs_visual_audit": False,
            "integrity_gate_triggered_count": 1,
            "integrity_gate_defects": ["XLSX_UNCACHED_FORMULAS [sheet.xlsx (B12)]: uncached"],
            "integrity_gate_requests": 2,
            "visual_gate_triggered_count": 1,
            "visual_gate_paths": ["chart.png"],
            "visual_gate_requests": 1,
            "warm_verify_triggered": True,
            "warm_verify_requests": 3,
            "warm_verify_tool_calls": 2,
            "warm_verify_nudge_sent": True,
            "structural_diff_defects": 1,
            "git_secret_leak_defects": 2,
        }

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        outcome = await run_guest_worker(cfg_finisher, session_opener=opener)
        persisted = json.loads(
            (tmp_path / "out_g13_def" / "outcome.json").read_text(encoding="utf-8")
        )
        assert len(cv_calls) == 1
        assert cv_calls[0]["mode"] == "auto"
        assert cv_calls[0]["strategy"] == "finisher"
        assert cv_calls[0]["finisher_max_requests"] == 12
        assert cv_calls[0]["finisher_wall_s"] == 180.0

        for target in (outcome, persisted):
            assert target["completion_verification_strategy"] == "finisher"
            assert target["completion_verification_triggered"] is True
            assert len(target["completion_verification_finisher_runs"]) == 1
            assert target["completion_verification_finisher_outcome"] == "fixed"
            assert target["completion_verification_finisher_mode"] == "verify_and_fix"
            assert target["completion_verification_finisher_mutated"] is True
            assert target["completion_verification_finisher_defects_fixed"] == [
                "Fixed cell B12 formula"
            ]
            assert target["completion_verification_finisher_effort"] == "medium"
            assert target["completion_verification_finisher_requests"] == 4
            assert target["completion_verification_finisher_tool_calls"] == 3
            assert target["completion_verification_finisher_mutating_tool_calls"] == 1
            assert target["completion_verification_finisher_cost_usd"] == pytest.approx(0.042)
            assert target["completion_verification_finisher_ended_by"] == "finish_qa"
            assert target["integrity_gate_triggered_count"] == 1
            assert target["integrity_gate_defects"] == [
                "XLSX_UNCACHED_FORMULAS [sheet.xlsx (B12)]: uncached"
            ]
            assert target["integrity_gate_requests"] == 2
            assert target["visual_gate_triggered_count"] == 1
            assert target["visual_gate_paths"] == ["chart.png"]
            assert target["visual_gate_requests"] == 1
            assert target["warm_verify_triggered"] is True
            assert target["warm_verify_requests"] == 3
            assert target["warm_verify_tool_calls"] == 2
            assert target["warm_verify_nudge_sent"] is True
            assert target["structural_diff_defects"] == 1
            assert target["git_secret_leak_defects"] == 2
            assert "fin-job-1" in target["verifier_transcripts"]
            assert (
                tmp_path / "out_g13_def" / target["verifier_transcripts"]["fin-job-1"]
            ).is_file()

    @pytest.mark.asyncio
    async def test_gen13_finisher_rejects_bool_max_requests_and_derives_reduced_double_fallbacks(
        self, tmp_path: Path
    ) -> None:
        """MINOR-1 & MINOR-4 regressions:
        * ``finisher_max_requests`` rejects ``True``/``False`` instead of coercing to ``1``/``0``.
        * Reduced test doubles omitting top-level ``challenge_kinds`` / ``critic_efforts`` /
          ``needs_visual_audit`` still derive them from ``finisher_runs``.
        """
        for bad_val in (True, False):
            with pytest.raises(ValidationError):
                GuestWorkerConfig.model_validate(
                    {
                        "instruction": "Verify output.",
                        "provider": "anthropic",
                        "model": "claude-sonnet-5-5",
                        "cwd": str(tmp_path),
                        "output_dir": str(tmp_path / "out_bool"),
                        "config_dir": str(tmp_path / "cfg_bool"),
                        "finisher_max_requests": bad_val,
                    }
                )

        async def on_prompt(
            _s: FakeSession, _text: str, _images: Sequence[ImageContent] | None = None
        ) -> None:
            return None

        fake = FakeSession(on_prompt=on_prompt)
        fake.completion_verification_telemetry = {  # type: ignore[attr-defined]
            "mode": "auto",
            "strategy": "finisher",
            "verdicts": [],
            "finisher_runs": [
                {
                    "outcome": "needs_fix",
                    "mode": "audit_only",
                    "effort": "high",
                    "needs_visual_audit": True,
                    "challenge_kind": "finisher_needs_fix",
                    "requests": 2,
                    "tool_calls": 1,
                    "mutating_tool_calls": 0,
                    "cost_usd": 0.01,
                    "ended_by": "finish_qa",
                }
            ],
        }

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = GuestWorkerConfig.model_validate(
            {
                "instruction": "Verify visual slide deck.",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cwd": str(tmp_path),
                "output_dir": str(tmp_path / "out_reduced"),
                "config_dir": str(tmp_path / "cfg_reduced"),
            }
        )
        outcome = await run_guest_worker(cfg, session_opener=opener)
        assert outcome["completion_verification_challenge_kinds"] == ["finisher_needs_fix"]
        assert outcome["completion_verification_critic_efforts"] == ["high"]
        assert outcome["completion_verification_needs_visual_audit"] is True

    @pytest.mark.asyncio
    async def test_step275_warm_verify_budget_exhaustion_completes_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PR #5328 MAJOR-3 end-to-end regression: exhausting Step 2.75's
        ``ScopedRequestBudget(8, scope='warm-adversarial-verify')`` on a real
        ``Session`` inside ``run_guest_worker`` emits the parent-turn refusal
        cue (never ``Subagent request budget reached``), records
        ``warm_verify_budget_hit=True``, and finishes with
        ``status='completed', terminal_reason='warm-verify-request-budget'``
        (never ``status='failed', terminal_reason='aborted'``)."""
        import local_operator.session.session as session_mod
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
            ToolResult,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "live_cfg_wv"))
        ws = tmp_path / "ws_wv_budget"
        ws.mkdir()
        target_file = ws / "output.txt"
        target_file.write_text("initial\n", encoding="utf-8")

        async def do_write(tool_call_id, args, signal=None, on_update=None, context=None):
            del signal, on_update, context
            p = ws / str(args.get("path", "output.txt"))
            p.write_text(str(args.get("content", "updated\n")), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="wrote")],
            )

        async def do_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del args, signal, on_update, context
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text=target_file.read_text(encoding="utf-8"))],
            )

        tools = [
            AgentTool(name="write", description="write", execute=do_write),
            AgentTool(name="read", description="read", execute=do_read),
        ]

        # Advance monotonic clock past the 60s Step 2.75 threshold once the
        # primary work finishes so Step 2.75 triggers deterministically.
        base_mono = session_mod.time.monotonic()
        mono_offset = {"s": 0.0}
        monkeypatch.setattr(session_mod.time, "monotonic", lambda: base_mono + mono_offset["s"])

        call_num = {"n": 0}
        seen_tool_results: list[str] = []

        def respond(request: ChatRequest) -> list[Any]:
            call_num["n"] += 1
            for msg in request.messages:
                if getattr(msg, "role", None) == "tool":
                    seen_tool_results.append(getattr(msg, "text", "") or "")
            # Request 1: emit 12 tool calls (1 write + 11 reads) to qualify as a
            # substantive mutating turn.
            if call_num["n"] == 1:
                events: list[Any] = [
                    StreamToolCallDelta(
                        index=0,
                        id="w-0",
                        name="write",
                        argument_delta=json.dumps({"path": "output.txt", "content": "done\n"}),
                    )
                ]
                for idx in range(1, 12):
                    events.append(
                        StreamToolCallDelta(
                            index=idx,
                            id=f"r-{idx}",
                            name="read",
                            argument_delta=json.dumps({"path": "output.txt"}),
                        )
                    )
                events.append(StreamEndEvent(stop_reason="toolUse"))
                return events
            # Request 2: complete primary turn after >= 60s elapsed -> Step 2.75 fires!
            if call_num["n"] == 2:
                mono_offset["s"] = 90.0
                return [
                    StreamTextDelta(delta="Primary work complete."),
                    StreamEndEvent(stop_reason="stop"),
                ]
            # Requests 3..10 (Step 2.75 budget = 8): keep requesting tool calls so
            # request 9 (7/8) hits the tool refusal cue and the 9th Step 2.75
            # request (attempt #11) exhausts ScopedRequestBudget(8).
            return [
                StreamTextDelta(delta=f"Warm verify probe {call_num['n']}."),
                StreamToolCallDelta(
                    index=0,
                    id=f"wv-read-{call_num['n']}",
                    name="read",
                    argument_delta=json.dumps({"path": "output.txt"}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=tools,
            transcript=Transcript(tmp_path / "real_sess_wv_budget"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        real_session.set_completion_verification("auto", strategy="verified")

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = _base_config(
            tmp_path / "wv_budget_run",
            cwd=str(ws),
            max_usd=5.0,
            completion_verification="auto",
            completion_verification_strategy="verified",
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        # 2 primary requests + 8 Step 2.75 requests = 10 dispatched provider calls.
        assert len(stream.requests) == 10
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "warm-verify-request-budget"
        assert outcome["warm_verify_triggered"] is True
        assert outcome["warm_verify_budget_hit"] is True
        assert outcome["warm_verify_requests"] == 8
        assert real_session.completion_verification_telemetry["warm_verify_budget_hit"] is True
        assert stream._scoped_request_budgets == []
        # Parent-turn refusal cue emitted on 7/8, never subagent wording.
        assert any(
            "Warm adversarial verification request budget reached (7 of 8 requests used)" in txt
            for txt in seen_tool_results
        )
        assert not any("Subagent request budget reached" in txt for txt in seen_tool_results)

    @pytest.mark.asyncio
    async def test_failed_turn_populates_outcome_error_diagnostic(self, tmp_path: Path) -> None:
        """Gen 16 telemetry fix (``t077`` Sonnet): when a turn terminates with
        ``stop_reason='error'``, ``outcome['error']`` records the turn error rather
        than ``None``."""

        def on_prompt(sess: FakeSession, text: str, images: Sequence[ImageContent] | None) -> None:
            del text, images
            err_msg = Message(role="assistant", content=[], stop_reason="error")
            sess.emit_event(MessageEndEvent(message=err_msg))
            sess.emit_event(
                AgentEndEvent(
                    messages=[err_msg],
                    error="invalid request (HTTP 400): bad tool_result payload",
                )
            )

        fake = FakeSession(on_prompt=on_prompt)

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            yield fake

        cfg = _base_config(tmp_path / "failed_turn_err")
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "failed"
        assert outcome["terminal_reason"] == "error"
        assert outcome["error"] is not None
        assert "HTTP 400" in outcome["error"]

    def test_gen16_1_kickoff_includes_best_effort_checkout_and_dialog_completion(
        self, tmp_path: Path
    ) -> None:
        """Gen 16.1 (`t065` & `t002` Sol): kickoff carries best-effort preference
        checkout completion and GUI import/save/submit dialog completion even
        when ``ask_dir`` is not configured."""
        for ask_dir in (None, str(tmp_path / "ask_dir")):
            prompt = build_kickoff_prompt(
                _base_config(tmp_path / f"ko_{bool(ask_dir)}", ask_dir=ask_dir)
            )
            assert (
                "complete requested bookings, purchases, and submissions even when a site" in prompt
            )
            assert "best-effort" in prompt
            assert "rather than abandoning checkout" in prompt
            assert (
                "finish requested GUI import/save/submit dialogs rather than stopping "
                "on a preview window" in prompt
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("gate_kind", "expected_limit", "expected_reason", "expected_cue", "hit_key", "req_key"),
        [
            (
                "integrity",
                12,
                "integrity-gate-request-budget",
                "Artifact integrity repair request budget reached (11 of 12 requests used)",
                "integrity_gate_budget_hit",
                "integrity_gate_requests",
            ),
            (
                "visual",
                6,
                "visual-gate-request-budget",
                "Visual inspection request budget reached (5 of 6 requests used)",
                "visual_gate_budget_hit",
                "visual_gate_requests",
            ),
            (
                "skipped_verification",
                5,
                "skipped-verification-request-budget",
                "Skipped-verification check request budget reached (4 of 5 requests used)",
                "skipped_verification_budget_hit",
                "skipped_verification_requests",
            ),
        ],
    )
    async def test_gen16_1_gate_budget_caps_complete_cleanly_with_explicit_terminal_reasons(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        gate_kind: str,
        expected_limit: int,
        expected_reason: str,
        expected_cue: str,
        hit_key: str,
        req_key: str,
    ) -> None:
        """Gen 16.1: exhausting Step 2.25 (12r), Step 2.30 (6r), or Step 2.45 (8r)
        on a real ``Session`` inside ``run_guest_worker`` emits the parent-turn
        refusal cue, sets ``*_budget_hit=True`` in ``outcome.json``, and finishes
        with ``status='completed'`` and the explicit terminal reason (never
        ``status='failed', terminal_reason='aborted'``)."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
            ToolResult,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / f"cfg_{gate_kind}"))
        ws = tmp_path / f"ws_{gate_kind}"
        ws.mkdir()

        async def do_write(tool_call_id, args, signal=None, on_update=None, context=None):
            del signal, on_update, context
            name = str(args.get("path", "out.txt"))
            p = ws / name
            if name.endswith(".png"):
                p.write_bytes(_png_bytes(40, 30))
            else:
                p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="wrote")],
            )

        async def do_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del args, signal, on_update, context
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text="read-ok")],
            )

        tools = [
            AgentTool(name="write", description="write", execute=do_write),
            AgentTool(name="read", description="read", execute=do_read),
        ]

        call_num = {"n": 0}
        seen_tool_results: list[str] = []

        def respond(request: ChatRequest) -> list[Any]:
            call_num["n"] += 1
            for msg in request.messages:
                if getattr(msg, "role", None) == "tool":
                    seen_tool_results.append(getattr(msg, "text", "") or "")
            if call_num["n"] == 1:
                if gate_kind == "integrity":
                    arg = {"path": "broken.py", "content": "def bad(:\n"}
                elif gate_kind == "visual":
                    arg = {"path": "chart.png", "content": "png"}
                else:
                    arg = {"path": "summary.txt", "content": "done\n"}
                return [
                    StreamToolCallDelta(
                        index=0, id="w-1", name="write", argument_delta=json.dumps(arg)
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            if call_num["n"] == 2:
                draft = (
                    "I left the import dialog open without confirming the import."
                    if gate_kind == "skipped_verification"
                    else "Primary task complete."
                )
                return [StreamTextDelta(delta=draft), StreamEndEvent(stop_reason="stop")]
            # Keep calling read inside the gate until ScopedRequestBudgetExceeded trips!
            return [
                StreamTextDelta(delta=f"Gate probe {call_num['n']}."),
                StreamToolCallDelta(
                    index=0,
                    id=f"probe-{call_num['n']}",
                    name="read",
                    argument_delta=json.dumps({"path": "out.txt"}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=tools,
            transcript=Transcript(tmp_path / f"real_sess_{gate_kind}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        real_session.set_completion_verification("auto", strategy="deterministic")

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = _base_config(
            tmp_path / f"run_{gate_kind}",
            cwd=str(ws),
            max_usd=5.0,
            completion_verification="auto",
            completion_verification_strategy="deterministic",
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        # 2 primary requests + expected_limit gate requests dispatched before cap trips.
        assert len(stream.requests) == 2 + expected_limit
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == expected_reason
        assert outcome[hit_key] is True
        assert outcome[req_key] == expected_limit
        if gate_kind == "skipped_verification":
            assert outcome["skipped_verification_triggered"] is True
        assert real_session.completion_verification_telemetry[hit_key] is True
        assert stream._scoped_request_budgets == []
        assert any(expected_cue in txt for txt in seen_tool_results)
        assert not any("Subagent request budget reached" in txt for txt in seen_tool_results)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("gate_kind", "expected_limit", "hit_key"),
        [
            ("integrity", 12, "integrity_gate_budget_hit"),
            ("visual", 6, "visual_gate_budget_hit"),
            ("skipped_verification", 5, "skipped_verification_budget_hit"),
        ],
    )
    async def test_gen16_1_terminal_error_on_gate_final_handoff_is_never_masked_as_completed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        gate_kind: str,
        expected_limit: int,
        hit_key: str,
    ) -> None:
        """Gen 16.1 (MAJOR-3): when a scoped gate hits ``tool_refusal_message()``
        on request ``limit - 1`` (setting ``*_budget_hit = True``) and the final
        handoff request ``limit`` returns a terminal provider error
        (``stop_reason='error'``), ``run_guest_worker`` MUST report
        ``status='failed'`` with the provider error preserved (never masked as
        ``status='completed'``)."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
            ToolResult,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / f"cfg_err_{gate_kind}"))
        ws = tmp_path / f"ws_err_{gate_kind}"
        ws.mkdir()

        async def do_write(tool_call_id, args, signal=None, on_update=None, context=None):
            del signal, on_update, context
            name = str(args.get("path", "out.txt"))
            p = ws / name
            if name.endswith(".png"):
                p.write_bytes(_png_bytes(40, 30))
            else:
                p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="wrote")],
            )

        async def do_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del args, signal, on_update, context
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text="read-ok")],
            )

        tools = [
            AgentTool(name="write", description="write", execute=do_write),
            AgentTool(name="read", description="read", execute=do_read),
        ]

        call_num = {"n": 0}
        final_handoff_call = 2 + expected_limit

        def respond(_request: ChatRequest) -> list[Any]:
            call_num["n"] += 1
            if call_num["n"] == 1:
                if gate_kind == "integrity":
                    arg = {"path": "broken.py", "content": "def bad(:\n"}
                elif gate_kind == "visual":
                    arg = {"path": "chart.png", "content": "png"}
                else:
                    arg = {"path": "summary.txt", "content": "done\n"}
                return [
                    StreamToolCallDelta(
                        index=0, id="w-1", name="write", argument_delta=json.dumps(arg)
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            if call_num["n"] == 2:
                draft = (
                    "I left the import dialog open without confirming the import."
                    if gate_kind == "skipped_verification"
                    else "Primary task complete."
                )
                return [StreamTextDelta(delta=draft), StreamEndEvent(stop_reason="stop")]
            if call_num["n"] == final_handoff_call:
                return [
                    StreamEndEvent(
                        stop_reason="error",
                        error="HTTP 400 Bad Request: invalid payload",
                    )
                ]
            return [
                StreamTextDelta(delta=f"Gate probe {call_num['n']}."),
                StreamToolCallDelta(
                    index=0,
                    id=f"probe-{call_num['n']}",
                    name="read",
                    argument_delta=json.dumps({"path": "out.txt"}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=tools,
            transcript=Transcript(tmp_path / f"real_sess_err_{gate_kind}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        real_session.set_completion_verification("auto", strategy="deterministic")

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = _base_config(
            tmp_path / f"run_err_{gate_kind}",
            cwd=str(ws),
            max_usd=5.0,
            completion_verification="auto",
            completion_verification_strategy="deterministic",
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )

        assert len(stream.requests) == final_handoff_call
        assert outcome[hit_key] is True
        assert outcome["status"] == "failed"
        assert outcome["terminal_reason"] == "error"
        assert outcome["error"] is not None
        assert "HTTP 400 Bad Request: invalid payload" in outcome["error"]
        assert stream._scoped_request_budgets == []

    @pytest.mark.asyncio
    async def test_gen19b_evidence_audit_telemetry_forwarded_to_outcome_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gen 19B: guest_worker forwards all Stage 1 / Stage 2 evidence-audit
        telemetry keys into ``outcome.json`` while preserving all existing keys."""
        from local_operator.harness.types import (
            AgentTool,
            ChatRequest,
            ModelSpec,
            StreamEndEvent,
            StreamTextDelta,
            StreamToolCallDelta,
            StreamUsageEvent,
            ToolResult,
            Usage,
        )
        from local_operator.session.session import Session
        from local_operator.session.transcript import Transcript
        from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_ea_tel"))
        ws = tmp_path / "ws_ea_tel"
        ws.mkdir()
        (ws / "src.txt").write_text("target=42\n", encoding="utf-8")

        async def do_read(tool_call_id, args, signal=None, on_update=None, context=None):
            del signal, on_update, context
            p = ws / str(args.get("path", "src.txt"))
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text=p.read_text(encoding="utf-8") if p.is_file() else "")],
            )

        async def do_write(tool_call_id, args, signal=None, on_update=None, context=None):
            del signal, on_update, context
            p = ws / str(args.get("path", "out.txt"))
            p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="wrote")],
            )

        tools = [
            AgentTool(name="read", description="read", execute=do_read),
            AgentTool(name="write", description="write", execute=do_write),
        ]

        step = {"n": 0}
        repair_payload = json.dumps(
            {
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "out.txt must contain target=42",
                        "status": "CONTRADICTED",
                        "evidence": (
                            "Read of src.txt showed target=42 while out.txt wrote target=0."
                        ),
                        "target": "out.txt",
                        "check": "read out.txt and verify target=42",
                    }
                ],
            }
        )

        def respond(req: ChatRequest) -> list[Any]:
            if req.purpose == "evidence_audit":
                u = Usage(
                    input_tokens=400,
                    output_tokens=120,
                    cache_read_tokens=19_600,
                    usd_cost=0.019,
                    provider="anthropic",
                    model_id="claude-sonnet-4-6",
                )
                return [
                    StreamTextDelta(delta=repair_payload),
                    StreamUsageEvent(usage=u),
                    StreamEndEvent(stop_reason="stop", usage=u),
                ]
            step["n"] += 1
            n = step["n"]
            if n <= 9:
                return [
                    StreamToolCallDelta(
                        index=0, id=f"r-{n}", name="read", argument_delta='{"path": "src.txt"}'
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            if n == 10:
                return [
                    StreamToolCallDelta(
                        index=0,
                        id="w-1",
                        name="write",
                        argument_delta='{"path": "out.txt", "content": "target=0\\n"}',
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            if n == 11:
                return [
                    StreamTextDelta(delta="Initial write done."),
                    StreamEndEvent(stop_reason="stop"),
                ]
            if n == 12:
                # Zero-tool Stage 2 reply -> triggers 1-shot anti-rubber-stamp nudge!
                return [
                    StreamTextDelta(delta="Looks fine from memory."),
                    StreamEndEvent(stop_reason="stop"),
                ]
            if n == 13:
                return [
                    StreamToolCallDelta(
                        index=0,
                        id="w-fix",
                        name="write",
                        argument_delta='{"path": "out.txt", "content": "target=42\\n"}',
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            return [
                StreamTextDelta(delta="Fixed out.txt to target=42."),
                StreamEndEvent(stop_reason="stop"),
            ]

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=tools,
            transcript=Transcript(tmp_path / "sess_ea_tel"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        real_session.set_completion_verification("auto", strategy="deterministic")
        # Route Step 2.35 to the preserved legacy warm-fork evidence auditor to verify
        # backwards-compatible Gen 19B/20 telemetry forwarding alongside Gen 21B.
        monkeypatch.setattr(
            real_session,
            "_contract_verification_continuation",
            real_session._post_mutation_verify_continuation,
        )

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = _base_config(
            tmp_path / "run_ea_tel",
            cwd=str(ws),
            max_usd=5.0,
            completion_verification="auto",
            completion_verification_strategy="deterministic",
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: _png_bytes(640, 480),
        )
        assert outcome["status"] == "completed"
        assert outcome["evidence_audit_ran"] is True
        assert outcome["evidence_audit_verdict"] == "REPAIR"
        assert outcome["evidence_audit_outcome"] == "repair"
        assert outcome["evidence_audit_gap_count"] == 1
        assert outcome["evidence_audit_cache_read_share"] == pytest.approx(0.98)
        assert outcome["evidence_audit_cost_usd"] == pytest.approx(0.019)
        assert outcome["evidence_audit_nudge_sent"] is True
        assert outcome["post_mutation_verify_triggered"] is True
        assert outcome["post_mutation_verify_zero_tool_yield"] is False
        assert outcome["post_mutation_verify_paths"] == ["out.txt"]
        assert outcome["post_mutation_verify_requests"] >= 2
        assert outcome["post_mutation_verify_budget_hit"] is False
