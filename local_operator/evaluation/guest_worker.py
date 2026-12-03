"""Target-resident ``local-operator`` SDK guest worker for desktop environments.

Runs a single autonomous desktop task directly inside a Linux X11 VM or
container using the centralized :func:`local_operator.sdk.open_session` runtime
(the exact ``Session`` loop, tool execution, subagent delegation, compaction,
and :meth:`Session.verify_completion` machinery — never a custom agent loop).

Key properties:

* **Benchmark-agnostic by construction.** Zero benchmark-specific prompts,
  hints, or evaluator dependencies.
* **Native + GUI hybrid surface.** Pins ``SessionSpec.tools`` to the native
  local working set (``read``, ``write``, ``edit``, ``glob``, ``grep``,
  ``bash``, ``eval``, ``todo``, ``task``, ``hub``, ``jobs``, ``wait``,
  ``agent``, ``team``) plus the declared ``desktop`` MCP tools from
  :mod:`local_operator.evaluation.desktop_mcp`, excluding host-only and
  interactive-only tools.
* **Spend & wall-time guardrails.** Enforces ``wall_s`` via ``session.abort``
  and optional ``max_usd`` via :class:`CappedAllowance` + ``RequestAdmission``.
* **Native completion verification.** Runs up to ``verifier_rounds`` (0..2)
  fresh-context :meth:`Session.verify_completion` checks with visual evidence,
  challenging the same session via :func:`build_verdict_challenge` on
  ``FAIL``/``INCONCLUSIVE`` verdicts.
* **Secret hygiene.** Reads only the named ``api_key_env`` variable, scrubs
  credential values from every persisted artifact (``events.jsonl.gz``,
  ``outcome.json``, ``verifier/*.jsonl``), and removes sensitive auth files on
  exit.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gzip
import json
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_operator import sdk
from local_operator.evaluation.adapters.api import bound_screen_frame
from local_operator.evaluation.desktop_mcp import (
    ASK_USER_TOOL,
    DEFAULT_SERVICE_PREFIX,
    DEFAULT_SETTLE_S,
    DESKTOP_ACTIONS_TOOL,
    DESKTOP_INSPECT_REGION_TOOL,
    DESKTOP_UI_TREE_TOOL,
)
from local_operator.evaluation.desktop_mcp import SERVER_NAME as DESKTOP_SERVER_NAME
from local_operator.evaluation.desktop_mcp import (
    START_SERVICE_TOOL,
    capture_screen_http,
    capture_screen_local,
    offered_tool_names,
)
from local_operator.evaluation.receipts import CappedAllowance
from local_operator.harness.request_admission import RequestAdmissionRefused
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    ImageContent,
    MessageEndEvent,
)
from local_operator.harness.verifier import VerifierLimits, build_verdict_challenge
from local_operator.harness.verifier_evidence import (
    VerifierEvidence,
    VerifierEvidenceItem,
)
from local_operator.headless_print import printable_event
from local_operator.mcp.tool_bridge import create_mcp_tool_name
from local_operator.model.costs import _recorded_cost, cost_summary, turn_cost
from local_operator.redaction_shapes import is_credential_name, scrub_secrets
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec

#: Native local-operator tools granted to the target-resident desktop worker.
#: Deliberately excludes host-only and interactive-only tools such as
#: ``web_search``, ``web_read``, ``web_fetch``, ``browser``, ``bridge``,
#: ``network``, ``sessions``, ``send``, ``wake``, ``monitor``, ``notify``,
#: ``ask``, and ``ask_withdraw``.
GUEST_WORKER_NATIVE_TOOLS: tuple[str, ...] = (
    "read",
    "write",
    "edit",
    "glob",
    "grep",
    "bash",
    "eval",
    "todo",
    "task",
    "hub",
    "jobs",
    "wait",
    "agent",
    "team",
)

#: Per-server MCP client request timeout (milliseconds). Sized above the 300 s
#: ``ask_user`` default so the MCP client never cuts a legitimate user reply.
DESKTOP_MCP_TIMEOUT_MS = 360_000

#: Minimum remaining wall-clock budget (seconds) required to start another
#: completion verification round.
MIN_VERIFIER_REMAINING_WALL_S = 120.0

#: Safety headroom reserved when sizing a verifier round's ``wall_s`` inside the
#: remaining episode wall budget.
VERIFIER_WALL_HEADROOM_S = 30.0

#: Bounded shutdown timeout when draining owned child/subagent work at exit.
DEFAULT_SHUTDOWN_TIMEOUT_S = 30.0

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")

#: Sensitive filenames under ``config_dir`` removed in ``finally`` so an
#: inference credential or temporary auth artifact never outlives the worker.
_SENSITIVE_CONFIG_PATTERNS = (
    "credentials.env",
    "credentials.json",
    "credentials.yml",
    "credentials.yaml",
    "auth.json",
    "auth_store.sqlite",
    "auth_store.sqlite-wal",
    "auth_store.sqlite-shm",
    "secrets.db",
    "secrets.db-wal",
    "secrets.db-shm",
    "secrets.enc",
    ".env",
)


class GuestWorkerConfig(BaseModel):
    """Validated JSON configuration for one target-resident worker run."""

    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    reasoning_effort: str | None = None
    api_key_env: str | None = None
    cwd: str = "/home/user"
    output_dir: str = Field(min_length=1)
    config_dir: str = Field(min_length=1)
    agent_home: str | None = None
    allow_volatile: bool = True
    wall_s: float = Field(default=3600.0, gt=0.0)
    max_usd: float | None = Field(default=None, gt=0.0)
    verifier_rounds: int = Field(default=2, ge=0, le=2)
    verifier_max_commands: int = Field(default=20, ge=1)
    verifier_wall_s: float = Field(default=180.0, gt=0.0)
    screenshot_url: str | None = None
    a11y_url: str | None = None
    ask_dir: str | None = None
    service_prefix: str = DEFAULT_SERVICE_PREFIX
    settle_s: float = Field(default=DEFAULT_SETTLE_S, ge=0.0)
    current_date: str | None = None
    extra_system_note: str | None = None
    mcp_ready_timeout_s: float = Field(default=30.0, gt=0.0)
    python_executable: str | None = None

    @field_validator("instruction", "provider", "model", "cwd", "output_dir", "config_dir")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must be a non-empty string")
        return stripped

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _ENV_NAME_RE.match(stripped):
            raise ValueError(
                f"api_key_env must be a valid environment variable name (got {value!r})"
            )
        return stripped

    @field_validator("wall_s", "verifier_wall_s", "settle_s", "mcp_ready_timeout_s")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("numeric timing field must be finite")
        return value

    @field_validator("max_usd")
    @classmethod
    def _validate_max_usd(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("max_usd must be finite")
        return value


def load_config(path: str | Path) -> GuestWorkerConfig:
    """Load and validate a :class:`GuestWorkerConfig` from a JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"guest worker config at {path} must be a JSON object")
    return GuestWorkerConfig.model_validate(data)


def guest_worker_tool_surface(*, ask_enabled: bool) -> tuple[str, ...]:
    """Return the exact ``SessionSpec.tools`` inventory for a guest worker run."""
    mcp_tools = tuple(
        create_mcp_tool_name(DESKTOP_SERVER_NAME, tool_name)
        for tool_name in offered_tool_names(ask_enabled=ask_enabled)
    )
    return (*GUEST_WORKER_NATIVE_TOOLS, *mcp_tools)


@dataclass(frozen=True)
class DesktopMcpDeclaration:
    """Resolved details of the ``mcp.json`` entry seeded for ``desktop_mcp``."""

    server_name: str
    config_path: Path
    command: str
    args: tuple[str, ...]
    enabled_tools: tuple[str, ...]
    session_tool_names: tuple[str, ...]


def declare_desktop_mcp_server(
    config: GuestWorkerConfig,
    *,
    config_dir: Path | None = None,
) -> DesktopMcpDeclaration:
    """Atomically write the ``desktop`` MCP server declaration into ``<config_dir>/mcp.json``."""
    target_dir = config_dir if config_dir is not None else Path(config.config_dir)
    executable = config.python_executable or sys.executable
    args = [
        "-m",
        "local_operator.evaluation.desktop_mcp",
        "--service-prefix",
        config.service_prefix,
        "--settle-s",
        str(config.settle_s),
    ]
    if config.screenshot_url:
        args.extend(["--screenshot-url", config.screenshot_url])
    if config.a11y_url:
        args.extend(["--a11y-url", config.a11y_url])
    if config.ask_dir:
        args.extend(["--ask-dir", config.ask_dir])

    ask_enabled = bool(config.ask_dir)
    enabled_tools = offered_tool_names(ask_enabled=ask_enabled)
    session_tools = tuple(
        create_mcp_tool_name(DESKTOP_SERVER_NAME, tool_name) for tool_name in enabled_tools
    )

    entry: dict[str, Any] = {
        "type": "stdio",
        "command": executable,
        "args": args,
        "preloadTools": True,
        "enabledTools": list(enabled_tools),
        # Allow worker subagents to inspect the desktop when helpful;
        # Session.verify_completion independently applies verifier_ceiling,
        # which withdraws all MCP tools and keeps the verifier strictly local
        # read-only (read/glob/grep/write-confined bash).
        "ownTurnOnly": False,
        "timeout": DESKTOP_MCP_TIMEOUT_MS,
    }

    config_path = target_dir / "mcp.json"
    document: dict[str, Any] = {}
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"existing mcp.json at {config_path} must be a JSON object")
        document = existing

    servers = document.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers[DESKTOP_SERVER_NAME] = entry
    document["mcpServers"] = servers

    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp_path = config_path.with_name(f".{config_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, config_path)

    return DesktopMcpDeclaration(
        server_name=DESKTOP_SERVER_NAME,
        config_path=config_path,
        command=executable,
        args=tuple(args),
        enabled_tools=enabled_tools,
        session_tool_names=session_tools,
    )


def _seed_config_dir(config: GuestWorkerConfig, config_dir: Path) -> DesktopMcpDeclaration:
    """Prepare the isolated ``LOCAL_OPERATOR_CONFIG_DIR`` before opening a session."""
    config_dir.mkdir(parents=True, exist_ok=True)
    declaration = declare_desktop_mcp_server(config, config_dir=config_dir)

    config_yml = config_dir / "config.yml"
    if not config_yml.exists():
        # Minimal valid config so ConfigManager never falls back to ambient defaults.
        config_yml.write_text(
            "values:\n"
            f"  hosting: {json.dumps(config.provider)}\n"
            f"  model_name: {json.dumps(config.model)}\n"
            "  auto_save_conversation: false\n",
            encoding="utf-8",
        )

    if config.extra_system_note and config.extra_system_note.strip():
        (config_dir / "system_prompt.md").write_text(
            config.extra_system_note.strip() + "\n", encoding="utf-8"
        )

    return declaration


def build_kickoff_prompt(config: GuestWorkerConfig) -> str:
    """Build the generic, benchmark-agnostic desktop-agent kickoff prompt."""
    actions_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_ACTIONS_TOOL)
    inspect_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_INSPECT_REGION_TOOL)
    ui_tree_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_UI_TREE_TOOL)
    service_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, START_SERVICE_TOOL)
    ask_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, ASK_USER_TOOL)

    lines = [
        "You are operating directly inside the target desktop machine.",
        (
            "You have your full native tools (read, write, edit, glob, grep, bash, eval, "
            "todo, task, hub, jobs, wait, agent, team) for direct file, shell, Python, and "
            "subagent work alongside desktop GUI MCP tools:"
        ),
        (
            f"- `{actions_tool}`: drive mouse/keyboard actions in model_visible coordinates "
            "and capture a fresh screenshot."
        ),
        (
            f"- `{inspect_tool}`: read-only 1:1 native-pixel zoom of a screen region for "
            "sharp text, icons, or dense controls."
        ),
        (
            f"- `{ui_tree_tool}`: on-demand accessibility tree inspection returning exact "
            "model_visible coordinates for visible interactive UI nodes."
        ),
        (
            f"- `{service_tool}`: launch any server, daemon, or background application that "
            "must stay running after your session exits."
        ),
    ]
    if config.ask_dir:
        lines.append(
            f"- `{ask_tool}`: ask the user a clarifying question when the request is "
            "ambiguous or missing required information."
        )
    lines.extend(
        [
            (
                "Prefer direct native file/shell/Python tools whenever they are faster and "
                "more reliable than GUI driving, and use the desktop tools whenever GUI state "
                "or visual interaction is needed. Verify every requirement before giving your "
                "final answer."
            ),
        ]
    )
    if config.current_date and config.current_date.strip():
        lines.append(f"Current date: {config.current_date.strip()}")
    lines.extend(["", "Task:", config.instruction])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Spend admission backed by CappedAllowance("provider_usd_micros", ...)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpendStop:
    reason: str
    recorded_micros: int
    cap_micros: int
    in_flight: int


class UsdSpendAdmission:
    """Request admission policy backed by ``CappedAllowance('provider_usd_micros')``."""

    def __init__(self, max_usd: float, *, model_label: str = "") -> None:
        cap_micros = max(1, round(max_usd * 1_000_000))
        self.allowance = CappedAllowance(
            resource="provider_usd_micros",
            value=cap_micros,
            reporting="required",
        )
        self._model_label = model_label
        self._recorded_micros = Fraction(0)
        self._cost_known = True
        self.pending: set[str] = set()
        self.stop: SpendStop | None = None

    @property
    def cap_micros(self) -> int:
        return int(self.allowance.value)

    def admit(self, request_id: str) -> Callable[[], None]:
        if self.stop is not None:
            raise RequestAdmissionRefused(self.stop.reason)
        reason: str | None = None
        if not self._cost_known:
            reason = "cost-unreported"
        elif self._recorded_micros >= self.cap_micros:
            reason = "budget-cap"
        if reason is not None:
            self.stop = SpendStop(
                reason=reason,
                recorded_micros=round(self._recorded_micros),
                cap_micros=self.cap_micros,
                in_flight=len(self.pending),
            )
            raise RequestAdmissionRefused(reason)

        self.pending.add(request_id)

        def finish() -> None:
            if request_id in self.pending:
                self._cost_known = False
                self.pending.discard(request_id)

        return finish

    def settle(self, observation: RequestFinalObservation) -> None:
        request_id = observation.request_id
        if request_id not in self.pending:
            return
        usage = observation.usage
        cost = _recorded_cost(usage) if usage is not None else None
        if cost is None and usage is not None:
            provider = observation.served_provider or observation.requested_provider
            model_id = observation.served_model_id or observation.requested_model_id
            label = f"{provider}/{model_id}" if provider and model_id else self._model_label
            if label:
                cost = turn_cost(label, usage)
        if cost is None or not math.isfinite(cost):
            self._cost_known = False
        else:
            self._recorded_micros += Fraction(str(cost)) * 1_000_000
        self.pending.discard(request_id)


# ---------------------------------------------------------------------------
# Secret collection, provider env bridging, scrubbing, and cleanup
# ---------------------------------------------------------------------------


def _collect_secret_values(api_key_env: str | None) -> list[str]:
    """Collect active secret values from the process environment for scrubbing."""
    secrets: list[str] = []
    seen: set[str] = set()

    def _add(val: str | None) -> None:
        if val and val not in seen:
            seen.add(val)
            secrets.append(val)

    if api_key_env:
        _add(os.environ.get(api_key_env))
    for name, value in os.environ.items():
        if not value:
            continue
        if is_credential_name(name) or (
            len(value) >= 8 and any(marker in name.upper() for marker in _SECRET_ENV_MARKERS)
        ):
            _add(value)
    return secrets


def _provider_standard_key_env(provider: str) -> str | None:
    """Return the first standard credential env var for ``provider``, if registered."""
    from local_operator.model.registry import SupportedHostingProviders

    for detail in SupportedHostingProviders:
        if detail.id == provider and detail.requiredCredentials:
            return str(detail.requiredCredentials[0])
    return None


def _bridge_provider_api_key(config: GuestWorkerConfig) -> tuple[str | None, str | None]:
    """Bridge a custom ``api_key_env`` onto the provider's standard env var temporarily.

    Returns ``(bridged_env_name, previous_value)`` so ``finally`` restores the
    exact prior environment state.
    """
    if not config.api_key_env:
        return None, None
    value = os.environ.get(config.api_key_env)
    if not value:
        return None, None
    standard_env = _provider_standard_key_env(config.provider)
    if not standard_env or standard_env == config.api_key_env:
        return None, None
    if os.environ.get(standard_env):
        return None, None
    previous = os.environ.get(standard_env)
    os.environ[standard_env] = value
    return standard_env, previous


def _restore_bridged_env(env_name: str | None, previous: str | None) -> None:
    if not env_name:
        return
    if previous is None:
        os.environ.pop(env_name, None)
    else:
        os.environ[env_name] = previous


def scrub_object(value: Any, secrets: Sequence[str]) -> Any:
    """Recursively scrub secrets from JSON-serializable Python values."""
    if isinstance(value, str):
        return scrub_secrets(value, secrets)
    if isinstance(value, list):
        return [scrub_object(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [scrub_object(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            (scrub_secrets(k, secrets) if isinstance(k, str) else k): scrub_object(v, secrets)
            for k, v in value.items()
        }
    return value


def _cleanup_sensitive_files(config_dir: Path) -> None:
    """Best-effort removal of sensitive credential/auth files inside ``config_dir``."""
    for filename in _SENSITIVE_CONFIG_PATTERNS:
        candidate = config_dir / filename
        try:
            if candidate.is_file() or candidate.is_symlink():
                candidate.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Telemetry and turn inspection helpers
# ---------------------------------------------------------------------------


def _message_text(message: Any) -> str:
    if message is None:
        return ""
    if hasattr(message, "text") and isinstance(message.text, str):
        return message.text
    parts: list[str] = []
    for block in getattr(message, "content", None) or ():
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
            if text:
                parts.append(text)
    return "\n".join(parts)


def _extract_stop_reason(event: AgentEndEvent | None) -> str | None:
    if event is None:
        return None
    reason = getattr(event, "stop_reason", None)
    if reason is not None:
        return str(reason)
    messages = getattr(event, "messages", None) or ()
    for msg in reversed(messages):
        if getattr(msg, "role", None) == "assistant":
            msg_reason = getattr(msg, "stop_reason", None)
            if msg_reason is not None:
                return str(msg_reason)
            break
    return None


def _turn_ended_cleanly(event: AgentEndEvent | None) -> bool:
    """Whether the last turn ended normally (not aborted, errored, or truncated)."""
    reason = _extract_stop_reason(event)
    if reason is None:
        return True
    return reason not in {"aborted", "error", "cancelled", "budget"}


def _capture_bounded_screenshot(
    capture_fn: Callable[[], bytes] | None,
) -> tuple[bytes | None, ImageContent | None, str | None]:
    """Capture raw PNG and a bounded :class:`ImageContent`, returning ``(raw, img, summary)``."""
    if capture_fn is None:
        return None, None, None
    try:
        raw_bytes = capture_fn()
        bounded = bound_screen_frame(raw_bytes)
    except Exception:  # noqa: BLE001 — screenshot capture is best-effort on headless rigs
        return None, None, None
    img = ImageContent(
        data=base64.b64encode(bounded.payload).decode("ascii"),
        mime_type=bounded.media_type,
    )
    summary = (
        f"Desktop screenshot captured "
        f"(model_visible={bounded.model_visible.width}×{bounded.model_visible.height}, "
        f"bytes={len(raw_bytes)})."
    )
    return raw_bytes, img, summary


def _copy_scrubbed_verifier_transcripts(
    output_dir: Path,
    transcript_dirs: Mapping[str, str],
    secrets: Sequence[str],
) -> dict[str, str]:
    """Copy verifier child ``transcript.jsonl`` files into ``output_dir/verifier/``, scrubbed."""
    copied: dict[str, str] = {}
    for job_id, directory in sorted(transcript_dirs.items()):
        source = Path(directory) / "transcript.jsonl"
        target = output_dir / "verifier" / f"{job_id}.jsonl"
        try:
            if not source.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with (
                source.open("r", encoding="utf-8", errors="replace") as src,
                target.open("w", encoding="utf-8") as dst,
            ):
                for line in src:
                    dst.write(scrub_secrets(line, secrets))
            copied[job_id] = str(target.relative_to(output_dir))
        except OSError:
            continue
    return copied


def _write_events_gzip(
    output_dir: Path,
    events: Sequence[dict[str, Any]],
    secrets: Sequence[str],
) -> str:
    """Write secret-scrubbed event rows to ``output_dir/events.jsonl.gz`` atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "events.jsonl.gz"
    tmp = output_dir / f".events.{uuid.uuid4().hex[:8]}.jsonl.gz.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in events:
            scrubbed = scrub_object(row, secrets)
            handle.write(json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, target)
    return target.name


def _write_outcome_json(
    output_dir: Path,
    outcome: Mapping[str, Any],
    secrets: Sequence[str],
) -> Path:
    """Write secret-scrubbed ``output_dir/outcome.json`` atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "outcome.json"
    tmp = output_dir / f".outcome.{uuid.uuid4().hex[:8]}.json.tmp"
    scrubbed = scrub_object(dict(outcome), secrets)
    tmp.write_text(json.dumps(scrubbed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------------------
# Main guest-worker episode execution
# ---------------------------------------------------------------------------


async def run_guest_worker(
    config: GuestWorkerConfig,
    *,
    session_opener: Callable[..., Any] | None = None,
    capture_screen_fn: Callable[[], bytes] | None = None,
    min_verifier_remaining_s: float = MIN_VERIFIER_REMAINING_WALL_S,
) -> dict[str, Any]:
    """Run one desktop task episode through ``sdk.open_session`` and write artifacts."""
    started_monotonic = time.monotonic()
    deadline = started_monotonic + float(config.wall_s)

    output_dir = Path(config.output_dir)
    config_dir = Path(config.config_dir)
    agent_home = Path(config.agent_home) if config.agent_home else config_dir / "agent-home"
    cwd = Path(config.cwd)
    output_dir.mkdir(parents=True, exist_ok=True)
    agent_home.mkdir(parents=True, exist_ok=True)

    screenshot_url = config.screenshot_url
    capture_fn: Callable[[], bytes] = capture_screen_fn or (
        (lambda: capture_screen_http(screenshot_url))
        if screenshot_url is not None
        else capture_screen_local
    )

    bridged_env_name: str | None = None
    bridged_env_prev: str | None = None
    secrets = _collect_secret_values(config.api_key_env)

    event_rows: list[dict[str, Any]] = []
    seen_request_ids: set[str] = set()
    request_usages: list[Any] = []
    request_count = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    reasoning_tokens = 0

    verifier_verdicts: list[dict[str, Any]] = []
    verifier_transcript_dirs: dict[str, str] = {}
    final_text = ""
    last_agent_end: AgentEndEvent | None = None
    wall_fired = False
    status = "completed"
    terminal_reason = "completed"
    error_diagnostic: str | None = None
    final_screen_rel: str | None = None

    model_label = f"{config.provider}/{config.model}"
    admission = (
        UsdSpendAdmission(config.max_usd, model_label=model_label)
        if config.max_usd is not None
        else None
    )

    try:
        bridged_env_name, bridged_env_prev = _bridge_provider_api_key(config)
        secrets = _collect_secret_values(config.api_key_env)
        _seed_config_dir(config, config_dir)

        tool_surface = guest_worker_tool_surface(ask_enabled=bool(config.ask_dir))
        spec = SessionSpec(
            hosting=config.provider,
            model=config.model,
            birth_effort=config.reasoning_effort,
            tools=tool_surface,
            approvals=ApprovalPolicy.auto(),
            mcp_ready_timeout_s=config.mcp_ready_timeout_s,
        )
        roots = SessionRoots(
            config_dir=config_dir,
            agent_home=agent_home,
            cwd=cwd,
            allow_volatile=config.allow_volatile,
        )

        opener = session_opener or sdk.open_session
        context = opener(spec, roots=roots, mode="own")

        request_unsubscribe: Callable[[], None] | None = None
        admission_uninstall: Callable[[], None] | None = None
        event_unsubscribe: Callable[[], None] | None = None
        wall_timer: asyncio.TimerHandle | None = None

        session: Any = await context.__aenter__()
        try:

            def _on_event(event: AgentEvent) -> None:
                nonlocal final_text, last_agent_end
                if (
                    isinstance(event, MessageEndEvent)
                    and getattr(event.message, "role", None) == "assistant"
                ):
                    text = _message_text(event.message)
                    if text:
                        final_text = text
                elif isinstance(event, AgentEndEvent):
                    last_agent_end = event
                    for msg in reversed(getattr(event, "messages", None) or ()):
                        if getattr(msg, "role", None) == "assistant":
                            text = _message_text(msg)
                            if text:
                                final_text = text
                            break
                try:
                    projected = printable_event(event)
                except Exception:  # noqa: BLE001 — never fail a run on event projection
                    projected = {"type": getattr(event, "type", type(event).__name__)}
                event_rows.append({"ts": round(time.time(), 3), "event": projected})

            def _on_request(observation: RequestFinalObservation) -> None:
                nonlocal request_count, input_tokens, output_tokens
                nonlocal cache_read_tokens, cache_write_tokens, reasoning_tokens
                req_id = observation.request_id
                if not req_id or req_id in seen_request_ids:
                    return
                seen_request_ids.add(req_id)
                if admission is not None:
                    admission.settle(observation)
                request_count += 1
                usage = observation.usage
                if usage is not None:
                    request_usages.append(usage)
                    input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
                    output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
                    cache_read_tokens += int(getattr(usage, "cache_read_tokens", 0) or 0)
                    cache_write_tokens += int(getattr(usage, "cache_write_tokens", 0) or 0)
                    reasoning_tokens += int(getattr(usage, "reasoning_tokens", 0) or 0)

            event_unsubscribe = session.subscribe(_on_event)
            if hasattr(session, "subscribe_requests"):
                request_unsubscribe = session.subscribe_requests(_on_request)
            if admission is not None and hasattr(session, "install_request_admission"):
                admission_uninstall = session.install_request_admission(admission.admit)

            def _on_wall() -> None:
                nonlocal wall_fired
                wall_fired = True
                if hasattr(session, "abort"):
                    session.abort("guest worker wall budget")

            loop = asyncio.get_running_loop()
            remaining_initial = max(0.0, deadline - time.monotonic())
            wall_timer = loop.call_later(remaining_initial, _on_wall)

            # Capture initial desktop screenshot before turn 1 (best-effort).
            _, initial_image, _ = _capture_bounded_screenshot(capture_fn)
            kickoff = build_kickoff_prompt(config)
            try:
                await session.prompt(
                    kickoff,
                    images=[initial_image] if initial_image is not None else None,
                )

                # Native Session.verify_completion loop (0..verifier_rounds).
                round_idx = 0
                while (
                    round_idx < config.verifier_rounds
                    and not wall_fired
                    and (admission is None or admission.stop is None)
                    and _turn_ended_cleanly(last_agent_end)
                ):
                    remaining = deadline - time.monotonic()
                    if remaining < min_verifier_remaining_s:
                        verifier_verdicts.append(
                            {
                                "round": round_idx + 1,
                                "status": "SKIPPED",
                                "reason": "insufficient-wall-time",
                                "remaining_s": round(max(0.0, remaining), 3),
                            }
                        )
                        break

                    _, screen_img, obs_summary = _capture_bounded_screenshot(capture_fn)
                    typed_evidence: VerifierEvidence | None = None
                    if screen_img is not None:
                        typed_evidence = VerifierEvidence(
                            items=(VerifierEvidenceItem("frame:final_screen", screen_img),),
                            required_modalities=frozenset({"image"}),
                        )

                    round_wall_s = min(
                        float(config.verifier_wall_s),
                        max(1.0, remaining - VERIFIER_WALL_HEADROOM_S),
                    )
                    verdict = await session.verify_completion(
                        request=config.instruction,
                        claim=final_text,
                        observation=obs_summary,
                        typed_evidence=typed_evidence,
                        limits=VerifierLimits(
                            max_commands=config.verifier_max_commands,
                            wall_s=round_wall_s,
                        ),
                    )
                    verdict_record = {"round": round_idx + 1, **verdict.as_record()}
                    verifier_verdicts.append(verdict_record)
                    if verdict.job_id and verdict.transcript_dir:
                        verifier_transcript_dirs[str(verdict.job_id)] = str(verdict.transcript_dir)

                    if verdict.status == "PASS":
                        break

                    round_idx += 1
                    if (
                        verdict.status in ("FAIL", "INCONCLUSIVE")
                        and round_idx < config.verifier_rounds
                        and not wall_fired
                        and (admission is None or admission.stop is None)
                    ):
                        challenge = build_verdict_challenge(verdict.status, verdict.findings)
                        last_agent_end = None
                        await session.prompt(
                            challenge,
                            images=[screen_img] if screen_img is not None else None,
                        )
            except RequestAdmissionRefused as refusal:
                if admission is None or admission.stop is None:
                    raise
                terminal_reason = refusal.reason
                status = "budget_cap"
            finally:
                if wall_timer is not None:
                    wall_timer.cancel()
                    wall_timer = None
                if hasattr(session, "shutdown_owned_work"):
                    try:
                        await session.shutdown_owned_work(
                            "guest-worker-complete", timeout_s=DEFAULT_SHUTDOWN_TIMEOUT_S
                        )
                    except Exception:  # noqa: BLE001 — proceed to SDK context exit
                        pass
        finally:
            if event_unsubscribe is not None:
                event_unsubscribe()
                event_unsubscribe = None
            await context.__aexit__(None, None, None)
            # Detach request observer and admission AFTER context exit so
            # cancellation/shutdown finals arriving during disposal are counted.
            if request_unsubscribe is not None:
                request_unsubscribe()
                request_unsubscribe = None
            if admission_uninstall is not None:
                admission_uninstall()
                admission_uninstall = None

        if wall_fired:
            status = "wall_timeout"
            terminal_reason = "wall-timeout"
        elif admission is not None and admission.stop is not None:
            status = "budget_cap"
            terminal_reason = admission.stop.reason
        elif not _turn_ended_cleanly(last_agent_end):
            status = "failed"
            terminal_reason = _extract_stop_reason(last_agent_end) or "turn-error"
    except Exception as error:  # noqa: BLE001 — record failed outcome durably
        status = "failed"
        terminal_reason = type(error).__name__
        error_diagnostic = f"{type(error).__name__}: {error}"
    finally:
        # Capture final desktop screenshot before restoring/cleaning config.
        raw_final, _, _ = _capture_bounded_screenshot(capture_fn)
        if raw_final is not None:
            try:
                final_screen_path = output_dir / "final_screen.png"
                final_screen_path.write_bytes(raw_final)
                final_screen_rel = final_screen_path.name
            except OSError:
                final_screen_rel = None

        events_file = _write_events_gzip(output_dir, event_rows, secrets)
        copied_transcripts = _copy_scrubbed_verifier_transcripts(
            output_dir, verifier_transcript_dirs, secrets
        )

        estimated_usd, estimated_unknown = cost_summary(
            request_usages, model_label=model_label, recorded_only=False
        )
        recorded_usd, _ = cost_summary(request_usages, model_label=model_label, recorded_only=True)

        elapsed_s = round(time.monotonic() - started_monotonic, 3)
        outcome: dict[str, Any] = {
            "status": status,
            "terminal_reason": terminal_reason,
            "provider": config.provider,
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "elapsed_s": elapsed_s,
            "requests": request_count,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
            "estimated_usd_cost": estimated_usd,
            "recorded_usd_cost": recorded_usd,
            "cost_unknown": estimated_unknown,
            "max_usd": config.max_usd,
            "final_text": final_text,
            "verifier_verdicts": verifier_verdicts,
            "verifier_transcripts": copied_transcripts,
            "final_screen": final_screen_rel,
            "events_file": events_file,
            "error": error_diagnostic,
        }
        _write_outcome_json(output_dir, outcome, secrets)
        _cleanup_sensitive_files(config_dir)
        _restore_bridged_env(bridged_env_name, bridged_env_prev)

    return scrub_object(outcome, secrets)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one desktop task episode using the target-resident local-operator SDK."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the guest worker JSON configuration file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except Exception as error:  # noqa: BLE001 — clean CLI error exit
        print(f"guest_worker: invalid config: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    outcome = asyncio.run(run_guest_worker(config))
    if outcome.get("status") == "completed":
        return 0
    if outcome.get("status") in {"wall_timeout", "budget_cap"}:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
