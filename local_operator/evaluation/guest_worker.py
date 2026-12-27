"""Target-resident ``local-operator`` SDK guest worker for desktop environments.

Runs a single autonomous desktop task directly inside a Linux X11 VM or
container using the centralized :func:`local_operator.sdk.open_session` runtime
(the exact ``Session`` loop, tool execution, subagent delegation, compaction,
and :meth:`Session.verify_completion` machinery — never a custom agent loop).

Key properties:

* **Benchmark-agnostic by construction.** Zero benchmark-specific prompts,
  hints, or evaluator dependencies.
* **Native + GUI hybrid surface.** Pins ``SessionSpec.tools`` to the native
  local execution surface (``read``, ``write``, ``edit``, ``glob``, ``grep``,
  ``bash``, ``eval``, ``todo``) plus the declared ``desktop`` MCP tools from
  :mod:`local_operator.evaluation.desktop_mcp`, excluding host-only,
  delegation/polling, multi-agent-catalog, and interactive-only tools.
* **Spend & wall-time guardrails.** Enforces ``wall_s`` via soft wrap-up
  steering, ``session.abort``, and bounded teardown timeouts, and optional
  ``max_usd`` via :class:`CappedAllowance` + ``RequestAdmission``.
* **Completion assurance.** Supports warm-cache in-session adversarial audits
  (``warm_audit_rounds`` 0..2, running automatically when ``verifier_rounds == 0``)
  and cold fresh-context :meth:`Session.verify_completion` checks
  (``verifier_rounds`` 0..2) with visual evidence, challenging the same session
  via :func:`build_verdict_challenge` on ``FAIL`` verdicts and (when
  ``verifier_challenge_on_inconclusive`` is true) on ``INCONCLUSIVE`` verdicts.
* **Secret hygiene.** Reads only the named ``api_key_env`` variable, scrubs
  credential values from every persisted artifact (``events.jsonl.gz``,
  ``outcome.json``, ``verifier/*.jsonl``), and removes sensitive auth files on
  exit.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import errno
import gzip
import inspect
import io
import json
import math
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from local_operator import sdk
from local_operator.atomic_files import (
    atomic_write_bytes,
    atomic_write_text,
    discard_temp,
    is_link,
    unique_temp,
)
from local_operator.evaluation.adapters.api import bound_screen_frame
from local_operator.evaluation.desktop_mcp import (
    ASK_USER_TOOL,
    DEFAULT_SERVICE_PREFIX,
    DEFAULT_SETTLE_S,
    DESKTOP_ACTIONS_TOOL,
    DESKTOP_INSPECT_REGION_TOOL,
    DESKTOP_STREAM_ID,
    DESKTOP_UI_TREE_TOOL,
)
from local_operator.evaluation.desktop_mcp import SERVER_NAME as DESKTOP_SERVER_NAME
from local_operator.evaluation.desktop_mcp import (
    START_SERVICE_TOOL,
    capture_screen_http,
    capture_screen_local,
    offered_tool_names,
    validate_service_prefix,
)
from local_operator.evaluation.receipts import CappedAllowance
from local_operator.harness.completion_gate import (
    build_warm_audit_tool_nudge_prompt,
    build_warm_completion_audit_prompt,
    detect_self_reported_caveats,
    should_run_warm_audit_tool_nudge,
    should_run_warm_completion_audit,
)
from local_operator.harness.request_admission import (
    RequestAdmissionRefused,
    ScopedRequestBudget,
)
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    CompactionEndEvent,
    ImageContent,
    MessageEndEvent,
    ToolExecutionEndEvent,
)
from local_operator.harness.verifier import (
    VerifierLimits,
    build_verdict_challenge,
    unmet_requirements,
)
from local_operator.harness.verifier_evidence import (
    VerifierEvidence,
    VerifierEvidenceItem,
)
from local_operator.harness.verifier_tools import (
    VERIFIER_SHELL_SAFE_INHERIT_VARS,
    build_local_verifier_inspector,
)
from local_operator.headless_print import printable_event
from local_operator.mcp.tool_bridge import create_mcp_tool_name
from local_operator.model.costs import _recorded_cost, cost_summary, turn_cost
from local_operator.providers.failover import (
    is_context_overflow,
    is_image_rejection,
    is_input_refusal,
    is_rendered_auth_error,
    is_rendered_out_of_credits_error,
    is_request_too_large,
    names_content_verdict,
)
from local_operator.redaction_shapes import is_credential_name, scrub_secrets
from local_operator.session.compression import ArchiveError, has_transcript, iter_lines
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec
from local_operator.tools.shell_env import (
    MODE_ALLOWLIST,
    is_credential_shaped,
    provider_credential_names,
)

#: Native local-operator tools granted to the target-resident desktop worker.
#: Deliberately excludes host-only, delegation/background-polling,
#: persistent-catalog/multi-agent-room, and interactive-only tools such as
#: ``task``, ``jobs``, ``wait``, ``agent``, ``hub``, ``team``,
#: ``web_search``, ``web_read``, ``web_fetch``, ``browser``, ``bridge``,
#: ``network``, ``sessions``, ``send``, ``wake``, ``monitor``, ``notify``,
#: ``ask``, and ``ask_withdraw``. Includes ``todo`` for lightweight
#: multi-requirement tracking (which arms ``Session._todo_continuation()`` on
#: complex tasks while adding zero turns for models that omit it).
#: Persistent daemons use ``mcp__desktop_start_service`` and long commands run
#: synchronously via ``bash(timeout=...)``.
GUEST_WORKER_NATIVE_TOOLS: tuple[str, ...] = (
    "read",
    "write",
    "edit",
    "glob",
    "grep",
    "bash",
    "eval",
    "todo",
)

#: Per-server MCP client request timeout (milliseconds). Sized above the 300 s
#: ``ask_user`` default so the MCP client never cuts a legitimate user reply.
DESKTOP_MCP_TIMEOUT_MS = 360_000

#: Default Critic v5 limits for guest-worker completion verification.
DEFAULT_VERIFIER_MAX_COMMANDS = 5
DEFAULT_VERIFIER_WALL_S = 135.0

#: Minimum remaining wall-clock budget (seconds) required to start another
#: completion verification round.
MIN_VERIFIER_REMAINING_WALL_S = 120.0

#: Safety headroom reserved when sizing a verifier round's ``wall_s`` inside the
#: remaining episode wall budget.
VERIFIER_WALL_HEADROOM_S = 30.0

#: Physical-RAM auto cap fraction seeded for dedicated single-task guest VMs.
#: Shared multi-session hosts keep ``memory_guard``'s strict 0.25 cap; an
#: isolated desktop VM has no peer sessions competing for RAM, so raising the
#: physical cap to 0.75 avoids false-positive kills on legitimate renders (e.g.
#: an 8 GB video render on a 31 GB VM with >24 GB available) while preserving
#: pressure-sensitive ``0.75 x available``, OS reserve, and swap-floor guards.
_DEDICATED_VM_MEMORY_PHYSICAL_CAP_FRACTION = 0.75

#: Bounded shutdown timeout when draining owned child/subagent work at exit.
DEFAULT_SHUTDOWN_TIMEOUT_S = 30.0

#: Grace window (seconds) after ``wall_s`` fires ``session.abort(...)`` before
#: force-cancelling a wedged ``session.prompt(...)`` task.
WALL_ABORT_GRACE_S = 30.0

#: Explicit per-step timeout (seconds) for exit teardown (``shutdown_owned_work``,
#: ``context.__aexit__``, and bounded screenshot capture) so a hung MCP server
#: or X11 display never stalls a wall-timeout exit past host kill thresholds.
TEARDOWN_STEP_TIMEOUT_S = 20.0

#: Soft wrap-up steering lead times (seconds before ``wall_s``) and minimum wall
#: budgets required to arm them. The convergence nudge fires 6 minutes before
#: timeout on long episodes so remaining work wraps up and deliverables are
#: verified on disk before the final 3-minute flush steer.
CONVERGENCE_STEER_LEAD_S = 360.0
MIN_WALL_FOR_CONVERGENCE_STEER_S = 1200.0
WRAPUP_STEER_LEAD_S = 180.0
MIN_WALL_FOR_WRAPUP_STEER_S = 300.0

_CONVERGENCE_STEER_PROMPT = (
    "Time check (~6 min left): if close to timeout, start wrapping up remaining "
    "work, render/save every deliverable to its exact target path, and verify "
    "all requirements on the saved state."
)
_WRAPUP_STEER_PROMPT = (
    "Approaching time limit (~3 min left): immediately save/flush all open "
    "deliverables to disk, verify persisted state, and conclude cleanly."
)

#: Maximum bounded continuation prompts issued after a turn ends in a
#: recoverable request-size/context/image error where the session compacted or
#: tightened its wire/image budget, or in a transient upstream error.
MAX_RECOVERABLE_ERROR_RETRIES = 4

#: Maximum character length for each ``artifact_errors[*]["message"]`` entry so
#: oversized auxiliary diagnostics cannot inflate ``outcome.json`` under tight
#: disk space (e.g. ``ENOSPC``).
MAX_ARTIFACT_ERROR_MESSAGE_CHARS = 512
_ARTIFACT_ERROR_TRUNCATION_SUFFIX = "... [truncated]"

_RECOVERABLE_ERROR_CONTINUATION_PROMPT = (
    "The previous model request failed due to a request-size or routing limit "
    "and context was automatically trimmed. Continue completing the task from "
    "where you left off."
)

_TRANSIENT_ERROR_CONTINUATION_PROMPT = (
    "The previous model request hit a transient upstream error. Continue "
    "completing the task from where you left off."
)

#: Rendered HTTP 401/402/403 status tags that represent permanent auth/billing
#: failures and must never be retried under any recovery path.
_PERMANENT_AUTH_BILLING_HTTP_RE = re.compile(r"\bhttp\s+(?:401|402|403)\b", re.IGNORECASE)

#: Rendered HTTP 4xx status tags that are NEVER transient upstream errors.
#: (400/404/413/422 may still be context/size/image-recoverable via
#: :func:`_is_context_recoverable_error`, so they are excluded only here.)
_NON_TRANSIENT_4XX_HTTP_RE = re.compile(
    r"\bhttp\s+(?:400|401|402|403|404|413|422)\b", re.IGNORECASE
)
_OTHER_NON_TRANSIENT_4XX_RE = re.compile(r"\bhttp\s+4(?!08\b|29\b)\d\d\b", re.IGNORECASE)
_NON_400_NON_TRANSIENT_4XX_RE = re.compile(r"\bhttp\s+4(?!00\b|08\b|29\b)\d\d\b", re.IGNORECASE)

#: Explicit gateway/proxy upload-receive timeout phrases that are transient
#: even when an intermediary mis-tags the response as HTTP 400 (rendering as
#: either ``provider timeout (HTTP 400): ...`` or ``invalid request (HTTP 400): ...``).
_TRANSIENT_UPLOAD_TIMEOUT_PHRASES: tuple[str, ...] = ("timed out receiving request body",)
_PROVIDER_TIMEOUT_HTTP_400_RE = re.compile(
    r"^(?:[\w./-]+:\s+)?provider\s+timeout\s*\(\s*http\s+400(?:\s*,|\s*\))",
    re.IGNORECASE,
)

#: Explicit transient HTTP statuses rendered by ``ProviderError.__str__``.
_TRANSIENT_HTTP_RE = re.compile(r"\bhttp\s+(?:429|500|502|503|504|529)\b", re.IGNORECASE)

#: Rendered non-retryable kind prefixes from ``ProviderError.__str__``.
_NON_TRANSIENT_KIND_PREFIXES: tuple[str, ...] = (
    "authentication failed",
    "out of credits",
    "invalid request",
    "aborted",
)

#: Permanent auth/billing/refusal/no-progress phrases that must never retry,
#: even when compaction succeeded during or at the end of the turn.
_PERMANENT_ERROR_MARKERS: tuple[str, ...] = (
    "no api key configured",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "authentication failed",
    "out of credits",
    "insufficient credits",
    "insufficient_quota",
    "insufficient quota",
    "billing hard limit",
    "billing_hard_limit",
    "credit balance is too low",
    "payment required",
    "spending limit",
    "account is deactivated",
    "key limit exceeded",
    "permission denied",
    "no progress:",
)

#: Unstatused transient provider, transport, or stream-disconnect phrases
#: consulted only after permanent errors and non-transient 4xx statuses are
#: ruled out.
_TRANSIENT_UPSTREAM_ERROR_MARKERS: tuple[str, ...] = (
    "transient provider error",
    "provider timeout",
    "temporarily rate-limited",
    "stream disconnected",
    "connection reset",
    "remoteprotocolerror",
    "readtimeout",
    "connecttimeout",
    "server disconnected",
    "overloaded",
    "rate limit",
    "rate_limit",
)

#: Non-credential desktop and Python runtime variables forwarded to the stdio
#: ``desktop`` MCP subprocess (``McpManager`` strips env outside its minimal default set).
_DESKTOP_MCP_PASSTHROUGH_ENV_VARS: tuple[str, ...] = (
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "XDG_SESSION_TYPE",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
)

#: Safe desktop and shell environment variables allowed into model ``bash``/``eval``
#: and verifier inspection child processes (strictly excluding provider API keys).
_SHELL_SAFE_INHERIT_VARS: tuple[str, ...] = VERIFIER_SHELL_SAFE_INHERIT_VARS

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Use "_AUTH" rather than "AUTH" so XAUTHORITY is never misclassified as a secret.
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "_AUTH")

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
    allow_ambient: bool = True
    wall_s: float = Field(default=3600.0, gt=0.0)
    max_usd: float | None = Field(default=None, gt=0.0)
    verifier_rounds: int = Field(default=0, ge=0, le=2)
    warm_audit_rounds: int = Field(default=0, ge=0, le=2)
    completion_verification: Literal["off", "auto", "on"] = "auto"
    completion_verification_strategy: Literal[
        "verified", "deterministic", "cold_critic", "finisher", "critic"
    ] = "deterministic"
    finisher_max_requests: int = Field(default=12, ge=1)
    finisher_wall_s: float = Field(default=180.0, gt=0.0)
    warm_audit_only_on_caveats: bool = False
    warm_audit_require_tool_check: bool = True
    warm_audit_max_requests: int = Field(default=14, ge=1, le=24)
    warm_audit_clean_max_requests: int = Field(default=10, ge=1, le=24)
    verifier_challenge_on_inconclusive: bool = False
    verifier_max_commands: int = Field(default=DEFAULT_VERIFIER_MAX_COMMANDS, ge=1)
    verifier_wall_s: float = Field(default=DEFAULT_VERIFIER_WALL_S, gt=0.0)
    verifier_reasoning_effort: str | None = Field(default="adaptive")
    verifier_repair_max_requests: int | None = Field(default=18, ge=1)
    subagent_max_requests: int | None = Field(default=20, ge=1)
    compaction_threshold_tokens: int | None = Field(default=None, gt=0)
    screenshot_url: str | None = None
    a11y_url: str | None = None
    ask_dir: str | None = None
    service_prefix: str = DEFAULT_SERVICE_PREFIX
    settle_s: float = Field(default=DEFAULT_SETTLE_S, ge=0.0)
    current_date: str | None = None
    extra_system_note: str | None = None
    mcp_ready_timeout_s: float = Field(default=30.0, gt=0.0)
    recoverable_retry_backoff_s: float = Field(default=15.0, ge=0.0)
    python_executable: str | None = None
    tool_surface_mode: Literal["stock", "mcp_only"] = "stock"
    raw_instruction_only: bool = False
    base_url: str | None = None
    openai_api: Literal["responses", "chat_completions"] | None = None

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

    @field_validator(
        "wall_s",
        "verifier_wall_s",
        "finisher_wall_s",
        "settle_s",
        "mcp_ready_timeout_s",
        "recoverable_retry_backoff_s",
    )
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("numeric timing field must be finite")
        return value

    @field_validator("service_prefix")
    @classmethod
    def _validate_service_prefix(cls, value: str) -> str:
        return validate_service_prefix(value)

    @field_validator("screenshot_url", "a11y_url", "base_url")
    @classmethod
    def _validate_http_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
            raise ValueError(
                f"endpoint URL must not contain whitespace/control chars (got {value!r})"
            )
        if "?" in stripped or "#" in stripped:
            raise ValueError(f"endpoint URL must not include query or fragment (got {value!r})")
        try:
            parsed = urllib.parse.urlsplit(stripped)
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"endpoint URL is malformed (got {value!r}): {exc}") from exc
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError(
                f"endpoint URL must use http:// or https:// with a host (got {value!r})"
            )
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError(f"endpoint URL must not contain userinfo (got {value!r})")
        if parsed.netloc.endswith(":") or (port is not None and not (1 <= port <= 65535)):
            raise ValueError(f"endpoint URL has an invalid port (got {value!r})")
        if parsed.query or parsed.fragment:
            raise ValueError(f"endpoint URL must not include query or fragment (got {value!r})")
        return stripped

    @field_validator("max_usd")
    @classmethod
    def _validate_max_usd(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("max_usd must be finite")
        return value

    @field_validator("verifier_reasoning_effort")
    @classmethod
    def _normalize_verifier_reasoning_effort(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped or stripped.lower() == "inherit":
            return None
        if stripped.lower() == "adaptive":
            return "adaptive"
        return stripped

    @field_validator(
        "warm_audit_only_on_caveats",
        "warm_audit_require_tool_check",
        mode="before",
    )
    @classmethod
    def _require_strict_bool(cls, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError("value must be a bool")
        return value

    @field_validator(
        "compaction_threshold_tokens",
        "verifier_repair_max_requests",
        "subagent_max_requests",
        "verifier_rounds",
        "warm_audit_rounds",
        "warm_audit_max_requests",
        "warm_audit_clean_max_requests",
        "finisher_max_requests",
        mode="before",
    )
    @classmethod
    def _reject_bool_positive_int(cls, value: Any) -> Any:
        # Pydantic v2 coerces bool -> int in non-strict mode (True -> 1), which
        # would silently pass ge=0/ge=1/gt=0; reject booleans explicitly.
        if isinstance(value, bool):
            raise ValueError("integer budget/round field must be an integer, not bool")
        return value

    @model_validator(mode="after")
    def _prevent_double_verification(self) -> "GuestWorkerConfig":
        # When an ablation or legacy caller explicitly enables an outer
        # verification loop (``verifier_rounds > 0`` or ``warm_audit_rounds > 0``)
        # without explicitly opting into core ``completion_verification``, turn
        # core completion verification off so the episode never runs multiple
        # verifiers back to back (or inside a warm-audit retry turn).
        if (
            self.verifier_rounds > 0 or self.warm_audit_rounds > 0
        ) and "completion_verification" not in self.model_fields_set:
            object.__setattr__(self, "completion_verification", "off")
        return self


def load_config(path: str | Path) -> GuestWorkerConfig:
    """Load and validate a :class:`GuestWorkerConfig` from a JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"guest worker config at {path} must be a JSON object")
    return GuestWorkerConfig.model_validate(data)


def guest_worker_tool_surface(
    *,
    ask_enabled: bool,
    mode: Literal["stock", "mcp_only"] = "stock",
) -> tuple[str, ...]:
    """Return the exact ``SessionSpec.tools`` inventory for a guest worker run."""
    mcp_tools = tuple(
        create_mcp_tool_name(DESKTOP_SERVER_NAME, tool_name)
        for tool_name in offered_tool_names(ask_enabled=ask_enabled)
    )
    if mode == "mcp_only":
        return mcp_tools
    if mode != "stock":
        raise ValueError(f"unsupported tool_surface_mode: {mode!r}")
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

    # Forward only non-credential desktop/runtime env vars so McpManager's
    # restricted stdio default env preserves X11/Wayland/D-Bus/locale/PYTHONPATH
    # without ever exposing provider API keys to the MCP server subprocess.
    passthrough_env = {
        name: os.environ[name] for name in _DESKTOP_MCP_PASSTHROUGH_ENV_VARS if os.environ.get(name)
    }

    entry: dict[str, Any] = {
        "type": "stdio",
        "command": executable,
        "args": args,
        "env": passthrough_env,
        "preloadTools": True,
        "enabledTools": list(enabled_tools),
        # Allow worker subagents to inspect the desktop when helpful;
        # Session.verify_completion independently applies verifier_ceiling,
        # which withdraws all MCP tools and runs the verifier exclusively
        # through its read-only local inspect_target host tool.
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


def _excluded_credential_env_names(config: GuestWorkerConfig) -> frozenset[str]:
    """Return currently-defined credential env var names child shells must never inherit.

    Only variables present in ``os.environ`` are listed so
    ``shell_environment.exclude`` does not emit repeated warnings for unset
    provider keys; ``mode: "allowlist"`` with ``_SHELL_SAFE_INHERIT_VARS``
    already blocks any credential variable that is not explicitly allowed.
    """
    excluded: set[str] = set(provider_credential_names())
    if config.api_key_env:
        excluded.add(config.api_key_env)
    standard_env = _provider_standard_key_env(config.provider)
    if standard_env:
        excluded.add(standard_env)
    # Keep bridged SDK proxy URL env vars out of untrusted model/verifier shells.
    base_url_env = _provider_base_url_env(config.provider)
    if config.base_url and base_url_env:
        excluded.add(base_url_env)
    for name in os.environ:
        if is_credential_shaped(name) or is_credential_name(name):
            excluded.add(name)
    return frozenset(name for name in excluded if name in os.environ)


def _seed_config_dir(config: GuestWorkerConfig, config_dir: Path) -> DesktopMcpDeclaration:
    """Prepare the isolated ``LOCAL_OPERATOR_CONFIG_DIR`` before opening a session."""
    config_dir.mkdir(parents=True, exist_ok=True)
    declaration = declare_desktop_mcp_server(config, config_dir=config_dir)

    config_yml = config_dir / "config.yml"
    excluded_creds = sorted(_excluded_credential_env_names(config))
    shell_env_block = {
        "mode": MODE_ALLOWLIST,
        "inherit": list(_SHELL_SAFE_INHERIT_VARS),
        "exclude": excluded_creds,
    }
    effective_openai_api = _effective_openai_api_mode(config)
    effective_openrouter_api = _effective_openrouter_api_mode(config)
    if not config_yml.exists():
        # Minimal valid config with strict shell_environment allowlist so
        # ConfigManager never falls back to ambient defaults and bash/eval
        # children never inherit provider API keys.
        values: dict[str, Any] = {
            "hosting": config.provider,
            "model_name": config.model,
            "auto_save_conversation": False,
            "shell_environment": shell_env_block,
            "bash": {
                "memory": {
                    "physical_cap_fraction": _DEDICATED_VM_MEMORY_PHYSICAL_CAP_FRACTION,
                }
            },
            # Dedicated disposable sandbox VM: disable shared-host unbounded-find
            # refusals and raise scratchpad ceiling to 2 GiB so large archives/
            # media pipelines run without artificial shared-host stops.
            "tools": {
                "search_interception": {
                    "block": False,
                }
            },
            "session": {
                "scratchpad": {
                    "max_bytes": 2 * 1024 * 1024 * 1024,
                }
            },
        }
        if config.compaction_threshold_tokens is not None:
            values["compaction"] = {
                "threshold_tokens": int(config.compaction_threshold_tokens),
            }
        # Single-run continuous autonomous sessions stay active between turns,
        # so disable 1h Anthropic cache TTL writes (2x write cost) in favor of 5m.
        providers_block: dict[str, Any] = {
            "anthropic": {"cache_ttl_1h_min_context_tokens": 0},
        }
        if effective_openai_api is not None:
            providers_block["openai"] = {"api": effective_openai_api}
        if effective_openrouter_api is not None:
            providers_block["openrouter"] = {"api": effective_openrouter_api}
        values["providers"] = providers_block
        doc: dict[str, Any] = {"values": values}
        config_yml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    else:
        try:
            existing = yaml.safe_load(config_yml.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — preserve unreadable custom file untouched
            existing = None
        if isinstance(existing, dict):
            raw_values = existing.get("values")
            changed = False
            if isinstance(raw_values, dict):
                values = raw_values
            else:
                values = {}
                existing["values"] = values
                changed = True
            if "shell_environment" not in values:
                values["shell_environment"] = shell_env_block
                changed = True
            bash_block = values.get("bash")
            if not isinstance(bash_block, dict):
                bash_block = {}
                values["bash"] = bash_block
                changed = True
            memory_block = bash_block.get("memory")
            if not isinstance(memory_block, dict):
                memory_block = {}
                bash_block["memory"] = memory_block
                changed = True
            if "physical_cap_fraction" not in memory_block:
                memory_block["physical_cap_fraction"] = _DEDICATED_VM_MEMORY_PHYSICAL_CAP_FRACTION
                changed = True
            tools_block = values.get("tools")
            if not isinstance(tools_block, dict):
                tools_block = {}
                values["tools"] = tools_block
                changed = True
            si_block = tools_block.get("search_interception")
            if not isinstance(si_block, dict):
                si_block = {}
                tools_block["search_interception"] = si_block
                changed = True
            if "block" not in si_block:
                si_block["block"] = False
                changed = True
            session_block = values.get("session")
            if not isinstance(session_block, dict):
                session_block = {}
                values["session"] = session_block
                changed = True
            scratchpad_block = session_block.get("scratchpad")
            if not isinstance(scratchpad_block, dict):
                scratchpad_block = {}
                session_block["scratchpad"] = scratchpad_block
                changed = True
            if "max_bytes" not in scratchpad_block:
                scratchpad_block["max_bytes"] = 2 * 1024 * 1024 * 1024
                changed = True
            if config.compaction_threshold_tokens is not None:
                compaction_block = values.get("compaction")
                if not isinstance(compaction_block, dict):
                    compaction_block = {}
                    values["compaction"] = compaction_block
                    changed = True
                threshold = int(config.compaction_threshold_tokens)
                existing_threshold = compaction_block.get("threshold_tokens")
                if type(existing_threshold) is not int or existing_threshold != threshold:
                    compaction_block["threshold_tokens"] = threshold
                    changed = True
            existing_providers = values.get("providers")
            if not isinstance(existing_providers, dict):
                existing_providers = {}
                values["providers"] = existing_providers
                changed = True
            anthropic_block = existing_providers.get("anthropic")
            if not isinstance(anthropic_block, dict):
                anthropic_block = {}
                existing_providers["anthropic"] = anthropic_block
                changed = True
            if "cache_ttl_1h_min_context_tokens" not in anthropic_block:
                anthropic_block["cache_ttl_1h_min_context_tokens"] = 0
                changed = True
            if effective_openai_api is not None:
                openai_block = existing_providers.get("openai")
                if not isinstance(openai_block, dict):
                    openai_block = {}
                    existing_providers["openai"] = openai_block
                    changed = True
                if openai_block.get("api") != effective_openai_api:
                    openai_block["api"] = effective_openai_api
                    changed = True
            if effective_openrouter_api is not None:
                openrouter_block = existing_providers.get("openrouter")
                if not isinstance(openrouter_block, dict):
                    openrouter_block = {}
                    existing_providers["openrouter"] = openrouter_block
                    changed = True
                if openrouter_block.get("api") != effective_openrouter_api:
                    openrouter_block["api"] = effective_openrouter_api
                    changed = True
            if changed:
                config_yml.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")

    if config.extra_system_note and config.extra_system_note.strip():
        (config_dir / "system_prompt.md").write_text(
            config.extra_system_note.strip() + "\n", encoding="utf-8"
        )

    return declaration


def build_kickoff_prompt(config: GuestWorkerConfig) -> str:
    """Build the lean, programmatic-first, benchmark-agnostic desktop-agent kickoff prompt."""
    if config.raw_instruction_only:
        return config.instruction
    actions_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_ACTIONS_TOOL)
    inspect_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_INSPECT_REGION_TOOL)
    ui_tree_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, DESKTOP_UI_TREE_TOOL)
    service_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, START_SERVICE_TOOL)
    ask_tool = create_mcp_tool_name(DESKTOP_SERVER_NAME, ASK_USER_TOOL)

    lines = [
        (  # i18n: ignore model-facing prompt
            "Native tools (`read`, `write`, `edit`, `glob`, `grep`, `bash`, `eval`, "
            "`todo`) + GUI MCP tools:"
        ),
        (  # i18n: ignore model-facing prompt
            f"- `{actions_tool}`: actions=[{{type,x,y,end_x,end_y,button,clicks,"
            "delta_x,delta_y,text,key,keys,seconds}]; valid types ONLY: click "
            "(NOT left_click), double_click, right_click, move, "
            "drag(x,y,end_x,end_y), scroll(|delta|<=500), type, paste_text, "
            'key (1 key), hotkey (keys=["ctrl","s"]), wait(<=30), screenshot. '
            "Keep x,y strictly inside screenshot bounds (0<=x<W, 0<=y<H). Batch UI sequences."
        ),
        (  # i18n: ignore model-facing prompt
            f"- `{inspect_tool}`: read-only 1:1 native-pixel zoom of a screen region "
            "for sharp text, icons, or dense controls."
        ),
        (f"- `{ui_tree_tool}` (a11y coords), `{service_tool}` (persistent daemons)."),
    ]
    if config.ask_dir:
        lines.append(  # i18n: ignore model-facing prompt
            f"- `{ask_tool}`: clarify genuinely ambiguous/missing/unavailable requirements."
        )
    lines.extend(
        [
            "Rules:",  # i18n: ignore model-facing prompt
            (  # i18n: ignore model-facing prompt
                "- **Programmatic first & batching:** Prefer direct `bash`, `read`, "
                "`glob`, `grep`, and persistent `eval` (HTTP/API/CDP/DOM/XML/OOXML/"
                "numeric transforms) over GUI clicks when faster/exact "
                "(respecting any task rule against API/DOM bypasses). Keep unavoidable "
                f"GUI clicks in batched `{actions_tool}` calls (never wrap GUI click-loops "
                "in `eval` `tool()`, though a single non-looping `eval` "
                f"`tool({actions_tool!r}, ...)` call is fine to paste large payloads/forms). "
                "Keep `eval` cells concise (<=30 lines) and define reusable helpers once "
                "in the persistent `eval` kernel; for multi-step or iterated scripts >30 "
                "lines, use `write` + `edit` in `$LOCAL_OPERATOR_SCRATCHPAD` (patch "
                "errors via `edit` instead of re-emitting multi-KB inline `eval` cells). "
                "Batch parallel read-only calls, skip filler prose, and do NOT take a "
                "standalone screenshot on Turn 1 (initial screenshot attached)."
            ),
            (  # i18n: ignore model-facing prompt
                "- **Sources, structure & visuals:** Sweep ALL open tabs/messages/files "
                "and re-check live channels if delayed updates are mentioned. Verify "
                "factual/numeric/citation values against primary sources (never chat "
                "approximations) and preserve untouched baseline entries/template "
                "structure (native charts, layouts, precision, column positions, "
                "transitions) in place. Check standard system tool paths (`/snap/bin`, "
                "`/usr/local/bin`) before downloading tools; for app-specific project "
                "files, validate or save via the installed native app or CLI. Inspect "
                "visual outputs via `read` (`visual=true`) or `eval` `show_image` (for "
                "5+ pages/slides, stitch a labeled contact sheet and zoom-crop suspect "
                "regions); visually render 3D/CAD exports. Verify delivered scripts/apps "
                "under the default system runtime (`python3`, `node` on `PATH`), not "
                "private scratchpad virtualenvs unless requested."
            ),
            (  # i18n: ignore model-facing prompt
                "- **Multi-leg & irreversible commits:** Verify end-to-end feasibility "
                "and total cost/constraints across ALL steps/legs before committing the "
                "first irreversible payment or submission. Before irreversible spatial/"
                "visual UI selections (maps, grids, layouts, seat/slot placement), "
                "inspect the rendered visual or `(x, y)` geometry rather than assuming "
                "sequential IDs. Before checkout/booking/send/push, verify codes/IDs via "
                "zoom crop and confirm selections/dates/amounts; complete requested orders "
                "even if preferences are best-effort (note caveats). "
                "In this autonomous sandboxed run, user-provided local/test data and forms are "
                "explicitly authorized to complete the requested submission or checkout. "
                "Scrub secrets only in repo copies, keeping originals."
            ),
        ]
    )
    if (config.completion_verification or "off").strip().lower() != "off":
        lines.append(  # i18n: ignore model-facing prompt
            "- **Pre-finish audit:** Before answering, run ONE consolidated check "
            "confirming final deliverable paths exist on disk and "
            "re-syncing/re-pushing any externally published artifact (avoid redundant "
            "multi-turn self-audits)."
        )
    else:
        lines.append(  # i18n: ignore model-facing prompt
            "- **Pre-finish audit:** Before answering, verify every explicit requirement "
            "directly against final persisted files or live state on disk (re-checking "
            "untouched baselines and re-syncing/re-pushing any externally published artifact)."
        )
    if config.ask_dir:
        lines.append(  # i18n: ignore model-facing prompt
            f"- **Clarification:** Use `{ask_tool}` for ambiguous/missing requirements "
            "instead of guessing; do not abandon orders over best-effort preference notices."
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

    def is_exhausted(self) -> bool:
        """Whether spend admission is already exhausted before the next ``admit()``."""
        return (
            self.stop is not None
            or not self._cost_known
            or self._recorded_micros >= self.cap_micros
        )

    def remaining_usd(self) -> float:
        """Return remaining USD budget, or ``0.0`` when exhausted or cost is unknown."""
        if self.is_exhausted():
            return 0.0
        remaining_micros = max(Fraction(0), Fraction(self.cap_micros) - self._recorded_micros)
        return float(remaining_micros) / 1_000_000.0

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
            # An unsettled request was aborted, cancelled (e.g. verifier_wall_s),
            # or failed before completing a billed stream; clear the pending
            # entry without poisoning future spend admission.
            self.pending.discard(request_id)

        return finish

    def settle(self, observation: RequestFinalObservation) -> None:
        request_id = observation.request_id
        if request_id not in self.pending:
            return
        usage = observation.usage
        if usage is None:
            # No usage frame arrived (aborted/failed stream before billing);
            # discard without marking session cost unknown.
            self.pending.discard(request_id)
            return
        cost = _recorded_cost(usage)
        total_tokens = (
            int(getattr(usage, "input_tokens", 0) or 0)
            + int(getattr(usage, "output_tokens", 0) or 0)
            + int(getattr(usage, "cache_read_tokens", 0) or 0)
            + int(getattr(usage, "cache_write_tokens", 0) or 0)
        )
        if cost is None and total_tokens <= 0:
            # Failed/cancelled stream that emitted a zero-token usage record;
            # nothing was billed, so keep spend admission healthy.
            self.pending.discard(request_id)
            return
        if cost is None:
            provider = observation.served_provider or observation.requested_provider
            model_id = observation.served_model_id or observation.requested_model_id
            label = f"{provider}/{model_id}" if provider and model_id else self._model_label
            if label:
                cost = turn_cost(label, usage)
        if cost is None or not math.isfinite(cost):
            if total_tokens > 0:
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
        if (
            is_credential_name(name)
            or is_credential_shaped(name)
            or (len(value) >= 8 and any(marker in name.upper() for marker in _SECRET_ENV_MARKERS))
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


def _provider_base_url_env(provider: str) -> str | None:
    """Return the SDK base-URL env var for ``provider``, if supported."""
    from local_operator.providers.registry import credential_provider_id

    canonical = credential_provider_id(provider)
    if canonical == "anthropic":
        return "ANTHROPIC_BASE_URL"
    if canonical == "openai":
        return "OPENAI_BASE_URL"
    if canonical == "openrouter":
        return "OPENROUTER_BASE_URL"
    return None


def _effective_openai_api_mode(
    config: GuestWorkerConfig,
) -> Literal["responses", "chat_completions"] | None:
    """Resolve explicit or proxy-implied OpenAI API wire mode for config seeding."""
    from local_operator.providers.registry import credential_provider_id

    if credential_provider_id(config.provider) == "openrouter":
        return None
    if config.openai_api is not None:
        return config.openai_api
    if credential_provider_id(config.provider) == "openai" and config.base_url:
        return "responses"
    return None


def _effective_openrouter_api_mode(
    config: GuestWorkerConfig,
) -> Literal["responses", "chat_completions"] | None:
    """Resolve explicit opt-in OpenRouter API wire mode for config seeding.

    OpenRouter defaults to ``chat_completions`` so non-OpenAI models keep their
    standard wire shape; only an explicit ``config.openai_api`` seeds
    ``providers.openrouter.api``.
    """
    from local_operator.providers.registry import credential_provider_id

    if credential_provider_id(config.provider) != "openrouter":
        return None
    return config.openai_api


def _bridge_provider_base_url(config: GuestWorkerConfig) -> tuple[str | None, str | None]:
    """Bridge ``config.base_url`` onto the provider's SDK base-URL env var."""
    if not config.base_url:
        return None, None
    env_name = _provider_base_url_env(config.provider)
    if not env_name:
        raise ValueError(f"base_url override is not supported for provider {config.provider!r}")
    previous = os.environ.get(env_name)
    os.environ[env_name] = config.base_url.rstrip("/")
    return env_name, previous


def _bridge_provider_api_key(config: GuestWorkerConfig) -> tuple[str | None, str | None]:
    """Bridge a custom ``api_key_env`` onto the provider's standard env var temporarily.

    Explicit ``config.api_key_env`` overrides any pre-existing ``standard_env``
    value for the duration of the run; ``finally`` restores the exact prior
    environment state via :func:`_restore_bridged_env`.
    """
    if not config.api_key_env:
        return None, None
    value = os.environ.get(config.api_key_env)
    if not value:
        return None, None
    standard_env = _provider_standard_key_env(config.provider)
    if not standard_env or standard_env == config.api_key_env:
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
            if candidate.is_file() or is_link(candidate):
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
    if getattr(event, "aborted", False):
        return "aborted"
    if getattr(event, "error", None):
        return "error"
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


def _extract_error_text(event_or_error: AgentEndEvent | str | None) -> str:
    """Return the rendered error string from an ``AgentEndEvent`` or raw text."""
    if event_or_error is None:
        return ""
    if isinstance(event_or_error, str):
        return event_or_error
    err = getattr(event_or_error, "error", None)
    return err if isinstance(err, str) else ""


def _resolve_guest_worker_terminal_outcome(
    *,
    status: str,
    terminal_reason: str,
    error_diagnostic: str | None,
    wall_fired: bool,
    admission_stop_reason: str | None,
    last_agent_end: AgentEndEvent | None,
    repair_stopped_at_budget: bool,
    unverified_check_stopped_at_budget: bool,
    integrity_gate_stopped_at_budget: bool,
    visual_gate_stopped_at_budget: bool,
    skipped_verification_stopped_at_budget: bool,
    warm_verify_stopped_at_budget: bool,
    warm_audit_stopped_at_budget: bool,
    post_mutation_verify_stopped_at_budget: bool = False,
    contract_verify_stopped_at_budget: bool = False,
) -> tuple[str, str, str | None]:
    """Resolve terminal ``(status, terminal_reason, error_diagnostic)`` for a run.

    Priority:
    1. ``wall_fired`` -> ``("wall_timeout", "wall-timeout")``
    2. ``admission_stop_reason`` -> ``("budget_cap", admission_stop_reason)``
    3. ``stop_reason == "error"`` -> ``("failed", "error")`` (never masked as
       ``status="completed"`` by any scoped-gate budget hit; note that
       ``ScopedRequestBudgetExceeded`` emits ``stop_reason="aborted"``, never
       ``"error"``)
    4. Any ``*_stopped_at_budget`` flag -> ``("completed", "<gate>-request-budget")``
    5. Any remaining unclean turn end -> ``("failed", stop_reason or "turn-error")``
    """
    if wall_fired:
        return "wall_timeout", "wall-timeout", error_diagnostic
    if admission_stop_reason is not None:
        return "budget_cap", admission_stop_reason, error_diagnostic

    last_stop_reason = _extract_stop_reason(last_agent_end)
    # Existing post-kickoff verifier repair contract: when kickoff already
    # succeeded and a transient upstream error occurs with zero repair requests
    # remaining, ``_prompt_with_recovery`` intentionally marks ``repair_budget``
    # exhausted rather than sleeping backoff or failing the episode.
    if repair_stopped_at_budget and (
        last_stop_reason != "error" or _is_transient_upstream_error(last_agent_end)
    ):
        return "completed", "repair-request-budget", error_diagnostic

    budget_reason: str | None = None
    if unverified_check_stopped_at_budget:
        budget_reason = "unverified-check-request-budget"
    elif integrity_gate_stopped_at_budget:
        budget_reason = "integrity-gate-request-budget"
    elif visual_gate_stopped_at_budget:
        budget_reason = "visual-gate-request-budget"
    elif post_mutation_verify_stopped_at_budget:
        budget_reason = "post-mutation-verify-request-budget"
    elif contract_verify_stopped_at_budget:
        budget_reason = "contract-verify-request-budget"
    elif skipped_verification_stopped_at_budget:
        budget_reason = "skipped-verification-request-budget"
    elif warm_verify_stopped_at_budget:
        budget_reason = "warm-verify-request-budget"
    elif warm_audit_stopped_at_budget:
        budget_reason = "warm-audit-request-budget"

    if last_stop_reason == "error" or (
        budget_reason is None and not _turn_ended_cleanly(last_agent_end)
    ):
        failed_reason = last_stop_reason or "turn-error"
        resolved_error = error_diagnostic
        if resolved_error is None:
            turn_err = _extract_error_text(last_agent_end).strip()
            if not turn_err:
                for msg in reversed(getattr(last_agent_end, "messages", None) or ()):
                    if getattr(msg, "role", None) == "assistant":
                        msg_err = getattr(msg, "error_message", None) or getattr(msg, "error", None)
                        if isinstance(msg_err, str) and msg_err.strip():
                            turn_err = msg_err.strip()
                        break
            resolved_error = turn_err or f"turn ended with stop_reason={failed_reason}"
        return "failed", failed_reason, resolved_error

    if budget_reason is not None:
        return "completed", budget_reason, error_diagnostic

    return status, terminal_reason, error_diagnostic


def _is_permanent_error(event_or_error: AgentEndEvent | str | None) -> bool:
    """Whether an error is a permanent auth/billing/refusal/no-progress failure.

    Permanent failures must NEVER be retried via ``context_recovered`` or
    ``transient_upstream``, even when local compaction succeeded during or
    after the failing turn.
    """
    err = _extract_error_text(event_or_error)
    if not err:
        return False
    if (
        is_rendered_auth_error(err)
        or is_rendered_out_of_credits_error(err)
        or is_input_refusal(err)
        or names_content_verdict(err)
    ):
        return True
    if _PERMANENT_AUTH_BILLING_HTTP_RE.search(err) is not None:
        return True
    lowered = err.lower()
    return any(marker in lowered for marker in _PERMANENT_ERROR_MARKERS)


def _is_context_recoverable_error(event_or_error: AgentEndEvent | str | None) -> bool:
    """Whether an error is a size/context/image refusal that shrinking context can cure."""
    err = _extract_error_text(event_or_error)
    if not err or _is_permanent_error(err):
        return False
    return is_request_too_large(err) or is_image_rejection(err) or is_context_overflow(err)


def _is_transient_upstream_error(event_or_error: AgentEndEvent | str | None) -> bool:
    """Whether an error is a transient rate-limit, 5xx, or transport failure.

    Explicitly excludes permanent auth/billing/refusal errors and all permanent
    HTTP 4xx statuses (400/401/402/403/404/413/422, etc.) so rendered quota or
    request errors such as ``rate limit or quota exceeded (HTTP 403): ...`` are
    never misclassified as transient.

    Exception: explicit gateway/proxy upload-receive timeouts that intermediaries
    mis-tag as HTTP 400 (e.g. ``provider timeout (HTTP 400): Timed out receiving
    request body``) are classified as transient after permanent-error filtering.
    """
    err = _extract_error_text(event_or_error)
    if not err or _is_permanent_error(err):
        return False
    lowered = err.lower()
    if lowered.startswith("aborted"):
        return False
    if _PROVIDER_TIMEOUT_HTTP_400_RE.match(err) is not None or (
        any(phrase in lowered for phrase in _TRANSIENT_UPLOAD_TIMEOUT_PHRASES)
        and _NON_400_NON_TRANSIENT_4XX_RE.search(err) is None
    ):
        return True
    if any(lowered.startswith(prefix) for prefix in _NON_TRANSIENT_KIND_PREFIXES):
        return False
    if _NON_TRANSIENT_4XX_HTTP_RE.search(err) is not None:
        return False
    if _TRANSIENT_HTTP_RE.search(err) is not None:
        return True
    if _OTHER_NON_TRANSIENT_4XX_RE.search(err) is not None:
        return False
    return any(marker in lowered for marker in _TRANSIENT_UPSTREAM_ERROR_MARKERS)


def _collect_verifier_touched_paths(
    session: Any,
    *,
    event_paths: Sequence[str],
    secrets: Sequence[str],
    max_paths: int = 24,
) -> tuple[str, ...]:
    """Return a deterministic, scrubbed manifest of files written/edited by the worker.

    Combines successful ``write``/``edit`` calls from ``session._context.messages``
    (preferring the canonical resolved ``details["path"]`` over raw ``args["path"]``
    so relative-path writes never emit duplicate bullets) with successful
    ``ToolExecutionEndEvent`` paths, deduplicating by recency and retaining the
    newest ``max_paths`` unique paths so late or Round-2 repair deliverables are
    never evicted by earlier scratch writes.
    """
    if max_paths <= 0:
        return ()
    ordered: dict[str, None] = {}

    def _add(raw_path: Any) -> None:
        if not isinstance(raw_path, str):
            return
        collapsed = " ".join(raw_path.replace("\r", " ").replace("\n", " ").split())
        cleaned = scrub_secrets(collapsed, secrets).strip()
        if not cleaned:
            return
        ordered.pop(cleaned, None)
        ordered[cleaned] = None

    ctx = getattr(session, "_context", None)
    messages = getattr(ctx, "messages", None) or ()
    tool_results: dict[str, Any] = {}
    for msg in messages:
        if getattr(msg, "role", None) == "tool" and getattr(msg, "tool_call_id", None):
            tool_results[str(msg.tool_call_id)] = msg
    for msg in messages:
        if getattr(msg, "role", None) != "assistant":
            continue
        for call in getattr(msg, "tool_calls", None) or ():
            if getattr(call, "name", None) not in {"write", "edit"}:
                continue
            res = tool_results.get(str(getattr(call, "id", "")))
            if res is None or getattr(res, "is_error", False):
                continue
            payload = getattr(res, "provider_payload", None)
            details = payload.get("details") if isinstance(payload, Mapping) else None
            canonical_path = details.get("path") if isinstance(details, Mapping) else None
            if isinstance(canonical_path, str) and canonical_path.strip():
                _add(canonical_path)
            else:
                args = getattr(call, "arguments", None)
                if isinstance(args, Mapping):
                    _add(args.get("path"))

    for path_item in event_paths:
        _add(path_item)

    paths = list(ordered.keys())
    return tuple(paths[-max_paths:])


def _compose_verifier_observation(
    obs_summary: str | None,
    touched_paths: Sequence[str],
) -> str | None:
    """Append the deterministic touched-paths manifest to ``obs_summary``."""
    parts: list[str] = []
    if obs_summary and obs_summary.strip():
        parts.append(obs_summary.strip())
    if touched_paths:
        listing = "\n".join(f"- {path}" for path in touched_paths)
        parts.append(f"Modified/created paths (worker session):\n{listing}")
    return "\n\n".join(parts) if parts else None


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


def _consume_detached_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve any exception on a detached timed-out task to avoid asyncio warnings."""
    if task.cancelled():
        return
    try:
        task.exception()
    except BaseException:  # noqa: BLE001
        pass


async def _await_with_hard_timeout(
    awaitable_or_task: Any,
    *,
    timeout_s: float,
    cancel_on_timeout: bool = True,
    post_cancel_drain_s: float = 0.05,
) -> tuple[bool, Any]:
    """Await ``awaitable_or_task`` with a *hard* wall-clock bound.

    Unlike ``asyncio.wait_for`` — which cancels a timed-out task and then blocks
    indefinitely waiting for it to unwind if its ``finally:`` block stalls or
    swallows ``CancelledError`` — ``asyncio.wait`` returns promptly at
    ``timeout_s``. When ``cancel_on_timeout`` is True, a timed-out task is
    cancelled, given a tiny drain slice (``post_cancel_drain_s``) so ordinary
    cancellable coroutines exit with zero pending tasks, and otherwise detached
    with a silent done-callback so durable receipt persistence never stalls.
    """
    task: asyncio.Task[Any] = (
        awaitable_or_task
        if isinstance(awaitable_or_task, asyncio.Task)
        else asyncio.create_task(awaitable_or_task)
    )
    budget = max(0.0, float(timeout_s))
    try:
        done, _pending = await asyncio.wait({task}, timeout=budget)
    except asyncio.CancelledError:
        if cancel_on_timeout:
            if not task.done():
                task.cancel()
                task.add_done_callback(_consume_detached_task_exception)
            else:
                _consume_detached_task_exception(task)
        raise
    if task in done:
        return True, task.result()
    if cancel_on_timeout and not task.done():
        task.cancel()
        drain = min(max(0.0, float(post_cancel_drain_s)), max(0.01, budget))
        if drain > 0.0:
            try:
                await asyncio.wait({task}, timeout=drain)
            except asyncio.CancelledError:
                if not task.done():
                    task.add_done_callback(_consume_detached_task_exception)
                else:
                    _consume_detached_task_exception(task)
                raise
        if not task.done():
            task.add_done_callback(_consume_detached_task_exception)
        else:
            _consume_detached_task_exception(task)
    return False, None


async def _capture_bounded_screenshot_async(
    capture_fn: Callable[[], bytes] | None,
    *,
    timeout_s: float = TEARDOWN_STEP_TIMEOUT_S,
) -> tuple[bytes | None, ImageContent | None, str | None]:
    """Capture a bounded screenshot in a daemon thread with an explicit timeout.

    Running the synchronous screenshot callable on a daemon thread (rather than
    the loop's default executor) guarantees that a wedged X11 server or HTTP
    screenshot endpoint times out cleanly AND never blocks ``asyncio.run``'s
    ``shutdown_default_executor(wait=True)`` on process exit.
    """
    if capture_fn is None:
        return None, None, None
    loop = asyncio.get_running_loop()
    future: asyncio.Future[tuple[bytes | None, ImageContent | None, str | None]] = (
        loop.create_future()
    )

    def _worker() -> None:
        result = _capture_bounded_screenshot(capture_fn)
        if not loop.is_closed():
            try:
                loop.call_soon_threadsafe(
                    lambda: future.set_result(result) if not future.done() else None
                )
            except RuntimeError:
                pass

    thread = threading.Thread(
        target=_worker,
        name="guest-worker-screenshot",
        daemon=True,
    )
    thread.start()
    try:
        return await asyncio.wait_for(future, timeout=timeout_s)
    except asyncio.TimeoutError:
        return None, None, None


def _copy_scrubbed_verifier_transcripts(
    output_dir: Path,
    transcript_dirs: Mapping[str, str],
    secrets: Sequence[str],
    *,
    artifact_errors: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Copy verifier child transcripts atomically into ``output_dir/verifier/``.

    Reads plain or compressed transcripts, scrubs secrets, and writes via
    :func:`atomic_write_text`. Per-job ``OSError`` / ``ArchiveError`` failures
    remove any staging temp without leaving a partial target file and, when
    ``artifact_errors`` is provided, record a scrubbed, bounded, UTF-8-safe
    diagnostic under ``artifact_errors[f"verifier:{job_id}"]``.
    """
    copied: dict[str, str] = {}
    for job_id, directory in sorted(transcript_dirs.items()):
        source_dir = Path(directory)
        target = output_dir / "verifier" / f"{job_id}.jsonl"
        try:
            if not has_transcript(source_dir):
                continue
            lines = [scrub_secrets(line, secrets) for line in iter_lines(source_dir)]
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                target,
                "".join(f"{line}\n" for line in lines),
                encoding="utf-8",
                hidden=True,
            )
            copied[job_id] = str(target.relative_to(output_dir))
        except (OSError, ArchiveError) as transcript_err:
            if artifact_errors is not None:
                artifact_errors[f"verifier:{job_id}"] = _artifact_error_record(
                    transcript_err, secrets
                )
            continue
    return copied


def _artifact_error_record(
    error: Exception,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a bounded, scrubbed, UTF-8-safe diagnostic for a failed auxiliary artifact."""
    raw_errno = error.errno if isinstance(error, OSError) else None
    err_no = raw_errno if isinstance(raw_errno, int) and not isinstance(raw_errno, bool) else None
    errno_name = errno.errorcode.get(err_no) if err_no is not None else None
    # Scrub secrets BEFORE normalizing/bounding so truncation can never split a
    # credential across the boundary and defeat exact-value or shape redaction.
    scrubbed = scrub_secrets(f"{type(error).__name__}: {error}", secrets)
    # Normalize lone surrogates (e.g. Linux surrogateescape paths in OSError) so
    # persisting outcome.json with ensure_ascii=False never raises UnicodeEncodeError.
    message = scrubbed.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if len(message) > MAX_ARTIFACT_ERROR_MESSAGE_CHARS:
        keep = MAX_ARTIFACT_ERROR_MESSAGE_CHARS - len(_ARTIFACT_ERROR_TRUNCATION_SUFFIX)
        message = f"{message[:keep]}{_ARTIFACT_ERROR_TRUNCATION_SUFFIX}"
    return {
        "error_type": type(error).__name__,
        "errno": err_no,
        "errno_name": errno_name,
        "message": message,
    }


def _strip_event_image_payloads(value: Any) -> Any:
    """Replace raw inline base64 image blobs inside archived event rows.

    Long visual sessions can emit 150-300+ tool-result screenshots; retaining raw
    base64 payloads in ``event_rows`` inflates RAM to ~1 GiB and can stall
    ``_write_events_gzip`` past host teardown limits. Keeping ``type``,
    ``mime_type``, other metadata, and ``omitted_bytes`` preserves full trace
    structure while shrinking ``events.jsonl.gz`` from ~80 MiB to ~150 KiB.
    """
    if isinstance(value, dict):
        if value.get("type") == "image" and isinstance(value.get("data"), str) and value["data"]:
            compact: dict[str, Any] = {
                k: _strip_event_image_payloads(v) for k, v in value.items() if k != "data"
            }
            compact["omitted_bytes"] = len(value["data"])
            return compact
        return {k: _strip_event_image_payloads(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_event_image_payloads(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_event_image_payloads(item) for item in value]
    return value


def _write_events_gzip(
    output_dir: Path,
    events: Sequence[dict[str, Any]],
    secrets: Sequence[str],
) -> str:
    """Write secret-scrubbed event rows to ``output_dir/events.jsonl.gz`` atomically.

    Opens the staging temp exclusively with ``O_CREAT | O_EXCL`` before
    entering cleanup handling so a pre-open failure (collision, permission
    error, cancellation) never unlinks a pre-existing path, while any write,
    gzip-header, or publish failure always removes this call's own newly
    created staging temp so a failed archive never strands partial data or
    consumes space needed by ``outcome.json``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "events.jsonl.gz"
    tmp = unique_temp(target, hidden=True)
    # Exclusive creation happens OUTSIDE the cleanup try: if os.open fails for
    # any reason (FileExistsError, PermissionError, CancelledError, ...), this
    # call never created ``tmp`` and must never unlink it.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            raw_file = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with (
            raw_file,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, compresslevel=1) as gz_file,
            io.TextIOWrapper(gz_file, encoding="utf-8") as handle,
        ):
            for row in events:
                scrubbed = scrub_object(row, secrets)
                handle.write(json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, target)
    except BaseException:
        discard_temp(tmp)
        raise
    return target.name


def _write_outcome_json(
    output_dir: Path,
    outcome: Mapping[str, Any],
    secrets: Sequence[str],
) -> Path:
    """Write secret-scrubbed ``output_dir/outcome.json`` atomically.

    Opens the staging temp exclusively with ``O_CREAT | O_EXCL`` before
    entering cleanup handling so a pre-open failure never unlinks a
    pre-existing path, while any write or publish failure removes this call's
    own staging temp and re-raises so primary receipt I/O errors are never
    swallowed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "outcome.json"
    tmp = unique_temp(target, hidden=True)
    scrubbed = scrub_object(dict(outcome), secrets)
    payload = json.dumps(scrubbed, indent=2, ensure_ascii=False) + "\n"
    # Exclusive creation happens OUTSIDE the cleanup try: if os.open fails for
    # any reason, this call never created ``tmp`` and must never unlink it.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(payload)
        os.replace(tmp, target)
    except BaseException:
        discard_temp(tmp)
        raise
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
    wall_abort_grace_s: float = WALL_ABORT_GRACE_S,
    teardown_timeout_s: float = TEARDOWN_STEP_TIMEOUT_S,
    wrapup_steer_lead_s: float = WRAPUP_STEER_LEAD_S,
    min_wall_for_wrapup_steer_s: float = MIN_WALL_FOR_WRAPUP_STEER_S,
    convergence_steer_lead_s: float = CONVERGENCE_STEER_LEAD_S,
    min_wall_for_convergence_steer_s: float = MIN_WALL_FOR_CONVERGENCE_STEER_S,
) -> dict[str, Any]:
    """Run one desktop task episode through ``sdk.open_session`` and write artifacts.

    Artifact durability & consumer contract:
    * ``outcome.json`` is the authoritative machine-readable receipt for
      session ``status``, ``terminal_reason``, usage/spend counters, and
      ``error``. Primary receipt I/O errors propagate unchanged.
    * Auxiliary artifacts (``events.jsonl.gz``, ``final_screen.png``,
      ``verifier/*.jsonl``) are best-effort and written atomically: an I/O or
      serialization failure removes only its own failed staging temp, leaves no
      partial target file behind, omits or clears the corresponding artifact
      pointer (``events_file=None``, ``final_screen=None``, or missing
      ``verifier_transcripts[job_id]``) so the receipt never references
      nonexistent data, records a scrubbed, bounded, UTF-8-safe entry under
      ``artifact_errors``, and still persists ``outcome.json`` without
      overwriting session status or masking runtime cancellation.
    * ``status == "completed"`` (and CLI exit code ``0`` from :func:`main`)
      reflects agent turn completion and receipt persistence only — **not**
      complete trajectory/artifact preservation. Downstream benchmark consumers
      requiring complete evidence must gate on ``events_file is not None`` and
      ``not outcome.get("artifact_errors")``.
    """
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
    bridged_base_url_env_name: str | None = None
    bridged_base_url_env_prev: str | None = None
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
    executed_tool_calls = 0
    event_todo_calls = 0
    core_cv_telemetry: dict[str, Any] = {}
    warm_audit_triggered = False
    warm_audit_rounds_completed = 0
    warm_audit_caveats_detected: list[str] = []
    warm_audit_tool_nudge_triggered = False
    warm_audit_tool_calls = 0
    final_text = ""
    last_agent_end: AgentEndEvent | None = None
    compaction_after_error = False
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
        bridged_base_url_env_name, bridged_base_url_env_prev = _bridge_provider_base_url(config)
        secrets = _collect_secret_values(config.api_key_env)
        excluded_creds = _excluded_credential_env_names(config)
        _seed_config_dir(config, config_dir)

        tool_surface = guest_worker_tool_surface(
            ask_enabled=bool(config.ask_dir),
            mode=config.tool_surface_mode,
        )

        async def _provide_completion_screenshot() -> ImageContent | None:
            _, screen_img, _ = await _capture_bounded_screenshot_async(
                capture_fn, timeout_s=teardown_timeout_s
            )
            return screen_img

        spec = SessionSpec(
            hosting=config.provider,
            model=config.model,
            birth_effort=config.reasoning_effort,
            tools=tool_surface,
            respect_tool_deferral=True,
            approvals=ApprovalPolicy.auto(),
            mcp_ready_timeout_s=config.mcp_ready_timeout_s,
            # Headless target-resident SDK worker has no TUI working line and
            # does not use interactive lop <guides>/<skills> catalogs.
            include_tool_intent=False,
            include_resources_catalog=False,
            completion_verification=config.completion_verification,
            completion_verification_effort=config.verifier_reasoning_effort,
            completion_verification_strategy=config.completion_verification_strategy,
            completion_screenshot_provider=_provide_completion_screenshot,
        )
        roots = SessionRoots(
            config_dir=config_dir,
            agent_home=agent_home,
            cwd=cwd,
            allow_volatile=config.allow_volatile,
            allow_ambient=config.allow_ambient,
        )

        opener = session_opener or sdk.open_session
        context = opener(spec, roots=roots, mode="own")

        request_unsubscribe: Callable[[], None] | None = None
        admission_uninstall: Callable[[], None] | None = None
        event_unsubscribe: Callable[[], None] | None = None
        wall_timer: asyncio.TimerHandle | None = None
        convergence_timer: asyncio.TimerHandle | None = None
        wrapup_timer: asyncio.TimerHandle | None = None

        session: Any = await context.__aenter__()
        try:
            # Configure the opt-in per-subtree subagent request cap directly on
            # the opened Session so SessionSpec's i18n-pinned validation surface
            # stays untouched and interactive sessions remain unbounded.
            if config.subagent_max_requests is not None and hasattr(
                session, "set_subagent_max_requests"
            ):
                session.set_subagent_max_requests(config.subagent_max_requests)
            # Single-run autonomous episodes exit after completing the task (and
            # any short warm-cache completion audit); turn-end EOQ economic
            # compaction assumes an unbounded multi-turn chat horizon and would
            # rewrite the warm prefix right before verification.
            if hasattr(session, "set_economic_compaction_enabled"):
                session.set_economic_compaction_enabled(False)
            if hasattr(session, "set_ephemeral_sandbox_deletes"):
                session.set_ephemeral_sandbox_deletes(True)
            if hasattr(session, "set_completion_verification"):
                try:
                    session.set_completion_verification(
                        config.completion_verification,
                        effort=config.verifier_reasoning_effort,
                        screenshot_provider=_provide_completion_screenshot,
                        strategy=config.completion_verification_strategy,
                        finisher_max_requests=config.finisher_max_requests,
                        finisher_wall_s=config.finisher_wall_s,
                    )
                except TypeError:
                    # Reduced test doubles may only accept the legacy signature.
                    session.set_completion_verification(
                        config.completion_verification,
                        effort=config.verifier_reasoning_effort,
                        screenshot_provider=_provide_completion_screenshot,
                    )
            if hasattr(session, "set_completion_verification_context"):
                session.set_completion_verification_context(
                    remaining_wall_s_provider=lambda: max(0.0, deadline - time.monotonic()),
                    remaining_usd_provider=(
                        admission.remaining_usd if admission is not None else None
                    ),
                    excluded_env_names=excluded_creds,
                    secrets=secrets,
                )

            touched_event_paths: list[str] = []

            def _on_event(event: AgentEvent) -> None:
                nonlocal final_text, last_agent_end, compaction_after_error
                nonlocal executed_tool_calls, event_todo_calls
                if (
                    isinstance(event, MessageEndEvent)
                    and getattr(event.message, "role", None) == "assistant"
                ):
                    text = _message_text(event.message)
                    if text:
                        final_text = text
                elif isinstance(event, AgentEndEvent):
                    last_agent_end = event
                    # Only compactions completing AFTER the failing AgentEndEvent
                    # count as post-error recovery for this turn.
                    compaction_after_error = False
                    for msg in reversed(getattr(event, "messages", None) or ()):
                        if getattr(msg, "role", None) == "assistant":
                            text = _message_text(msg)
                            if text:
                                final_text = text
                            break
                elif (
                    isinstance(event, ToolExecutionEndEvent)
                    or getattr(event, "type", None) == "tool_execution_end"
                ):
                    executed_tool_calls += 1
                    tool_name = getattr(event, "tool_name", None)
                    if tool_name == "todo":
                        event_todo_calls += 1
                    result = getattr(event, "result", None)
                    if (
                        tool_name in {"write", "edit"}
                        and not getattr(event, "is_error", False)
                        and result is not None
                        and not getattr(result, "is_error", False)
                    ):
                        details = getattr(result, "details", None)
                        raw_path = details.get("path") if isinstance(details, Mapping) else None
                        if isinstance(raw_path, str) and raw_path.strip():
                            touched_event_paths.append(raw_path.strip())
                elif (
                    isinstance(event, CompactionEndEvent)
                    or getattr(event, "type", None) == "compaction_end"
                ) and bool(getattr(event, "success", False)):
                    if (
                        last_agent_end is not None
                        and _extract_stop_reason(last_agent_end) == "error"
                    ):
                        compaction_after_error = True
                try:
                    projected = _strip_event_image_payloads(printable_event(event))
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

            wall_event = asyncio.Event()
            in_active_prompt = False

            def _inject_steer(prompt_text: str) -> None:
                # Only steer a currently active, streaming turn; calling
                # Session.steer on an idle session (e.g. right as a turn
                # finishes) would spawn a new turn during teardown.
                if (
                    wall_fired
                    or not in_active_prompt
                    or not getattr(session, "_is_streaming", True)
                    or not hasattr(session, "steer")
                ):
                    return
                try:
                    try:
                        session.steer(
                            prompt_text,
                            harness_injected=True,
                            owner_typed=False,
                            delivery="queue",
                        )
                    except TypeError:
                        session.steer(prompt_text)
                except Exception:  # noqa: BLE001 — best-effort soft steer nudge
                    pass

            def _on_convergence_steer() -> None:
                _inject_steer(_CONVERGENCE_STEER_PROMPT)

            def _on_wrapup_steer() -> None:
                _inject_steer(_WRAPUP_STEER_PROMPT)

            def _on_wall() -> None:
                nonlocal wall_fired
                wall_fired = True
                wall_event.set()
                if hasattr(session, "abort"):
                    try:
                        session.abort("guest worker wall budget")
                    except Exception:  # noqa: BLE001 — grace timeout will still cancel
                        pass

            loop = asyncio.get_running_loop()
            remaining_initial = max(0.0, deadline - time.monotonic())
            wall_timer = loop.call_later(remaining_initial, _on_wall)
            if (
                float(config.wall_s) >= min_wall_for_convergence_steer_s
                and 0.0 <= convergence_steer_lead_s < float(config.wall_s)
                and convergence_steer_lead_s > wrapup_steer_lead_s
            ):
                convergence_delay = max(
                    0.0, (deadline - convergence_steer_lead_s) - time.monotonic()
                )
                convergence_timer = loop.call_later(convergence_delay, _on_convergence_steer)
            if float(
                config.wall_s
            ) >= min_wall_for_wrapup_steer_s and 0.0 <= wrapup_steer_lead_s < float(config.wall_s):
                wrapup_delay = max(0.0, (deadline - wrapup_steer_lead_s) - time.monotonic())
                wrapup_timer = loop.call_later(wrapup_delay, _on_wrapup_steer)

            async def _await_bounded_prompt(
                text: str,
                *,
                images: Sequence[ImageContent] | None = None,
                harness_injected: bool = False,
            ) -> None:
                """Run ``session.prompt`` bounded by ``wall_event`` + ``wall_abort_grace_s``.

                When ``wall_s`` fires, ``_on_wall`` calls ``session.abort(...)``
                and sets ``wall_event``. If ``session.prompt`` fails to unwind
                within ``wall_abort_grace_s`` (e.g. a wedged MCP tool or HTTP
                stream), we cancel the prompt task cleanly and proceed to
                bounded teardown so the worker always writes ``outcome.json``
                and exits cleanly.
                """
                nonlocal in_active_prompt

                async def _invoke_prompt() -> None:
                    prompt_kwargs: dict[str, Any] = {"images": images}
                    try:
                        params = inspect.signature(session.prompt).parameters
                    except (TypeError, ValueError):
                        params = {}
                    has_var_kw = any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                    if has_var_kw or "input_surface" in params:
                        prompt_kwargs["input_surface"] = "sdk"
                    if has_var_kw or "inline_ui" in params:
                        prompt_kwargs["inline_ui"] = False
                    if harness_injected and (has_var_kw or "harness_injected" in params):
                        prompt_kwargs["harness_injected"] = True
                    await session.prompt(text, **prompt_kwargs)

                prompt_task: asyncio.Task[Any] = asyncio.create_task(_invoke_prompt())
                wall_wait_task: asyncio.Task[bool] = asyncio.create_task(wall_event.wait())
                cancel_drain_s = min(5.0, teardown_timeout_s)
                in_active_prompt = True
                try:
                    done, _ = await asyncio.wait(
                        {prompt_task, wall_wait_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if prompt_task in done:
                        try:
                            prompt_task.result()
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if not wall_fired or (current is not None and current.cancelling() > 0):
                                raise
                            # Prompt was cancelled synchronously by session.abort() on wall timeout.
                        except RequestAdmissionRefused:
                            raise
                        except Exception:  # noqa: BLE001 — preserve wall-timeout status
                            if not wall_fired:
                                raise
                        return
                    # Wall deadline fired while prompt is still running: allow
                    # session.abort() up to wall_abort_grace_s to unwind cleanly,
                    # using hard-bounded waits so a wedged MCP/subprocess cleanup
                    # inside prompt_task cannot block receipt persistence.
                    try:
                        finished, _ = await _await_with_hard_timeout(
                            prompt_task,
                            timeout_s=wall_abort_grace_s,
                            cancel_on_timeout=False,
                        )
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if current is not None and current.cancelling() > 0:
                            # Defer cancellation + single bounded drain to the outer
                            # CancelledError handler so we never drain twice.
                            raise
                        # Prompt cancelled itself in response to session.abort().
                        finished = True
                    except RequestAdmissionRefused:
                        raise
                    except Exception:  # noqa: BLE001 — preserve wall-timeout status
                        if not wall_fired:
                            raise
                        finished = True
                    if not finished:
                        prompt_task.cancel()
                        try:
                            await _await_with_hard_timeout(
                                prompt_task,
                                timeout_s=cancel_drain_s,
                                cancel_on_timeout=True,
                            )
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if current is not None and current.cancelling() > 0:
                                raise
                            # Prompt finished cancelling after wall grace timeout.
                        except Exception:  # noqa: BLE001
                            pass
                        if not prompt_task.done():
                            prompt_task.add_done_callback(_consume_detached_task_exception)
                except asyncio.CancelledError:
                    if not prompt_task.done():
                        prompt_task.cancel()
                        try:
                            await _await_with_hard_timeout(
                                prompt_task,
                                timeout_s=cancel_drain_s,
                                cancel_on_timeout=True,
                            )
                        except (asyncio.CancelledError, Exception):
                            pass
                    if not prompt_task.done():
                        prompt_task.add_done_callback(_consume_detached_task_exception)
                    raise
                finally:
                    in_active_prompt = False
                    if not wall_wait_task.done():
                        wall_wait_task.cancel()
                        try:
                            await wall_wait_task
                        except asyncio.CancelledError:
                            pass

            async def _prompt_with_recovery(
                prompt_text: str,
                *,
                images: Sequence[ImageContent] | None = None,
                repair_budget: ScopedRequestBudget | None = None,
            ) -> None:
                """Send a prompt, continuing up to ``MAX_RECOVERABLE_ERROR_RETRIES`` times
                when a turn fails on a recoverable size/context/image error where the
                session compacted after the error or tightened its wire/image budget, or
                on a transient upstream error."""
                nonlocal last_agent_end, compaction_after_error
                current_text = prompt_text
                current_images = list(images) if images is not None else None
                retries = 0
                while True:
                    if wall_fired:
                        return
                    last_agent_end = None
                    compaction_after_error = False
                    wire_budget_before = getattr(session, "_wire_budget_override", None)
                    images_budget_before = getattr(session, "_request_images_budget_override", None)
                    images_rejected_before = bool(getattr(session, "_images_rejected", False))
                    await _await_bounded_prompt(
                        current_text,
                        images=current_images,
                        harness_injected=retries > 0,
                    )
                    if (
                        _turn_ended_cleanly(last_agent_end)
                        or _extract_stop_reason(last_agent_end) != "error"
                        or wall_fired
                        or time.monotonic() >= deadline
                        or (admission is not None and admission.stop is not None)
                        or (repair_budget is not None and repair_budget.exhausted)
                        or retries >= MAX_RECOVERABLE_ERROR_RETRIES
                    ):
                        return
                    if _is_permanent_error(last_agent_end):
                        return
                    wire_budget_after = getattr(session, "_wire_budget_override", None)
                    images_budget_after = getattr(session, "_request_images_budget_override", None)
                    images_rejected_after = bool(getattr(session, "_images_rejected", False))
                    wire_budget_tightened = wire_budget_after is not None and (
                        wire_budget_before is None or wire_budget_after < wire_budget_before
                    )
                    images_budget_tightened = images_budget_after is not None and (
                        images_budget_before is None or images_budget_after < images_budget_before
                    )
                    context_recovered = _is_context_recoverable_error(last_agent_end) and (
                        compaction_after_error
                        or wire_budget_tightened
                        or images_budget_tightened
                        or (images_rejected_after and not images_rejected_before)
                    )
                    transient_upstream = not context_recovered and _is_transient_upstream_error(
                        last_agent_end
                    )
                    if not context_recovered and not transient_upstream:
                        return
                    if admission is not None and admission.is_exhausted():
                        # Bail out before sleeping backoff or issuing another prompt;
                        # admit() latches SpendStop and raises RequestAdmissionRefused.
                        admission.admit(f"recovery-preflight-{retries}")
                        return
                    if repair_budget is not None and (
                        repair_budget.exhausted or repair_budget.remaining <= 0
                    ):
                        # Zero repair requests remain for a retry: mark the
                        # repair budget exhausted and exit without sleeping
                        # backoff or appending a futile continuation prompt.
                        repair_budget.exhausted = True
                        return
                    if transient_upstream:
                        remaining_wall = max(0.0, deadline - time.monotonic())
                        backoff_s = min(float(config.recoverable_retry_backoff_s), remaining_wall)
                        if backoff_s > 0.0:
                            await asyncio.sleep(backoff_s)
                        if wall_fired or time.monotonic() >= deadline:
                            return
                        if admission is not None and admission.is_exhausted():
                            admission.admit(f"recovery-post-sleep-{retries}")
                            return
                        if repair_budget is not None and (
                            repair_budget.exhausted or repair_budget.remaining <= 0
                        ):
                            repair_budget.exhausted = True
                            return
                        current_text = _TRANSIENT_ERROR_CONTINUATION_PROMPT
                    else:
                        current_text = _RECOVERABLE_ERROR_CONTINUATION_PROMPT
                    retries += 1
                    # Do not re-attach the original frame on continuation prompts.
                    current_images = None

            # Capture initial desktop screenshot before turn 1 (best-effort, bounded).
            _, initial_image, _ = await _capture_bounded_screenshot_async(
                capture_fn, timeout_s=teardown_timeout_s
            )
            if initial_image is not None:
                from local_operator.harness.types import CapturedFrame
                from local_operator.mcp.tool_bridge import capture_producer_scope

                init_scope = capture_producer_scope(
                    DESKTOP_SERVER_NAME,
                    DESKTOP_ACTIONS_TOOL,
                    getattr(session, "session_id", "") or "",
                )
                if init_scope is not None:
                    initial_image = initial_image.model_copy(
                        update={
                            "captured_frame": CapturedFrame(
                                producer_scope=init_scope,
                                stream_id=DESKTOP_STREAM_ID,
                                revision_id="initial_screen",
                            )
                        }
                    )
            kickoff = build_kickoff_prompt(config)
            repair_stopped_at_budget = False
            unverified_check_stopped_at_budget = False
            integrity_gate_stopped_at_budget = False
            visual_gate_stopped_at_budget = False
            post_mutation_verify_stopped_at_budget = False
            contract_verify_stopped_at_budget = False
            skipped_verification_stopped_at_budget = False
            warm_verify_stopped_at_budget = False
            warm_audit_stopped_at_budget = False
            try:
                await _prompt_with_recovery(
                    kickoff,
                    images=[initial_image] if initial_image is not None else None,
                )

                # Warm-cache in-session adversarial completion audit (0..warm_audit_rounds).
                # Automatically skipped when cold verifier_rounds > 0 so both
                # never double-fire on the same episode.
                has_visual_surface = any(
                    name.startswith(f"mcp__{DESKTOP_SERVER_NAME}_") for name in tool_surface
                )
                ask_tool_name = (
                    create_mcp_tool_name(DESKTOP_SERVER_NAME, ASK_USER_TOOL)
                    if config.ask_dir
                    else None
                )
                while (
                    config.warm_audit_rounds > 0
                    and config.verifier_rounds == 0
                    and not wall_fired
                    and (admission is None or admission.stop is None)
                    and _turn_ended_cleanly(last_agent_end)
                ):
                    remaining_wall_s = max(0.0, deadline - time.monotonic())
                    remaining_usd = admission.remaining_usd() if admission is not None else None
                    should_audit, _audit_reason = should_run_warm_completion_audit(
                        tool_calls=executed_tool_calls,
                        remaining_wall_s=remaining_wall_s,
                        remaining_usd=remaining_usd,
                        rounds_completed=warm_audit_rounds_completed,
                        max_rounds=config.warm_audit_rounds,
                        aborted=wall_fired,
                        last_assistant_text=final_text,
                        only_on_caveats=config.warm_audit_only_on_caveats,
                    )
                    if not should_audit:
                        break
                    caveat_signals = detect_self_reported_caveats(final_text)
                    for signal_phrase in caveat_signals:
                        if signal_phrase not in warm_audit_caveats_detected:
                            warm_audit_caveats_detected.append(signal_phrase)
                    audit_prompt = build_warm_completion_audit_prompt(
                        caveat_signals=caveat_signals,
                        has_visual_surface=has_visual_surface,
                        ask_tool=ask_tool_name,
                    )
                    warm_audit_triggered = True
                    tool_calls_before_audit = executed_tool_calls
                    # Reuse parent-turn "verifier-repair" scope so the reserve-handoff
                    # cue directs the parent session to report fixes/verification
                    # rather than printing a subagent handoff cue. Clean-draft audits
                    # use a tighter request cap so verified tasks cannot wander into
                    # multi-turn GUI tours while caveat-driven repairs keep full cap.
                    round_request_cap = (
                        config.warm_audit_max_requests
                        if caveat_signals
                        else min(
                            config.warm_audit_max_requests,
                            config.warm_audit_clean_max_requests,
                        )
                    )
                    audit_budget = ScopedRequestBudget(
                        round_request_cap,
                        scope="verifier-repair",
                    )
                    audit_uninstall: Callable[[], None] | None = None
                    if hasattr(session, "install_scoped_request_budget"):
                        audit_uninstall = session.install_scoped_request_budget(audit_budget)
                    round_exhausted = False
                    try:
                        try:
                            await _prompt_with_recovery(
                                audit_prompt,
                                repair_budget=audit_budget,
                            )
                        finally:
                            if audit_uninstall is not None:
                                audit_uninstall()
                                audit_uninstall = None
                        round_exhausted = audit_budget.exhausted
                        # Deterministic tool-verification enforcement: if no tool
                        # ran across the warm audit so far (and no caveat-triggered
                        # next round is already guaranteed to follow), issue at most
                        # one tiny warm-cache nudge budgeted strictly from
                        # ``audit_budget.remaining`` (>= 2 requests: 1 tool check +
                        # 1 reply). Installing a fresh ScopedRequestBudget sized to
                        # ``remaining`` avoids the cap>=3 reserve-handoff gate
                        # blocking the nudge's tool call when ``remaining == 2``
                        # while keeping total round+nudge requests <= round_request_cap.
                        if (
                            not round_exhausted
                            and not wall_fired
                            and (admission is None or admission.stop is None)
                            and _turn_ended_cleanly(last_agent_end)
                        ):
                            has_next_caveat_round = bool(
                                detect_self_reported_caveats(final_text)
                            ) and (warm_audit_rounds_completed + 1 < config.warm_audit_rounds)
                            if not has_next_caveat_round:
                                cumulative_audit_tools = warm_audit_tool_calls + max(
                                    0, executed_tool_calls - tool_calls_before_audit
                                )
                                remaining_audit_reqs = audit_budget.remaining
                                nudge_ok, _nudge_reason = should_run_warm_audit_tool_nudge(
                                    require_tool_check=config.warm_audit_require_tool_check,
                                    audit_tool_calls=cumulative_audit_tools,
                                    already_nudged=warm_audit_tool_nudge_triggered,
                                    remaining_wall_s=max(0.0, deadline - time.monotonic()),
                                    remaining_usd=(
                                        admission.remaining_usd() if admission is not None else None
                                    ),
                                    aborted=wall_fired,
                                    remaining_requests=remaining_audit_reqs,
                                )
                                if nudge_ok:
                                    warm_audit_tool_nudge_triggered = True
                                    nudge_prompt = build_warm_audit_tool_nudge_prompt(
                                        has_visual_surface=has_visual_surface,
                                    )
                                    nudge_budget = ScopedRequestBudget(
                                        remaining_audit_reqs,
                                        scope="verifier-repair",
                                    )
                                    nudge_uninstall: Callable[[], None] | None = None
                                    if hasattr(session, "install_scoped_request_budget"):
                                        nudge_uninstall = session.install_scoped_request_budget(
                                            nudge_budget
                                        )
                                    try:
                                        await _prompt_with_recovery(
                                            nudge_prompt,
                                            repair_budget=nudge_budget,
                                        )
                                    finally:
                                        if nudge_uninstall is not None:
                                            nudge_uninstall()
                                    if nudge_budget.exhausted:
                                        round_exhausted = True
                    finally:
                        warm_audit_tool_calls += max(
                            0, executed_tool_calls - tool_calls_before_audit
                        )
                        if audit_uninstall is not None:
                            audit_uninstall()
                    warm_audit_rounds_completed += 1
                    if round_exhausted:
                        warm_audit_stopped_at_budget = True
                        break
                    # Fast-exit when the audit turn verified clean with zero tool
                    # calls and left no new caveats in its final summary.
                    if (
                        executed_tool_calls == tool_calls_before_audit
                        and not detect_self_reported_caveats(final_text)
                    ):
                        break

                # Native Session.verify_completion loop (0..verifier_rounds).
                # Inspections and repair permission are DECOUPLED:
                # - verifier_rounds=0: neither inspection nor repair.
                # - verifier_rounds=1: one fresh inspection; if FAIL with
                #   concrete UNMET findings (or INCONCLUSIVE when enabled),
                #   allow at most one bounded repair pass with NO second
                #   inspection, retaining the Round-1 verdict/findings honestly.
                # - verifier_rounds=2: Round-1 inspection -> at most one
                #   bounded repair pass -> Round-2 reinspection.
                round_idx = 0
                repairs_attempted = 0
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
                    if admission is not None:
                        min_verifier_remaining_usd = min(
                            0.50, 0.50 * (admission.cap_micros / 1_000_000.0)
                        )
                        if admission.remaining_usd() < min_verifier_remaining_usd:
                            verifier_verdicts.append(
                                {
                                    "round": round_idx + 1,
                                    "status": "SKIPPED",
                                    "reason": "insufficient-usd-budget",
                                    "remaining_usd": round(admission.remaining_usd(), 4),
                                }
                            )
                            break

                    _, screen_img, obs_summary = await _capture_bounded_screenshot_async(
                        capture_fn, timeout_s=teardown_timeout_s
                    )
                    touched_paths = _collect_verifier_touched_paths(
                        session,
                        event_paths=touched_event_paths,
                        secrets=secrets,
                    )
                    verifier_observation = _compose_verifier_observation(obs_summary, touched_paths)
                    evidence_items: tuple[VerifierEvidenceItem, ...] = (
                        (VerifierEvidenceItem("frame:final_screen", screen_img),)
                        if screen_img is not None
                        else ()
                    )
                    # Leave required_modalities empty so text-only, visual-only, and
                    # mixed visual+text verifications all converge cleanly while
                    # assess_completion still requires every MET row to cite an
                    # Evidence ID matching its declared modality.
                    typed_evidence = VerifierEvidence(
                        items=evidence_items,
                        required_modalities=frozenset(),
                    )

                    round_wall_s = min(
                        float(config.verifier_wall_s),
                        max(1.0, remaining - VERIFIER_WALL_HEADROOM_S),
                    )
                    inspector_tool = build_local_verifier_inspector(
                        cwd=cwd,
                        excluded_env_names=excluded_creds,
                        secrets=secrets,
                        deadline=time.monotonic() + round_wall_s,
                    )
                    legacy_verifier_effort = config.verifier_reasoning_effort
                    if legacy_verifier_effort == "adaptive":
                        from local_operator.harness.verifier import (
                            should_escalate_critic_effort,
                        )

                        escalate_legacy = should_escalate_critic_effort(
                            mutation_count=len(touched_paths),
                            turn_tool_calls=executed_tool_calls,
                            caveats=bool(detect_self_reported_caveats(final_text)),
                        )
                        legacy_verifier_effort = None if escalate_legacy else "medium"
                    # Host-inspector-only surface withdraws local tools
                    # (``verifier_ceiling``), so set ``local_tool_allowance=0``
                    # instead of padding the request cap for unavailable tools.
                    completed_verify, verdict = await _await_with_hard_timeout(
                        session.verify_completion(
                            request=config.instruction,
                            claim=final_text,
                            observation=verifier_observation,
                            typed_evidence=typed_evidence,
                            host_tools=[inspector_tool],
                            limits=VerifierLimits(
                                max_commands=config.verifier_max_commands,
                                local_tool_allowance=0,
                                wall_s=round_wall_s,
                            ),
                            reasoning_effort=legacy_verifier_effort,
                        ),
                        timeout_s=round_wall_s + wall_abort_grace_s,
                    )
                    if not completed_verify:
                        if wall_fired:
                            break
                        raise asyncio.TimeoutError("verify_completion timed out")
                    verdict_record: dict[str, Any] = {"round": round_idx + 1, **verdict.as_record()}
                    verifier_verdicts.append(verdict_record)
                    if verdict.job_id and verdict.transcript_dir:
                        verifier_transcript_dirs[str(verdict.job_id)] = str(verdict.transcript_dir)

                    if verdict.status == "PASS":
                        break

                    round_idx += 1
                    # Challenge on FAIL only when concrete evidenced UNMET lines
                    # exist; challenge on INCONCLUSIVE only when configured.
                    should_challenge = (
                        verdict.status == "FAIL" and bool(unmet_requirements(verdict.findings))
                    ) or (
                        verdict.status == "INCONCLUSIVE"
                        and config.verifier_challenge_on_inconclusive
                    )
                    if not should_challenge:
                        break
                    if (
                        repairs_attempted < 1
                        and not wall_fired
                        and (admission is None or admission.stop is None)
                    ):
                        repairs_attempted += 1
                        challenge = build_verdict_challenge(verdict.status, verdict.findings)
                        repair_requests_before = request_count
                        repair_budget: ScopedRequestBudget | None = (
                            ScopedRequestBudget(
                                config.verifier_repair_max_requests,
                                scope="verifier-repair",
                            )
                            if config.verifier_repair_max_requests is not None
                            else None
                        )
                        repair_uninstall: Callable[[], None] | None = None
                        if repair_budget is not None and hasattr(
                            session, "install_scoped_request_budget"
                        ):
                            repair_uninstall = session.install_scoped_request_budget(repair_budget)
                        try:
                            await _prompt_with_recovery(
                                challenge,
                                images=[screen_img] if screen_img is not None else None,
                                repair_budget=repair_budget,
                            )
                        finally:
                            if repair_uninstall is not None:
                                repair_uninstall()
                        repair_used = (
                            repair_budget.used
                            if repair_budget is not None and repair_budget.used > 0
                            else max(0, request_count - repair_requests_before)
                        )
                        repair_hit = bool(repair_budget is not None and repair_budget.exhausted)
                        # Record repair attempt honestly on the Round-1 verdict
                        # row while retaining its findings/status verbatim.
                        verdict_record["repair_attempted"] = True
                        verdict_record["repair_requests"] = repair_used
                        verdict_record["repair_budget_hit"] = repair_hit
                        if repair_hit:
                            repair_stopped_at_budget = True
                            break
            except RequestAdmissionRefused as refusal:
                if admission is None or admission.stop is None:
                    raise
                terminal_reason = refusal.reason
                status = "budget_cap"
            finally:
                raw_cv_telemetry = getattr(session, "completion_verification_telemetry", None)
                if isinstance(raw_cv_telemetry, Mapping):
                    core_cv_telemetry = dict(raw_cv_telemetry)
                    for row in (
                        *(core_cv_telemetry.get("verdicts") or ()),
                        *(core_cv_telemetry.get("finisher_runs") or ()),
                    ):
                        if isinstance(row, Mapping):
                            jid = row.get("job_id")
                            tdir = row.get("transcript_dir")
                            if jid and tdir:
                                verifier_transcript_dirs[str(jid)] = str(tdir)
                    cv_transcripts = core_cv_telemetry.get("contract_verifier_transcripts")
                    if isinstance(cv_transcripts, Mapping):
                        for jid, tdir in cv_transcripts.items():
                            if jid and tdir:
                                verifier_transcript_dirs[str(jid)] = str(tdir)
                    if core_cv_telemetry.get("repair_budget_hit"):
                        repair_stopped_at_budget = True
                    if core_cv_telemetry.get("unverified_check_budget_hit"):
                        unverified_check_stopped_at_budget = True
                    if core_cv_telemetry.get("integrity_gate_budget_hit"):
                        integrity_gate_stopped_at_budget = True
                    if core_cv_telemetry.get("visual_gate_budget_hit"):
                        visual_gate_stopped_at_budget = True
                    if core_cv_telemetry.get("post_mutation_verify_budget_hit"):
                        post_mutation_verify_stopped_at_budget = True
                    if core_cv_telemetry.get("contract_repair_budget_hit") or bool(
                        getattr(session, "_contract_recheck_budget_hit", False)
                    ):
                        contract_verify_stopped_at_budget = True
                    if core_cv_telemetry.get("skipped_verification_budget_hit"):
                        skipped_verification_stopped_at_budget = True
                    if core_cv_telemetry.get("warm_verify_budget_hit"):
                        warm_verify_stopped_at_budget = True
                if convergence_timer is not None:
                    convergence_timer.cancel()
                    convergence_timer = None
                if wrapup_timer is not None:
                    wrapup_timer.cancel()
                    wrapup_timer = None
                if wall_timer is not None:
                    wall_timer.cancel()
                    wall_timer = None
                if hasattr(session, "shutdown_owned_work"):
                    try:
                        await _await_with_hard_timeout(
                            session.shutdown_owned_work(
                                "guest-worker-complete",
                                timeout_s=min(DEFAULT_SHUTDOWN_TIMEOUT_S, teardown_timeout_s),
                            ),
                            timeout_s=teardown_timeout_s,
                        )
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            # Unconditionally cancel timers even if cancellation or an error
            # struck before the inner prompt try-block (e.g. initial screenshot).
            if convergence_timer is not None:
                convergence_timer.cancel()
                convergence_timer = None
            if wrapup_timer is not None:
                wrapup_timer.cancel()
                wrapup_timer = None
            if wall_timer is not None:
                wall_timer.cancel()
                wall_timer = None
            if event_unsubscribe is not None:
                event_unsubscribe()
                event_unsubscribe = None
            try:
                # Hard-bound SDK/MCP disposal so a wedged child transport or
                # uninterruptible finally-block never delays wall-timeout exit
                # past host kill thresholds before outcome.json is persisted.
                await _await_with_hard_timeout(
                    context.__aexit__(None, None, None),
                    timeout_s=teardown_timeout_s,
                )
            finally:
                # Detach request observer and admission AFTER context exit so
                # cancellation/shutdown finals arriving during disposal are counted.
                if request_unsubscribe is not None:
                    request_unsubscribe()
                    request_unsubscribe = None
                if admission_uninstall is not None:
                    admission_uninstall()
                    admission_uninstall = None

        status, terminal_reason, error_diagnostic = _resolve_guest_worker_terminal_outcome(
            status=status,
            terminal_reason=terminal_reason,
            error_diagnostic=error_diagnostic,
            wall_fired=wall_fired,
            admission_stop_reason=(
                admission.stop.reason
                if admission is not None and admission.stop is not None
                else None
            ),
            last_agent_end=last_agent_end,
            repair_stopped_at_budget=repair_stopped_at_budget,
            unverified_check_stopped_at_budget=unverified_check_stopped_at_budget,
            integrity_gate_stopped_at_budget=integrity_gate_stopped_at_budget,
            visual_gate_stopped_at_budget=visual_gate_stopped_at_budget,
            post_mutation_verify_stopped_at_budget=post_mutation_verify_stopped_at_budget,
            contract_verify_stopped_at_budget=contract_verify_stopped_at_budget,
            skipped_verification_stopped_at_budget=skipped_verification_stopped_at_budget,
            warm_verify_stopped_at_budget=warm_verify_stopped_at_budget,
            warm_audit_stopped_at_budget=warm_audit_stopped_at_budget,
        )
    except (asyncio.CancelledError, KeyboardInterrupt) as cancel_err:
        status = "cancelled"
        terminal_reason = type(cancel_err).__name__
        error_diagnostic = f"{type(cancel_err).__name__}: {cancel_err}"
        raise
    except Exception as error:  # noqa: BLE001 — record failed outcome durably
        status = "failed"
        terminal_reason = type(error).__name__
        error_diagnostic = f"{type(error).__name__}: {error}"
    except BaseException as fatal_err:
        status = "cancelled"
        terminal_reason = type(fatal_err).__name__
        error_diagnostic = f"{type(fatal_err).__name__}: {fatal_err}"
        raise
    finally:
        try:
            artifact_errors: dict[str, dict[str, Any]] = {}

            # Capture final desktop screenshot before restoring/cleaning config,
            # bounded so a hung display/HTTP screenshot endpoint never stalls exit.
            raw_final, _, _ = await _capture_bounded_screenshot_async(
                capture_fn, timeout_s=teardown_timeout_s
            )
            if raw_final is not None:
                try:
                    final_screen_path = output_dir / "final_screen.png"
                    atomic_write_bytes(final_screen_path, raw_final, hidden=True)
                    final_screen_rel = final_screen_path.name
                except OSError as screen_err:
                    final_screen_rel = None
                    artifact_errors["final_screen"] = _artifact_error_record(screen_err, secrets)

            # Auxiliary trace archive: best-effort so archive I/O or
            # serialization failures never drop the authoritative outcome.json
            # receipt or mask an in-flight runtime cancellation.
            events_file: str | None = None
            try:
                events_file = _write_events_gzip(output_dir, event_rows, secrets)
            except (OSError, zlib.error, TypeError, ValueError) as events_err:
                events_file = None
                artifact_errors["events_file"] = _artifact_error_record(events_err, secrets)

            copied_transcripts = _copy_scrubbed_verifier_transcripts(
                output_dir,
                verifier_transcript_dirs,
                secrets,
                artifact_errors=artifact_errors,
            )

            estimated_usd, estimated_unknown = cost_summary(
                request_usages, model_label=model_label, recorded_only=False
            )
            recorded_usd, _ = cost_summary(
                request_usages, model_label=model_label, recorded_only=True
            )

            core_verdicts_raw = core_cv_telemetry.get("verdicts")
            core_verdicts = (
                [dict(row) for row in core_verdicts_raw if isinstance(row, Mapping)]
                if isinstance(core_verdicts_raw, Sequence)
                and not isinstance(core_verdicts_raw, (str, bytes))
                else []
            )
            core_finisher_runs_raw = core_cv_telemetry.get("finisher_runs")
            core_finisher_runs = (
                [dict(row) for row in core_finisher_runs_raw if isinstance(row, Mapping)]
                if isinstance(core_finisher_runs_raw, Sequence)
                and not isinstance(core_finisher_runs_raw, (str, bytes))
                else []
            )
            latest_finisher = core_finisher_runs[-1] if core_finisher_runs else None
            raw_strategy = core_cv_telemetry.get("strategy")
            core_strategy = (
                str(raw_strategy)
                if raw_strategy
                in ("verified", "deterministic", "cold_critic", "finisher", "critic")
                else config.completion_verification_strategy
            )
            core_finisher_outcome = core_cv_telemetry.get("finisher_outcome")
            if core_finisher_outcome is None and latest_finisher is not None:
                core_finisher_outcome = latest_finisher.get("outcome")
            core_finisher_mode = core_cv_telemetry.get("finisher_mode")
            if core_finisher_mode is None and latest_finisher is not None:
                core_finisher_mode = latest_finisher.get("mode")
            core_finisher_mutated = bool(
                core_cv_telemetry.get(
                    "finisher_mutated",
                    any(bool(row.get("mutated")) for row in core_finisher_runs),
                )
            )
            raw_defects_fixed = core_cv_telemetry.get("finisher_defects_fixed")
            if isinstance(raw_defects_fixed, Sequence) and not isinstance(
                raw_defects_fixed, (str, bytes)
            ):
                core_finisher_defects_fixed = [str(item) for item in raw_defects_fixed if item]
            else:
                core_finisher_defects_fixed = [
                    str(item)
                    for row in core_finisher_runs
                    for item in (row.get("defects_fixed") or ())
                    if item
                ]
            raw_unfixed_risks = core_cv_telemetry.get("finisher_unfixed_risks")
            if isinstance(raw_unfixed_risks, Sequence) and not isinstance(
                raw_unfixed_risks, (str, bytes)
            ):
                core_finisher_unfixed_risks = [str(item) for item in raw_unfixed_risks if item]
            else:
                core_finisher_unfixed_risks = [
                    str(item)
                    for row in core_finisher_runs
                    for item in (row.get("unfixed_risks") or ())
                    if item
                ]
            core_finisher_effort = core_cv_telemetry.get("finisher_effort")
            if core_finisher_effort is None and latest_finisher is not None:
                core_finisher_effort = latest_finisher.get("effort")
            raw_finisher_reqs = core_cv_telemetry.get("finisher_requests")
            core_finisher_requests = (
                int(raw_finisher_reqs)
                if isinstance(raw_finisher_reqs, int) and not isinstance(raw_finisher_reqs, bool)
                else sum(
                    int(row.get("requests") or 0)
                    for row in core_finisher_runs
                    if isinstance(row.get("requests"), int)
                    and not isinstance(row.get("requests"), bool)
                )
            )
            raw_finisher_tools = core_cv_telemetry.get("finisher_tool_calls")
            core_finisher_tool_calls = (
                int(raw_finisher_tools)
                if isinstance(raw_finisher_tools, int) and not isinstance(raw_finisher_tools, bool)
                else sum(
                    int(row.get("tool_calls") or 0)
                    for row in core_finisher_runs
                    if isinstance(row.get("tool_calls"), int)
                    and not isinstance(row.get("tool_calls"), bool)
                )
            )
            raw_finisher_mutating_tools = core_cv_telemetry.get("finisher_mutating_tool_calls")
            core_finisher_mutating_tool_calls = (
                int(raw_finisher_mutating_tools)
                if isinstance(raw_finisher_mutating_tools, int)
                and not isinstance(raw_finisher_mutating_tools, bool)
                else sum(
                    int(row.get("mutating_tool_calls") or 0)
                    for row in core_finisher_runs
                    if isinstance(row.get("mutating_tool_calls"), int)
                    and not isinstance(row.get("mutating_tool_calls"), bool)
                )
            )
            raw_finisher_cost = core_cv_telemetry.get("finisher_cost_usd")
            if (
                isinstance(raw_finisher_cost, (int, float))
                and not isinstance(raw_finisher_cost, bool)
                and math.isfinite(raw_finisher_cost)
            ):
                core_finisher_cost_usd = float(raw_finisher_cost)
            else:
                core_finisher_cost_usd = 0.0
                for row in core_finisher_runs:
                    row_cost = row.get("cost_usd")
                    if (
                        isinstance(row_cost, (int, float))
                        and not isinstance(row_cost, bool)
                        and math.isfinite(row_cost)
                    ):
                        core_finisher_cost_usd += float(row_cost)
            core_finisher_ended_by = core_cv_telemetry.get("finisher_ended_by")
            if core_finisher_ended_by is None and latest_finisher is not None:
                core_finisher_ended_by = latest_finisher.get("ended_by")
            core_triggered = bool(
                core_cv_telemetry.get("triggered", bool(core_verdicts or core_finisher_runs))
            )
            core_repair_attempted = bool(core_cv_telemetry.get("repair_attempted", False))
            raw_share = core_cv_telemetry.get("repair_cache_read_share")
            core_repair_cache_read_share = (
                float(raw_share)
                if isinstance(raw_share, (int, float)) and not isinstance(raw_share, bool)
                else None
            )
            core_unverified_check_attempted = bool(
                core_cv_telemetry.get(
                    "unverified_check_attempted",
                    any(bool(row.get("unverified_check_attempted")) for row in core_verdicts),
                )
            )
            raw_unverified_reqs = core_cv_telemetry.get("unverified_check_requests")
            if isinstance(raw_unverified_reqs, int) and not isinstance(raw_unverified_reqs, bool):
                core_unverified_check_requests = raw_unverified_reqs
            else:
                core_unverified_check_requests = sum(
                    int(row.get("unverified_check_requests") or 0)
                    for row in core_verdicts
                    if isinstance(row.get("unverified_check_requests"), int)
                    and not isinstance(row.get("unverified_check_requests"), bool)
                )
            raw_unverified_share = core_cv_telemetry.get("unverified_check_cache_read_share")
            if raw_unverified_share is None:
                for row in reversed(core_verdicts):
                    if row.get("unverified_check_attempted"):
                        candidate_share = row.get("unverified_check_cache_read_share")
                        if candidate_share is not None:
                            raw_unverified_share = candidate_share
                            break
            core_unverified_check_cache_read_share = (
                float(raw_unverified_share)
                if isinstance(raw_unverified_share, (int, float))
                and not isinstance(raw_unverified_share, bool)
                else None
            )
            raw_challenge_kinds = core_cv_telemetry.get("challenge_kinds")
            if isinstance(raw_challenge_kinds, Sequence) and not isinstance(
                raw_challenge_kinds, (str, bytes)
            ):
                core_challenge_kinds = [str(item) for item in raw_challenge_kinds if item]
            else:
                core_challenge_kinds = [
                    str(row["challenge_kind"])
                    for row in (*core_verdicts, *core_finisher_runs)
                    if row.get("challenge_kind")
                ]
            raw_critic_efforts = core_cv_telemetry.get("critic_efforts")
            if isinstance(raw_critic_efforts, Sequence) and not isinstance(
                raw_critic_efforts, (str, bytes)
            ):
                core_critic_efforts = [str(item) for item in raw_critic_efforts if item]
            else:
                core_critic_efforts = [
                    str(row["critic_effort_resolved"])
                    for row in core_verdicts
                    if row.get("critic_effort_resolved")
                ] + [str(row["effort"]) for row in core_finisher_runs if row.get("effort")]
            raw_needs_visual_audit = core_cv_telemetry.get("needs_visual_audit")
            if isinstance(raw_needs_visual_audit, bool):
                core_needs_visual_audit = raw_needs_visual_audit
            else:
                core_needs_visual_audit = any(
                    bool(row.get("needs_visual_audit"))
                    for row in (*core_verdicts, *core_finisher_runs)
                )
            raw_attached_unmet_images = core_cv_telemetry.get("repair_attached_unmet_images")
            if isinstance(raw_attached_unmet_images, int) and not isinstance(
                raw_attached_unmet_images, bool
            ):
                core_repair_attached_unmet_images = raw_attached_unmet_images
            else:
                core_repair_attached_unmet_images = sum(
                    int(row.get("repair_attached_unmet_images") or 0)
                    for row in core_verdicts
                    if isinstance(row.get("repair_attached_unmet_images"), int)
                    and not isinstance(row.get("repair_attached_unmet_images"), bool)
                )
            raw_mutations = core_cv_telemetry.get("artifact_ledger_mutation_count", 0)
            core_ledger_mutation_count = (
                int(raw_mutations)
                if isinstance(raw_mutations, int) and not isinstance(raw_mutations, bool)
                else 0
            )
            raw_session_todos = core_cv_telemetry.get("todo_calls")
            total_todo_calls = (
                max(event_todo_calls, int(raw_session_todos))
                if isinstance(raw_session_todos, int) and not isinstance(raw_session_todos, bool)
                else event_todo_calls
            )
            raw_integrity_count = core_cv_telemetry.get("integrity_gate_triggered_count", 0)
            core_integrity_gate_triggered_count = (
                int(raw_integrity_count)
                if isinstance(raw_integrity_count, int)
                and not isinstance(raw_integrity_count, bool)
                else 0
            )
            core_integrity_gate_triggered = bool(
                core_cv_telemetry.get(
                    "integrity_gate_triggered",
                    core_integrity_gate_triggered_count > 0,
                )
            )
            raw_integrity_defects = core_cv_telemetry.get("integrity_gate_defects")
            core_integrity_gate_defects = (
                [str(item) for item in raw_integrity_defects if item]
                if isinstance(raw_integrity_defects, Sequence)
                and not isinstance(raw_integrity_defects, (str, bytes))
                else []
            )
            raw_integrity_reqs = core_cv_telemetry.get("integrity_gate_requests", 0)
            core_integrity_gate_requests = (
                int(raw_integrity_reqs)
                if isinstance(raw_integrity_reqs, int) and not isinstance(raw_integrity_reqs, bool)
                else 0
            )
            core_integrity_gate_budget_hit = bool(
                core_cv_telemetry.get("integrity_gate_budget_hit", False)
            )
            raw_visual_count = core_cv_telemetry.get("visual_gate_triggered_count", 0)
            core_visual_gate_triggered_count = (
                int(raw_visual_count)
                if isinstance(raw_visual_count, int) and not isinstance(raw_visual_count, bool)
                else 0
            )
            core_visual_gate_triggered = bool(
                core_cv_telemetry.get(
                    "visual_gate_triggered",
                    core_visual_gate_triggered_count > 0,
                )
            )
            raw_visual_paths = core_cv_telemetry.get("visual_gate_paths")
            core_visual_gate_paths = (
                [str(item) for item in raw_visual_paths if item]
                if isinstance(raw_visual_paths, Sequence)
                and not isinstance(raw_visual_paths, (str, bytes))
                else []
            )
            raw_visual_reqs = core_cv_telemetry.get("visual_gate_requests", 0)
            core_visual_gate_requests = (
                int(raw_visual_reqs)
                if isinstance(raw_visual_reqs, int) and not isinstance(raw_visual_reqs, bool)
                else 0
            )
            core_visual_gate_budget_hit = bool(
                core_cv_telemetry.get("visual_gate_budget_hit", False)
            )
            core_post_mutation_verify_triggered = bool(
                core_cv_telemetry.get("post_mutation_verify_triggered", False)
            )
            raw_pmv_paths = core_cv_telemetry.get("post_mutation_verify_paths")
            core_post_mutation_verify_paths = (
                [str(item) for item in raw_pmv_paths if item]
                if isinstance(raw_pmv_paths, Sequence)
                and not isinstance(raw_pmv_paths, (str, bytes))
                else []
            )
            raw_pmv_reqs = core_cv_telemetry.get("post_mutation_verify_requests", 0)
            core_post_mutation_verify_requests = (
                int(raw_pmv_reqs)
                if isinstance(raw_pmv_reqs, int) and not isinstance(raw_pmv_reqs, bool)
                else 0
            )
            core_post_mutation_verify_budget_hit = bool(
                core_cv_telemetry.get("post_mutation_verify_budget_hit", False)
            )
            core_post_mutation_verify_zero_tool_yield = bool(
                core_cv_telemetry.get("post_mutation_verify_zero_tool_yield", False)
            )
            core_evidence_audit_ran = bool(core_cv_telemetry.get("evidence_audit_ran", False))
            raw_ea_verdict = core_cv_telemetry.get("evidence_audit_verdict")
            core_evidence_audit_verdict = (
                str(raw_ea_verdict)
                if isinstance(raw_ea_verdict, str) and raw_ea_verdict.strip()
                else None
            )
            raw_ea_outcome = core_cv_telemetry.get("evidence_audit_outcome")
            core_evidence_audit_outcome = (
                str(raw_ea_outcome)
                if isinstance(raw_ea_outcome, str) and raw_ea_outcome.strip()
                else None
            )
            raw_ea_gaps = core_cv_telemetry.get("evidence_audit_gap_count", 0)
            core_evidence_audit_gap_count = (
                int(raw_ea_gaps)
                if isinstance(raw_ea_gaps, int) and not isinstance(raw_ea_gaps, bool)
                else 0
            )
            raw_ea_share = core_cv_telemetry.get("evidence_audit_cache_read_share")
            core_evidence_audit_cache_read_share = (
                float(raw_ea_share)
                if isinstance(raw_ea_share, (int, float))
                and not isinstance(raw_ea_share, bool)
                and math.isfinite(raw_ea_share)
                else None
            )
            raw_ea_cost = core_cv_telemetry.get("evidence_audit_cost_usd", 0.0)
            core_evidence_audit_cost_usd = (
                float(raw_ea_cost)
                if isinstance(raw_ea_cost, (int, float))
                and not isinstance(raw_ea_cost, bool)
                and math.isfinite(raw_ea_cost)
                else 0.0
            )
            core_evidence_audit_nudge_sent = bool(
                core_cv_telemetry.get("evidence_audit_nudge_sent", False)
            )
            core_contract_verifier_ran = bool(core_cv_telemetry.get("contract_verifier_ran", False))
            raw_cv_verdict = core_cv_telemetry.get("contract_verifier_verdict")
            core_contract_verifier_verdict = (
                str(raw_cv_verdict)
                if isinstance(raw_cv_verdict, str) and raw_cv_verdict.strip()
                else None
            )
            raw_cv_outcome = core_cv_telemetry.get("contract_verifier_outcome")
            core_contract_verifier_outcome = (
                str(raw_cv_outcome)
                if isinstance(raw_cv_outcome, str) and raw_cv_outcome.strip()
                else None
            )
            raw_cv_defects = core_cv_telemetry.get("contract_verifier_defect_count", 0)
            core_contract_verifier_defect_count = (
                int(raw_cv_defects)
                if isinstance(raw_cv_defects, int) and not isinstance(raw_cv_defects, bool)
                else 0
            )
            raw_cv_reqs = core_cv_telemetry.get("contract_verifier_requests", 0)
            core_contract_verifier_requests = (
                int(raw_cv_reqs)
                if isinstance(raw_cv_reqs, int) and not isinstance(raw_cv_reqs, bool)
                else 0
            )
            raw_cv_cost = core_cv_telemetry.get("contract_verifier_cost_usd", 0.0)
            core_contract_verifier_cost_usd = (
                float(raw_cv_cost)
                if isinstance(raw_cv_cost, (int, float))
                and not isinstance(raw_cv_cost, bool)
                and math.isfinite(raw_cv_cost)
                else 0.0
            )
            raw_cv_sandbox = core_cv_telemetry.get("contract_verifier_sandbox_mode")
            core_contract_verifier_sandbox_mode = (
                str(raw_cv_sandbox)
                if isinstance(raw_cv_sandbox, str) and raw_cv_sandbox.strip()
                else None
            )
            core_contract_verifier_script_written = bool(
                core_cv_telemetry.get("contract_verifier_script_written", False)
            )
            raw_cv_summary = core_cv_telemetry.get("contract_verifier_summary")
            core_contract_verifier_summary = (
                str(raw_cv_summary).strip()[:1000]
                if isinstance(raw_cv_summary, str) and raw_cv_summary.strip()
                else None
            )
            raw_cv_defect_checks = core_cv_telemetry.get("contract_verifier_defect_checks")
            core_contract_verifier_defect_checks = (
                [str(item) for item in raw_cv_defect_checks[:8] if item]
                if isinstance(raw_cv_defect_checks, Sequence)
                and not isinstance(raw_cv_defect_checks, (str, bytes))
                else []
            )
            raw_cv_tool_trace = core_cv_telemetry.get("contract_verifier_tool_trace")
            core_contract_verifier_tool_trace = (
                [str(item)[:180] for item in raw_cv_tool_trace[:8] if item]
                if isinstance(raw_cv_tool_trace, Sequence)
                and not isinstance(raw_cv_tool_trace, (str, bytes))
                else []
            )
            core_visual_inspector_ran = bool(core_cv_telemetry.get("visual_inspector_ran", False))
            raw_vi_verdict = core_cv_telemetry.get("visual_inspector_verdict")
            core_visual_inspector_verdict = (
                str(raw_vi_verdict)
                if isinstance(raw_vi_verdict, str) and raw_vi_verdict.strip()
                else None
            )
            raw_vi_outcome = core_cv_telemetry.get("visual_inspector_outcome")
            core_visual_inspector_outcome = (
                str(raw_vi_outcome)
                if isinstance(raw_vi_outcome, str) and raw_vi_outcome.strip()
                else None
            )
            raw_vi_defects = core_cv_telemetry.get("visual_inspector_defect_count", 0)
            core_visual_inspector_defect_count = (
                int(raw_vi_defects)
                if isinstance(raw_vi_defects, int) and not isinstance(raw_vi_defects, bool)
                else 0
            )
            raw_vi_crops = core_cv_telemetry.get("visual_inspector_crops_attached", 0)
            core_visual_inspector_crops_attached = (
                int(raw_vi_crops)
                if isinstance(raw_vi_crops, int) and not isinstance(raw_vi_crops, bool)
                else 0
            )
            raw_vi_reqs = core_cv_telemetry.get("visual_inspector_requests", 0)
            core_visual_inspector_requests = (
                int(raw_vi_reqs)
                if isinstance(raw_vi_reqs, int) and not isinstance(raw_vi_reqs, bool)
                else 0
            )
            raw_vi_cost = core_cv_telemetry.get("visual_inspector_cost_usd", 0.0)
            core_visual_inspector_cost_usd = (
                float(raw_vi_cost)
                if isinstance(raw_vi_cost, (int, float))
                and not isinstance(raw_vi_cost, bool)
                and math.isfinite(raw_vi_cost)
                else 0.0
            )
            raw_vi_summary = core_cv_telemetry.get("visual_inspector_summary")
            core_visual_inspector_summary = (
                str(raw_vi_summary).strip()[:200]
                if isinstance(raw_vi_summary, str) and raw_vi_summary.strip()
                else None
            )
            raw_vi_defect_targets = core_cv_telemetry.get("visual_inspector_defect_targets")
            core_visual_inspector_defect_targets = (
                [str(item) for item in raw_vi_defect_targets[:6] if item]
                if isinstance(raw_vi_defect_targets, Sequence)
                and not isinstance(raw_vi_defect_targets, (str, bytes))
                else []
            )
            raw_vi_tool_trace = core_cv_telemetry.get("visual_inspector_tool_trace")
            core_visual_inspector_tool_trace = (
                [str(item) for item in raw_vi_tool_trace[:6] if item]
                if isinstance(raw_vi_tool_trace, Sequence)
                and not isinstance(raw_vi_tool_trace, (str, bytes))
                else []
            )
            core_contract_repair_triggered = bool(
                core_cv_telemetry.get("contract_repair_triggered", False)
            )
            raw_cr_reqs = core_cv_telemetry.get("contract_repair_requests", 0)
            core_contract_repair_requests = (
                int(raw_cr_reqs)
                if isinstance(raw_cr_reqs, int) and not isinstance(raw_cr_reqs, bool)
                else 0
            )
            core_contract_repair_budget_hit = bool(
                core_cv_telemetry.get("contract_repair_budget_hit", False)
            )
            core_contract_repair_edited = bool(
                core_cv_telemetry.get("contract_repair_edited", False)
            )
            core_deterministic_recheck_ran = bool(
                core_cv_telemetry.get("deterministic_recheck_ran", False)
            )
            raw_dr_passed = core_cv_telemetry.get("deterministic_recheck_passed")
            core_deterministic_recheck_passed = (
                raw_dr_passed if isinstance(raw_dr_passed, bool) else None
            )
            core_deterministic_recheck_followup_triggered = bool(
                core_cv_telemetry.get("deterministic_recheck_followup_triggered", False)
            )
            raw_dr_reqs = core_cv_telemetry.get("deterministic_recheck_followup_requests", 0)
            core_deterministic_recheck_followup_requests = (
                int(raw_dr_reqs)
                if isinstance(raw_dr_reqs, int) and not isinstance(raw_dr_reqs, bool)
                else 0
            )
            core_skipped_verification_triggered = bool(
                core_cv_telemetry.get("skipped_verification_triggered", False)
            )
            raw_skipped_snippets = core_cv_telemetry.get("skipped_verification_snippets")
            core_skipped_verification_snippets = (
                [str(item) for item in raw_skipped_snippets if item]
                if isinstance(raw_skipped_snippets, Sequence)
                and not isinstance(raw_skipped_snippets, (str, bytes))
                else []
            )
            raw_skipped_reqs = core_cv_telemetry.get("skipped_verification_requests", 0)
            core_skipped_verification_requests = (
                int(raw_skipped_reqs)
                if isinstance(raw_skipped_reqs, int) and not isinstance(raw_skipped_reqs, bool)
                else 0
            )
            core_skipped_verification_budget_hit = bool(
                core_cv_telemetry.get("skipped_verification_budget_hit", False)
            )
            core_warm_verify_triggered = bool(core_cv_telemetry.get("warm_verify_triggered", False))
            raw_warm_verify_reqs = core_cv_telemetry.get("warm_verify_requests", 0)
            core_warm_verify_requests = (
                int(raw_warm_verify_reqs)
                if isinstance(raw_warm_verify_reqs, int)
                and not isinstance(raw_warm_verify_reqs, bool)
                else 0
            )
            raw_warm_verify_tools = core_cv_telemetry.get("warm_verify_tool_calls", 0)
            core_warm_verify_tool_calls = (
                int(raw_warm_verify_tools)
                if isinstance(raw_warm_verify_tools, int)
                and not isinstance(raw_warm_verify_tools, bool)
                else 0
            )
            core_warm_verify_nudge_sent = bool(
                core_cv_telemetry.get("warm_verify_nudge_sent", False)
            )
            core_warm_verify_budget_hit = bool(
                core_cv_telemetry.get("warm_verify_budget_hit", False)
            )
            raw_struct_defects = core_cv_telemetry.get("structural_diff_defects", 0)
            core_structural_diff_defects = (
                int(raw_struct_defects)
                if isinstance(raw_struct_defects, int) and not isinstance(raw_struct_defects, bool)
                else 0
            )
            raw_git_secret_defects = core_cv_telemetry.get("git_secret_leak_defects", 0)
            core_git_secret_leak_defects = (
                int(raw_git_secret_defects)
                if isinstance(raw_git_secret_defects, int)
                and not isinstance(raw_git_secret_defects, bool)
                else 0
            )
            core_warm_evidence_verify_ran = bool(
                core_cv_telemetry.get("warm_evidence_verify_ran", False)
            )
            core_warm_evidence_verify_fast_exit = bool(
                core_cv_telemetry.get("warm_evidence_verify_fast_exit", False)
            )
            raw_wev_imgs = core_cv_telemetry.get("warm_evidence_verify_images_attached", 0)
            core_warm_evidence_verify_images_attached = (
                int(raw_wev_imgs)
                if isinstance(raw_wev_imgs, int) and not isinstance(raw_wev_imgs, bool)
                else 0
            )
            raw_wev_diff_chars = core_cv_telemetry.get(
                "warm_evidence_verify_structural_diff_chars", 0
            )
            core_warm_evidence_verify_structural_diff_chars = (
                int(raw_wev_diff_chars)
                if isinstance(raw_wev_diff_chars, int) and not isinstance(raw_wev_diff_chars, bool)
                else 0
            )
            core_early_surrender_triggered = bool(
                core_cv_telemetry.get("early_surrender_triggered", False)
            )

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
                "completion_verification_mode": config.completion_verification,
                "completion_verification_strategy": core_strategy,
                "completion_verification_triggered": core_triggered,
                "completion_verification_verdicts": core_verdicts,
                "completion_verification_finisher_runs": core_finisher_runs,
                "completion_verification_finisher_outcome": core_finisher_outcome,
                "completion_verification_finisher_mode": core_finisher_mode,
                "completion_verification_finisher_mutated": core_finisher_mutated,
                "completion_verification_finisher_defects_fixed": core_finisher_defects_fixed,
                "completion_verification_finisher_unfixed_risks": core_finisher_unfixed_risks,
                "completion_verification_finisher_effort": core_finisher_effort,
                "completion_verification_finisher_requests": core_finisher_requests,
                "completion_verification_finisher_tool_calls": core_finisher_tool_calls,
                "completion_verification_finisher_mutating_tool_calls": (
                    core_finisher_mutating_tool_calls
                ),
                "completion_verification_finisher_cost_usd": core_finisher_cost_usd,
                "completion_verification_finisher_ended_by": core_finisher_ended_by,
                "completion_verification_repair_attempted": core_repair_attempted,
                "completion_verification_repair_cache_read_share": core_repair_cache_read_share,
                "completion_verification_unverified_check_attempted": (
                    core_unverified_check_attempted
                ),
                "completion_verification_unverified_check_requests": (
                    core_unverified_check_requests
                ),
                "completion_verification_unverified_check_cache_read_share": (
                    core_unverified_check_cache_read_share
                ),
                "completion_verification_challenge_kinds": core_challenge_kinds,
                "completion_verification_critic_efforts": core_critic_efforts,
                "completion_verification_needs_visual_audit": core_needs_visual_audit,
                "completion_verification_repair_attached_unmet_images": (
                    core_repair_attached_unmet_images
                ),
                "artifact_ledger_mutation_count": core_ledger_mutation_count,
                "todo_calls": total_todo_calls,
                "integrity_gate_triggered": core_integrity_gate_triggered,
                "integrity_gate_triggered_count": core_integrity_gate_triggered_count,
                "integrity_gate_defects": core_integrity_gate_defects,
                "integrity_gate_requests": core_integrity_gate_requests,
                "integrity_gate_budget_hit": core_integrity_gate_budget_hit,
                "visual_gate_triggered": core_visual_gate_triggered,
                "visual_gate_triggered_count": core_visual_gate_triggered_count,
                "visual_gate_paths": core_visual_gate_paths,
                "visual_gate_requests": core_visual_gate_requests,
                "visual_gate_budget_hit": core_visual_gate_budget_hit,
                "post_mutation_verify_triggered": core_post_mutation_verify_triggered,
                "post_mutation_verify_paths": core_post_mutation_verify_paths,
                "post_mutation_verify_requests": core_post_mutation_verify_requests,
                "post_mutation_verify_budget_hit": core_post_mutation_verify_budget_hit,
                "post_mutation_verify_zero_tool_yield": core_post_mutation_verify_zero_tool_yield,
                "evidence_audit_ran": core_evidence_audit_ran,
                "evidence_audit_verdict": core_evidence_audit_verdict,
                "evidence_audit_outcome": core_evidence_audit_outcome,
                "evidence_audit_gap_count": core_evidence_audit_gap_count,
                "evidence_audit_cache_read_share": core_evidence_audit_cache_read_share,
                "evidence_audit_cost_usd": core_evidence_audit_cost_usd,
                "evidence_audit_nudge_sent": core_evidence_audit_nudge_sent,
                "contract_verifier_ran": core_contract_verifier_ran,
                "contract_verifier_verdict": core_contract_verifier_verdict,
                "contract_verifier_outcome": core_contract_verifier_outcome,
                "contract_verifier_defect_count": core_contract_verifier_defect_count,
                "contract_verifier_requests": core_contract_verifier_requests,
                "contract_verifier_cost_usd": core_contract_verifier_cost_usd,
                "contract_verifier_sandbox_mode": core_contract_verifier_sandbox_mode,
                "contract_verifier_script_written": core_contract_verifier_script_written,
                "contract_verifier_summary": core_contract_verifier_summary,
                "contract_verifier_defect_checks": core_contract_verifier_defect_checks,
                "contract_verifier_tool_trace": core_contract_verifier_tool_trace,
                "visual_inspector_ran": core_visual_inspector_ran,
                "visual_inspector_verdict": core_visual_inspector_verdict,
                "visual_inspector_outcome": core_visual_inspector_outcome,
                "visual_inspector_defect_count": core_visual_inspector_defect_count,
                "visual_inspector_crops_attached": core_visual_inspector_crops_attached,
                "visual_inspector_requests": core_visual_inspector_requests,
                "visual_inspector_cost_usd": core_visual_inspector_cost_usd,
                "visual_inspector_summary": core_visual_inspector_summary,
                "visual_inspector_defect_targets": core_visual_inspector_defect_targets,
                "visual_inspector_tool_trace": core_visual_inspector_tool_trace,
                "contract_repair_triggered": core_contract_repair_triggered,
                "contract_repair_requests": core_contract_repair_requests,
                "contract_repair_budget_hit": core_contract_repair_budget_hit,
                "contract_repair_edited": core_contract_repair_edited,
                "deterministic_recheck_ran": core_deterministic_recheck_ran,
                "deterministic_recheck_passed": core_deterministic_recheck_passed,
                "deterministic_recheck_followup_triggered": (
                    core_deterministic_recheck_followup_triggered
                ),
                "deterministic_recheck_followup_requests": (
                    core_deterministic_recheck_followup_requests
                ),
                "skipped_verification_triggered": core_skipped_verification_triggered,
                "skipped_verification_snippets": core_skipped_verification_snippets,
                "skipped_verification_requests": core_skipped_verification_requests,
                "skipped_verification_budget_hit": core_skipped_verification_budget_hit,
                "warm_verify_triggered": core_warm_verify_triggered,
                "warm_verify_requests": core_warm_verify_requests,
                "warm_verify_tool_calls": core_warm_verify_tool_calls,
                "warm_verify_nudge_sent": core_warm_verify_nudge_sent,
                "warm_verify_budget_hit": core_warm_verify_budget_hit,
                "structural_diff_defects": core_structural_diff_defects,
                "git_secret_leak_defects": core_git_secret_leak_defects,
                "warm_evidence_verify_ran": core_warm_evidence_verify_ran,
                "warm_evidence_verify_fast_exit": core_warm_evidence_verify_fast_exit,
                "warm_evidence_verify_images_attached": (core_warm_evidence_verify_images_attached),
                "warm_evidence_verify_structural_diff_chars": (
                    core_warm_evidence_verify_structural_diff_chars
                ),
                "early_surrender_triggered": core_early_surrender_triggered,
                "warm_audit_triggered": warm_audit_triggered,
                "warm_audit_rounds_completed": warm_audit_rounds_completed,
                "warm_audit_caveats_detected": warm_audit_caveats_detected,
                "warm_audit_tool_nudge_triggered": warm_audit_tool_nudge_triggered,
                "warm_audit_tool_calls": warm_audit_tool_calls,
                "final_screen": final_screen_rel,
                "events_file": events_file,
                "artifact_errors": artifact_errors,
                "error": error_diagnostic,
            }
            _write_outcome_json(output_dir, outcome, secrets)
        finally:
            # Always clean sensitive files and restore bridged env vars even if
            # artifact persistence raised an I/O error.
            _cleanup_sensitive_files(config_dir)
            _restore_bridged_env(bridged_base_url_env_name, bridged_base_url_env_prev)
            _restore_bridged_env(bridged_env_name, bridged_env_prev)

    return scrub_object(outcome, secrets)


async def _run_with_sigterm(config: GuestWorkerConfig) -> dict[str, Any]:
    """Run ``run_guest_worker`` while translating POSIX ``SIGTERM`` into task cancellation."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    installed = False
    if task is not None and hasattr(signal, "SIGTERM"):
        try:
            loop.add_signal_handler(signal.SIGTERM, task.cancel)
            installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            installed = False
    try:
        return await run_guest_worker(config)
    finally:
        if installed:
            loop.remove_signal_handler(signal.SIGTERM)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one desktop task episode using the target-resident local-operator SDK."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the guest worker JSON configuration file.",
    )
    parser.add_argument(
        "--verifier-challenge-on-inconclusive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override config.verifier_challenge_on_inconclusive: challenge the agent "
            "after an INCONCLUSIVE verifier verdict (use "
            "--no-verifier-challenge-on-inconclusive to stop cleanly on INCONCLUSIVE "
            "while still challenging FAIL)."
        ),
    )
    parser.add_argument(
        "--warm-audit-rounds",
        type=int,
        default=None,
        choices=(0, 1, 2),
        help=(
            "Override config.warm_audit_rounds (0..2; default 0 in GuestWorkerConfig). "
            "Runs an in-session warm-cache completion audit when verifier_rounds == 0; "
            "setting --warm-audit-rounds > 0 disables core completion_verification unless "
            "--completion-verification is explicitly passed."
        ),
    )
    parser.add_argument(
        "--verifier-rounds",
        type=int,
        default=None,
        choices=(0, 1, 2),
        help=(
            "Override config.verifier_rounds (0..2; default 0 in GuestWorkerConfig). "
            "Setting --verifier-rounds > 0 disables core completion_verification unless "
            "--completion-verification is explicitly passed."
        ),
    )
    parser.add_argument(
        "--completion-verification",
        choices=("off", "auto", "on"),
        default=None,
        help=(
            "Override config.completion_verification ('off', 'auto', or 'on'; "
            "default 'auto' in GuestWorkerConfig)."
        ),
    )
    parser.add_argument(
        "--completion-verification-strategy",
        choices=("verified", "deterministic", "cold_critic", "finisher", "critic"),
        default=None,
        help=(
            "Override config.completion_verification_strategy "
            "('verified', 'deterministic', 'cold_critic', 'finisher', or 'critic'; "
            "default 'deterministic' in GuestWorkerConfig)."
        ),
    )
    parser.add_argument(
        "--finisher-max-requests",
        type=int,
        default=None,
        help=("Override config.finisher_max_requests (default 12 in GuestWorkerConfig)."),
    )
    parser.add_argument(
        "--finisher-wall-s",
        type=float,
        default=None,
        help=("Override config.finisher_wall_s (default 180.0 in GuestWorkerConfig)."),
    )
    parser.add_argument(
        "--verifier-reasoning-effort",
        type=str,
        default=None,
        help=(
            "Override config.verifier_reasoning_effort (default 'adaptive'; pass "
            "'medium'/'low'/'high' to pin a rung, or 'inherit' to inherit the "
            "parent model's effort)."
        ),
    )
    parser.add_argument(
        "--warm-audit-clean-max-requests",
        type=int,
        default=None,
        help=(
            "Override config.warm_audit_clean_max_requests (1..24; default 10). "
            "Caps clean-draft warm audit rounds while caveat-driven rounds keep "
            "config.warm_audit_max_requests."
        ),
    )
    parser.add_argument(
        "--warm-audit-only-on-caveats",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override config.warm_audit_only_on_caveats (default False): when enabled, "
            "skip warm audits on clean drafts and trigger only when the draft admits "
            "a genuine unresolved defect or unverified deliverable."
        ),
    )
    parser.add_argument(
        "--warm-audit-require-tool-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override config.warm_audit_require_tool_check (default True): when enabled, "
            "issue at most one warm-cache follow-up nudge if Round 1 exits with zero tool "
            "calls instead of inspecting actual saved/live state."
        ),
    )
    return parser


def _run_cli_with_bounded_loop_shutdown(
    config: GuestWorkerConfig,
    *,
    loop_shutdown_timeout_s: float = 2.0,
) -> tuple[dict[str, Any] | None, int | None, bool]:
    """Run ``_run_with_sigterm`` on a dedicated loop that cannot hang on wedged tasks.

    Mirrors ``asyncio.Runner``'s ``SIGINT`` cancellation semantics (first ``SIGINT``
    cancels ``main_task`` so ``run_guest_worker`` runs its full bounded teardown
    and persists ``outcome.json`` + ``events.jsonl.gz``; a second ``SIGINT``
    raises ``KeyboardInterrupt`` immediately), while bounding orphaned-task and
    executor teardown to ``loop_shutdown_timeout_s``.

    Returns ``(outcome, signal_exit_code, had_wedged_tasks)`` so callers preserve
    ``had_wedged_tasks`` even on ``SIGTERM`` (``143``) and ``SIGINT`` (``130``).
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    had_wedged_tasks = False
    outcome: dict[str, Any] | None = None
    signal_exit_code: int | None = None
    interrupt_count = 0
    installed_sigint = False
    main_task = loop.create_task(_run_with_sigterm(config))

    def _on_sigint(_signum: int, _frame: Any) -> None:
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count == 1 and not main_task.done():
            # Cancel main_task on the loop thread and wake the selector so
            # run_guest_worker runs its full bounded teardown and writes
            # outcome.json + events.jsonl.gz cleanly.
            loop.call_soon_threadsafe(main_task.cancel)
            return
        raise KeyboardInterrupt()

    if (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGINT")
        and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    ):
        signal.signal(signal.SIGINT, _on_sigint)
        installed_sigint = True

    try:
        try:
            outcome = loop.run_until_complete(main_task)
        except asyncio.CancelledError:
            if interrupt_count > 0 and main_task.uncancel() == 0:
                signal_exit_code = 130
            else:
                signal_exit_code = 143
        except KeyboardInterrupt:
            signal_exit_code = 130
    finally:
        if installed_sigint and signal.getsignal(signal.SIGINT) is _on_sigint:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            if pending:
                for task in pending:
                    task.cancel()
                loop.run_until_complete(
                    asyncio.wait(pending, timeout=max(0.0, float(loop_shutdown_timeout_s)))
                )
                still_pending = [t for t in pending if not t.done()]
                for task in pending:
                    if task.done():
                        _consume_detached_task_exception(task)
                    else:
                        task.add_done_callback(_consume_detached_task_exception)
                if still_pending:
                    had_wedged_tasks = True
                    # Suppress noisy "Task was destroyed but it is pending!" logs
                    # after we intentionally detached wedged teardown tasks.
                    loop.set_exception_handler(lambda _loop, _ctx: None)
            shutdown_slice = (
                min(0.5, max(0.0, float(loop_shutdown_timeout_s)))
                if had_wedged_tasks
                else max(0.0, float(loop_shutdown_timeout_s))
            )
            try:
                loop.run_until_complete(
                    _await_with_hard_timeout(
                        loop.shutdown_asyncgens(),
                        timeout_s=shutdown_slice,
                    )
                )
            except Exception:  # noqa: BLE001
                pass
            try:
                # Let _await_with_hard_timeout own the timeout exclusively (no
                # timeout= kwarg on shutdown_default_executor) so CPython 3.12's
                # internal timeout never swallows TimeoutError into return None.
                completed_exec, _ = loop.run_until_complete(
                    _await_with_hard_timeout(
                        loop.shutdown_default_executor(),
                        timeout_s=shutdown_slice,
                    )
                )
                if not completed_exec:
                    had_wedged_tasks = True
            except Exception:  # noqa: BLE001
                pass
        finally:
            asyncio.set_event_loop(None)
            loop.close()
    return outcome, signal_exit_code, had_wedged_tasks


def _main_with_wedged_status(argv: Sequence[str] | None = None) -> tuple[int, bool]:
    """Internal CLI runner returning ``(exit_code, had_wedged_tasks)``."""
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except Exception as error:  # noqa: BLE001 — clean CLI error exit
        print(f"guest_worker: invalid config: {type(error).__name__}: {error}", file=sys.stderr)
        return 2, False
    updates: dict[str, Any] = {}
    if args.verifier_challenge_on_inconclusive is not None:
        updates["verifier_challenge_on_inconclusive"] = bool(
            args.verifier_challenge_on_inconclusive
        )
    if args.warm_audit_rounds is not None:
        updates["warm_audit_rounds"] = int(args.warm_audit_rounds)
    if args.verifier_rounds is not None:
        updates["verifier_rounds"] = int(args.verifier_rounds)
    if args.completion_verification is not None:
        updates["completion_verification"] = str(args.completion_verification)
    elif (args.verifier_rounds is not None and int(args.verifier_rounds) > 0) or (
        args.warm_audit_rounds is not None and int(args.warm_audit_rounds) > 0
    ):
        # Caller explicitly asked for legacy outer --verifier-rounds > 0 or
        # --warm-audit-rounds > 0 without explicitly requesting core
        # --completion-verification on/auto: turn core completion verification
        # off to avoid double/triple verification.
        updates["completion_verification"] = "off"
    if args.completion_verification_strategy is not None:
        updates["completion_verification_strategy"] = str(args.completion_verification_strategy)
    if args.finisher_max_requests is not None:
        updates["finisher_max_requests"] = int(args.finisher_max_requests)
    if args.finisher_wall_s is not None:
        updates["finisher_wall_s"] = float(args.finisher_wall_s)
    if args.verifier_reasoning_effort is not None:
        updates["verifier_reasoning_effort"] = str(args.verifier_reasoning_effort)
    if args.warm_audit_clean_max_requests is not None:
        updates["warm_audit_clean_max_requests"] = int(args.warm_audit_clean_max_requests)
    if args.warm_audit_only_on_caveats is not None:
        updates["warm_audit_only_on_caveats"] = bool(args.warm_audit_only_on_caveats)
    if args.warm_audit_require_tool_check is not None:
        updates["warm_audit_require_tool_check"] = bool(args.warm_audit_require_tool_check)
    if updates:
        try:
            config = GuestWorkerConfig.model_validate({**config.model_dump(), **updates})
        except Exception as error:  # noqa: BLE001 — clean CLI error exit
            print(
                f"guest_worker: invalid config: {type(error).__name__}: {error}",
                file=sys.stderr,
            )
            return 2, False
    outcome, signal_exit_code, had_wedged_tasks = _run_cli_with_bounded_loop_shutdown(config)
    if signal_exit_code is not None:
        return signal_exit_code, had_wedged_tasks
    if outcome is not None and outcome.get("status") in {"completed", "wall_timeout", "budget_cap"}:
        return 0, had_wedged_tasks
    return 1, had_wedged_tasks


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for one guest-worker episode.

    Exit code ``0`` reflects agent turn completion (``status`` in
    ``{"completed", "wall_timeout", "budget_cap"}``) and receipt persistence
    only — **not** complete trajectory/artifact preservation. Downstream
    benchmark consumers requiring complete evidence must read ``outcome.json``
    and gate on ``events_file is not None`` and
    ``not outcome.get("artifact_errors")``.
    """
    code, _had_wedged = _main_with_wedged_status(argv)
    return code


if __name__ == "__main__":
    _exit_code, _had_wedged_tasks = _main_with_wedged_status()
    if _had_wedged_tasks:
        # Flush buffers and exit immediately so orphaned non-daemon threads
        # from wedged teardown cannot hang Python interpreter shutdown after
        # outcome.json has already been durably written.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        os._exit(_exit_code)
    sys.exit(_exit_code)
