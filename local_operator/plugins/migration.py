"""Read-only 11-harness MCP integration scanner and secret-safe migration sealer.

Discovers MCP server configurations across 11 macOS AI harnesses without ever
modifying foreign configuration files:

1. ``claude-desktop``  -- ``~/Library/Application Support/Claude/claude_desktop_config.json``
2. ``claude-code``     -- ``~/.claude.json``, ``<cwd>/.mcp.json``, ``<cwd>/.claude/.mcp.json``,
                          ``~/.claude/plugins/installed_plugins.json`` (+ plugin ``.mcp.json``)
3. ``cursor``          -- ``~/.cursor/mcp.json``, ``<cwd>/.cursor/mcp.json``
4. ``windsurf``        -- ``~/.codeium/windsurf/mcp_config.json``
5. ``vscode``          -- ``~/Library/Application Support/Code/User/mcp.json``,
                          ``~/Library/Application Support/Code/User/settings.json``,
                          ``<cwd>/.vscode/mcp.json``
6. ``antigravity``     -- ``~/.gemini/antigravity/mcp_config.json``,
                          ``~/.gemini/config/mcp_config.json``,
                          ``~/.gemini/config/plugins/<name>/mcp_config.json``
7. ``codex``           -- ``~/.codex/config.toml``, ``<cwd>/.codex/config.toml``
8. ``gemini-cli``      -- ``~/.gemini/settings.json``, ``<cwd>/.gemini/settings.json``
9. ``opencode``        -- ``~/.config/opencode/opencode.json[c]``, ``<cwd>/opencode.json[c]``
10. ``cline``          -- ``~/Library/Application Support/Code/User/globalStorage/
                          saoudrizwan.claude-dev/settings/cline_mcp_settings.json``,
                          ``~/.cline/data/settings/cline_mcp_settings.json``
11. ``roo-code``       -- ``~/Library/Application Support/Code/User/globalStorage/
                          rooveterinaryinc.roo-cline/settings/mcp_settings.json``,
                          ``<cwd>/.roo/mcp.json``

Security contract:
- :func:`scan_harness_integrations` NEVER returns raw or partial secret values
  anywhere in models, logs, or exceptions. Candidates expose only key names and
  :class:`MigrationSecretHint` metadata.
- :func:`apply_harness_migration` NEVER accepts secret values from callers. It
  re-reads foreign configs on the backend, seals inline literal secrets directly
  into Local Operator's encrypted ``secrets/store.db`` under collision-safe
  ``${SERVER_KEY}`` references (audit session ``"plugin-migration"``), and writes
  Local Operator-owned entries into ``mcp.json`` via
  :func:`~local_operator.mcp.config.add_server` with atomic rollback on failure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

from local_operator.mcp.config import (
    SERVER_NAME_RE,
    MCPConfigWriteError,
    _coerce_server_config,
    _read_json,
    _scope_path,
    add_server,
    mcp_scope_savepoint,
    remove_server,
    write_scope_document,
)
from local_operator.paths import config_dir
from local_operator.plugins.catalog import get_curated_plugin, match_server_to_catalog
from local_operator.plugins.store import McpServerProvenance, PluginStore

logger = logging.getLogger(__name__)

MIGRATION_AUDIT_SESSION_ID = "plugin-migration"

HarnessId = Literal[
    "claude-desktop",
    "claude-code",
    "cursor",
    "windsurf",
    "vscode",
    "antigravity",
    "codex",
    "gemini-cli",
    "opencode",
    "cline",
    "roo-code",
]

SUPPORTED_HARNESSES: tuple[HarnessId, ...] = (
    "claude-desktop",
    "claude-code",
    "cursor",
    "windsurf",
    "vscode",
    "antigravity",
    "codex",
    "gemini-cli",
    "opencode",
    "cline",
    "roo-code",
)

HARNESS_LABELS: dict[HarnessId, str] = {
    "claude-desktop": "Claude Desktop",
    "claude-code": "Claude Code",
    "cursor": "Cursor",
    "windsurf": "Windsurf",
    "vscode": "VS Code",
    "antigravity": "Antigravity",
    "codex": "Codex",
    "gemini-cli": "Gemini CLI",
    "opencode": "OpenCode",
    "cline": "Cline",
    "roo-code": "Roo Code",
}

_ENV_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]{0,127})\}")
_ENV_PREFIX_REF_RE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]{0,127})\}")
_OPENCODE_ENV_REF_RE = re.compile(r"(?<!\$)\{env:([A-Za-z_][A-Za-z0-9_]{0,127})\}")
_VSCODE_INPUT_REF_RE = re.compile(r"\$\{input:([A-Za-z0-9_.:-]+)\}")
_SAFE_KEY_CHARS_RE = re.compile(r"[^A-Za-z0-9_]+")
_AUTH_SCHEME_RE = re.compile(r"^(Bearer|Basic|Token|ApiKey)\s+(.+)$", re.IGNORECASE)
_AUTH_SCHEME_ONLY_RE = re.compile(r"^(?:Bearer|Basic|Token|ApiKey)\s*$", re.IGNORECASE)
_BENIGN_PLAIN_VALUE_RE = re.compile(r"^[A-Za-z0-9._:/+-]{1,48}$")
_HEADER_ARG_FLAG_RE = re.compile(r"^(--header|-H)(?:=(.*))?$")
_ENV_ARG_FLAG_RE = re.compile(r"^(--env|-e)(?:=(.*))?$")
_ENV_KV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SENSITIVE_ARG_FLAG_RE = re.compile(
    r"^(--?[A-Za-z0-9_-]*(?:key|token|secret|pass|passwd|pwd|auth|bearer|pat|cred)[A-Za-z0-9_-]*)"
    r"(?:=(.*))?$",
    re.IGNORECASE,
)
_SENSITIVE_QUERY_KEY_RE = re.compile(
    r"(?:key|token|secret|pass|passwd|pwd|auth|bearer|pat|cred|sig)",
    re.IGNORECASE,
)
_DOCKER_COMMANDS = frozenset({"docker", "podman"})

# Env vars that hold non-sensitive runtime settings when carrying a short plain value.
_BENIGN_ENV_KEYS = frozenset(
    {
        "NODE_ENV",
        "LOG_LEVEL",
        "FASTMCP_LOG_LEVEL",
        "DEBUG",
        "PORT",
        "HOST",
        "TZ",
        "LANG",
        "LC_ALL",
        "NO_COLOR",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "TRANSPORT",
        "MCP_TRANSPORT",
    }
)

# Standard non-credential HTTP headers that should not be sealed as secrets.
_BENIGN_HEADER_NAMES = frozenset(
    {
        "accept",
        "accept-language",
        "content-type",
        "user-agent",
    }
)

# Token prefixes that ALWAYS force sealing even if paired with an unusual key name.
_SECRET_VALUE_PREFIXES = (
    "sk-",
    "pk-",
    "rk_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxr-",
    "xapp-",
    "lin_api_",
    "ntn_",
    "secret_",
    "aiza",
    "akia",
    "asia",
    "eyj",
    "npm_",
    "pypi-",
    "sntrys_",
    "whsec_",
)


# ---------------------------------------------------------------------------
# Public Pydantic Models (Zero Secret Values by Construction)
# ---------------------------------------------------------------------------


class MigrationSecretHint(BaseModel):
    """Metadata describing one credential slot without exposing any secret bytes."""

    model_config = ConfigDict(extra="forbid")

    name: str
    location: Literal["env", "header", "input"]
    has_inline_value: bool
    secret_ref_name: str | None = None


class MigrationCandidate(BaseModel):
    """Sanitized, deduplicated candidate MCP server discovered from foreign harnesses."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    transport: Literal["stdio", "http", "sse"]
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    env_keys: list[str] = Field(default_factory=list)
    header_keys: list[str] = Field(default_factory=list)
    secrets: list[MigrationSecretHint] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    source_paths: list[str] = Field(default_factory=list)
    enabled: bool = True
    already_owned: bool = False
    conflict: bool = False
    needs_oauth: bool = False
    catalog_id: str | None = None
    catalog_name: str | None = None
    catalog_category: str | None = None
    catalog_icon: str | None = None


class HarnessScanSummary(BaseModel):
    """Per-harness detection summary for migration UI/CLI headers."""

    model_config = ConfigDict(extra="forbid")

    harness: HarnessId
    label: str
    detected: bool
    paths_found: list[str] = Field(default_factory=list)
    server_count: int = 0


class MigrationScanResult(BaseModel):
    """Result of a read-only 11-harness scan (contains zero secret values)."""

    model_config = ConfigDict(extra="forbid")

    harnesses: list[HarnessScanSummary] = Field(default_factory=list)
    candidates: list[MigrationCandidate] = Field(default_factory=list)
    detected_harnesses: list[str] = Field(default_factory=list)
    total_detected: int = 0


class MigrationOAuthItem(BaseModel):
    """One imported remote HTTP/SSE server ready for 1-click OAuth sign-in."""

    model_config = ConfigDict(extra="forbid")

    server_name: str
    transport: Literal["http", "sse"]
    url: str
    catalog_id: str | None = None
    catalog_name: str | None = None


class MigrationApplyResult(BaseModel):
    """Outcome of sealing secrets and adopting selected servers into ``mcp.json``."""

    model_config = ConfigDict(extra="forbid")

    imported: list[str] = Field(default_factory=list)
    renamed: dict[str, str] = Field(default_factory=dict)
    skipped: list[str] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)
    secrets_sealed_keys: list[str] = Field(default_factory=list)
    needs_oauth: list[str] = Field(default_factory=list)
    oauth_checklist: list[MigrationOAuthItem] = Field(default_factory=list)
    scope: Literal["global", "project"] = "global"
    config_path: str | None = None


# ---------------------------------------------------------------------------
# Internal Representation (Never Serialized Outward; repr Masks env/headers)
# ---------------------------------------------------------------------------


@dataclass
class _RawDiscoveredServer:
    harness: HarnessId
    source_path: str
    name: str
    transport: Literal["stdio", "http", "sse"]
    command: str | None = None
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    url: str | None = None
    env: dict[str, str] = field(default_factory=dict, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    oauth: bool = False
    timeout_ms: float | None = None
    enabled: bool = True

    def fingerprint(self) -> str:
        """Stable SHA-256 digest of the normalized server config for deduplication."""
        canonical = {
            "name": self.name,
            "transport": self.transport,
            "command": self.command,
            "args": self.args,
            "cwd": self.cwd,
            "url": self.url,
            "env": sorted(self.env.items()),
            "headers": sorted(self.headers.items()),
            "oauth": self.oauth,
            "timeout_ms": self.timeout_ms,
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class _GroupedCandidate:
    candidate_id: str
    primary: _RawDiscoveredServer
    sources: list[str]
    source_paths: list[str]
    public: MigrationCandidate


# ---------------------------------------------------------------------------
# Safe JSON / JSONC / TOML Readers
# ---------------------------------------------------------------------------


def strip_jsonc(text: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments and trailing commas from JSONC safely.

    Operates as a character-level state machine so ``//`` and ``/*`` sequences
    inside double-quoted strings (such as ``https://mcp.example.com``) are
    preserved byte-for-byte.
    """
    out: list[str] = []
    idx = 0
    length = len(text)
    in_string = False
    escaped = False

    # Pass 1: strip line and block comments outside string literals.
    while idx < length:
        ch = text[idx]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            idx += 1
            continue

        if ch == "/" and idx + 1 < length:
            nxt = text[idx + 1]
            if nxt == "/":
                idx += 2
                while idx < length and text[idx] not in ("\n", "\r"):
                    idx += 1
                continue
            if nxt == "*":
                idx += 2
                while idx + 1 < length and not (text[idx] == "*" and text[idx + 1] == "/"):
                    idx += 1
                idx = idx + 2 if idx + 1 < length else length
                continue

        out.append(ch)
        idx += 1

    no_comments = "".join(out)

    # Pass 2: strip trailing commas before ``}`` or ``]`` outside string literals.
    final: list[str] = []
    idx = 0
    length = len(no_comments)
    in_string = False
    escaped = False

    while idx < length:
        ch = no_comments[idx]
        if in_string:
            final.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue

        if ch == '"':
            in_string = True
            final.append(ch)
            idx += 1
            continue

        if ch == ",":
            look = idx + 1
            while look < length and no_comments[look] in " \t\r\n":
                look += 1
            if look < length and no_comments[look] in ("}", "]"):
                idx += 1
                continue

        final.append(ch)
        idx += 1

    return "".join(final)


def _read_json_or_jsonc(path: Path, *, allow_jsonc: bool = False) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if not raw_text.strip():
        return None
    try:
        loaded = json.loads(raw_text)
    except ValueError:
        if not allow_jsonc:
            return None
        try:
            loaded = json.loads(strip_jsonc(raw_text))
        except ValueError:
            return None
    return loaded if isinstance(loaded, dict) else None


def _read_toml_file(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            loaded = tomllib.load(handle)
        return loaded if isinstance(loaded, dict) else None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError):
        return None


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------


def _expand_vars(
    text: str,
    *,
    plugin_root: str | None = None,
    workspace_folder: str | None = None,
    normalize_env_syntax: bool = True,
) -> str:
    result = text
    if plugin_root is not None:
        result = result.replace("${CLAUDE_PLUGIN_ROOT}", plugin_root).replace(
            "${PLUGIN_ROOT}", plugin_root
        )
    if workspace_folder is not None:
        result = result.replace("${workspaceFolder}", workspace_folder)
    if normalize_env_syntax:
        result = _ENV_PREFIX_REF_RE.sub(r"${\1}", result)
        result = _OPENCODE_ENV_REF_RE.sub(r"${\1}", result)
    return result


def _sanitize_server_name(raw_name: str) -> str | None:
    cleaned = raw_name.strip()
    if not cleaned:
        return None
    if SERVER_NAME_RE.fullmatch(cleaned):
        return cleaned
    coerced = re.sub(r"[^A-Za-z0-9_.:-]+", "-", cleaned).strip("-.")
    if not coerced:
        return None
    coerced = coerced[:100]
    return coerced if SERVER_NAME_RE.fullmatch(coerced) else None


def _sanitize_url_for_display(url: str | None) -> str | None:
    """Redact any embedded userinfo or query string from a remote URL preview."""
    if not url:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if not parsed.scheme or not parsed.hostname:
        return None
    host = parsed.hostname
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    # Drop userinfo and query/fragment so query API keys never leak in scan output.
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _has_only_safe_secret_refs(val: str, *, location: Literal["env", "header"]) -> bool:
    """True when ``val`` contains ``${VAR}`` refs and NO residual inline literal secret."""
    if not _ENV_VAR_REF_RE.search(val):
        return False
    residual = _ENV_VAR_REF_RE.sub("", val).strip()
    if not residual:
        return True
    if location == "header" and _AUTH_SCHEME_ONLY_RE.fullmatch(residual):
        return True
    # Pure punctuation separators between refs (e.g. "${USER}:${PASS}") contain no alnum.
    return not any(ch.isalnum() for ch in residual)


def _is_pure_ref_or_input(val: str, *, location: Literal["env", "header"] = "env") -> bool:
    if _VSCODE_INPUT_REF_RE.search(val):
        residual = _VSCODE_INPUT_REF_RE.sub("", val).strip()
        if not residual or (location == "header" and _AUTH_SCHEME_ONLY_RE.fullmatch(residual)):
            return True
    return _has_only_safe_secret_refs(val, location=location)


def _sanitize_header_arg_value(raw_val: str) -> tuple[str, bool, str]:
    """Return ``(redacted_text, has_inline_secret, header_name)`` for a ``--header`` value."""
    if ":" in raw_val:
        hdr_name, hdr_val = raw_val.split(":", 1)
        clean_name = hdr_name.strip() or "header"
        clean_val = hdr_val.strip()
        if (
            not clean_val
            or _is_benign_header_literal(clean_name, clean_val)
            or _is_pure_ref_or_input(clean_val, location="header")
        ):
            return raw_val, False, clean_name
        return f"{clean_name}: <redacted>", True, clean_name
    if not raw_val.strip() or _is_pure_ref_or_input(raw_val, location="header"):
        return raw_val, False, "header"
    return "<redacted>", True, "header"


def _sanitize_env_arg_value(raw_val: str) -> tuple[str, bool, str | None, str | None]:
    """Return ``(redacted_text, has_inline_secret, key, raw_secret_val)`` for ``-e``/``--env``."""
    kv = _ENV_KV_RE.fullmatch(raw_val)
    if not kv:
        # Bare ``-e KEY`` passes an env var name through with no inline value.
        return raw_val, False, None, None
    key, val = kv.group(1), kv.group(2)
    if (
        not val.strip()
        or _is_benign_env_literal(key, val)
        or _is_pure_ref_or_input(val, location="env")
    ):
        return raw_val, False, key, None
    return f"{key}=<redacted>", True, key, val


def _find_sensitive_url_query_params(url: str | None) -> list[str]:
    """Return names of query parameters in ``url`` that carry inline credentials."""
    if not url or "?" not in url:
        return []
    try:
        parsed = urlsplit(url)
    except ValueError:
        return []
    if not parsed.query:
        return []
    sensitive: list[str] = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=True):
        if not v.strip() or _is_pure_ref_or_input(v, location="header"):
            continue
        if _SENSITIVE_QUERY_KEY_RE.search(k) or _looks_like_secret_value(v):
            label = k or "query"
            if label not in sensitive:
                sensitive.append(label)
    return sensitive


def _sanitize_args_for_display(args: Sequence[str]) -> list[str]:
    """Mask secret flag values, headers, env assignments, URLs, and positional tokens."""
    redacted: list[str] = []
    pending_mode: Literal["secret", "header", "env"] | None = None
    for arg in args:
        if pending_mode == "secret":
            if _is_pure_ref_or_input(arg, location="env"):
                redacted.append(arg)
            else:
                redacted.append("<redacted>")  # i18n: ignore secret placeholder token
            pending_mode = None
            continue
        if pending_mode == "header":
            masked, _has_sec, _hdr = _sanitize_header_arg_value(arg)
            redacted.append(masked)
            pending_mode = None
            continue
        if pending_mode == "env":
            masked, _has_sec, _k, _v = _sanitize_env_arg_value(arg)
            redacted.append(masked)
            pending_mode = None
            continue

        hdr_match = _HEADER_ARG_FLAG_RE.fullmatch(arg)
        if hdr_match:
            flag, inline_val = hdr_match.group(1), hdr_match.group(2)
            if inline_val is not None:
                masked, _has_sec, _hdr = _sanitize_header_arg_value(inline_val)
                redacted.append(f"{flag}={masked}")
            else:
                redacted.append(flag)
                pending_mode = "header"
            continue

        env_match = _ENV_ARG_FLAG_RE.fullmatch(arg)
        if env_match:
            flag, inline_val = env_match.group(1), env_match.group(2)
            if inline_val is not None:
                masked, _has_sec, _k, _v = _sanitize_env_arg_value(inline_val)
                redacted.append(f"{flag}={masked}")
            else:
                redacted.append(flag)
                pending_mode = "env"
            continue

        sens_match = _SENSITIVE_ARG_FLAG_RE.fullmatch(arg)
        if sens_match:
            flag, inline_val = sens_match.group(1), sens_match.group(2)
            if inline_val is not None:
                if _is_pure_ref_or_input(inline_val, location="env"):
                    redacted.append(arg)
                else:
                    redacted.append(f"{flag}=<redacted>")  # i18n: ignore secret placeholder token
            else:
                redacted.append(flag)
                pending_mode = "secret"
            continue

        if "://" in arg and ("@" in arg or "?" in arg):
            cleaned_url = _sanitize_url_for_display(arg)
            redacted.append(cleaned_url or "<redacted-url>")
            continue

        # Positional KEY=secret or bare secret token (e.g. sk-..., ghp_..., Bearer ...).
        kv_pos = _ENV_KV_RE.fullmatch(arg)
        if kv_pos and not _is_benign_env_literal(kv_pos.group(1), kv_pos.group(2)):
            if _looks_like_secret_value(kv_pos.group(2)) or _SENSITIVE_QUERY_KEY_RE.search(
                kv_pos.group(1)
            ):
                redacted.append(f"{kv_pos.group(1)}=<redacted>")  # i18n: ignore secret placeholder
                continue
        if _looks_like_secret_value(arg):
            redacted.append("<redacted>")  # i18n: ignore secret placeholder token
            continue

        redacted.append(arg)
    return redacted


def _inspect_and_lift_args(
    command: str | None,
    args: Sequence[str],
    existing_env: Mapping[str, str],
) -> tuple[list[str], dict[str, str], list[str]]:
    """Lift unambiguous Docker/Podman ``-e KEY=VAL`` secrets into ``env`` and flag unsealable args.

    Returns ``(rewritten_args, lifted_env, unsealable_labels)``. ``mcp/secret_refs.py``
    deliberately never substitutes ``${VAR}`` inside ``args`` (argv is visible via
    ``ps``), so any unsealable inline secret remaining in ``args`` must be refused
    rather than written in plaintext to ``mcp.json``.
    """
    cmd_base = Path(command).name.lower() if command else ""
    can_lift_docker_env = cmd_base in _DOCKER_COMMANDS

    rewritten: list[str] = []
    lifted_env: dict[str, str] = {}
    unsealable: list[str] = []

    def _flag(label: str) -> None:
        if label not in unsealable:
            unsealable.append(label)

    pending_mode: Literal["secret", "header", "env"] | None = None
    pending_flag = ""
    for arg in args:
        if pending_mode == "secret":
            if arg.strip() and not _is_pure_ref_or_input(arg, location="env"):
                _flag(pending_flag)
            rewritten.append(arg)
            pending_mode = None
            continue
        if pending_mode == "header":
            _masked, has_sec, _hdr = _sanitize_header_arg_value(arg)
            if has_sec:
                _flag(pending_flag)
            rewritten.append(arg)
            pending_mode = None
            continue
        if pending_mode == "env":
            _masked, has_sec, key, raw_val = _sanitize_env_arg_value(arg)
            if has_sec and key is not None and raw_val is not None:
                if can_lift_docker_env and key not in existing_env and key not in lifted_env:
                    lifted_env[key] = raw_val
                    rewritten.append(key)
                else:
                    _flag(f"{pending_flag} {key}")
                    rewritten.append(arg)
            else:
                rewritten.append(arg)
            pending_mode = None
            continue

        hdr_match = _HEADER_ARG_FLAG_RE.fullmatch(arg)
        if hdr_match:
            flag, inline_val = hdr_match.group(1), hdr_match.group(2)
            if inline_val is not None:
                _masked, has_sec, _hdr = _sanitize_header_arg_value(inline_val)
                if has_sec:
                    _flag(flag)
                rewritten.append(arg)
            else:
                rewritten.append(arg)
                pending_mode = "header"
                pending_flag = flag
            continue

        env_match = _ENV_ARG_FLAG_RE.fullmatch(arg)
        if env_match:
            flag, inline_val = env_match.group(1), env_match.group(2)
            if inline_val is not None:
                _masked, has_sec, key, raw_val = _sanitize_env_arg_value(inline_val)
                if has_sec and key is not None and raw_val is not None:
                    if can_lift_docker_env and key not in existing_env and key not in lifted_env:
                        lifted_env[key] = raw_val
                        rewritten.append(f"{flag}={key}")
                    else:
                        _flag(f"{flag}={key}")
                        rewritten.append(arg)
                else:
                    rewritten.append(arg)
            else:
                rewritten.append(arg)
                pending_mode = "env"
                pending_flag = flag
            continue

        sens_match = _SENSITIVE_ARG_FLAG_RE.fullmatch(arg)
        if sens_match:
            flag, inline_val = sens_match.group(1), sens_match.group(2)
            if inline_val is not None:
                if inline_val.strip() and not _is_pure_ref_or_input(inline_val, location="env"):
                    _flag(flag)
                rewritten.append(arg)
            else:
                rewritten.append(arg)
                pending_mode = "secret"
                pending_flag = flag
            continue

        if "://" in arg:
            try:
                parsed = urlsplit(arg)
            except ValueError:
                parsed = None
            if parsed is not None:
                if (
                    parsed.username is not None
                    or parsed.password is not None
                    or "@" in parsed.netloc
                ):
                    _flag("url-credentials")
                for qkey in _find_sensitive_url_query_params(arg):
                    _flag(f"url-query:{qkey}")
            rewritten.append(arg)
            continue

        kv_pos = _ENV_KV_RE.fullmatch(arg)
        if kv_pos and not _is_benign_env_literal(kv_pos.group(1), kv_pos.group(2)):
            if _looks_like_secret_value(kv_pos.group(2)) or _SENSITIVE_QUERY_KEY_RE.search(
                kv_pos.group(1)
            ):
                _flag(f"arg:{kv_pos.group(1)}")
                rewritten.append(arg)
                continue
        if _looks_like_secret_value(arg):
            _flag("positional-token")

        rewritten.append(arg)

    return rewritten, lifted_env, unsealable


def _make_secret_key_base(server_name: str, field_key: str) -> str:
    prefix = _SAFE_KEY_CHARS_RE.sub("_", server_name.upper()).strip("_") or "MCP"
    suffix = _SAFE_KEY_CHARS_RE.sub("_", field_key.upper()).strip("_") or "KEY"
    if suffix.startswith(f"{prefix}_"):
        candidate = suffix
    else:
        candidate = f"{prefix}_{suffix}"
    if not candidate[0].isalpha() and candidate[0] != "_":
        candidate = f"MCP_{candidate}"
    # Avoid reserved provider namespace refused by SecretStore for role="agent".
    if candidate.startswith("LOP_PROVIDER_"):
        candidate = f"MCP_{candidate}"
    return candidate[:128]


def _allocate_secret_key(
    server_name: str,
    field_key: str,
    used_keys: set[str],
    existing_store_keys: set[str] | None = None,
) -> str:
    base = _make_secret_key_base(server_name, field_key)
    blocked = used_keys | (existing_store_keys or set())
    if base not in blocked:
        used_keys.add(base)
        return base
    counter = 2
    while True:
        suffix = f"_{counter}"
        candidate = f"{base[: 128 - len(suffix)]}{suffix}"
        if candidate not in blocked:
            used_keys.add(candidate)
            return candidate
        counter += 1


def _looks_like_secret_value(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if lower.startswith(_SECRET_VALUE_PREFIXES):
        return True
    if _AUTH_SCHEME_RE.match(stripped):
        return True
    if "://" in stripped and "@" in stripped:
        return True
    return False


def _is_benign_env_literal(key: str, value: str) -> bool:
    """True only when BOTH the env key and its short plain value are clearly non-secret."""
    if key.upper() not in _BENIGN_ENV_KEYS:
        return False
    stripped = value.strip()
    if not stripped:
        return True
    if _looks_like_secret_value(stripped):
        return False
    return bool(_BENIGN_PLAIN_VALUE_RE.fullmatch(stripped))


def _is_benign_header_literal(header_name: str, value: str) -> bool:
    if header_name.strip().lower() not in _BENIGN_HEADER_NAMES:
        return False
    return not _looks_like_secret_value(value)


def _extract_secret_hints(
    server_name: str,
    env: Mapping[str, str],
    headers: Mapping[str, str],
    *,
    command: str | None = None,
    args: Sequence[str] = (),
    url: str | None = None,
) -> list[MigrationSecretHint]:
    """Compute zero-value :class:`MigrationSecretHint` metadata for a server."""
    hints: list[MigrationSecretHint] = []
    used_keys: set[str] = set()

    locations: tuple[tuple[Literal["env", "header"], Mapping[str, str]], ...] = (
        ("env", env),
        ("header", headers),
    )
    for location, mapping in locations:
        for raw_key, raw_val in mapping.items():
            key = str(raw_key)
            val = str(raw_val)
            input_matches = _VSCODE_INPUT_REF_RE.findall(val)
            if input_matches:
                for inp_id in input_matches:
                    suggested = _allocate_secret_key(server_name, inp_id or key, used_keys)
                    hints.append(
                        MigrationSecretHint(
                            name=key,
                            location="input",
                            has_inline_value=False,
                            secret_ref_name=suggested,
                        )
                    )
                continue

            env_refs = _ENV_VAR_REF_RE.findall(val)
            if env_refs:
                for ref in env_refs:
                    hints.append(
                        MigrationSecretHint(
                            name=key,
                            location=location,
                            has_inline_value=False,
                            secret_ref_name=ref,
                        )
                    )
                if _has_only_safe_secret_refs(val, location=location):
                    continue
                # Mixed ${VAR} + inline literal secret (m4): also emit inline hint.
                suggested = _allocate_secret_key(server_name, key, used_keys)
                hints.append(
                    MigrationSecretHint(
                        name=key,
                        location=location,
                        has_inline_value=True,
                        secret_ref_name=suggested,
                    )
                )
                continue

            if not val.strip():
                continue

            if location == "env" and _is_benign_env_literal(key, val):
                continue
            if location == "header" and _is_benign_header_literal(key, val):
                continue

            suggested = _allocate_secret_key(server_name, key, used_keys)
            hints.append(
                MigrationSecretHint(
                    name=key,
                    location=location,
                    has_inline_value=True,
                    secret_ref_name=suggested,
                )
            )

    # Surface inline credentials detected in CLI args or URL query parameters (B1).
    _rewritten, lifted_env, unsealable_args = _inspect_and_lift_args(command, args, env)
    for key in lifted_env:
        suggested = _allocate_secret_key(server_name, key, used_keys)
        hints.append(
            MigrationSecretHint(
                name=key,
                location="env",
                has_inline_value=True,
                secret_ref_name=suggested,
            )
        )
    for label in unsealable_args:
        loc: Literal["env", "header"] = "header" if label in ("--header", "-H") else "env"
        hints.append(
            MigrationSecretHint(
                name=label,
                location=loc,
                has_inline_value=True,
                secret_ref_name=None,
            )
        )
    for qkey in _find_sensitive_url_query_params(url):
        hints.append(
            MigrationSecretHint(
                name=f"query:{qkey}",
                location="header",
                has_inline_value=True,
                secret_ref_name=None,
            )
        )

    return hints


def _normalize_server_entry(
    harness: HarnessId,
    source_path: str,
    raw_name: str,
    raw: Mapping[str, Any],
    *,
    plugin_root: str | None = None,
    workspace_folder: str | None = None,
) -> _RawDiscoveredServer | None:
    """Normalize one harness-specific server dict into :class:`_RawDiscoveredServer`."""
    name = _sanitize_server_name(raw_name)
    if name is None:
        return None

    def _exp(s: str) -> str:
        return _expand_vars(s, plugin_root=plugin_root, workspace_folder=workspace_folder)

    # Enabled / disabled flags across harnesses.
    enabled = True
    if raw.get("disabled") is True:
        enabled = False
    elif raw.get("enabled") is False:
        enabled = False

    # Command + args (OpenCode allows command as list[str]).
    command: str | None = None
    args: list[str] = []
    raw_cmd = raw.get("command")
    if isinstance(raw_cmd, list):
        cmd_parts = [_exp(str(part)) for part in raw_cmd if isinstance(part, str) and part.strip()]
        if cmd_parts:
            command = cmd_parts[0]
            args.extend(cmd_parts[1:])
    elif isinstance(raw_cmd, str) and raw_cmd.strip():
        command = _exp(raw_cmd.strip())

    raw_args = raw.get("args")
    if isinstance(raw_args, list):
        args.extend(_exp(str(a)) for a in raw_args if isinstance(a, (str, int, float)))

    # Optional working directory for stdio servers.
    raw_cwd = raw.get("cwd")
    server_cwd = _exp(raw_cwd.strip()) if isinstance(raw_cwd, str) and raw_cwd.strip() else None

    # URL and transport inference across all 11 harnesses.
    raw_type = str(raw.get("type") or raw.get("transport") or "").strip().lower()
    raw_http_url = raw.get("httpUrl")
    raw_server_url = raw.get("serverUrl")
    raw_url = raw.get("url")

    url: str | None = None
    inferred_remote_transport: Literal["http", "sse"] | None = None

    if isinstance(raw_http_url, str) and raw_http_url.strip():
        url = _exp(raw_http_url.strip())
        inferred_remote_transport = "http"
    elif isinstance(raw_server_url, str) and raw_server_url.strip():
        url = _exp(raw_server_url.strip())
        inferred_remote_transport = "sse" if raw_type == "sse" else "http"
    elif isinstance(raw_url, str) and raw_url.strip():
        url = _exp(raw_url.strip())
        if harness == "gemini-cli" and raw_type not in (
            "http",
            "streamable-http",
            "streamablehttp",
        ):
            # Gemini CLI treats ``httpUrl`` as Streamable HTTP and bare ``url`` as SSE.
            inferred_remote_transport = "sse"
        elif raw_type == "sse":
            inferred_remote_transport = "sse"
        else:
            inferred_remote_transport = "http"

    transport: Literal["stdio", "http", "sse"]
    if raw_type in ("stdio", "local") or (command and not url):
        transport = "stdio"
    elif raw_type == "sse":
        transport = "sse"
    elif raw_type in ("http", "streamable-http", "streamablehttp", "remote"):
        transport = "http"
    elif url is not None:
        transport = inferred_remote_transport or "http"
    else:
        return None

    if transport == "stdio" and not command:
        return None
    if transport in ("http", "sse") and not url:
        return None

    # Environment variables (OpenCode uses ``environment``).
    env: dict[str, str] = {}
    for env_field in ("environment", "env"):
        raw_env = raw.get(env_field)
        if isinstance(raw_env, Mapping):
            for k, v in raw_env.items():
                if isinstance(k, str) and k.strip() and v is not None:
                    env[k.strip()] = _exp(str(v))

    # Headers (Codex also uses ``http_headers``, ``env_http_headers``, ``bearer_token_env_var``).
    headers: dict[str, str] = {}
    for hdr_field in ("headers", "http_headers"):
        raw_hdrs = raw.get(hdr_field)
        if isinstance(raw_hdrs, Mapping):
            for k, v in raw_hdrs.items():
                if isinstance(k, str) and k.strip() and v is not None:
                    headers[k.strip()] = _exp(str(v))

    raw_env_hdrs = raw.get("env_http_headers")
    if isinstance(raw_env_hdrs, Mapping):
        for hdr_name, env_var in raw_env_hdrs.items():
            if isinstance(hdr_name, str) and hdr_name.strip() and isinstance(env_var, str):
                cleaned_var = env_var.strip()
                if cleaned_var:
                    if cleaned_var.startswith("${") and cleaned_var.endswith("}"):
                        headers[hdr_name.strip()] = _exp(cleaned_var)
                    else:
                        headers[hdr_name.strip()] = f"${{{cleaned_var}}}"

    bearer_env = raw.get("bearer_token_env_var")
    if isinstance(bearer_env, str) and bearer_env.strip():
        var_name = bearer_env.strip()
        has_auth = any(k.lower() == "authorization" for k in headers)
        if not has_auth:
            if var_name.startswith("${") and var_name.endswith("}"):
                headers["Authorization"] = f"Bearer {_exp(var_name)}"
            else:
                headers["Authorization"] = f"Bearer ${{{var_name}}}"

    # Timeout (Codex ``tool_timeout_sec`` in seconds -> LO ``timeout`` in ms).
    # Reject non-finite (inf/nan) and non-positive (<= 0) foreign timeouts so
    # foreign configs can neither emit non-JSON Infinity nor disable timeouts.
    timeout_ms: float | None = None
    raw_timeout = raw.get("timeout")
    if (
        isinstance(raw_timeout, (int, float))
        and not isinstance(raw_timeout, bool)
        and math.isfinite(raw_timeout)
        and raw_timeout > 0
    ):
        timeout_ms = float(raw_timeout)
    else:
        raw_sec = raw.get("tool_timeout_sec")
        if (
            isinstance(raw_sec, (int, float))
            and not isinstance(raw_sec, bool)
            and math.isfinite(raw_sec)
            and raw_sec > 0
        ):
            converted = float(raw_sec) * 1000.0
            if math.isfinite(converted):
                timeout_ms = converted

    # Explicit OAuth markers.
    oauth = False
    raw_auth = raw.get("auth")
    if isinstance(raw_auth, Mapping) and str(raw_auth.get("type") or "").lower() == "oauth":
        oauth = True
    raw_oauth = raw.get("oauth")
    if raw_oauth is True or (
        isinstance(raw_oauth, Mapping) and raw_oauth.get("enabled") is not False
    ):
        oauth = True

    return _RawDiscoveredServer(
        harness=harness,
        source_path=source_path,
        name=name,
        transport=transport,
        command=command,
        args=args,
        cwd=server_cwd,
        url=url,
        env=env,
        headers=headers,
        oauth=oauth,
        timeout_ms=timeout_ms,
        enabled=enabled,
    )


def _extract_server_mapping(
    doc: Mapping[str, Any] | None,
    *,
    key_paths: Sequence[tuple[str, ...]],
    allow_top_level_servers: bool = False,
) -> dict[str, Mapping[str, Any]]:
    """Extract ``{name: raw_config}`` trying ``key_paths`` in order."""
    if not isinstance(doc, Mapping):
        return {}
    for path in key_paths:
        node: Any = doc
        for segment in path:
            if not isinstance(node, Mapping):
                node = None
                break
            node = node.get(segment)
        if isinstance(node, Mapping):
            extracted = {
                str(k): v
                for k, v in node.items()
                if isinstance(k, str)
                and isinstance(v, Mapping)
                and any(
                    field in v
                    for field in ("command", "url", "httpUrl", "serverUrl", "type", "transport")
                )
            }
            if extracted:
                return extracted
    if allow_top_level_servers:
        return {
            str(k): v
            for k, v in doc.items()
            if isinstance(k, str)
            and isinstance(v, Mapping)
            and any(
                field in v
                for field in ("command", "url", "httpUrl", "serverUrl", "type", "transport")
            )
        }
    return {}


def _is_contained_path(path: Path, root: Path) -> bool:
    try:
        resolved_root = root.expanduser().resolve()
        resolved_path = path.expanduser().resolve()
    except OSError:
        return False
    return resolved_path == resolved_root or resolved_path.is_relative_to(resolved_root)


def _iter_claude_installed_plugin_dirs(installed_path: Path) -> list[Path]:
    """Extract symlink-contained plugin root directories from Claude Code's registry JSON."""
    plugins_root = installed_path.parent
    doc = _read_json_or_jsonc(installed_path)
    if doc is None:
        return []

    raw_paths: list[str] = []

    def _collect(node: Any) -> None:
        if isinstance(node, Mapping):
            for key in ("installPath", "install_path", "path"):
                val = node.get(key)
                if isinstance(val, str) and val.strip():
                    raw_paths.append(val.strip())
                    return
            for val in node.values():
                _collect(val)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    if "plugins" in doc:
        _collect(doc["plugins"])
    elif "installedPlugins" in doc:
        _collect(doc["installedPlugins"])
    else:
        _collect(doc)

    dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        p = Path(raw).expanduser()
        # Enforce strict containment inside ~/.claude/plugins so symlinks
        # escaping the plugins directory cannot smuggle arbitrary filesystem paths.
        if not _is_contained_path(p, plugins_root):
            continue
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            dirs.append(resolved)
    return dirs


# ---------------------------------------------------------------------------
# Per-Harness Scanners (Strictly Read-Only)
# ---------------------------------------------------------------------------


def _scan_single_harness(
    harness: HarnessId,
    *,
    home: Path,
    cwd: Path | None,
) -> tuple[list[str], list[_RawDiscoveredServer]]:
    """Read-only scan of one harness. Returns ``(paths_found, discovered_servers)``."""
    paths_found: list[str] = []
    servers: list[_RawDiscoveredServer] = []
    ws_str = str(cwd) if cwd is not None else None

    def _record_path(path: Path) -> None:
        s = str(path)
        if s not in paths_found:
            paths_found.append(s)

    def _add_from_mapping(
        path: Path,
        mapping: Mapping[str, Mapping[str, Any]],
        *,
        plugin_root: str | None = None,
    ) -> None:
        for srv_name, raw_cfg in mapping.items():
            entry = _normalize_server_entry(
                harness,
                str(path),
                srv_name,
                raw_cfg,
                plugin_root=plugin_root,
                workspace_folder=ws_str,
            )
            if entry is not None:
                servers.append(entry)

    if harness == "claude-desktop":
        path = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        doc = _read_json_or_jsonc(path)
        if doc is not None:
            _record_path(path)
            _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))

    elif harness == "claude-code":
        claude_json = home / ".claude.json"
        doc = _read_json_or_jsonc(claude_json)
        if doc is not None:
            _record_path(claude_json)
            combined = _extract_server_mapping(doc, key_paths=(("mcpServers",),))
            if cwd is not None and isinstance(doc.get("projects"), Mapping):
                projects = doc["projects"]
                proj_node = projects.get(str(cwd))
                if proj_node is None:
                    try:
                        proj_node = projects.get(str(cwd.resolve()))
                    except OSError:
                        proj_node = None
                if isinstance(proj_node, Mapping):
                    proj_servers = _extract_server_mapping(proj_node, key_paths=(("mcpServers",),))
                    combined.update(proj_servers)
            _add_from_mapping(claude_json, combined)

        if cwd is not None:
            for proj_file in (cwd / ".mcp.json", cwd / ".claude" / ".mcp.json"):
                if not _is_contained_path(proj_file, cwd):
                    continue
                pdoc = _read_json_or_jsonc(proj_file)
                if pdoc is not None:
                    _record_path(proj_file)
                    _add_from_mapping(
                        proj_file,
                        _extract_server_mapping(
                            pdoc,
                            key_paths=(("mcpServers",),),
                            allow_top_level_servers=True,
                        ),
                    )

        installed_plugins = home / ".claude" / "plugins" / "installed_plugins.json"
        if _is_contained_path(installed_plugins, home) and installed_plugins.is_file():
            _record_path(installed_plugins)
            for plugin_dir in _iter_claude_installed_plugin_dirs(installed_plugins):
                plugin_root_str = str(plugin_dir)
                dot_mcp = plugin_dir / ".mcp.json"
                if _is_contained_path(dot_mcp, plugin_dir) and dot_mcp.is_file():
                    pdoc = _read_json_or_jsonc(dot_mcp)
                    if pdoc is not None:
                        _record_path(dot_mcp)
                        _add_from_mapping(
                            dot_mcp,
                            _extract_server_mapping(
                                pdoc,
                                key_paths=(("mcpServers",),),
                                allow_top_level_servers=True,
                            ),
                            plugin_root=plugin_root_str,
                        )
                plugin_manifest = plugin_dir / ".claude-plugin" / "plugin.json"
                if _is_contained_path(plugin_manifest, plugin_dir) and plugin_manifest.is_file():
                    mdoc = _read_json_or_jsonc(plugin_manifest)
                    if mdoc is not None:
                        inline_mcp = mdoc.get("mcpServers")
                        if isinstance(inline_mcp, Mapping):
                            _record_path(plugin_manifest)
                            _add_from_mapping(
                                plugin_manifest,
                                _extract_server_mapping(
                                    {"mcpServers": inline_mcp}, key_paths=(("mcpServers",),)
                                ),
                                plugin_root=plugin_root_str,
                            )

    elif harness == "cursor":
        candidates = [home / ".cursor" / "mcp.json"]
        if cwd is not None and _is_contained_path(cwd / ".cursor" / "mcp.json", cwd):
            candidates.append(cwd / ".cursor" / "mcp.json")
        for path in candidates:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                _record_path(path)
                _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))

    elif harness == "windsurf":
        path = home / ".codeium" / "windsurf" / "mcp_config.json"
        doc = _read_json_or_jsonc(path, allow_jsonc=True)
        if doc is not None:
            _record_path(path)
            _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))

    elif harness == "vscode":
        user_code = home / "Library" / "Application Support" / "Code" / "User"
        vscode_targets: list[tuple[Path, tuple[tuple[str, ...], ...]]] = [
            (user_code / "mcp.json", (("servers",), ("mcp", "servers"), ("mcpServers",))),
            (user_code / "settings.json", (("mcp", "servers"),)),
        ]
        if cwd is not None and _is_contained_path(cwd / ".vscode" / "mcp.json", cwd):
            vscode_targets.append(
                (cwd / ".vscode" / "mcp.json", (("servers",), ("mcp", "servers"), ("mcpServers",)))
            )
        for path, key_paths in vscode_targets:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                mapping = _extract_server_mapping(doc, key_paths=key_paths)
                if mapping or path.name == "mcp.json":
                    _record_path(path)
                _add_from_mapping(path, mapping)

    elif harness == "antigravity":
        for path in (
            home / ".gemini" / "antigravity" / "mcp_config.json",
            home / ".gemini" / "config" / "mcp_config.json",
        ):
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                _record_path(path)
                _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))
        plugins_dir = home / ".gemini" / "config" / "plugins"
        if plugins_dir.is_dir():
            try:
                children = sorted(plugins_dir.iterdir(), key=lambda p: p.name.casefold())
            except OSError:
                children = []
            for child in children:
                if not child.is_dir() or child.name.startswith("."):
                    continue
                if not _is_contained_path(child, plugins_dir):
                    continue
                cfg_path = child / "mcp_config.json"
                if not _is_contained_path(cfg_path, child) or not cfg_path.is_file():
                    continue
                doc = _read_json_or_jsonc(cfg_path, allow_jsonc=True)
                if doc is not None:
                    _record_path(cfg_path)
                    _add_from_mapping(
                        cfg_path,
                        _extract_server_mapping(
                            doc, key_paths=(("mcpServers",),), allow_top_level_servers=True
                        ),
                        plugin_root=str(child.resolve()),
                    )

    elif harness == "codex":
        codex_paths = [home / ".codex" / "config.toml"]
        if cwd is not None and _is_contained_path(cwd / ".codex" / "config.toml", cwd):
            codex_paths.append(cwd / ".codex" / "config.toml")
        for path in codex_paths:
            doc = _read_toml_file(path)
            if doc is not None:
                _record_path(path)
                _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcp_servers",),)))

    elif harness == "gemini-cli":
        gemini_paths = [home / ".gemini" / "settings.json"]
        if cwd is not None and _is_contained_path(cwd / ".gemini" / "settings.json", cwd):
            gemini_paths.append(cwd / ".gemini" / "settings.json")
        for path in gemini_paths:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                mapping = _extract_server_mapping(doc, key_paths=(("mcpServers",),))
                if mapping:
                    _record_path(path)
                    _add_from_mapping(path, mapping)

    elif harness == "opencode":
        opencode_paths = [
            home / ".config" / "opencode" / "opencode.json",
            home / ".config" / "opencode" / "opencode.jsonc",
        ]
        if cwd is not None:
            for candidate in (cwd / "opencode.json", cwd / "opencode.jsonc"):
                if _is_contained_path(candidate, cwd):
                    opencode_paths.append(candidate)
        for path in opencode_paths:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                mapping = _extract_server_mapping(doc, key_paths=(("mcp", "servers"), ("mcp",)))
                if mapping:
                    _record_path(path)
                    _add_from_mapping(path, mapping)

    elif harness == "cline":
        cline_paths = [
            home
            / "Library"
            / "Application Support"
            / "Code"
            / "User"
            / "globalStorage"
            / "saoudrizwan.claude-dev"
            / "settings"
            / "cline_mcp_settings.json",
            home / ".cline" / "data" / "settings" / "cline_mcp_settings.json",
        ]
        for path in cline_paths:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                _record_path(path)
                _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))

    elif harness == "roo-code":
        roo_paths = [
            home
            / "Library"
            / "Application Support"
            / "Code"
            / "User"
            / "globalStorage"
            / "rooveterinaryinc.roo-cline"
            / "settings"
            / "mcp_settings.json",
        ]
        if cwd is not None and _is_contained_path(cwd / ".roo" / "mcp.json", cwd):
            roo_paths.append(cwd / ".roo" / "mcp.json")
        for path in roo_paths:
            doc = _read_json_or_jsonc(path, allow_jsonc=True)
            if doc is not None:
                _record_path(path)
                _add_from_mapping(path, _extract_server_mapping(doc, key_paths=(("mcpServers",),)))

    return paths_found, servers


# ---------------------------------------------------------------------------
# Owned Local Operator Server Inspection
# ---------------------------------------------------------------------------


def _load_owned_lo_servers(
    *,
    cwd: Path | None,
    config_root: Path | None,
) -> dict[str, dict[str, Any]]:
    """Read ONLY Local Operator-owned ``mcp.json`` entries (never foreign passive imports)."""
    owned: dict[str, dict[str, Any]] = {}
    paths: list[Path] = [_scope_path(cwd, "global", config_root=config_root)]
    if cwd is not None:
        proj = _scope_path(cwd, "project", config_root=config_root)
        try:
            if proj.expanduser().resolve() != paths[0].expanduser().resolve():
                paths.insert(0, proj)
        except OSError:
            pass

    for path in paths:
        doc = _read_json(path)
        if not isinstance(doc, Mapping):
            continue
        raw_servers = doc.get("mcpServers")
        if not isinstance(raw_servers, Mapping):
            continue
        for name, raw_cfg in raw_servers.items():
            if isinstance(name, str) and isinstance(raw_cfg, Mapping) and name not in owned:
                owned[name] = dict(raw_cfg)
    return owned


def _owned_entry_matches(raw_owned: Mapping[str, Any], cand: _RawDiscoveredServer) -> bool:
    """True when an owned LO ``mcp.json`` entry points to the same underlying server."""
    cfg = _coerce_server_config(dict(raw_owned))
    if cfg is None:
        return False
    if cfg.type != cand.transport:
        return False
    if cand.transport == "stdio":
        return (
            getattr(cfg, "command", None) == cand.command
            and list(getattr(cfg, "args", [])) == cand.args
        )
    return getattr(cfg, "url", None) == cand.url


def _server_needs_oauth(
    cand: _RawDiscoveredServer,
    *,
    catalog_id: str | None,
    secrets: Sequence[MigrationSecretHint],
) -> bool:
    """True when a remote HTTP/SSE server is ready for OAuth 2.1 sign-in."""
    if cand.transport not in ("http", "sse"):
        return False
    if cand.oauth:
        return True
    if catalog_id is not None:
        plugin = get_curated_plugin(catalog_id)
        if plugin is not None:
            if plugin.auth_mode == "mcp_oauth" or (plugin.mcp is not None and plugin.mcp.oauth):
                return True
            if plugin.auth_mode in ("keyless", "provider_setup"):
                # Keep explicit imported OAuth above, but do not promise
                # generic sign-in for an app that needs registered credentials.
                return False
    has_header_auth = any(h.location in ("header", "input") for h in secrets) or any(
        k.lower() not in _BENIGN_HEADER_NAMES for k in cand.headers
    )
    return not has_header_auth


# ---------------------------------------------------------------------------
# Public Scan API
# ---------------------------------------------------------------------------


def _collect_grouped_candidates(
    *,
    harnesses: Sequence[str] | None = None,
    home_dir: Path | None = None,
    cwd: Path | None = None,
    config_root: Path | None = None,
) -> tuple[list[HarnessScanSummary], list[_GroupedCandidate]]:
    home = home_dir.expanduser() if home_dir is not None else Path.home()
    resolved_cwd = cwd.expanduser() if cwd is not None else None
    owned = _load_owned_lo_servers(cwd=resolved_cwd, config_root=config_root)

    active_harnesses: list[HarnessId]
    if harnesses is not None:
        requested = {h.strip().lower() for h in harnesses if isinstance(h, str)}
        active_harnesses = [h for h in SUPPORTED_HARNESSES if h in requested]
    else:
        active_harnesses = list(SUPPORTED_HARNESSES)

    summaries: list[HarnessScanSummary] = []
    # Deduplicate identical normalized server configs across harnesses by fingerprint.
    by_fingerprint: dict[str, tuple[_RawDiscoveredServer, list[str], list[str]]] = {}
    ordered_fps: list[str] = []

    for harness in active_harnesses:
        paths_found, raw_servers = _scan_single_harness(harness, home=home, cwd=resolved_cwd)
        summaries.append(
            HarnessScanSummary(
                harness=harness,
                label=HARNESS_LABELS[harness],
                detected=bool(paths_found),
                paths_found=paths_found,
                server_count=len(raw_servers),
            )
        )
        for srv in raw_servers:
            fp = srv.fingerprint()
            if fp not in by_fingerprint:
                by_fingerprint[fp] = (srv, [srv.harness], [srv.source_path])
                ordered_fps.append(fp)
            else:
                primary, src_list, path_list = by_fingerprint[fp]
                if srv.harness not in src_list:
                    src_list.append(srv.harness)
                if srv.source_path not in path_list:
                    path_list.append(srv.source_path)
                # Keep enabled=True if at least one harness has it enabled.
                if srv.enabled and not primary.enabled:
                    primary.enabled = True

    grouped: list[_GroupedCandidate] = []
    used_ids: set[str] = set()

    for fp in ordered_fps:
        primary, src_list, path_list = by_fingerprint[fp]
        cand_id = primary.name
        if cand_id in used_ids:
            alt = f"{primary.name}:{src_list[0]}"
            if alt not in used_ids:
                cand_id = alt
            else:
                idx = 2
                while f"{alt}:{idx}" in used_ids:
                    idx += 1
                cand_id = f"{alt}:{idx}"
        used_ids.add(cand_id)

        catalog_match = match_server_to_catalog(
            name=primary.name,
            url=primary.url,
            command=primary.command,
            args=primary.args,
        )
        catalog_id = catalog_match.id if catalog_match is not None else None
        secret_hints = _extract_secret_hints(
            primary.name,
            primary.env,
            primary.headers,
            command=primary.command,
            args=primary.args,
            url=primary.url,
        )
        already_owned = primary.name in owned
        conflict = already_owned and not _owned_entry_matches(owned[primary.name], primary)
        needs_oauth = _server_needs_oauth(
            primary,
            catalog_id=catalog_id,
            secrets=secret_hints,
        )

        public = MigrationCandidate(
            id=cand_id,
            name=primary.name,
            transport=primary.transport,
            command=primary.command,
            args=_sanitize_args_for_display(primary.args),
            url=_sanitize_url_for_display(primary.url),
            env_keys=sorted(primary.env.keys()),
            header_keys=sorted(primary.headers.keys()),
            secrets=secret_hints,
            sources=list(src_list),
            source_paths=list(path_list),
            enabled=primary.enabled,
            already_owned=already_owned,
            conflict=conflict,
            needs_oauth=needs_oauth,
            catalog_id=catalog_id,
            catalog_name=catalog_match.name if catalog_match is not None else None,
            catalog_category=catalog_match.category if catalog_match is not None else None,
            catalog_icon=catalog_match.icon if catalog_match is not None else None,
        )
        grouped.append(
            _GroupedCandidate(
                candidate_id=cand_id,
                primary=primary,
                sources=list(src_list),
                source_paths=list(path_list),
                public=public,
            )
        )

    return summaries, grouped


def scan_harness_integrations(
    *,
    harnesses: Sequence[str] | None = None,
    home_dir: Path | None = None,
    cwd: Path | None = None,
    config_root: Path | None = None,
) -> MigrationScanResult:
    """Scan all 11 macOS AI harnesses read-only without returning any secret values."""
    summaries, grouped = _collect_grouped_candidates(
        harnesses=harnesses,
        home_dir=home_dir,
        cwd=cwd,
        config_root=config_root,
    )
    detected_harnesses = [s.harness for s in summaries if s.detected]
    candidates = [g.public for g in grouped]
    return MigrationScanResult(
        harnesses=summaries,
        candidates=candidates,
        detected_harnesses=detected_harnesses,
        total_detected=len(candidates),
    )


# ---------------------------------------------------------------------------
# Secret-Safe Apply & Rollback
# ---------------------------------------------------------------------------


def _list_existing_secret_keys(config_root: Path | None) -> set[str]:
    """Best-effort list of key names already in ``secrets/store.db`` (zero values read)."""
    try:
        from local_operator.secrets import access
        from local_operator.secrets.keys import store_path

        base = config_root if config_root is not None else config_dir()
        if not store_path(base).exists():
            return set()
        store = access.open_store(base)
        return {rec.name for rec in store.list()}
    except Exception:  # noqa: BLE001 — collision probe never blocks migration
        return set()


def _build_default_secrets_writer(
    config_root: Path | None,
) -> tuple[Callable[[str, str], None], Callable[[str], None]]:
    """Return ``(write_fn, delete_fn)`` backed by Local Operator's encrypted SecretStore."""
    base = config_root if config_root is not None else config_dir()

    def _write(key: str, value: str) -> None:
        from local_operator.secrets import access

        store = access.open_store(base, create=True)
        store.initialize()
        # Use set() only (never update()) so migration can never clobber a
        # pre-existing secret even under a concurrent write race (B4).
        store.set(
            key,
            value.encode("utf-8"),
            description="Sealed during MCP harness migration",
            session_id=MIGRATION_AUDIT_SESSION_ID,
        )

    def _delete(key: str) -> None:
        from local_operator.secrets import access

        try:
            store = access.open_store(base)
            store.delete(key, session_id=MIGRATION_AUDIT_SESSION_ID)
        except Exception:  # noqa: BLE001 — best-effort rollback cleanup
            pass

    return _write, _delete


def _prepare_sanitized_fields(
    server_name: str,
    raw_env: Mapping[str, str],
    raw_headers: Mapping[str, str],
    *,
    used_keys: set[str],
    existing_store_keys: set[str],
    seal_secrets: bool,
) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str]]]:
    """Replace inline literal secrets with ``${SERVER_KEY}`` refs and collect seal list."""
    sanitized_env: dict[str, str] = {}
    sanitized_headers: dict[str, str] = {}
    pending_secrets: list[tuple[str, str]] = []

    location_pairs: tuple[
        tuple[Literal["env", "header"], Mapping[str, str], dict[str, str]], ...
    ] = (
        ("env", raw_env, sanitized_env),
        ("header", raw_headers, sanitized_headers),
    )
    for location, source_map, target_map in location_pairs:
        for raw_key, raw_val in source_map.items():
            key = str(raw_key)
            val = str(raw_val)

            # 1. VS Code ${input:...} placeholders -> ${SERVER_INPUT} ref (nothing to seal).
            if _VSCODE_INPUT_REF_RE.search(val):

                def _replace_input(match: re.Match[str], _k: str = key) -> str:
                    inp_id = match.group(1)
                    ref_key = _allocate_secret_key(
                        server_name, inp_id or _k, used_keys, existing_store_keys
                    )
                    return f"${{{ref_key}}}"

                target_map[key] = _VSCODE_INPUT_REF_RE.sub(_replace_input, val)
                continue

            # 2. Existing ${VAR} references: preserve pure refs verbatim; seal
            # any inline literal secret residual in mixed values like
            # "Bearer ${PREFIX}:sk-secret" (m4).
            if _ENV_VAR_REF_RE.search(val):
                if _has_only_safe_secret_refs(val, location=location):
                    target_map[key] = val
                    continue
                pieces: list[str] = []
                cursor = 0
                for match in _ENV_VAR_REF_RE.finditer(val):
                    seg = val[cursor : match.start()]
                    if seg:
                        if (
                            location == "header"
                            and cursor == 0
                            and _AUTH_SCHEME_ONLY_RE.fullmatch(seg.strip())
                        ) or not any(ch.isalnum() for ch in seg):
                            pieces.append(seg)
                        else:
                            lead_punct_len = 0
                            while lead_punct_len < len(seg) and not seg[lead_punct_len].isalnum():
                                lead_punct_len += 1
                            prefix_punct = seg[:lead_punct_len]
                            literal_secret = seg[lead_punct_len:]
                            ref_key = _allocate_secret_key(
                                server_name, key, used_keys, existing_store_keys
                            )
                            if seal_secrets:
                                pending_secrets.append((ref_key, literal_secret))
                            pieces.append(f"{prefix_punct}${{{ref_key}}}")
                    pieces.append(match.group(0))
                    cursor = match.end()
                tail = val[cursor:]
                if tail:
                    if not any(ch.isalnum() for ch in tail):
                        pieces.append(tail)
                    else:
                        lead_punct_len = 0
                        while lead_punct_len < len(tail) and not tail[lead_punct_len].isalnum():
                            lead_punct_len += 1
                        prefix_punct = tail[:lead_punct_len]
                        literal_secret = tail[lead_punct_len:]
                        ref_key = _allocate_secret_key(
                            server_name, key, used_keys, existing_store_keys
                        )
                        if seal_secrets:
                            pending_secrets.append((ref_key, literal_secret))
                        pieces.append(f"{prefix_punct}${{{ref_key}}}")
                target_map[key] = "".join(pieces)
                continue

            # 3. Empty or clearly benign non-secret literals -> keep verbatim.
            if not val.strip():
                target_map[key] = val
                continue
            if location == "env" and _is_benign_env_literal(key, val):
                target_map[key] = val
                continue
            if location == "header" and _is_benign_header_literal(key, val):
                target_map[key] = val
                continue

            # 4. Inline literal secret -> allocate collision-safe ref and schedule sealing.
            if not seal_secrets:
                ref_key = _allocate_secret_key(server_name, key, used_keys, existing_store_keys)
                target_map[key] = f"${{{ref_key}}}"
                continue

            ref_key = _allocate_secret_key(server_name, key, used_keys, existing_store_keys)
            if location == "header":
                scheme_match = _AUTH_SCHEME_RE.match(val.strip())
                if scheme_match:
                    scheme = scheme_match.group(1)
                    token = scheme_match.group(2).strip()
                    pending_secrets.append((ref_key, token))
                    target_map[key] = f"{scheme} ${{{ref_key}}}"
                    continue
            pending_secrets.append((ref_key, val))
            target_map[key] = f"${{{ref_key}}}"

    return sanitized_env, sanitized_headers, pending_secrets


def _choose_renamed_server(base_name: str, taken: set[str]) -> str:
    idx = 2
    while True:
        suffix = f"-{idx}"
        candidate = f"{base_name[: 100 - len(suffix)]}{suffix}"
        if candidate not in taken and SERVER_NAME_RE.fullmatch(candidate):
            return candidate
        idx += 1


def _validate_remote_url_for_write(url: str) -> str | None:
    """Return an error reason if ``url`` is unsafe for ``mcp.json``, else ``None``."""
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return "invalid remote URL (contains whitespace)"
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError:
        return "invalid remote URL"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "remote URL must use http:// or https://"
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return "remote URL must not embed credentials"
    sensitive_query = _find_sensitive_url_query_params(cleaned)
    if sensitive_query:
        keys_str = ", ".join(sensitive_query[:4])
        return (
            f"refused: unsealable inline secret in URL query parameter ({keys_str}); "
            "move credentials to headers before migrating"
        )
    return None


def apply_harness_migration(
    *,
    selected_ids: Sequence[str] | None = None,
    harnesses: Sequence[str] | None = None,
    scope: Literal["global", "project"] = "global",
    conflict_policy: Literal["skip", "rename", "overwrite"] = "skip",
    include_disabled: bool = False,
    home_dir: Path | None = None,
    cwd: Path | None = None,
    config_root: Path | None = None,
    secrets_writer: Callable[[str, str], None] | None = None,
    seal_secrets: bool = True,
) -> MigrationApplyResult:
    """Adopt foreign harness MCP servers into Local Operator's ``mcp.json`` safely.

    Re-reads foreign configs directly on the backend (never accepts secret values
    from the caller), seals inline literal secrets into ``secrets/store.db``
    under collision-safe ``${SERVER_KEY}`` refs, writes entries via
    :func:`~local_operator.mcp.config.add_server`, rolls back on sealing errors,
    and records catalog provenance in :class:`~local_operator.plugins.store.PluginStore`.
    """
    resolved_cwd = cwd.expanduser() if cwd is not None else None
    target_path = _scope_path(resolved_cwd, scope, config_root=config_root)

    _summaries, grouped = _collect_grouped_candidates(
        harnesses=harnesses,
        home_dir=home_dir,
        cwd=resolved_cwd,
        config_root=config_root,
    )

    if selected_ids is not None:
        by_id = {g.candidate_id: g for g in grouped}
        by_name: dict[str, list[_GroupedCandidate]] = {}
        for g in grouped:
            by_name.setdefault(g.primary.name, []).append(g)
        chosen: list[_GroupedCandidate] = []
        seen_cids: set[str] = set()
        for raw_sel in selected_ids:
            if not isinstance(raw_sel, str):
                continue
            sel = raw_sel.strip()
            if not sel:
                continue
            picked: _GroupedCandidate | None = None
            if sel in by_id:
                picked = by_id[sel]
            elif sel in by_name and len(by_name[sel]) == 1:
                picked = by_name[sel][0]
            if picked is not None and picked.candidate_id not in seen_cids:
                seen_cids.add(picked.candidate_id)
                chosen.append(picked)
    else:
        chosen = list(grouped)

    if secrets_writer is None:
        writer_fn, delete_fn = _build_default_secrets_writer(config_root)
    else:
        writer_fn = secrets_writer
        delete_fn = None

    existing_store_keys = _list_existing_secret_keys(config_root)
    used_secret_keys: set[str] = set()

    result = MigrationApplyResult(scope=scope, config_path=str(target_path))
    plugin_store = PluginStore(config_root=config_root)

    for group in chosen:
        srv = group.primary
        pub = group.public

        if not srv.enabled and not include_disabled and selected_ids is None:
            result.skipped.append(srv.name)
            continue

        if srv.transport in ("http", "sse"):
            if not srv.url:
                result.errors[group.candidate_id] = "missing remote URL"
                continue
            url_err = _validate_remote_url_for_write(srv.url)
            if url_err is not None:
                result.errors[group.candidate_id] = url_err
                continue

        effective_args = list(srv.args)
        effective_env = dict(srv.env)
        if srv.transport == "stdio" and srv.args:
            rewritten_args, lifted_env, unsealable_args = _inspect_and_lift_args(
                srv.command, srv.args, effective_env
            )
            if unsealable_args:
                flags_str = ", ".join(unsealable_args[:4])
                result.errors[group.candidate_id] = (
                    f"refused: unsealable inline secret in CLI args ({flags_str}); "
                    "move credentials into env/headers before migrating"
                )
                continue
            effective_args = rewritten_args
            if lifted_env:
                effective_env.update(lifted_env)

        # Catalog matching is discovery, not part of the profile mutation.
        catalog_plugin = get_curated_plugin(pub.catalog_id) if pub.catalog_id else None
        write_oauth = bool(
            srv.transport in ("http", "sse")
            and (
                srv.oauth
                or (
                    catalog_plugin is not None
                    and (
                        catalog_plugin.auth_mode == "mcp_oauth"
                        or (catalog_plugin.mcp is not None and catalog_plugin.mcp.oauth)
                    )
                )
            )
        )

        try:
            with mcp_scope_savepoint(resolved_cwd, scope, config_root=config_root) as savepoint:
                # The conflict decision, scope write and provenance all use the
                # same committed profile state as installs and direct MCP writers.
                existing_doc = _read_json(target_path) or {}
                raw_existing_servers = existing_doc.get("mcpServers")
                existing_names = (
                    set(raw_existing_servers) if isinstance(raw_existing_servers, dict) else set()
                )

                target_name = srv.name
                replacing_existing = False
                if target_name in existing_names:
                    if conflict_policy == "skip":
                        result.skipped.append(srv.name)
                        continue
                    if conflict_policy == "rename":
                        target_name = _choose_renamed_server(srv.name, existing_names)
                    elif conflict_policy == "overwrite":
                        replacing_existing = True

                # ALWAYS avoid colliding with pre-existing keys in store.db — even under
                # conflict_policy="overwrite" — so migration never clobbers unrelated
                # secrets and rollback by deleting newly created keys remains 100% atomic (B4).
                store_keys_for_alloc = set(existing_store_keys)
                server_used_keys = set(used_secret_keys)
                sanitized_env, sanitized_headers, pending_secrets = _prepare_sanitized_fields(
                    target_name,
                    effective_env,
                    srv.headers,
                    used_keys=server_used_keys,
                    existing_store_keys=store_keys_for_alloc,
                    seal_secrets=seal_secrets,
                )

                if replacing_existing:
                    remove_server(
                        target_name,
                        scope=scope,
                        cwd=resolved_cwd,
                        config_root=config_root,
                        savepoint=savepoint,
                    )
                if srv.transport == "stdio":
                    add_server(
                        target_name,
                        command=srv.command,
                        args=effective_args or None,
                        env=sanitized_env or None,
                        scope=scope,
                        cwd=resolved_cwd,
                        config_root=config_root,
                        savepoint=savepoint,
                    )
                else:
                    add_server(
                        target_name,
                        url=srv.url,
                        headers=sanitized_headers or None,
                        oauth=write_oauth,
                        transport=srv.transport,
                        scope=scope,
                        cwd=resolved_cwd,
                        config_root=config_root,
                        savepoint=savepoint,
                    )
                # Preserve optional migrated fields not accepted by add_server()
                # (e.g., Codex ``tool_timeout_sec`` -> ``timeout`` ms and stdio ``cwd``).
                if srv.timeout_ms is not None or (srv.transport == "stdio" and srv.cwd):
                    updated_doc = _read_json(target_path) or {}
                    srv_map = updated_doc.get("mcpServers")
                    if isinstance(srv_map, dict) and isinstance(srv_map.get(target_name), dict):
                        if srv.timeout_ms is not None:
                            srv_map[target_name]["timeout"] = srv.timeout_ms
                        if srv.transport == "stdio" and srv.cwd:
                            srv_map[target_name]["cwd"] = srv.cwd
                        write_scope_document(target_path, updated_doc, savepoint=savepoint)

                # Only synchronous local secret-store writes run here, AFTER the MCP
                # config validates. On failure restore this scope before another writer
                # can commit on top of it, and only delete keys this import created.
                sealed_this_server: list[str] = []
                created_new_keys: list[str] = []
                for secret_key, raw_secret in pending_secrets:
                    existed_in_store = secret_key in existing_store_keys
                    try:
                        writer_fn(secret_key, raw_secret)
                        sealed_this_server.append(secret_key)
                        if not existed_in_store:
                            created_new_keys.append(secret_key)
                            existing_store_keys.add(secret_key)
                    except Exception as exc:  # noqa: BLE001
                        # Secret-store exceptions can quote values, so only log their type.
                        logger.debug(
                            "Failed sealing secret key %s during migration for server %s (%s)",
                            secret_key,
                            target_name,
                            type(exc).__name__,
                        )
                        if delete_fn is not None:
                            for created_key in created_new_keys:
                                delete_fn(created_key)
                                existing_store_keys.discard(created_key)
                        raise MCPConfigWriteError(
                            [f"failed to seal secret key {secret_key!r} ({type(exc).__name__})"],
                            "seal_failed",
                        ) from None

                used_secret_keys.update(server_used_keys)

                # Provenance is advisory for imports, unlike managed installs.
                if pub.catalog_id is not None:
                    try:
                        plugin_store.record_mcp_provenance(
                            target_name,
                            McpServerProvenance(
                                plugin_id=pub.catalog_id,
                                marketplace_id="local-operator-curated",
                                scope=scope,
                            ),
                        )
                    except Exception:  # noqa: BLE001
                        logger.debug("Failed recording migration provenance for %s", target_name)
        except MCPConfigWriteError as exc:
            if exc.code == "seal_failed":
                result.errors[group.candidate_id] = str(exc)
            elif exc.code == "rollback_failed":
                logger.error("%s", exc)
                result.errors[group.candidate_id] = "config rollback failed (rollback_failed)"
            else:
                result.errors[group.candidate_id] = f"config write failed ({exc.code})"
            continue

        if target_name not in result.imported:
            result.imported.append(target_name)
        if target_name != srv.name:
            result.renamed[srv.name] = target_name
        result.secrets_sealed_keys.extend(sealed_this_server)

        if pub.needs_oauth and srv.transport in ("http", "sse") and srv.url:
            if target_name not in result.needs_oauth:
                result.needs_oauth.append(target_name)
            oauth_item = MigrationOAuthItem(
                server_name=target_name,
                transport=srv.transport,
                url=_sanitize_url_for_display(srv.url) or srv.url,
                catalog_id=pub.catalog_id,
                catalog_name=pub.catalog_name,
            )
            result.oauth_checklist = [
                item for item in result.oauth_checklist if item.server_name != target_name
            ]
            result.oauth_checklist.append(oauth_item)

    result.secrets_sealed_keys = sorted(set(result.secrets_sealed_keys))
    return result


__all__ = [
    "HARNESS_LABELS",
    "HarnessId",
    "HarnessScanSummary",
    "MIGRATION_AUDIT_SESSION_ID",
    "MigrationApplyResult",
    "MigrationCandidate",
    "MigrationOAuthItem",
    "MigrationScanResult",
    "MigrationSecretHint",
    "SUPPORTED_HARNESSES",
    "apply_harness_migration",
    "scan_harness_integrations",
    "strip_jsonc",
]
