"""Dual-track Plugin Generative UI schema, safe evaluator, and TUI Markdown lowering.

Supports two complementary tracks for rendering rich plugin tool results across
Desktop UI, TUI, and Mobile without executing untrusted plugin code on Track A:

1. **Track A -- Declarative Native Views (``lo.ui/v1``):**
   Declared in a plugin manifest via ``ui_views: list[PluginUiViewSpec]`` or
   returned inline via ``CallToolResult._meta["local_operator/ui"]``. Views bind
   tool output fields through a strictly bounded, data-only expression engine
   supporting ONLY ``$path`` (bounded JSONPath subset, max depth 16, blocks
   ``__dunder__``), ``$fmt`` (explicit ``{name}`` substitution via regex, never
   ``str.format`` attribute/index traversal), and ``$map`` (value lookup table
   with default).

2. **Track B -- Sandboxed MCP Apps (``ui://``):**
   Interoperates with SEP-1865 ``io.modelcontextprotocol/ui`` and ChatGPT Apps
   SDK ``ui://`` resources, carrying a host-verified :class:`McpAppDescriptor`
   alongside or instead of declarative sections.

Security invariants:
- Host attribution (``plugin_id``, ``plugin_name``, ``server_name``,
  ``tool_name``, ``verified``) is ALWAYS stamped by the host caller and cannot
  be forged by plugin manifests or tool output.
- ``evidence_list`` links allow ONLY ``https://`` URLs without whitespace or
  embedded userinfo; all other schemes (``javascript:``, ``data:``, ``file:``,
  ``http://``, etc.) are stripped.
- Resolved payloads are strictly capped at ``MAX_PLUGIN_UI_BYTES`` (256 KiB).
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Annotated, Any, Literal, Union
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PLUGIN_UI_SCHEMA_VERSION: Literal[1] = 1
MAX_PLUGIN_UI_BYTES = 262_144  # 256 KiB serialized JSON cap
MIN_PLUGIN_UI_HEIGHT_PX = 120
MAX_PLUGIN_UI_HEIGHT_PX = 800
DEFAULT_PLUGIN_UI_HEIGHT_PX = 560
MAX_EXPR_DEPTH = 16
MAX_FMT_OUTPUT_CHARS = 8_192
MAX_EVAL_TOTAL_CHARS = 65_536
MAX_EVAL_NODES = 2_048
MAX_TABLE_ROWS = 32
MAX_SECTIONS = 32
MAX_LIST_ITEMS = 64

UiSurface = Literal["inline", "canvas", "settings"]
UiMode = Literal["declarative", "mcp_app", "dual"]
UiTone = Literal["neutral", "info", "success", "warn", "danger", "accent"]
UiComparisonStatus = Literal["match", "diff", "missing", "info"]
UiChartType = Literal["bar", "line", "pie", "series", "heatmap"]
UiFormFieldKind = Literal["text", "number", "toggle", "select", "multi_select", "secret_ref"]
UiActionTone = Literal["primary", "secondary", "danger"]
UiVerification = Literal["builtin", "official", "community", "local"]

_VIEW_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_FIELD_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_ACTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_BARE_MCP_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UI_URI_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FMT_PLACEHOLDER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PATH_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_UI_URI_FORBIDDEN_CHARS = frozenset("@\\'\"`<>;")

_ALLOWED_EXPR_OPERATORS = frozenset({"$path", "$fmt", "$map"})
_ALLOWED_TONES: frozenset[str] = frozenset(
    {"neutral", "info", "success", "warn", "danger", "accent"}
)
_TONE_ALIASES: dict[str, UiTone] = {
    "neutral": "neutral",
    "default": "neutral",
    "muted": "neutral",
    "info": "info",
    "success": "success",
    "ok": "success",
    "pass": "success",
    "warn": "warn",
    "warning": "warn",
    "danger": "danger",
    "error": "danger",
    "critical": "danger",
    "high": "danger",
    "accent": "accent",
}
_COMPARISON_STATUSES: frozenset[str] = frozenset({"match", "diff", "missing", "info"})
_FORBIDDEN_PATH_SEGMENTS = frozenset(
    {
        "__proto__",
        "__class__",
        "__dict__",
        "__globals__",
        "__builtins__",
        "__subclasses__",
        "__mro__",
        "__bases__",
        "__init__",
        "__code__",
        "__closure__",
        "__import__",
    }
)


class UiExpressionError(ValueError):
    """Raised when a declarative UI expression violates syntax or safety bounds."""


class PluginUiBudgetError(ValueError):
    """Raised when a resolved plugin UI payload exceeds :data:`MAX_PLUGIN_UI_BYTES`."""


def _has_control_or_whitespace(text: str) -> bool:
    """True when ``text`` contains any whitespace or Unicode C0/C1 control char."""
    return any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in text)


def validate_bare_mcp_tool_name(value: str) -> str:
    """Validate that ``value`` is a bare MCP tool name belonging to a single server.

    Rejects cross-server/mangled prefixes (``mcp__``), path/URI delimiters
    (``/``, ``:``, ``..``), backticks, whitespace, and control characters.
    """
    if not isinstance(value, str):
        raise ValueError("MCP tool name must be a string")
    if _has_control_or_whitespace(value):
        raise ValueError("MCP tool name must not contain whitespace or control characters")
    cleaned = value.strip()
    if (
        not cleaned
        or not _BARE_MCP_TOOL_NAME_RE.fullmatch(cleaned)
        or cleaned.lower().startswith("mcp__")
        or ".." in cleaned
    ):
        raise ValueError(f"invalid bare MCP tool name {value!r}")
    return cleaned


def validate_ui_resource_uri(raw: object) -> str | None:
    """Validate a ``ui://`` MCP App resource URI; return canonical URI or ``None``.

    Rejects whitespace, C0/C1 Unicode control characters, userinfo (``@``),
    backslashes, quotes, backticks, angle brackets, semicolons, and ``..`` path
    traversal segments (raw or percent-encoded).
    """
    if not isinstance(raw, str):
        return None
    if not raw or len(raw) > 2048:
        return None
    if _has_control_or_whitespace(raw):
        return None
    if any(ch in _UI_URI_FORBIDDEN_CHARS for ch in raw):
        return None
    if not raw.startswith("ui://") or raw.count("://") != 1:
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None
    if parsed.scheme != "ui" or parsed.username is not None or parsed.password is not None:
        return None
    host = parsed.netloc
    if not host or not _UI_URI_HOST_RE.fullmatch(host) or ".." in host:
        return None
    if parsed.path:
        for seg in parsed.path.split("/"):
            decoded = unquote(seg)
            if seg == ".." or decoded == ".." or "/" in decoded or "\\" in decoded:
                return None
    return raw


def sanitize_evidence_url(raw: object) -> str | None:
    """Allow ONLY clean ``https://`` URLs without whitespace, controls, or userinfo.

    Drops ``javascript:``, ``data:``, ``file:``, ``http://``, relative paths,
    C0/C1 control characters, embedded whitespace, port 0, malformed IPv6
    literals, and ``user:pass@host`` credentials.
    """
    if not isinstance(raw, str) or not raw:
        return None
    if len(raw) > 2048:
        return None
    if _has_control_or_whitespace(raw):
        return None
    if raw.count("://") != 1:
        return None
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return None
    if port is not None and port == 0:
        return None
    if parsed.scheme.lower() != "https":
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("http", "https") or "://" in parsed.netloc:
        return None
    if ":" in host:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return None
    else:
        labels = host.split(".")
        if any(not _HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
            return None
    # Normalize scheme casing while preserving exact path/query/fragment.
    return f"https://{raw[len(parsed.scheme) + 3:]}"


def _is_forbidden_segment(segment: str) -> bool:
    if not segment:
        return True
    if segment in _FORBIDDEN_PATH_SEGMENTS:
        return True
    if segment.startswith("__") or segment.endswith("__"):
        return True
    return False


def parse_json_path(path: str) -> tuple[str | int, ...]:
    """Parse a bounded JSONPath subset ``$.a.b[0].c`` into path segments.

    Constraints:
    - Must start with ``$``.
    - Supports ``.field``, ``[0]``, ``['field']``, and ``["field"]`` segments.
    - Maximum depth is :data:`MAX_EXPR_DEPTH` (16 segments).
    - Blocks ``__dunder__`` segments (e.g. ``__class__``, ``__globals__``,
      ``__proto__``) and rejects recursive descent (``..``), wildcards (``*``),
      or filter scripts.
    """
    if not isinstance(path, str) or not path.startswith("$"):
        raise UiExpressionError(f"$path must start with '$', got {path!r}")
    if len(path) > 512:
        raise UiExpressionError("$path exceeds maximum length (512 chars)")

    segments: list[str | int] = []
    idx = 1
    length = len(path)

    while idx < length:
        if len(segments) >= MAX_EXPR_DEPTH:
            raise UiExpressionError(
                f"$path exceeds maximum depth of {MAX_EXPR_DEPTH} segments: {path!r}"
            )
        ch = path[idx]
        if ch == ".":
            idx += 1
            if idx >= length or path[idx] == ".":
                raise UiExpressionError(f"invalid '.' segment in $path: {path!r}")
            start = idx
            while idx < length and path[idx] not in ".[":
                idx += 1
            ident = path[start:idx]
            if not ident or not _PATH_IDENT_RE.fullmatch(ident):
                raise UiExpressionError(f"invalid field name {ident!r} in $path: {path!r}")
            if _is_forbidden_segment(ident):
                raise UiExpressionError(f"forbidden segment {ident!r} in $path: {path!r}")
            segments.append(ident)
        elif ch == "[":
            idx += 1
            if idx >= length:
                raise UiExpressionError(f"unterminated '[' in $path: {path!r}")
            quote = path[idx]
            if quote in ("'", '"'):
                idx += 1
                chars: list[str] = []
                closed = False
                while idx < length:
                    c = path[idx]
                    if c == "\\":
                        if idx + 1 >= length:
                            raise UiExpressionError(f"unterminated escape in $path: {path!r}")
                        chars.append(path[idx + 1])
                        idx += 2
                        continue
                    if c == quote:
                        idx += 1
                        closed = True
                        break
                    chars.append(c)
                    idx += 1
                if not closed or idx >= length or path[idx] != "]":
                    raise UiExpressionError(f"unterminated quoted key in $path: {path!r}")
                idx += 1
                key = "".join(chars)
                if _is_forbidden_segment(key):
                    raise UiExpressionError(f"forbidden segment {key!r} in $path: {path!r}")
                segments.append(key)
            else:
                close = path.find("]", idx)
                if close == -1:
                    raise UiExpressionError(f"unterminated '[' in $path: {path!r}")
                raw_index = path[idx:close]
                if not raw_index.isdigit():
                    raise UiExpressionError(
                        f"array index in $path must be a non-negative integer, got {raw_index!r}"
                    )
                index = int(raw_index)
                if index > 10_000:
                    raise UiExpressionError(f"array index {index} exceeds bound in $path")
                segments.append(index)
                idx = close + 1
        else:
            raise UiExpressionError(f"unexpected character {ch!r} at pos {idx} in $path: {path!r}")

    return tuple(segments)


def _tokenize_fmt_template(template: str) -> list[tuple[Literal["lit", "var"], str]]:
    """Tokenize a ``$fmt`` string into literal spans and validated ``{name}`` vars.

    Supports ``{{`` and ``}}`` for literal braces. Rejects Python format-string
    attribute access (``{x.y}``), indexing (``{x[0]}``), conversion flags
    (``{x!r}``), format specs (``{x:s}``), positional indices (``{0}``), and
    ``__dunder__`` names.
    """
    if not isinstance(template, str):
        raise UiExpressionError("$fmt template must be a string")
    if len(template) > 4096:
        raise UiExpressionError("$fmt template exceeds maximum length (4096 chars)")

    tokens: list[tuple[Literal["lit", "var"], str]] = []
    buf: list[str] = []
    idx = 0
    length = len(template)

    while idx < length:
        ch = template[idx]
        if ch == "{":
            if idx + 1 < length and template[idx + 1] == "{":
                buf.append("{")
                idx += 2
                continue
            close = template.find("}", idx + 1)
            if close == -1:
                raise UiExpressionError(f"unclosed '{{' in $fmt template: {template!r}")
            name = template[idx + 1 : close]
            if not _FMT_PLACEHOLDER_RE.fullmatch(name) or _is_forbidden_segment(name):
                raise UiExpressionError(
                    f"forbidden placeholder '{{{name}}}' in $fmt template; "
                    "only simple identifier names are permitted"
                )
            if buf:
                tokens.append(("lit", "".join(buf)))
                buf = []
            tokens.append(("var", name))
            idx = close + 1
        elif ch == "}":
            if idx + 1 < length and template[idx + 1] == "}":
                buf.append("}")
                idx += 2
                continue
            raise UiExpressionError(f"unmatched '}}' in $fmt template: {template!r}")
        else:
            buf.append(ch)
            idx += 1

    if buf:
        tokens.append(("lit", "".join(buf)))
    return tokens


def validate_expr(value: Any, *, depth: int = 0) -> None:
    """Validate that a declarative value uses ONLY safe ``$path``/``$fmt``/``$map``."""
    if depth > MAX_EXPR_DEPTH:
        raise UiExpressionError(f"expression nesting exceeds maximum depth ({MAX_EXPR_DEPTH})")

    if isinstance(value, Mapping):
        dollar_keys = [k for k in value if isinstance(k, str) and k.startswith("$")]
        if dollar_keys:
            unknown = [k for k in dollar_keys if k not in _ALLOWED_EXPR_OPERATORS]
            if unknown:
                raise UiExpressionError(
                    f"unsupported UI expression operator(s): {unknown}; "
                    "only $path, $fmt, and $map are permitted"
                )
            if len(dollar_keys) != 1:
                raise UiExpressionError(
                    f"expression object must specify exactly one operator, got {dollar_keys}"
                )
            op = dollar_keys[0]
            if op == "$path":
                extra = set(value.keys()) - {"$path", "default"}
                if extra:
                    raise UiExpressionError(f"unexpected keys in $path expression: {sorted(extra)}")
                raw_path = value["$path"]
                if not isinstance(raw_path, str):
                    raise UiExpressionError("$path value must be a string")
                parse_json_path(raw_path)
                if "default" in value:
                    validate_expr(value["default"], depth=depth + 1)
                return
            if op == "$fmt":
                extra = set(value.keys()) - {"$fmt", "args", "values"}
                if extra:
                    raise UiExpressionError(f"unexpected keys in $fmt expression: {sorted(extra)}")
                raw_tpl = value["$fmt"]
                if not isinstance(raw_tpl, str):
                    raise UiExpressionError("$fmt value must be a string")
                _tokenize_fmt_template(raw_tpl)
                raw_args = value.get("args", value.get("values"))
                if raw_args is not None:
                    if not isinstance(raw_args, Mapping):
                        raise UiExpressionError("$fmt args must be a mapping")
                    for arg_name, arg_expr in raw_args.items():
                        if not isinstance(arg_name, str) or not _FMT_PLACEHOLDER_RE.fullmatch(
                            arg_name
                        ):
                            raise UiExpressionError(f"invalid $fmt arg name {arg_name!r}")
                        if _is_forbidden_segment(arg_name):
                            raise UiExpressionError(f"forbidden $fmt arg name {arg_name!r}")
                        validate_expr(arg_expr, depth=depth + 1)
                return
            if op == "$map":
                raw_map = value["$map"]
                if isinstance(raw_map, Mapping):
                    extra = set(value.keys()) - {"$map"}
                    if extra:
                        raise UiExpressionError(
                            f"unexpected sibling keys with nested $map: {sorted(extra)}"
                        )
                    map_body: Mapping[str, Any] = raw_map
                elif isinstance(raw_map, str):
                    # Flat form: {"$map": "$.tier", "cases": {...}, "default": ...}
                    map_body = {
                        "path": raw_map,
                        **{k: v for k, v in value.items() if k != "$map"},
                    }
                else:
                    raise UiExpressionError("$map must be a mapping or a $path string")
                allowed_map_keys = {"path", "cases", "table", "values", "default"}
                extra_map = set(map_body.keys()) - allowed_map_keys
                if extra_map:
                    raise UiExpressionError(
                        f"unexpected keys in $map expression: {sorted(extra_map)}"
                    )
                map_path = map_body.get("path")
                if not isinstance(map_path, str):
                    raise UiExpressionError("$map requires a string 'path'")
                parse_json_path(map_path)
                table = map_body.get("cases")
                if table is None:
                    table = map_body.get("table")
                if table is None:
                    table = map_body.get("values")
                if not isinstance(table, Mapping):
                    raise UiExpressionError("$map requires a 'cases'/'table'/'values' mapping")
                for case_val in table.values():
                    validate_expr(case_val, depth=depth + 1)
                if "default" in map_body:
                    validate_expr(map_body["default"], depth=depth + 1)
                return

        for child_key, child_val in value.items():
            if isinstance(child_key, str) and _is_forbidden_segment(child_key):
                raise UiExpressionError(f"forbidden key {child_key!r} in UI spec")
            validate_expr(child_val, depth=depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_expr(item, depth=depth + 1)


def resolve_json_path(payload: Any, path: str) -> tuple[bool, Any]:
    """Resolve ``path`` against ``payload`` using ONLY mapping/sequence indexing.

    Returns ``(found, value)``. Never calls ``getattr`` on Python objects.
    """
    segments = parse_json_path(path)
    current: Any = payload
    for seg in segments:
        if isinstance(seg, int):
            if isinstance(current, (list, tuple)) and 0 <= seg < len(current):
                current = current[seg]
            else:
                return False, None
        else:
            if isinstance(current, Mapping) and seg in current:
                current = current[seg]
            else:
                return False, None
    return True, current


@dataclass
class _EvalBudget:
    """Cumulative evaluation cap preventing exponential ``$fmt`` amplification (DoS)."""

    max_total_chars: int = MAX_EVAL_TOTAL_CHARS
    max_nodes: int = MAX_EVAL_NODES
    max_fmt_chars: int = MAX_FMT_OUTPUT_CHARS
    used_chars: int = 0
    used_nodes: int = 0

    def charge_node(self) -> None:
        self.used_nodes += 1
        if self.used_nodes > self.max_nodes:
            raise PluginUiBudgetError(
                f"UI expression evaluation exceeded node budget ({self.max_nodes})"
            )

    def charge_chars(self, count: int) -> None:
        if count <= 0:
            return
        self.used_chars += count
        if self.used_chars > self.max_total_chars:
            raise PluginUiBudgetError(
                f"UI expression evaluation exceeded char budget ({self.max_total_chars})"
            )


def evaluate_expr(
    expr: Any,
    payload: Any,
    *,
    depth: int = 0,
    _budget: _EvalBudget | None = None,
) -> Any:
    """Evaluate a declarative expression (``$path``, ``$fmt``, ``$map``) safely."""
    if depth > MAX_EXPR_DEPTH:
        raise UiExpressionError(f"expression evaluation exceeded depth {MAX_EXPR_DEPTH}")
    budget = _budget if _budget is not None else _EvalBudget()
    budget.charge_node()

    if isinstance(expr, Mapping):
        dollar_keys = [k for k in expr if isinstance(k, str) and k.startswith("$")]
        if dollar_keys:
            validate_expr(expr, depth=depth)
            op = dollar_keys[0]
            if op == "$path":
                found, resolved = resolve_json_path(payload, expr["$path"])
                if not found or resolved is None:
                    if "default" in expr:
                        return evaluate_expr(
                            expr["default"], payload, depth=depth + 1, _budget=budget
                        )
                    return None
                return resolved

            if op == "$fmt":
                tokens = _tokenize_fmt_template(expr["$fmt"])
                raw_args = expr.get("args", expr.get("values")) or {}
                eval_args = {
                    str(k): evaluate_expr(v, payload, depth=depth + 1, _budget=budget)
                    for k, v in raw_args.items()
                }
                pieces: list[str] = []
                fmt_chars = 0
                for kind, text in tokens:
                    if kind == "lit":
                        chunk = text
                    else:
                        val = eval_args.get(text)
                        chunk = "" if val is None else str(val)
                    fmt_chars += len(chunk)
                    if fmt_chars > budget.max_fmt_chars:
                        raise PluginUiBudgetError(
                            f"$fmt output exceeded single-expression cap ({budget.max_fmt_chars})"
                        )
                    budget.charge_chars(len(chunk))
                    pieces.append(chunk)
                return "".join(pieces)

            if op == "$map":
                raw_map = expr["$map"]
                if isinstance(raw_map, Mapping):
                    map_body: Mapping[str, Any] = raw_map
                else:
                    map_body = {
                        "path": raw_map,
                        **{k: v for k, v in expr.items() if k != "$map"},
                    }
                found, key_val = resolve_json_path(payload, map_body["path"])
                table = map_body.get("cases")
                if table is None:
                    table = map_body.get("table")
                if table is None:
                    table = map_body.get("values")
                assert isinstance(table, Mapping)

                matched = False
                mapped: Any = None
                if found and key_val is not None:
                    # Handle bool explicitly BEFORE int/str checks (True == 1 in Python)
                    # and never probe dict keys with unhashable list/dict payloads.
                    if isinstance(key_val, bool):
                        for tk, tv in table.items():
                            if type(tk) is bool and tk is key_val:
                                matched = True
                                mapped = tv
                                break
                        if not matched:
                            lower_bool = "true" if key_val else "false"
                            if lower_bool in table:
                                matched = True
                                mapped = table[lower_bool]
                    elif isinstance(key_val, (str, int, float)):
                        if key_val in table:
                            for tk, tv in table.items():
                                if type(tk) is not bool and tk == key_val:
                                    matched = True
                                    mapped = tv
                                    break
                        if not matched:
                            as_str = str(key_val)
                            if as_str in table:
                                matched = True
                                mapped = table[as_str]
                if matched:
                    return evaluate_expr(mapped, payload, depth=depth + 1, _budget=budget)
                if "default" in map_body:
                    return evaluate_expr(
                        map_body["default"], payload, depth=depth + 1, _budget=budget
                    )
                return None

        return {
            k: evaluate_expr(v, payload, depth=depth + 1, _budget=budget) for k, v in expr.items()
        }

    if isinstance(expr, list):
        return [evaluate_expr(item, payload, depth=depth + 1, _budget=budget) for item in expr]

    return expr


def _coerce_tone(value: Any, default: UiTone = "neutral") -> UiTone:
    if isinstance(value, str):
        mapped = _TONE_ALIASES.get(value.strip().lower())
        if mapped is not None:
            return mapped
    return default


def _coerce_str(value: Any, default: str = "", *, max_len: int = 2048) -> str:
    if value is None:
        return default
    text = str(value).strip()
    if len(text) > max_len:
        return text[:max_len]
    return text


def _coerce_opt_str(value: Any, *, max_len: int = 2048) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:max_len]


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else default
    if isinstance(value, str):
        try:
            f = float(value.strip())
            return f if math.isfinite(f) else default
        except ValueError:
            return default
    return default


def _coerce_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        try:
            f = float(value.strip())
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Declarative Specification Models (Input)
# ---------------------------------------------------------------------------


class UiPredicate(BaseModel):
    """Data-only predicate gating whether a view matches a tool payload."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    path: str | None = None
    exists: bool | None = None
    equals: Any = Field(default=None, alias="eq")
    not_equals: Any = Field(default=None, alias="neq")
    in_values: list[Any] | None = Field(default=None, alias="in")
    gt: float | None = None
    gte: float | None = None
    lt: float | None = None
    lte: float | None = None
    all: list[UiPredicate] | None = None
    any: list[UiPredicate] | None = None

    @model_validator(mode="after")
    def _validate_predicate(self) -> UiPredicate:
        if self.path is not None:
            parse_json_path(self.path)
        has_leaf = self.path is not None
        has_compound = self.all is not None or self.any is not None
        if not has_leaf and not has_compound:
            raise ValueError("UiPredicate requires 'path', 'all', or 'any'")
        return self

    def evaluate(self, payload: Any, *, depth: int = 0) -> bool:
        if depth > MAX_EXPR_DEPTH:
            return False
        if self.all is not None and not all(
            child.evaluate(payload, depth=depth + 1) for child in self.all
        ):
            return False
        if self.any is not None and not any(
            child.evaluate(payload, depth=depth + 1) for child in self.any
        ):
            return False
        if self.path is None:
            return True

        found, val = resolve_json_path(payload, self.path)
        if self.exists is not None:
            present = found and val is not None
            if present is not self.exists:
                return False
        if "equals" in self.model_fields_set:
            if not found or val != self.equals:
                return False
        if "not_equals" in self.model_fields_set:
            if found and val == self.not_equals:
                return False
        if self.in_values is not None:
            if not found or val not in self.in_values:
                return False
        if any(bound is not None for bound in (self.gt, self.gte, self.lt, self.lte)):
            num = _coerce_opt_float(val) if found else None
            if num is None:
                return False
            if self.gt is not None and not (num > self.gt):
                return False
            if self.gte is not None and not (num >= self.gte):
                return False
            if self.lt is not None and not (num < self.lt):
                return False
            if self.lte is not None and not (num <= self.lte):
                return False
        return True


class UiMatchSpec(BaseModel):
    """Tool-name glob patterns and optional payload predicate for view matching."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tools: list[str] = Field(min_length=1, max_length=64)
    when: UiPredicate | None = None

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values if isinstance(v, str) and v.strip()]
        if not cleaned:
            raise ValueError("match.tools must contain at least one non-empty glob pattern")
        return cleaned


class UiBadgeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    label: Any
    tone: Any = "neutral"

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiBadgeSpec:
        validate_expr(self.label)
        validate_expr(self.tone)
        return self


class UiHeaderSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["header"] = "header"
    title: Any
    subtitle: Any = None
    badges: list[UiBadgeSpec] | dict[str, Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiHeaderSection:
        validate_expr(self.title)
        validate_expr(self.subtitle)
        if isinstance(self.badges, dict):
            validate_expr(self.badges)
        return self


class UiMeterThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    warn: float | None = None
    danger: float | None = None


class UiMeterFactorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    label: Any
    value: Any
    max: Any = 100
    weight: Any = None
    tone: Any = None

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiMeterFactorSpec:
        validate_expr(self.label)
        validate_expr(self.value)
        validate_expr(self.max)
        validate_expr(self.weight)
        validate_expr(self.tone)
        return self


class UiMeterSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["meter"] = "meter"
    label: Any
    value: Any
    max: Any = 100
    unit: str = ""
    thresholds: UiMeterThresholds | None = None
    factors: list[UiMeterFactorSpec] | dict[str, Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiMeterSection:
        validate_expr(self.label)
        validate_expr(self.value)
        validate_expr(self.max)
        if isinstance(self.factors, dict):
            validate_expr(self.factors)
        return self


class UiComparisonRowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    label: Any
    left: Any = None
    right: Any = None
    status: Any = None

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiComparisonRowSpec:
        validate_expr(self.label)
        validate_expr(self.left)
        validate_expr(self.right)
        validate_expr(self.status)
        return self


class UiComparisonSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["comparison"] = "comparison"
    title: Any = None
    left_title: Any
    right_title: Any
    rows: list[UiComparisonRowSpec] | dict[str, Any] = Field(default_factory=list)
    highlight_diffs: bool = True

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiComparisonSection:
        validate_expr(self.title)
        validate_expr(self.left_title)
        validate_expr(self.right_title)
        if isinstance(self.rows, dict):
            validate_expr(self.rows)
        return self


class UiKeyValueItemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    label: Any
    value: Any
    mono: bool = False
    copyable: bool = False
    tone: Any = "neutral"

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiKeyValueItemSpec:
        validate_expr(self.label)
        validate_expr(self.value)
        validate_expr(self.tone)
        return self


class UiKeyValueSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["key_value"] = "key_value"
    title: Any = None
    items: list[UiKeyValueItemSpec] | dict[str, Any] = Field(default_factory=list)
    columns: Literal[1, 2] = 2

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiKeyValueSection:
        validate_expr(self.title)
        if isinstance(self.items, dict):
            validate_expr(self.items)
        return self


class UiEvidenceItemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    title: Any
    source: Any = None
    url: Any = None
    badge: Any = None
    excerpt: Any = None
    tone: Any = "neutral"

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiEvidenceItemSpec:
        validate_expr(self.title)
        validate_expr(self.source)
        validate_expr(self.url)
        validate_expr(self.badge)
        validate_expr(self.excerpt)
        validate_expr(self.tone)
        return self


class UiEvidenceListSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["evidence_list"] = "evidence_list"
    title: Any = None
    items: list[UiEvidenceItemSpec] | dict[str, Any] = Field(default_factory=list)
    chips: list[UiBadgeSpec] | dict[str, Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiEvidenceListSection:
        validate_expr(self.title)
        if isinstance(self.items, dict):
            validate_expr(self.items)
        if isinstance(self.chips, dict):
            validate_expr(self.chips)
        return self


class UiTableSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["table"] = "table"
    title: Any
    columns: list[Any] | dict[str, Any]
    rows: list[list[Any]] | dict[str, Any] = Field(default_factory=list)
    max_rows: int = Field(default=MAX_TABLE_ROWS, ge=1, le=MAX_TABLE_ROWS)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiTableSection:
        validate_expr(self.title)
        validate_expr(self.columns)
        validate_expr(self.rows)
        return self


class UiChartSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["chart"] = "chart"
    chart_type: UiChartType
    title: Any
    data: Any
    unit: str | None = None
    right_unit: str | None = Field(default=None, alias="rightUnit")
    mode: Literal["grouped", "stacked", "percent", "dual"] | None = None
    labels: Any = None
    columns: Any = None
    row_labels: Any = Field(default=None, alias="rowLabels")

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiChartSection:
        validate_expr(self.title)
        validate_expr(self.data)
        validate_expr(self.labels)
        validate_expr(self.columns)
        validate_expr(self.row_labels)
        return self


class UiFormFieldSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    key: str
    label: str
    kind: UiFormFieldKind = "text"
    required: bool = False
    default: Any = None
    options: list[str] = Field(default_factory=list)
    help_text: str = ""

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        cleaned = value.strip()
        if not _FIELD_KEY_RE.fullmatch(cleaned) or _is_forbidden_segment(cleaned):
            raise ValueError(f"invalid form field key {value!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_field(self) -> UiFormFieldSpec:
        if self.kind in ("select", "multi_select") and not self.options:
            raise ValueError(f"form field {self.key!r} of kind {self.kind!r} requires options")
        validate_expr(self.default)
        return self


class UiFormSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["form"] = "form"
    title: Any
    description: Any = None
    fields: list[UiFormFieldSpec] = Field(min_length=1, max_length=32)
    submit_tool: str
    submit_label: str = "Save"
    args_template: dict[str, Any] = Field(default_factory=dict)

    @field_validator("submit_tool")
    @classmethod
    def _validate_submit_tool(cls, value: str) -> str:
        return validate_bare_mcp_tool_name(value)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiFormSection:
        validate_expr(self.title)
        validate_expr(self.description)
        validate_expr(self.args_template)
        return self


class UiActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    label: str
    tone: UiActionTone = "secondary"
    tool: str
    args_template: dict[str, Any] = Field(default_factory=dict)
    confirm: bool = False
    prompt_fields: list[UiFormFieldSpec] = Field(default_factory=list, max_length=16)
    send_result_to_model: bool = True

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _ACTION_ID_RE.fullmatch(cleaned):
            raise ValueError(f"invalid action id {value!r}")
        return cleaned

    @field_validator("tool")
    @classmethod
    def _validate_tool(cls, value: str) -> str:
        return validate_bare_mcp_tool_name(value)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiActionSpec:
        validate_expr(self.args_template)
        return self


class UiActionBarSection(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: Literal["action_bar"] = "action_bar"
    title: Any = None
    actions: list[UiActionSpec] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _validate_exprs(self) -> UiActionBarSection:
        validate_expr(self.title)
        return self


UiSectionSpec = Annotated[
    Union[
        UiHeaderSection,
        UiMeterSection,
        UiComparisonSection,
        UiKeyValueSection,
        UiEvidenceListSection,
        UiTableSection,
        UiChartSection,
        UiFormSection,
        UiActionBarSection,
    ],
    Field(discriminator="kind"),
]


class UiLayoutSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    sections: list[UiSectionSpec] = Field(default_factory=list, max_length=MAX_SECTIONS)
    density: Literal["compact", "comfortable"] = "comfortable"


class PluginUiViewSpec(BaseModel):
    """Declarative UI view specification attached to a plugin manifest or tool result."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal[1] = 1
    id: str
    title: str
    description: str = ""
    match: UiMatchSpec
    surface: UiSurface = "inline"
    mode: UiMode = "declarative"
    resource_uri: str | None = None
    max_height_px: int = DEFAULT_PLUGIN_UI_HEIGHT_PX
    input_schema: dict[str, Any] | None = None
    layout: UiLayoutSpec | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _VIEW_ID_RE.fullmatch(cleaned):
            raise ValueError(f"invalid ui_view id {value!r}")
        return cleaned

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ui_view title must be non-empty")
        return cleaned

    @field_validator("resource_uri")
    @classmethod
    def _validate_resource_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        validated = validate_ui_resource_uri(value)
        if validated is None:
            raise ValueError(f"resource_uri must be a valid 'ui://' URI, got {value!r}")
        return validated

    @field_validator("max_height_px", mode="before")
    @classmethod
    def _clamp_max_height_px(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("max_height_px must be an integer")
        return max(MIN_PLUGIN_UI_HEIGHT_PX, min(MAX_PLUGIN_UI_HEIGHT_PX, int(value)))

    @model_validator(mode="after")
    def _validate_mode_requirements(self) -> PluginUiViewSpec:
        if self.mode == "declarative" and self.layout is None:
            raise ValueError("declarative ui_view requires 'layout'")
        if self.mode == "mcp_app" and self.resource_uri is None:
            raise ValueError("mcp_app ui_view requires a 'ui://' resource_uri")
        if self.mode == "dual" and self.layout is None and self.resource_uri is None:
            raise ValueError("dual ui_view requires 'layout' and/or 'resource_uri'")
        return self


# ---------------------------------------------------------------------------
# Resolved Output Models (Host-Stamped, Sanitized, Bounded)
# ---------------------------------------------------------------------------


class PluginUiAttribution(BaseModel):
    """Unforgeable host-stamped attribution identifying the plugin and tool."""

    model_config = ConfigDict(extra="forbid")

    plugin_id: str
    plugin_name: str
    server_name: str
    tool_name: str
    verified: UiVerification = "community"


class McpAppDescriptor(BaseModel):
    """Descriptor for Track B sandboxed ``ui://`` MCP App rendering."""

    model_config = ConfigDict(extra="forbid")

    resource_uri: str
    server_name: str
    tool_name: str
    available_display_modes: list[str] = Field(default_factory=lambda: ["inline"])

    @field_validator("resource_uri")
    @classmethod
    def _validate_uri(cls, value: str) -> str:
        validated = validate_ui_resource_uri(value)
        if validated is None:
            raise ValueError(f"McpAppDescriptor resource_uri must start with 'ui://': {value!r}")
        return validated


class ResolvedBadge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    tone: UiTone = "neutral"


class ResolvedHeaderSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["header"] = "header"
    title: str
    subtitle: str | None = None
    badges: list[ResolvedBadge] = Field(default_factory=list)


class ResolvedMeterFactor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    value: float
    max: float = 100.0
    weight: float | None = None
    tone: UiTone = "neutral"


class ResolvedMeterSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["meter"] = "meter"
    label: str
    value: float
    max: float = 100.0
    unit: str = ""
    thresholds: UiMeterThresholds | None = None
    tone: UiTone = "neutral"
    factors: list[ResolvedMeterFactor] = Field(default_factory=list)


class ResolvedComparisonRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    left: str
    right: str
    status: UiComparisonStatus = "info"


class ResolvedComparisonSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["comparison"] = "comparison"
    title: str | None = None
    left_title: str
    right_title: str
    rows: list[ResolvedComparisonRow] = Field(default_factory=list)
    highlight_diffs: bool = True


class ResolvedKeyValueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    value: str
    mono: bool = False
    copyable: bool = False
    tone: UiTone = "neutral"


class ResolvedKeyValueSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["key_value"] = "key_value"
    title: str | None = None
    items: list[ResolvedKeyValueItem] = Field(default_factory=list)
    columns: Literal[1, 2] = 2


class ResolvedEvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    source: str | None = None
    url: str | None = None
    badge: str | None = None
    excerpt: str | None = None
    tone: UiTone = "neutral"


class ResolvedEvidenceListSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["evidence_list"] = "evidence_list"
    title: str | None = None
    items: list[ResolvedEvidenceItem] = Field(default_factory=list)
    chips: list[ResolvedBadge] = Field(default_factory=list)


class ResolvedTableSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["table"] = "table"
    title: str
    columns: list[str]
    rows: list[list[Any]] = Field(default_factory=list)
    max_rows: int = MAX_TABLE_ROWS
    # Aligned with inline-ui-v1 so Desktop delegates to InlineUiHost directly.
    inline_ui: dict[str, Any] = Field(default_factory=dict)


class ResolvedChartSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["chart"] = "chart"
    chart_type: UiChartType
    title: str
    data: Any
    unit: str | None = None
    inline_ui: dict[str, Any] = Field(default_factory=dict)


class ResolvedFormField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    kind: UiFormFieldKind = "text"
    required: bool = False
    default: Any = None
    options: list[str] = Field(default_factory=list)
    help_text: str = ""


class ResolvedFormSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["form"] = "form"
    title: str
    description: str | None = None
    fields: list[ResolvedFormField] = Field(default_factory=list)
    submit_tool: str
    submit_label: str = "Save"
    args_template: dict[str, Any] = Field(default_factory=dict)


class ResolvedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    tone: UiActionTone = "secondary"
    tool: str
    args_template: dict[str, Any] = Field(default_factory=dict)
    confirm: bool = False
    prompt_fields: list[ResolvedFormField] = Field(default_factory=list)
    send_result_to_model: bool = True


class ResolvedActionBarSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["action_bar"] = "action_bar"
    title: str | None = None
    actions: list[ResolvedAction] = Field(default_factory=list)


ResolvedUiSection = Annotated[
    Union[
        ResolvedHeaderSection,
        ResolvedMeterSection,
        ResolvedComparisonSection,
        ResolvedKeyValueSection,
        ResolvedEvidenceListSection,
        ResolvedTableSection,
        ResolvedChartSection,
        ResolvedFormSection,
        ResolvedActionBarSection,
    ],
    Field(discriminator="kind"),
]


class ResolvedPluginUi(BaseModel):
    """Fully evaluated, host-attributed plugin UI payload bounded to 256 KiB."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    view_id: str
    title: str
    surface: UiSurface = "inline"
    mode: UiMode = "declarative"
    max_height_px: int = DEFAULT_PLUGIN_UI_HEIGHT_PX
    attribution: PluginUiAttribution
    sections: list[ResolvedUiSection] = Field(default_factory=list)
    mcp_app: McpAppDescriptor | None = None


# ---------------------------------------------------------------------------
# View Matching & Evaluation Engine
# ---------------------------------------------------------------------------


def match_ui_view(spec: PluginUiViewSpec, tool_name: str, payload: Any = None) -> bool:
    """Return True when ``spec`` matches ``tool_name`` and its optional ``when`` predicate."""
    if not tool_name:
        return False
    bare = tool_name.split("/")[-1]
    matched_tool = any(
        fnmatchcase(tool_name, pat) or fnmatchcase(bare, pat) for pat in spec.match.tools
    )
    if not matched_tool:
        return False
    if spec.match.when is not None:
        return spec.match.when.evaluate(payload)
    return True


def _resolve_badges(
    raw: list[UiBadgeSpec] | dict[str, Any],
    payload: Any,
    *,
    budget: _EvalBudget,
) -> list[ResolvedBadge]:
    out: list[ResolvedBadge] = []
    if isinstance(raw, dict):
        evaluated = evaluate_expr(raw, payload, _budget=budget)
        if not isinstance(evaluated, list):
            return out
        for item in evaluated[:MAX_LIST_ITEMS]:
            if isinstance(item, str) and item.strip():
                out.append(ResolvedBadge(label=_coerce_str(item, max_len=128)))
            elif isinstance(item, Mapping):
                label = _coerce_str(item.get("label") or item.get("text") or "", max_len=128)
                if label:
                    out.append(ResolvedBadge(label=label, tone=_coerce_tone(item.get("tone"))))
        return out

    for badge in raw[:MAX_LIST_ITEMS]:
        label = _coerce_str(evaluate_expr(badge.label, payload, _budget=budget), max_len=128)
        if label:
            tone = _coerce_tone(evaluate_expr(badge.tone, payload, _budget=budget))
            out.append(ResolvedBadge(label=label, tone=tone))
    return out


def _meter_tone_for(value: float, thresholds: UiMeterThresholds | None) -> UiTone:
    if thresholds is None:
        return "info"
    if thresholds.danger is not None and value >= thresholds.danger:
        return "danger"
    if thresholds.warn is not None and value >= thresholds.warn:
        return "warn"
    return "success"


def _resolve_comparison_status(raw: Any, left: str, right: str) -> UiComparisonStatus:
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in _COMPARISON_STATUSES:
            return norm  # type: ignore[return-value]
    if not left or not right:
        return "missing"
    return "match" if left == right else "diff"


def _resolve_section(
    section: UiSectionSpec,
    payload: Any,
    *,
    budget: _EvalBudget,
    allowed_tools: frozenset[str] | None = None,
) -> ResolvedUiSection | None:
    def _ev(expr: Any) -> Any:
        return evaluate_expr(expr, payload, _budget=budget)

    if isinstance(section, UiHeaderSection):
        return ResolvedHeaderSection(
            title=_coerce_str(_ev(section.title), default=""),
            subtitle=_coerce_opt_str(_ev(section.subtitle)),
            badges=_resolve_badges(section.badges, payload, budget=budget),
        )

    if isinstance(section, UiMeterSection):
        val = _coerce_float(_ev(section.value), 0.0)
        max_val = _coerce_float(_ev(section.max), 100.0)
        if max_val <= 0:
            max_val = 100.0
        tone = _meter_tone_for(val, section.thresholds)
        factors: list[ResolvedMeterFactor] = []
        if isinstance(section.factors, dict):
            raw_factors = _ev(section.factors)
            if isinstance(raw_factors, list):
                for item in raw_factors[:MAX_LIST_ITEMS]:
                    if not isinstance(item, Mapping):
                        continue
                    f_label = _coerce_str(item.get("label") or item.get("name"), max_len=256)
                    if not f_label:
                        continue
                    f_val = _coerce_float(item.get("value", item.get("score")), 0.0)
                    f_max = _coerce_float(item.get("max", 100.0), 100.0)
                    if f_max <= 0:
                        f_max = 100.0
                    f_weight = _coerce_opt_float(item.get("weight"))
                    f_tone = _coerce_tone(item.get("tone"), default=tone)
                    factors.append(
                        ResolvedMeterFactor(
                            label=f_label,
                            value=f_val,
                            max=f_max,
                            weight=f_weight,
                            tone=f_tone,
                        )
                    )
        else:
            for factor in section.factors[:MAX_LIST_ITEMS]:
                f_label = _coerce_str(_ev(factor.label), max_len=256)
                if not f_label:
                    continue
                f_val = _coerce_float(_ev(factor.value), 0.0)
                f_max = _coerce_float(_ev(factor.max), 100.0)
                if f_max <= 0:
                    f_max = 100.0
                f_weight = _coerce_opt_float(_ev(factor.weight))
                f_tone_raw = _ev(factor.tone)
                f_tone = _coerce_tone(f_tone_raw, default=tone) if f_tone_raw is not None else tone
                factors.append(
                    ResolvedMeterFactor(
                        label=f_label,
                        value=f_val,
                        max=f_max,
                        weight=f_weight,
                        tone=f_tone,
                    )
                )
        return ResolvedMeterSection(
            label=_coerce_str(_ev(section.label), default="Score"),
            value=val,
            max=max_val,
            unit=section.unit,
            thresholds=section.thresholds,
            tone=tone,
            factors=factors,
        )

    if isinstance(section, UiComparisonSection):
        rows: list[ResolvedComparisonRow] = []
        if isinstance(section.rows, dict):
            raw_rows = _ev(section.rows)
            if isinstance(raw_rows, list):
                for item in raw_rows[:MAX_LIST_ITEMS]:
                    if not isinstance(item, Mapping):
                        continue
                    r_label = _coerce_str(item.get("label") or item.get("field"), max_len=256)
                    if not r_label:
                        continue
                    r_left = _coerce_str(item.get("left"), default="")
                    r_right = _coerce_str(item.get("right"), default="")
                    r_status = _resolve_comparison_status(item.get("status"), r_left, r_right)
                    rows.append(
                        ResolvedComparisonRow(
                            label=r_label,
                            left=r_left,
                            right=r_right,
                            status=r_status,
                        )
                    )
        else:
            for row in section.rows[:MAX_LIST_ITEMS]:
                r_label = _coerce_str(_ev(row.label), max_len=256)
                r_left = _coerce_str(_ev(row.left), default="")
                r_right = _coerce_str(_ev(row.right), default="")
                r_status = _resolve_comparison_status(_ev(row.status), r_left, r_right)
                rows.append(
                    ResolvedComparisonRow(
                        label=r_label,
                        left=r_left,
                        right=r_right,
                        status=r_status,
                    )
                )
        return ResolvedComparisonSection(
            title=_coerce_opt_str(_ev(section.title)),
            left_title=_coerce_str(_ev(section.left_title), default="Left"),
            right_title=_coerce_str(_ev(section.right_title), default="Right"),
            rows=rows,
            highlight_diffs=section.highlight_diffs,
        )

    if isinstance(section, UiKeyValueSection):
        kv_items: list[ResolvedKeyValueItem] = []
        if isinstance(section.items, dict):
            raw_items = _ev(section.items)
            if isinstance(raw_items, list):
                for item in raw_items[:MAX_LIST_ITEMS]:
                    if not isinstance(item, Mapping):
                        continue
                    label = _coerce_str(item.get("label") or item.get("key"), max_len=256)
                    if not label:
                        continue
                    kv_items.append(
                        ResolvedKeyValueItem(
                            label=label,
                            value=_coerce_str(item.get("value"), default=""),
                            mono=bool(item.get("mono", False)),
                            copyable=bool(item.get("copyable", False)),
                            tone=_coerce_tone(item.get("tone")),
                        )
                    )
        else:
            for item in section.items[:MAX_LIST_ITEMS]:
                kv_items.append(
                    ResolvedKeyValueItem(
                        label=_coerce_str(_ev(item.label), max_len=256),
                        value=_coerce_str(_ev(item.value), default=""),
                        mono=item.mono,
                        copyable=item.copyable,
                        tone=_coerce_tone(_ev(item.tone)),
                    )
                )
        return ResolvedKeyValueSection(
            title=_coerce_opt_str(_ev(section.title)),
            items=kv_items,
            columns=section.columns,
        )

    if isinstance(section, UiEvidenceListSection):
        ev_items: list[ResolvedEvidenceItem] = []
        if isinstance(section.items, dict):
            raw_ev = _ev(section.items)
            if isinstance(raw_ev, list):
                for item in raw_ev[:MAX_LIST_ITEMS]:
                    if not isinstance(item, Mapping):
                        continue
                    e_title = _coerce_str(item.get("title"), max_len=512)
                    if not e_title:
                        continue
                    # Strict URL guard: allow ONLY clean https:// URLs.
                    safe_url = sanitize_evidence_url(item.get("url"))
                    ev_items.append(
                        ResolvedEvidenceItem(
                            title=e_title,
                            source=_coerce_opt_str(item.get("source"), max_len=256),
                            url=safe_url,
                            badge=_coerce_opt_str(item.get("badge"), max_len=128),
                            excerpt=_coerce_opt_str(item.get("excerpt"), max_len=1024),
                            tone=_coerce_tone(item.get("tone")),
                        )
                    )
        else:
            for item in section.items[:MAX_LIST_ITEMS]:
                e_title = _coerce_str(_ev(item.title), max_len=512)
                safe_url = sanitize_evidence_url(_ev(item.url))
                ev_items.append(
                    ResolvedEvidenceItem(
                        title=e_title,
                        source=_coerce_opt_str(_ev(item.source), max_len=256),
                        url=safe_url,
                        badge=_coerce_opt_str(_ev(item.badge), max_len=128),
                        excerpt=_coerce_opt_str(_ev(item.excerpt), max_len=1024),
                        tone=_coerce_tone(_ev(item.tone)),
                    )
                )
        return ResolvedEvidenceListSection(
            title=_coerce_opt_str(_ev(section.title)),
            items=ev_items,
            chips=_resolve_badges(section.chips, payload, budget=budget),
        )

    if isinstance(section, UiTableSection):
        title = _coerce_str(_ev(section.title), default="Table", max_len=256)
        raw_cols = _ev(section.columns)
        columns = [
            _coerce_str(c, max_len=128)
            for c in (raw_cols if isinstance(raw_cols, list) else [])
            if _coerce_str(c, max_len=128)
        ][:8]
        raw_rows = _ev(section.rows)
        limit = min(section.max_rows, MAX_TABLE_ROWS)
        rows_out: list[list[Any]] = []
        if isinstance(raw_rows, list) and columns:
            for row in raw_rows[:limit]:
                if isinstance(row, Mapping):
                    cells = [row.get(col, "") for col in columns]
                elif isinstance(row, (list, tuple)):
                    cells = list(row[: len(columns)])
                    while len(cells) < len(columns):
                        cells.append("")
                else:
                    continue
                sanitized_cells: list[Any] = []
                for cell in cells:
                    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
                        sanitized_cells.append(cell if math.isfinite(float(cell)) else "")
                    else:
                        sanitized_cells.append(_coerce_str(cell, default="", max_len=256))
                rows_out.append(sanitized_cells)
        inline_payload = {
            "type": "table",
            "title": title,
            "columns": columns,
            "rows": rows_out,
        }
        return ResolvedTableSection(
            title=title,
            columns=columns,
            rows=rows_out,
            max_rows=limit,
            inline_ui=inline_payload,
        )

    if isinstance(section, UiChartSection):
        title = _coerce_str(_ev(section.title), default="Chart", max_len=256)
        data = _ev(section.data)
        inline_payload: dict[str, Any] = {
            "type": section.chart_type,
            "title": title,
        }
        if section.unit:
            inline_payload["unit"] = section.unit
        if section.chart_type in ("bar", "line", "pie"):
            points = data[:MAX_TABLE_ROWS] if isinstance(data, list) else []
            inline_payload["data"] = points
            resolved_data: Any = points
        elif section.chart_type == "series":
            labels = _ev(section.labels)
            inline_payload["mode"] = section.mode or "grouped"
            if isinstance(labels, list):
                inline_payload["labels"] = labels[:MAX_TABLE_ROWS]
            elif isinstance(data, Mapping) and isinstance(data.get("labels"), list):
                inline_payload["labels"] = data["labels"][:MAX_TABLE_ROWS]
            if isinstance(data, Mapping) and isinstance(data.get("series"), list):
                inline_payload["series"] = data["series"][:4]
            elif isinstance(data, list):
                inline_payload["series"] = data[:4]
            if section.right_unit:
                inline_payload["rightUnit"] = section.right_unit
            resolved_data = data
        else:  # heatmap
            cols = _ev(section.columns)
            row_labels = _ev(section.row_labels)
            if isinstance(cols, list):
                inline_payload["columns"] = cols[:8]
            elif isinstance(data, Mapping) and isinstance(data.get("columns"), list):
                inline_payload["columns"] = data["columns"][:8]
            if isinstance(row_labels, list):
                inline_payload["rowLabels"] = row_labels[:MAX_TABLE_ROWS]
            elif isinstance(data, Mapping) and isinstance(data.get("rowLabels"), list):
                inline_payload["rowLabels"] = data["rowLabels"][:MAX_TABLE_ROWS]
            if isinstance(data, Mapping) and isinstance(data.get("rows"), list):
                inline_payload["rows"] = data["rows"][:MAX_TABLE_ROWS]
            elif isinstance(data, list):
                inline_payload["rows"] = data[:MAX_TABLE_ROWS]
            resolved_data = data
        return ResolvedChartSection(
            chart_type=section.chart_type,
            title=title,
            data=resolved_data,
            unit=section.unit,
            inline_ui=inline_payload,
        )

    if isinstance(section, UiFormSection):
        if allowed_tools is not None and section.submit_tool not in allowed_tools:
            return None
        resolved_fields = [
            ResolvedFormField(
                key=field.key,
                label=field.label,
                kind=field.kind,
                required=field.required,
                default=_ev(field.default),
                options=list(field.options),
                help_text=field.help_text,
            )
            for field in section.fields
        ]
        resolved_args = _ev(section.args_template)
        return ResolvedFormSection(
            title=_coerce_str(_ev(section.title), default="Settings"),
            description=_coerce_opt_str(_ev(section.description)),
            fields=resolved_fields,
            submit_tool=section.submit_tool,
            submit_label=section.submit_label,
            args_template=resolved_args if isinstance(resolved_args, dict) else {},
        )

    # UiActionBarSection
    resolved_actions: list[ResolvedAction] = []
    for action in section.actions:
        if allowed_tools is not None and action.tool not in allowed_tools:
            continue
        prompt_fields = [
            ResolvedFormField(
                key=field.key,
                label=field.label,
                kind=field.kind,
                required=field.required,
                default=_ev(field.default),
                options=list(field.options),
                help_text=field.help_text,
            )
            for field in action.prompt_fields
        ]
        resolved_args = _ev(action.args_template)
        resolved_actions.append(
            ResolvedAction(
                id=action.id,
                label=action.label,
                tone=action.tone,
                tool=action.tool,
                args_template=resolved_args if isinstance(resolved_args, dict) else {},
                confirm=action.confirm,
                prompt_fields=prompt_fields,
                send_result_to_model=action.send_result_to_model,
            )
        )
    if not resolved_actions:
        return None
    return ResolvedActionBarSection(
        title=_coerce_opt_str(_ev(section.title)),
        actions=resolved_actions,
    )


def evaluate_ui_view(
    spec: PluginUiViewSpec,
    payload: Any,
    *,
    plugin_id: str,
    plugin_name: str,
    server_name: str,
    tool_name: str,
    verified: UiVerification = "community",
    mcp_app_uri: str | None = None,
    available_display_modes: Sequence[str] | None = None,
    allowed_tools: Collection[str] | None = None,
) -> ResolvedPluginUi:
    """Evaluate ``spec`` against ``payload`` and stamp unforgeable host attribution.

    Raises :class:`PluginUiBudgetError` if intermediate expression evaluation
    exceeds the char/node budget OR the serialized JSON output exceeds
    :data:`MAX_PLUGIN_UI_BYTES` (256 KiB). When ``allowed_tools`` is provided,
    forms and actions targeting tools outside that set are dropped.
    """
    budget = _EvalBudget()
    allowed_set = frozenset(allowed_tools) if allowed_tools is not None else None
    sections: list[ResolvedUiSection] = []
    if spec.layout is not None and spec.mode in ("declarative", "dual"):
        for sec in spec.layout.sections[:MAX_SECTIONS]:
            resolved_sec = _resolve_section(sec, payload, budget=budget, allowed_tools=allowed_set)
            if resolved_sec is not None:
                sections.append(resolved_sec)

    effective_uri = validate_ui_resource_uri(mcp_app_uri or spec.resource_uri)
    mcp_app: McpAppDescriptor | None = None
    if effective_uri is not None and (spec.mode in ("mcp_app", "dual") or mcp_app_uri is not None):
        modes = [m for m in (available_display_modes or ("inline",)) if isinstance(m, str) and m]
        mcp_app = McpAppDescriptor(
            resource_uri=effective_uri,
            server_name=server_name,
            tool_name=tool_name,
            available_display_modes=modes or ["inline"],
        )

    effective_mode: UiMode = spec.mode
    if sections and mcp_app is not None:
        effective_mode = "dual"
    elif mcp_app is not None and not sections:
        effective_mode = "mcp_app"

    resolved = ResolvedPluginUi(
        schema_version=1,
        view_id=spec.id,
        title=spec.title,
        surface=spec.surface,
        mode=effective_mode,
        max_height_px=spec.max_height_px,
        attribution=PluginUiAttribution(
            plugin_id=plugin_id,
            plugin_name=plugin_name,
            server_name=server_name,
            tool_name=tool_name,
            verified=verified,
        ),
        sections=sections,
        mcp_app=mcp_app,
    )

    serialized = json.dumps(
        resolved.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(serialized) > MAX_PLUGIN_UI_BYTES:
        raise PluginUiBudgetError(
            f"resolved plugin UI payload for {spec.id!r} exceeds "
            f"{MAX_PLUGIN_UI_BYTES} bytes ({len(serialized)} bytes)"
        )
    return resolved


# ---------------------------------------------------------------------------
# TUI Deterministic Markdown Lowering
# ---------------------------------------------------------------------------


_ANSI_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]")


def _escape_md_cell(value: object) -> str:
    """Flatten line breaks and strip ANSI CSI / Unicode C0/C1 controls for Markdown cells."""
    if value is None:
        return ""
    cleaned = _ANSI_CSI_RE.sub("", str(value))
    chars: list[str] = []
    for ch in cleaned:
        if ch.isspace():
            chars.append(" ")
        elif ch == "|":
            chars.append("\\|")
        elif not unicodedata.category(ch).startswith("C"):
            chars.append(ch)
    return "".join(chars).strip()


def _escape_md_link_text(value: object) -> str:
    """Escape Markdown link label brackets and backticks to prevent link injection."""
    base = _escape_md_cell(value)
    return base.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("`", "\\`")


def _encode_md_link_url(url: str) -> str:
    """Percent-encode parentheses/brackets/quotes in a sanitized URL for Markdown links."""
    return (
        url.replace("(", "%28")
        .replace(")", "%29")
        .replace("[", "%5B")
        .replace("]", "%5D")
        .replace("<", "%3C")
        .replace(">", "%3E")
        .replace('"', "%22")
        .replace("'", "%27")
    )


def _md_code_span(value: object) -> str:
    """Wrap sanitized text in a CommonMark inline code span safe against backtick breakout."""
    cleaned = _escape_md_cell(value)
    longest_run = max((len(m.group(0)) for m in re.finditer(r"`+", cleaned)), default=0)
    fence = "`" * (longest_run + 1)
    if cleaned.startswith("`") or cleaned.endswith("`"):
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def _progress_bar(value: float, maximum: float, *, bar_width: int = 12) -> str:
    ratio = 0.0 if maximum <= 0 else max(0.0, min(1.0, value / maximum))
    filled = int(round(ratio * bar_width))
    return ("\u2588" * filled) + ("\u2591" * (bar_width - filled))


def _fmt_num(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _render_inline_widget_markdown(payload: dict[str, Any]) -> str | None:
    """Delegate table/chart lowering to ``inline_ui_text._validate_widget`` lazily."""
    try:
        from local_operator.session.inline_ui_text import _validate_widget

        widget = _validate_widget(payload)
        if widget is not None:
            return widget["terminal"]
    except Exception:  # noqa: BLE001 — fallback renderer handles non-standard shapes
        return None
    return None


def render_plugin_ui_markdown(resolved: ResolvedPluginUi, width: int = 80) -> str:
    """Lower a :class:`ResolvedPluginUi` into deterministic Markdown for TUI rendering."""
    blocks: list[str] = []
    attr = resolved.attribution
    blocks.append(
        f"**{_escape_md_cell(resolved.title)}** "
        f"({_escape_md_cell(attr.plugin_name)} | {attr.verified})"
    )

    for section in resolved.sections:
        if isinstance(section, ResolvedHeaderSection):
            lines = [f"### {_escape_md_cell(section.title)}"]
            if section.subtitle:
                lines.append(_escape_md_cell(section.subtitle))
            if section.badges:
                badge_str = " ".join(f"[{_escape_md_cell(b.label)}]" for b in section.badges)
                lines.append(badge_str)
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedMeterSection):
            bar = _progress_bar(section.value, section.max)
            unit = section.unit
            if unit == "%":
                score_text = f"{_fmt_num(section.value)}%"
            elif unit:
                score_text = f"{_fmt_num(section.value)}/{_fmt_num(section.max)} {unit}"
            else:
                score_text = f"{_fmt_num(section.value)}/{_fmt_num(section.max)}"
            tone_tag = f" [{section.tone.upper()}]" if section.tone in ("warn", "danger") else ""
            lines = [f"**{_escape_md_cell(section.label)}:** `{bar}` {score_text}{tone_tag}"]
            for factor in section.factors:
                f_bar = _progress_bar(factor.value, factor.max, bar_width=10)
                if factor.weight is not None:
                    w_pct = factor.weight * 100 if factor.weight <= 1 else factor.weight
                    w_suffix = f" (weight {_fmt_num(w_pct)}%)"
                else:
                    w_suffix = ""
                lines.append(
                    f"- {_escape_md_cell(factor.label)}: `{f_bar}` "
                    f"{_fmt_num(factor.value)}/{_fmt_num(factor.max)}{w_suffix}"
                )
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedComparisonSection):
            lines: list[str] = []
            if section.title:
                lines.append(f"**{_escape_md_cell(section.title)}**")
            if width < 70:
                # Narrow terminal: render stacked per-field cards instead of an
                # ellipsized multi-column table.
                for row in section.rows:
                    lines.append(f"**{_escape_md_cell(row.label)}** [{row.status.upper()}]")
                    lines.append(
                        f"- **{_escape_md_cell(section.left_title)}:** "
                        f"{_escape_md_cell(row.left) or '-'}"
                    )
                    lines.append(
                        f"- **{_escape_md_cell(section.right_title)}:** "
                        f"{_escape_md_cell(row.right) or '-'}"
                    )
            else:
                lines.append(  # i18n: ignore deterministic markdown table header
                    f"| Field | {_escape_md_cell(section.left_title)} | "
                    f"{_escape_md_cell(section.right_title)} | Status |"
                )
                lines.append("| --- | --- | --- | --- |")
                for row in section.rows:
                    lines.append(
                        f"| {_escape_md_cell(row.label)} | "
                        f"{_escape_md_cell(row.left) or '-'} | "
                        f"{_escape_md_cell(row.right) or '-'} | "
                        f"{row.status.upper()} |"
                    )
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedKeyValueSection):
            lines = []
            if section.title:
                lines.append(f"**{_escape_md_cell(section.title)}**")
            for item in section.items:
                val = _escape_md_cell(item.value)
                rendered_val = _md_code_span(item.value) if item.mono and val else val
                lines.append(f"- **{_escape_md_cell(item.label)}:** {rendered_val}")
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedEvidenceListSection):
            lines = []
            if section.title:
                lines.append(f"**{_escape_md_cell(section.title)}**")
            if section.chips:
                chips_str = " ".join(f"[{_escape_md_cell(c.label)}]" for c in section.chips)
                lines.append(f"Tags: {chips_str}")  # i18n: ignore markdown list builder
            for idx, item in enumerate(section.items, start=1):
                safe_url = sanitize_evidence_url(item.url)
                title_md = (
                    f"[{_escape_md_link_text(item.title)}]({_encode_md_link_url(safe_url)})"
                    if safe_url is not None
                    else _escape_md_link_text(item.title)
                )
                meta_parts: list[str] = []
                if item.source:
                    meta_parts.append(_escape_md_cell(item.source))
                if item.badge:
                    meta_parts.append(f"[{_escape_md_cell(item.badge)}]")
                suffix = f" -- {' '.join(meta_parts)}" if meta_parts else ""
                lines.append(f"{idx}. {title_md}{suffix}")
                if item.excerpt:
                    lines.append(f"   {_escape_md_cell(item.excerpt)}")
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedTableSection):
            delegated = _render_inline_widget_markdown(section.inline_ui)
            if delegated is not None:
                blocks.append(delegated)
            else:
                lines = [f"**{_escape_md_cell(section.title)}**"]
                if section.columns:
                    lines.append(
                        "| " + " | ".join(_escape_md_cell(c) for c in section.columns) + " |"
                    )
                    lines.append("| " + " | ".join(["---"] * len(section.columns)) + " |")
                    for row in section.rows:
                        lines.append(
                            "| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |"
                        )
                blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedChartSection):
            delegated = _render_inline_widget_markdown(section.inline_ui)
            if delegated is not None:
                blocks.append(delegated)
            else:
                lines = [f"**{_escape_md_cell(section.title)}** ({section.chart_type})"]
                if isinstance(section.data, list):
                    for point in section.data[:MAX_TABLE_ROWS]:
                        if isinstance(point, (list, tuple)) and len(point) >= 2:
                            lines.append(
                                f"- {_escape_md_cell(point[0])}: {_escape_md_cell(point[1])}"
                            )
                blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedFormSection):
            lines = [f"**{_escape_md_cell(section.title)}**"]
            if section.description:
                lines.append(_escape_md_cell(section.description))
            for field in section.fields:
                req = ", required" if field.required else ""
                default_part = (
                    f" = {_md_code_span(field.default)}"
                    if field.default is not None and field.kind != "secret_ref"
                    else ""
                )
                opts_part = (
                    f" [{' | '.join(_escape_md_cell(o) for o in field.options)}]"
                    if field.options
                    else ""
                )
                lines.append(
                    f"- **{_escape_md_cell(field.label)}** "
                    f"({_md_code_span(field.key)}, {field.kind}{req})"
                    f"{default_part}{opts_part}"
                )
            lines.append(  # i18n: ignore markdown form summary line
                f"Submit: [{_escape_md_cell(section.submit_label)}] -> "
                f"{_md_code_span(section.submit_tool)}"
            )
            blocks.append("\n".join(lines))

        elif isinstance(section, ResolvedActionBarSection):
            lines = []
            if section.title:
                lines.append(f"**{_escape_md_cell(section.title)}**")
            labels = []
            for action in section.actions:
                tag = " (confirm)" if action.confirm else ""
                labels.append(f"[{_escape_md_cell(action.label)}{tag}]")
            lines.append("Actions: " + " ".join(labels))  # i18n: ignore markdown action bar
            blocks.append("\n".join(lines))

    if resolved.mcp_app is not None and not resolved.sections:
        blocks.append(  # i18n: ignore markdown mcp-app fallback note
            f"Interactive MCP App available in Desktop UI "
            f"({_md_code_span(resolved.mcp_app.resource_uri)})."
        )

    return "\n\n".join(block for block in blocks if block.strip())


__all__ = [
    "DEFAULT_PLUGIN_UI_HEIGHT_PX",
    "MAX_EVAL_NODES",
    "MAX_EVAL_TOTAL_CHARS",
    "MAX_EXPR_DEPTH",
    "MAX_FMT_OUTPUT_CHARS",
    "MAX_LIST_ITEMS",
    "MAX_PLUGIN_UI_BYTES",
    "MAX_PLUGIN_UI_HEIGHT_PX",
    "MAX_SECTIONS",
    "MAX_TABLE_ROWS",
    "MIN_PLUGIN_UI_HEIGHT_PX",
    "McpAppDescriptor",
    "PLUGIN_UI_SCHEMA_VERSION",
    "PluginUiAttribution",
    "PluginUiBudgetError",
    "PluginUiViewSpec",
    "ResolvedAction",
    "ResolvedActionBarSection",
    "ResolvedBadge",
    "ResolvedChartSection",
    "ResolvedComparisonRow",
    "ResolvedComparisonSection",
    "ResolvedEvidenceItem",
    "ResolvedEvidenceListSection",
    "ResolvedFormField",
    "ResolvedFormSection",
    "ResolvedHeaderSection",
    "ResolvedKeyValueItem",
    "ResolvedKeyValueSection",
    "ResolvedMeterFactor",
    "ResolvedMeterSection",
    "ResolvedPluginUi",
    "ResolvedTableSection",
    "ResolvedUiSection",
    "UiActionBarSection",
    "UiActionSpec",
    "UiActionTone",
    "UiBadgeSpec",
    "UiChartSection",
    "UiChartType",
    "UiComparisonRowSpec",
    "UiComparisonSection",
    "UiComparisonStatus",
    "UiEvidenceItemSpec",
    "UiEvidenceListSection",
    "UiExpressionError",
    "UiFormFieldKind",
    "UiFormFieldSpec",
    "UiFormSection",
    "UiHeaderSection",
    "UiKeyValueItemSpec",
    "UiKeyValueSection",
    "UiLayoutSpec",
    "UiMatchSpec",
    "UiMeterFactorSpec",
    "UiMeterSection",
    "UiMeterThresholds",
    "UiMode",
    "UiPredicate",
    "UiSectionSpec",
    "UiSurface",
    "UiTableSection",
    "UiTone",
    "evaluate_expr",
    "evaluate_ui_view",
    "match_ui_view",
    "parse_json_path",
    "render_plugin_ui_markdown",
    "resolve_json_path",
    "sanitize_evidence_url",
    "validate_bare_mcp_tool_name",
    "validate_expr",
    "validate_ui_resource_uri",
]
