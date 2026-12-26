"""Bridge between MCP server tools and harness ``AgentTool``s.

Implements the MCP tool bridge: tool-name mangling,
schema normalization, outbound argument hygiene, result flattening, and the
retriable-connection-error classification that drives the manager's
reconnect-once + retry-once policy. Pure functions only, and no MCP SDK
import at module scope, so this module stays importable (and cheap) when the
SDK extra is absent; the one SDK reference sits inside the branch that only
runs once an SDK-validated content block has actually arrived.
"""

from __future__ import annotations

import base64
import copy
import difflib
import hashlib
import json
import math
import re
import threading
import unicodedata
from collections import deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.intent import INTENT_FIELD, apply_intent_schema
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    Content,
    ImageContent,
    TextContent,
    ToolContext,
    ToolExecuteFn,
    ToolResult,
)
from local_operator.tools.result_normalize import (
    RESULT_NORMALIZATION_DEFAULT,
    elide_unchanged_snapshot_lines,
    is_eligible_snapshot_text,
    is_search_tool,
    is_snapshot_tool,
    normalize_tool_text,
    seen_url_key,
    shown_urls,
    snapshot_exact_hash,
    snapshot_header_and_body_lines,
)

if TYPE_CHECKING:
    # Annotation-only: the SDK is an optional extra, and this module must
    # stay importable (and cheap) for config-only callers.
    from mcp.types import CallToolResult, ContentBlock, Tool

# Network-level and stale-session errors that warrant a reconnect + single
# retry. Conservative: only errors where the server is likely alive but the
# connection object is stale (dead SSE, expired session, refused after
# restart). Mirrors the established retriable error patterns.
_RETRIABLE_PATTERNS = (
    "econnrefused",
    "econnreset",
    "epipe",
    "enetunreach",
    "ehostunreach",
    "connection refused",
    "connection reset",
    "broken pipe",
    "network is unreachable",
    "no route to host",
    "fetch failed",
    "transport not connected",
    "transport closed",
    "connection closed",
    "network error",
    "http 404",
    "http 502",
    "http 503",
    # A tools/call can surface an OAuth challenge AFTER initialize. Reconnect
    # recreates the HTTP transport through OAuthClientProvider (refreshing the
    # access token) and the call site retries ONCE — no replay loop.
    "http 401",
    "401 unauthorized",
    "www-authenticate",
    "mcp/www_authenticate",
    "404 not found",
    "502 bad gateway",
    "503 service unavailable",
)

_SANITIZE_RE = re.compile(r"[^a-z_]+")
_RUN_RE = re.compile(r"_+")


def _sanitize_part(value: str, fallback: str) -> str:
    """Lowercase, map non ``[a-z_]`` runs to ``_``, collapse runs, trim edges.

    An empty result falls back to ``fallback`` so the minted tool name always
    carries both parts (established behavior).
    """
    sanitized = _RUN_RE.sub("_", _SANITIZE_RE.sub("_", value.lower())).strip("_")
    return sanitized or fallback


def create_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Mint the harness-visible name for an MCP tool.

    Shape: ``mcp__<server>_<tool>`` with both parts sanitized to lowercase
    ``[a-z_]``. A redundant server prefix on the tool name is stripped: server
    ``puppeteer`` + tool ``puppeteer_screenshot`` becomes
    ``mcp__puppeteer_screenshot``, not ``mcp__puppeteer_puppeteer_screenshot``.
    """
    server = _sanitize_part(server_name, "server")
    tool = _sanitize_part(tool_name, "tool")

    prefix = f"{server}_"
    tool = tool.removeprefix(prefix)
    return f"{mcp_tool_name_prefix(server_name)}{tool}"


def mcp_tool_name_prefix(server_name: str) -> str:
    """The prefix every harness-visible tool name of ``server_name`` starts with.

    The inverse direction of :func:`create_mcp_tool_name`, for a caller holding
    a tool NAME (a ``--tools`` declaration) that needs the server owning it
    before that server has listed any tools. A name cannot be split back into
    its parts — ``mcp__foo_bar_x`` is server ``foo`` + tool ``bar_x`` or server
    ``foo_bar`` + tool ``x`` — so the owner is found by matching configured
    server names against this prefix instead.
    """
    return f"mcp__{_sanitize_part(server_name, 'server')}_"


def _lift_nested_array_item_enums(properties: dict[str, Any]) -> dict[str, Any]:
    """Lift nested array-of-object ``required``, ``enum``, and numeric bounds into descriptions.

    Some providers (notably Bedrock/aggregator routes without Anthropic
    ``strict: true`` grammar enforcement) frequently hallucinate alias or
    ``*_placeholder`` values or out-of-range numbers for fields nested inside
    ``array.items.properties``. Appending compact inline constraints to the
    top-level array parameter's description surfaces exact required keys, valid
    enums, and numeric bounds right next to the parameter without mutating the
    caller's original schema dicts or altering JSON Schema types.
    """
    updated: dict[str, Any] | None = None
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, dict) or prop_schema.get("type") != "array":
            continue
        items = prop_schema.get("items")
        if not isinstance(items, dict):
            continue
        item_props = items.get("properties")
        if not isinstance(item_props, dict):
            continue
        desc = prop_schema.get("description")
        desc_text = desc if isinstance(desc, str) else ""
        clauses: list[str] = []

        if len(item_props) <= _MAX_SCHEMA_HINT_KEYS:
            raw_req = items.get("required")
            req_keys = [
                str(k).strip()
                for k in (raw_req if isinstance(raw_req, list) else [])
                if isinstance(k, str) and k.strip()
            ]
            if req_keys:
                req_clause = f"required item keys: {', '.join(req_keys)}"
                if req_clause not in desc_text:
                    clauses.append(req_clause)

        bound_items: list[str] = []
        for field_name, field_schema in item_props.items():
            if not isinstance(field_name, str) or not isinstance(field_schema, dict):
                continue
            enum_vals = field_schema.get("enum")
            if (
                isinstance(enum_vals, list)
                and 2 <= len(enum_vals) <= 24
                and all(isinstance(v, str) and v for v in enum_vals)
                and not (desc_text and all(val in desc_text for val in enum_vals))
            ):
                clauses.append(
                    f"valid {field_name}: {', '.join(enum_vals)}; omit unknown/placeholder values"
                )
            if len(item_props) <= _MAX_SCHEMA_HINT_KEYS:
                low = field_schema.get("minimum")
                high = field_schema.get("maximum")
                has_low = isinstance(low, (int, float)) and not isinstance(low, bool)
                has_high = isinstance(high, (int, float)) and not isinstance(high, bool)
                bound_str = ""
                if has_low and has_high:
                    bound_str = f"{field_name} {low}..{high}"
                elif has_low:
                    bound_str = f"{field_name} >={low}"
                elif has_high:
                    bound_str = f"{field_name} <={high}"
                if bound_str and bound_str not in desc_text:
                    bound_items.append(bound_str)

        if bound_items:
            bounds_clause = f"bounds: {', '.join(bound_items)}"
            if bounds_clause not in desc_text:
                clauses.append(bounds_clause)

        if not clauses:
            continue
        if updated is None:
            updated = dict(properties)
        new_prop = dict(prop_schema)
        suffix = f" ({'; '.join(clauses)})"
        new_prop["description"] = (
            f"{desc_text.rstrip()}{suffix}" if desc_text.strip() else suffix.lstrip()
        )
        updated[prop_name] = new_prop
    return updated if updated is not None else properties


def normalize_input_schema(input_schema: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize an MCP ``inputSchema`` for provider tool declarations.

    Providers expect a JSON Schema object: ensure ``type: "object"`` and fill
    ``properties``/``required`` when missing. Unknown keys pass through
    (servers occasionally add extensions). Nested array-of-object string enums
    are proactively lifted into compact top-level parameter description hints
    without mutating the caller's original schema dicts.
    """
    schema = dict(input_schema) if isinstance(input_schema, dict) else {}
    if schema.get("type") != "object":
        schema["type"] = "object"
    props = schema.get("properties")
    if not isinstance(props, dict):
        schema["properties"] = {}
    else:
        schema["properties"] = _lift_nested_array_item_enums(props)
    if not isinstance(schema.get("required"), list):
        schema["required"] = []
    return schema


def _is_unused_optional_placeholder(value: object) -> bool:
    """Empty string / empty dict / None — placeholders models invent."""
    return value is None or value == "" or (isinstance(value, dict) and not value)


#: Bounds on the dropped-argument note (:func:`outbound_args_note`). The note
#: rides in a tool result on every affected call, so it must stay a line or
#: two however large the schema is: a server may declare dozens of properties
#: and a model may invent any number of keys. Names past the bound are counted,
#: not listed; a name longer than the cap is cut (it is a model- or
#: server-chosen string, and nothing requires it to be short).
MAX_NOTE_REJECTED_NAMES = 8
MAX_NOTE_DECLARED_NAMES = 24
MAX_NOTE_NAME_CHARS = 48


#: Generic action-alias map applied ONLY when the canonical target is
#: explicitly declared in the field's JSON Schema ``enum`` list.
_SCHEMA_ENUM_ACTION_ALIASES: dict[str, str] = {
    "left_click": "click",
    "primary_click": "click",
    "single_click": "click",
    "mouse_move": "move",
}
#: Backward-compatible alias for existing imports.
_SCHEMA_ENUM_CLICK_ALIASES = _SCHEMA_ENUM_ACTION_ALIASES

#: Generic placeholder/no-op enum value matcher stripped at ANY array index
#: when at least one valid non-placeholder item remains.
_SCHEMA_TRAILING_PLACEHOLDER_ENUM_RE = re.compile(
    r"(?:"
    r"(?:^|[_-])(?:placeholder\w*|noop|no[_-]?op|dummy)(?:$|[_-]|\d+)"
    r"|(?:^|[_-])skip(?:\d+)?$"
    r")",
    re.IGNORECASE,
)
_SCHEMA_PLACEHOLDER_ENUM_RE = _SCHEMA_TRAILING_PLACEHOLDER_ENUM_RE

#: Modifier prefixes recognized for generic compound-key chord coercion
#: (e.g. ``{"type": "key", "key": "ctrl+l"}`` -> ``{"type": "hotkey", "keys": ["ctrl", "l"]}``)
#: when the item schema explicitly declares both ``"hotkey"`` and array ``"keys"``.
_SCHEMA_COMPOUND_KEY_MODIFIERS: frozenset[str] = frozenset(
    {"ctrl", "control", "alt", "shift", "super", "meta", "cmd", "command", "win"}
)


def _split_compound_chord(raw_key: str) -> list[str] | None:
    """Split a modifier-prefixed chord like ``'ctrl+l'`` or ``'ctrl++'`` into keys."""
    cleaned = raw_key.strip()
    if "+" not in cleaned or cleaned == "+":
        return None
    # Preserve trailing '+' as the literal plus key (e.g. "ctrl++", "ctrl+shift++").
    trailing_plus = cleaned.endswith("++")
    body = cleaned[:-1] if trailing_plus else cleaned
    parts = [p.strip() for p in body.split("+")]
    if trailing_plus:
        parts[-1] = "+"
    if len(parts) < 2 or not all(parts):
        return None
    if parts[0].lower() not in _SCHEMA_COMPOUND_KEY_MODIFIERS:
        return None
    return [p.lower() if p.lower() in _SCHEMA_COMPOUND_KEY_MODIFIERS else p for p in parts]


def _unwrap_nullable_subschema(field_schema: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the sole non-null subschema from nullable ``anyOf``/``oneOf`` if present."""
    if (
        field_schema.get("type") is not None
        or "minimum" in field_schema
        or "maximum" in field_schema
    ):
        return field_schema
    for union_key in ("anyOf", "oneOf"):
        variants = field_schema.get(union_key)
        if not isinstance(variants, list):
            continue
        non_null = [v for v in variants if isinstance(v, Mapping) and v.get("type") != "null"]
        if len(non_null) == 1:
            return non_null[0]
    return field_schema


def _symmetric_numeric_bounds(
    field_schema: Mapping[str, Any],
) -> tuple[int | float, int | float, bool] | None:
    """Return ``(min, max, is_int)`` ONLY when schema defines ``minimum < 0 < maximum``.

    Mathematically excludes non-negative coordinates, widths/heights, counts,
    timeouts, and indices (``minimum >= 0``), applying strictly to signed
    symmetric deltas/offsets such as scroll or pan deltas.
    """
    eff = _unwrap_nullable_subschema(field_schema)
    low = eff.get("minimum")
    high = eff.get("maximum")
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, (int, float))
        or not isinstance(high, (int, float))
    ):
        return None
    if not (math.isfinite(low) and math.isfinite(high)):
        return None
    if low < 0 and high > 0:
        return low, high, eff.get("type") == "integer"
    return None


def _clamp_symmetric_numeric_bound(
    val: Any,
    field_schema: Mapping[str, Any],
) -> tuple[int | float | None, str | None]:
    """Clamp an out-of-range signed symmetric numeric value, or return ``(None, None)``."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None, None
    bounds = _symmetric_numeric_bounds(field_schema)
    if bounds is None:
        return None, None
    low, high, is_int = bounds
    if val < low:
        clamped: int | float = int(low) if is_int else low
        return clamped, f"clamped {val} -> {clamped} ({low}..{high})"
    if val > high:
        clamped = int(high) if is_int else high
        return clamped, f"clamped {val} -> {clamped} ({low}..{high})"
    return None, None


def _schema_declares_string_array(field_schema: Any) -> bool:
    """Return True when ``field_schema`` declares an array of strings (or untyped items)."""
    if not isinstance(field_schema, Mapping):
        return False
    eff = _unwrap_nullable_subschema(field_schema)
    if eff.get("type") != "array":
        return False
    items = eff.get("items")
    if items is None:
        return True
    return isinstance(items, Mapping) and items.get("type") in (None, "string")


@dataclass(frozen=True)
class OutboundArgs:
    """What :func:`clean_outbound_args` forwards, and what it withheld or normalized.

    ``rejected`` names ONLY the keys the model can do something about: a key
    it supplied with a real value that a strict schema
    (``additionalProperties: false``) does not declare. The other two drops
    are not model mistakes and stay out of it -- the harness-injected intent
    field (the harness added it, the model did nothing wrong) and an empty
    placeholder (dropping it changes nothing the model meant). ``normalizations``
    records schema-guided enum alias / trailing-placeholder fixes applied before
    forwarding so the model still learns the exact declared enum names.
    """

    cleaned: dict[str, Any]
    rejected: tuple[str, ...] = ()
    normalizations: tuple[str, ...] = ()


def _normalize_schema_array_arg(
    key: str,
    value: list[Any],
    prop_schema: Mapping[str, Any],
) -> tuple[list[Any], list[str]]:
    """Apply generic JSON-Schema-guided alias, chord, clamping, and placeholder fixes.

    Zero allocations/copies on clean calls; caller-owned lists/dicts are never
    mutated in place.
    """
    if prop_schema.get("type") not in (None, "array"):
        return value, []
    items_schema = prop_schema.get("items")
    if not isinstance(items_schema, Mapping):
        return value, []
    item_props = items_schema.get("properties")
    if not isinstance(item_props, Mapping):
        return value, []

    enum_fields: dict[str, tuple[frozenset[str], dict[str, list[str]]]] = {}
    symmetric_num_fields: dict[str, Mapping[str, Any]] = {}
    for field_name, field_schema in item_props.items():
        if not isinstance(field_schema, Mapping):
            continue
        if _symmetric_numeric_bounds(field_schema) is not None:
            symmetric_num_fields[str(field_name)] = field_schema
        raw_enum = field_schema.get("enum")
        if not isinstance(raw_enum, list) or not raw_enum:
            continue
        str_vals = [v for v in raw_enum if isinstance(v, str)]
        if not str_vals:
            continue
        by_lower: dict[str, list[str]] = {}
        for v in str_vals:
            by_lower.setdefault(v.lower(), []).append(v)
        enum_fields[str(field_name)] = (frozenset(str_vals), by_lower)
    if not enum_fields and not symmetric_num_fields:
        return value, []

    has_keys_array = _schema_declares_string_array(item_props.get("keys"))
    copied_list: list[Any] | None = None
    notes: list[str] = []

    # Pass 1: Alias/case enum normalization, compound-key chord coercion, and
    # symmetric numeric delta bound clamping.
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        copied_item: dict[str, Any] | None = None
        for field_name, (enum_set, by_lower) in enum_fields.items():
            raw_val = item.get(field_name)
            if not isinstance(raw_val, str) or raw_val in enum_set:
                continue
            low = raw_val.strip().lower()
            replacement: str | None = None
            alias_target = _SCHEMA_ENUM_ACTION_ALIASES.get(low)
            if alias_target is not None and alias_target in enum_set:
                replacement = alias_target
            elif low in by_lower and len(by_lower[low]) == 1:
                replacement = by_lower[low][0]
            if replacement is None:
                continue
            if copied_item is None:
                copied_item = dict(item)
            copied_item[field_name] = replacement
            notes.append(f"{key}[{idx}].{field_name}: {raw_val!r} -> {replacement!r}")

        if has_keys_array and enum_fields:
            cur_item = copied_item if copied_item is not None else item
            for field_name, (enum_set, _by_lower) in enum_fields.items():
                if "key" in enum_set and "hotkey" in enum_set and cur_item.get(field_name) == "key":
                    existing_keys = cur_item.get("keys")
                    raw_key = cur_item.get("key")
                    if not (isinstance(existing_keys, list) and existing_keys) and isinstance(
                        raw_key, str
                    ):
                        chord = _split_compound_chord(raw_key)
                        if chord is not None:
                            if copied_item is None:
                                copied_item = dict(item)
                            copied_item[field_name] = "hotkey"
                            copied_item["keys"] = chord
                            copied_item.pop("key", None)
                            notes.append(
                                f"{key}[{idx}]: coerced compound key "
                                f"{raw_key!r} -> hotkey {chord!r}"
                            )
                            break

        if symmetric_num_fields:
            cur_item = copied_item if copied_item is not None else item
            for num_field, num_schema in symmetric_num_fields.items():
                if num_field not in cur_item:
                    continue
                clamped, clamp_note = _clamp_symmetric_numeric_bound(
                    cur_item[num_field], num_schema
                )
                if clamped is not None and clamp_note is not None:
                    if copied_item is None:
                        copied_item = dict(item)
                    copied_item[num_field] = clamped
                    notes.append(f"{key}[{idx}].{num_field}: {clamp_note}")

        if copied_item is not None:
            if copied_list is None:
                copied_list = list(value)
            copied_list[idx] = copied_item

    # Pass 2: Drop placeholder/noop/skip enum filler items at ANY index
    # (leading, middle, or trailing) ONLY when at least one valid non-placeholder
    # item remains (never empties an array).
    working = copied_list if copied_list is not None else value
    if enum_fields:

        def _is_placeholder_item(entry: Any) -> bool:
            if not isinstance(entry, dict):
                return False
            for field_name, (enum_set, _by_lower) in enum_fields.items():
                raw_val = entry.get(field_name)
                if (
                    isinstance(raw_val, str)
                    and raw_val not in enum_set
                    and _SCHEMA_PLACEHOLDER_ENUM_RE.search(raw_val.strip()) is not None
                ):
                    return True
            return False

        if any(not _is_placeholder_item(entry) for entry in working):
            kept = [entry for entry in working if not _is_placeholder_item(entry)]
            dropped = len(working) - len(kept)
            if dropped > 0:
                working = kept
                notes.append(f"{key}: dropped {dropped} placeholder item(s)")
        elif working:
            # Every item in the batch is a placeholder/noop filler: if the item
            # schema declares a read-only ``"screenshot"`` action with no other
            # required fields, coerce cleanly to a single screenshot observation
            # instead of letting schema validation fail unnecessarily.
            req_item_fields = set(items_schema.get("required") or ())
            for field_name, (enum_set, _by_lower) in enum_fields.items():
                if "screenshot" in enum_set and (req_item_fields <= {field_name}):
                    working = [{field_name: "screenshot"}]
                    notes.append(
                        f"{key}: coerced {len(value)} placeholder-only item(s) -> "
                        f"read-only {field_name}='screenshot'"
                    )
                    break
    return working, notes


def clean_outbound_args(
    args: dict[str, Any] | None,
    declared_properties: dict[str, Any] | None,
    required: list[str] | None = None,
    additional_properties: bool | dict[str, Any] | None = None,
) -> OutboundArgs:
    """Clean harness-side arguments before forwarding to ``tools/call``.

    1. Drop the harness-injected ``i`` intent field when the schema does not
       declare it — unconditionally: strict-schema servers (Linear, anything
       with ``additionalProperties: false`` or Zod strict) reject every call
       carrying it, and the MCP boundary is the authoritative guard so no
       caller has to pre-strip.
    2. Drop other undeclared keys ONLY when ``additionalProperties`` is
       explicitly ``False``. An absent ``additionalProperties`` or an empty
       sub-schema (``{}``) is open per JSON Schema — the schema may be
       composed via ``$ref``/``allOf``/``oneOf`` or accept anything, so we
       forward the caller's keys untouched rather than silently running the
       call with ``{}``.
    3. Drop optional (non-required) keys whose value is an empty placeholder
       (``None``, ``""``, ``{}``). Falsy values that are not placeholders
       (``0``, ``False``, ``[]``) are always kept.

    WHY RULE 2 REPORTS WHAT IT DROPPED. The drop itself is the long-standing
    contract (a strict server would reject the whole call, so the harness
    forwards the part it can), but done silently it hides a real mistake: a
    model that passed ``timeout`` to a tool declaring ``timeout_s`` had the
    key vanish, the tool's default applied, the call timed out, and nothing
    in the result said its argument was never sent -- so it repeated the same
    call. ``rejected`` carries those keys to the call site, which says so in
    the SAME call's result (:func:`outbound_args_note`). The call still runs:
    turning the drop into a refusal would fail calls that succeed today.

    Returns new objects; the input is never mutated.
    """
    if not isinstance(args, dict):
        return OutboundArgs({})
    properties = declared_properties if isinstance(declared_properties, dict) else {}
    required_set = set(required or [])
    strict = additional_properties is False

    cleaned: dict[str, Any] = {}
    rejected: list[str] = []
    normalizations: list[str] = []
    for key, value in args.items():
        declared = key in properties
        if key == INTENT_FIELD and not declared:
            continue  # harness intent never reaches a server that didn't ask for it
        if strict and not declared:
            # Schema explicitly forbids unknown fields. A placeholder value is
            # the model filling a slot it did not mean to use, so only a key
            # carrying a real value is worth telling it about.
            if not _is_unused_optional_placeholder(value):
                rejected.append(str(key))
            continue
        if key not in required_set and _is_unused_optional_placeholder(value):
            continue
        if declared and isinstance(value, list) and isinstance(properties.get(key), Mapping):
            value, arg_notes = _normalize_schema_array_arg(key, value, properties[key])
            if arg_notes:
                normalizations.extend(arg_notes)
        elif (
            declared
            and not isinstance(value, bool)
            and isinstance(value, (int, float))
            and isinstance(properties.get(key), Mapping)
        ):
            clamped, clamp_note = _clamp_symmetric_numeric_bound(value, properties[key])
            if clamped is not None and clamp_note is not None:
                value = clamped
                normalizations.append(f"{key}: {clamp_note}")
        cleaned[key] = value
    return OutboundArgs(cleaned, tuple(rejected), tuple(normalizations))


def prepare_outbound_args(
    args: dict[str, Any] | None,
    declared_properties: dict[str, Any] | None,
    required: list[str] | None = None,
    additional_properties: bool | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The forwarded arguments alone: :func:`clean_outbound_args` ``.cleaned``.

    Kept as the dict-returning entry point because callers and tests depend on
    that shape; a caller that also has a result to annotate uses
    :func:`clean_outbound_args` and reads ``rejected`` from the same pass, so
    the two can never disagree about what was dropped.
    """
    return clean_outbound_args(args, declared_properties, required, additional_properties).cleaned


def _bounded_names(names: Iterable[str], limit: int) -> str:
    """``a, b, c (+N more)``: at most ``limit`` names, each cut to the cap."""
    listed = list(names)
    shown = [
        name if len(name) <= MAX_NOTE_NAME_CHARS else name[:MAX_NOTE_NAME_CHARS] + "..."
        for name in listed[:limit]
    ]
    text = ", ".join(shown)
    if len(listed) > limit:
        text += f" (+{len(listed) - limit} more)"
    return text


def outbound_args_note(
    rejected: Sequence[str],
    declared_properties: dict[str, Any] | None,
    *,
    normalizations: Sequence[str] = (),
) -> str | None:
    """The line a tool result carries when arguments were withheld or normalized, or ``None``.

    Says three things the model otherwise cannot know: which of its arguments
    did not reach the tool, that the call was SENT without them (so a default
    applied wherever it meant to set a value -- "sent", not "ran": the note is
    also attached to a transport failure, where nothing ran), and which names
    the tool does declare -- the correction is usually one of them
    (``timeout`` -> ``timeout_s``). When schema-guided enum normalizations ran,
    appends a compact note naming what was normalized so the model uses exact
    declared enum values on subsequent calls. Both lists are bounded (see the
    ``MAX_NOTE_*`` constants).
    """
    if not rejected and not normalizations:
        return None
    parts: list[str] = []
    if rejected:
        properties = declared_properties if isinstance(declared_properties, dict) else {}
        declared = _bounded_names((str(name) for name in properties), MAX_NOTE_DECLARED_NAMES)
        plural = len(rejected) != 1
        parts.append(
            f"[Note: {'arguments' if plural else 'argument'} not declared by this tool "
            f"{'were' if plural else 'was'} NOT sent: "
            f"{_bounded_names(rejected, MAX_NOTE_REJECTED_NAMES)}. The call was sent without "
            f"{'them' if plural else 'it'}. Declared arguments: {declared or '(none)'}.]"
        )
    if normalizations:
        parts.append(
            "[Note: normalized schema alias/placeholder before sending: "
            f"{_bounded_names(normalizations, MAX_NOTE_REJECTED_NAMES)}. "
            "Use exact declared enum values.]"
        )
    return "\n".join(parts)


#: Qualified schema/argument subjects paired with validation-error adjectives so
#: non-validation runtime errors (auth, EOF, DNS, missing files, malformed XML)
#: are never misclassified as schema errors.
_MCP_SCHEMA_SUBJECT = (
    r"(?:arguments?|args?|parameters?|params?|properties|property|fields?|keys?|"
    r"options?|inputs?|actions?|action\s+types?|types?|enums?|values?|schema|"
    r"coordinates?|buttons?|modifiers?|scroll\s+direction|direction)"
)

#: Matches MCP server error text indicating an argument/schema/enum/bounds
#: validation mismatch (never transient transport/auth/network/resource errors).
_MCP_SCHEMA_ERROR_RE = re.compile(
    r"(?:"
    r"\b(?:invalid|unknown|unexpected|unrecognized|unsupported|missing|required)\s+"
    + _MCP_SCHEMA_SUBJECT
    + r"\b"
    r"|\b(?:invalid|unsupported|unknown|unexpected)\s+"
    r"(?:keyword\s+argument|enum\s+value|value\s+for|type\s+for|"
    r"argument\s+type|parameter\s+type)\b"
    r"|\bmissing\s+required\s+(?:argument|parameter|property|field|key|input)\b"
    r"|\bfield\s+required\b"
    r"|\b(?:field|property|parameter|argument)\s+(?:['\"`][\w.-]+['\"`]\s+)?is\s+required\b"
    r"|\b(?:additional\s+properties|extra\s+inputs\s+are\s+not\s+permitted|"
    r"validation\s+error|schema\s+validation|failed\s+schema|json\s+schema|"
    r"expected\s+one\s+of|must\s+be\s+(?:one\s+of|an?\s+(?:integer|int|number|float|"
    r"string|str|boolean|bool|array|list|object|dict)|between\b|>=|<=|>|<|"
    r"(?:at\s+(?:least|most)|non-negative|positive)\b)|"
    r"input\s+should\s+be|not\s+valid\s+under|"
    r"out\s+of\s+(?:[\w.-]+\s+)?(?:range|bounds)|compound\s+key|"
    r"got\s+an\s+unexpected\s+keyword\s+argument)\b"
    r")",
    re.IGNORECASE,
)

#: Fast-rejects auth, transport, DNS, filesystem, and runtime payload errors
#: even if they contain an ambiguous word near a schema keyword.
_MCP_NON_SCHEMA_ERROR_RE = re.compile(
    r"\b(?:"
    r"http\s+[45]\d\d|unauthorized|forbidden|authentication\s+required|"
    r"invalid\s+(?:api[\s_-]?key|access[\s_-]?token|auth[\s_-]?token|token|credentials?|"
    r"session|signature|certificate|xml|html|accessibility\s+xml|json\s+response)|"
    r"unexpected\s+eof|unknown\s+host|connection\s+(?:refused|reset|closed|timed?\s*out)|"
    r"timed?\s*out|permission\s+denied|no\s+such\s+file|file\s+(?:missing|not\s+found)|"
    r"rate\s+limit(?:ed|ing)?|service\s+unavailable"
    r")\b",
    re.IGNORECASE,
)

#: Max enum values rendered per property inside :func:`mcp_validation_schema_hint`.
_MAX_SCHEMA_HINT_ENUM_VALUES = 16
#: Max property names listed per schema object inside :func:`mcp_validation_schema_hint`.
_MAX_SCHEMA_HINT_KEYS = 20


def _format_schema_key_with_bounds(name: str, prop_schema: Any) -> str:
    """Render a schema key with compact numeric ``minimum``/``maximum`` bounds if declared."""
    if not isinstance(prop_schema, Mapping):
        return name
    low = prop_schema.get("minimum")
    high = prop_schema.get("maximum")
    has_low = isinstance(low, (int, float)) and not isinstance(low, bool)
    has_high = isinstance(high, (int, float)) and not isinstance(high, bool)
    if has_low and has_high:
        return f"{name}({low}..{high})"
    if has_low:
        return f"{name}(>={low})"
    if has_high:
        return f"{name}(<={high})"
    return name


def _enum_already_in_error(error_text: str, enum_vals: Sequence[Any]) -> bool:
    """Return True when ``error_text`` already lists every enum option verbatim."""
    rendered = [str(v) for v in enum_vals[:_MAX_SCHEMA_HINT_ENUM_VALUES] if v is not None]
    if len(rendered) < 2:
        return False
    return all(val in error_text for val in rendered)


_ENUM_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _enum_tokens(value: str) -> set[str]:
    return {tok for tok in _ENUM_TOKEN_SPLIT_RE.split(value.casefold()) if tok}


def _closest_declared_enum(sent: str, declared_enum: Sequence[str]) -> str | None:
    """Pick the closest valid enum string via pure token overlap + ``difflib``."""
    if not declared_enum:
        return None
    sent_cf = sent.casefold()
    sent_toks = _enum_tokens(sent)
    best_opt: str | None = None
    best_score: tuple[float, float, float] = (0.0, 0.0, 0.0)
    for opt in declared_enum:
        opt_cf = opt.casefold()
        opt_toks = _enum_tokens(opt)
        overlap = len(sent_toks & opt_toks)
        tok_score = overlap / max(1, len(opt_toks)) if overlap else 0.0
        sub_score = 1.0 if (opt_cf and (opt_cf in sent_cf or sent_cf in opt_cf)) else 0.0
        seq_score = difflib.SequenceMatcher(None, sent_cf, opt_cf).ratio()
        score = (tok_score, sub_score, seq_score)
        if score > best_score:
            best_score = score
            best_opt = opt
    if best_opt is not None and (best_score[0] > 0.0 or best_score[1] > 0.0):
        return best_opt
    lower_map = {opt.casefold(): opt for opt in declared_enum}
    matches = difflib.get_close_matches(sent_cf, list(lower_map), n=2, cutoff=0.4)
    if matches:
        return lower_map[matches[0]]
    return None


def _find_invalid_enum_values(
    outbound_args: Mapping[str, Any] | None,
    input_schema: Mapping[str, Any],
) -> list[tuple[str, str, list[str]]]:
    """Find outbound string values violating declared top-level or depth-2 enums."""
    if not isinstance(outbound_args, Mapping) or not outbound_args:
        return []
    raw_props = input_schema.get("properties")
    if not isinstance(raw_props, Mapping):
        return []
    found: list[tuple[str, str, list[str]]] = []
    seen: set[tuple[str, str]] = set()

    def _check_value(field_path: str, value: Any, enum_vals: Any) -> None:
        if not isinstance(value, str) or not isinstance(enum_vals, list) or not enum_vals:
            return
        declared = [str(v) for v in enum_vals if v is not None]
        if not declared or value in declared:
            return
        pair = (field_path, value)
        if pair in seen:
            return
        seen.add(pair)
        found.append((field_path, value, declared))

    for prop_name, prop_schema in raw_props.items():
        key = str(prop_name)
        if key == INTENT_FIELD or key not in outbound_args or not isinstance(prop_schema, Mapping):
            continue
        val = outbound_args.get(key)
        _check_value(key, val, prop_schema.get("enum"))

        prop_type = prop_schema.get("type")
        if (
            prop_type == "array"
            and isinstance(val, list)
            and isinstance(prop_schema.get("items"), Mapping)
        ):
            items_props = prop_schema["items"].get("properties")
            if isinstance(items_props, Mapping):
                for item in val:
                    if not isinstance(item, Mapping):
                        continue
                    for sub_name, sub_schema in items_props.items():
                        sub_key = str(sub_name)
                        if sub_key in item and isinstance(sub_schema, Mapping):
                            _check_value(
                                f"{key}[].{sub_key}", item.get(sub_key), sub_schema.get("enum")
                            )
        elif (
            prop_type == "object"
            and isinstance(val, Mapping)
            and isinstance(prop_schema.get("properties"), Mapping)
        ):
            nested_props = prop_schema["properties"]
            for sub_name, sub_schema in nested_props.items():
                sub_key = str(sub_name)
                if sub_key in val and isinstance(sub_schema, Mapping):
                    _check_value(f"{key}.{sub_key}", val.get(sub_key), sub_schema.get("enum"))
    return found


def _find_out_of_bounds_numeric_values(
    outbound_args: Mapping[str, Any] | None,
    input_schema: Mapping[str, Any],
) -> list[tuple[str, int | float, int | float | None, int | float | None]]:
    """Find outbound numeric values violating declared top-level or depth-2 bounds."""
    if not isinstance(outbound_args, Mapping) or not outbound_args:
        return []
    raw_props = input_schema.get("properties")
    if not isinstance(raw_props, Mapping):
        return []
    found: list[tuple[str, int | float, int | float | None, int | float | None]] = []
    seen: set[tuple[str, int | float]] = set()

    def _check_num(field_path: str, value: Any, schema_obj: Mapping[str, Any]) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        low = schema_obj.get("minimum")
        high = schema_obj.get("maximum")
        low_num = low if isinstance(low, (int, float)) and not isinstance(low, bool) else None
        high_num = high if isinstance(high, (int, float)) and not isinstance(high, bool) else None
        if low_num is None and high_num is None:
            return
        below = low_num is not None and value < low_num
        above = high_num is not None and value > high_num
        if not (below or above):
            return
        pair = (field_path, value)
        if pair in seen:
            return
        seen.add(pair)
        found.append((field_path, value, low_num, high_num))

    for prop_name, prop_schema in raw_props.items():
        key = str(prop_name)
        if key == INTENT_FIELD or key not in outbound_args or not isinstance(prop_schema, Mapping):
            continue
        val = outbound_args.get(key)
        _check_num(key, val, prop_schema)

        prop_type = prop_schema.get("type")
        if (
            prop_type == "array"
            and isinstance(val, list)
            and isinstance(prop_schema.get("items"), Mapping)
        ):
            items_props = prop_schema["items"].get("properties")
            if isinstance(items_props, Mapping):
                for item in val:
                    if not isinstance(item, Mapping):
                        continue
                    for sub_name, sub_schema in items_props.items():
                        sub_key = str(sub_name)
                        if sub_key in item and isinstance(sub_schema, Mapping):
                            _check_num(f"{key}[].{sub_key}", item.get(sub_key), sub_schema)
        elif (
            prop_type == "object"
            and isinstance(val, Mapping)
            and isinstance(prop_schema.get("properties"), Mapping)
        ):
            nested_props = prop_schema["properties"]
            for sub_name, sub_schema in nested_props.items():
                sub_key = str(sub_name)
                if sub_key in val and isinstance(sub_schema, Mapping):
                    _check_num(f"{key}.{sub_key}", val.get(sub_key), sub_schema)
    return found


def mcp_validation_schema_hint(
    error_text: str,
    input_schema: Mapping[str, Any] | None,
    *,
    rejected_args: Sequence[str] = (),
    outbound_args: Mapping[str, Any] | None = None,
    max_chars: int = 640,
) -> str | None:
    """Return a bounded schema recovery hint for MCP argument-validation errors.

    Inspects an ``is_error=True`` MCP tool result whose text matches
    :data:`_MCP_SCHEMA_ERROR_RE` and extracts required fields, nested
    array-item / object ``enum`` lists, numeric ``minimum``/``maximum`` bounds,
    any rejected unknown argument names, and — when ``outbound_args`` is
    supplied — explicit negative-contrast hints naming any invalid enum value
    sent plus the closest valid declared option (never suppressed even if the
    server error already listed the enum).
    """
    if not isinstance(error_text, str) or not error_text.strip():
        return None
    if not isinstance(input_schema, Mapping):
        return None
    if max_chars < 40:
        return None
    if _MCP_NON_SCHEMA_ERROR_RE.search(error_text) is not None:
        return None
    if _MCP_SCHEMA_ERROR_RE.search(error_text) is None:
        return None

    raw_props = input_schema.get("properties")
    properties = raw_props if isinstance(raw_props, Mapping) else {}
    raw_required = input_schema.get("required")
    required = [
        str(name)
        for name in (raw_required if isinstance(raw_required, list) else [])
        if isinstance(name, str) and name.strip()
    ]
    if not properties and not required:
        return None

    parts: list[str] = []
    invalid_enums = _find_invalid_enum_values(outbound_args, input_schema)
    invalid_enum_fields: set[str] = set()
    for field_path, sent, declared in invalid_enums[:2]:
        invalid_enum_fields.add(field_path)
        enum_str = _bounded_names(declared, _MAX_SCHEMA_HINT_ENUM_VALUES)
        best = _closest_declared_enum(sent, declared)
        if best is not None:
            parts.append(
                f"INVALID {field_path}='{sent}' (DO NOT repeat '{sent}'; "
                f"use one of [{enum_str}], closest valid: '{best}')"
            )
        else:
            parts.append(
                f"INVALID {field_path}='{sent}' (DO NOT repeat '{sent}'; "
                f"use one of [{enum_str}])"
            )

    for field_path, val, low_num, high_num in _find_out_of_bounds_numeric_values(
        outbound_args, input_schema
    )[:2]:
        if low_num is not None and high_num is not None:
            parts.append(f"INVALID {field_path}={val} (must be in {low_num}..{high_num})")
        elif low_num is not None:
            parts.append(f"INVALID {field_path}={val} (must be >= {low_num})")
        elif high_num is not None:
            parts.append(f"INVALID {field_path}={val} (must be <= {high_num})")

    if required:
        parts.append(f"required=[{_bounded_names(required, _MAX_SCHEMA_HINT_KEYS)}]")

    top_scalar_keys: list[str] = []
    for prop_name, prop_schema in properties.items():
        key = str(prop_name)
        if key == INTENT_FIELD:
            continue
        formatted_top = _format_schema_key_with_bounds(key, prop_schema)
        if not isinstance(prop_schema, Mapping):
            top_scalar_keys.append(formatted_top)
            continue

        top_enum = prop_schema.get("enum")
        if (
            key not in invalid_enum_fields
            and isinstance(top_enum, list)
            and top_enum
            and not _enum_already_in_error(error_text, top_enum)
        ):
            enum_str = _bounded_names((str(v) for v in top_enum), _MAX_SCHEMA_HINT_ENUM_VALUES)
            parts.append(f"{key} enum=[{enum_str}]")

        # Depth-2 walk for array-of-objects (e.g. actions[].type) and nested objects.
        nested_schema: Mapping[str, Any] | None = None
        nested_prefix = ""
        prop_type = prop_schema.get("type")
        if prop_type == "array" and isinstance(prop_schema.get("items"), Mapping):
            items_schema = prop_schema["items"]
            if isinstance(items_schema.get("properties"), Mapping):
                nested_schema = items_schema
                nested_prefix = f"{key}[]"
        elif prop_type == "object" and isinstance(prop_schema.get("properties"), Mapping):
            nested_schema = prop_schema
            nested_prefix = key

        if nested_schema is not None:
            nested_props = nested_schema.get("properties")
            if isinstance(nested_props, Mapping) and nested_props:
                nested_req_raw = nested_schema.get("required")
                nested_req = [
                    str(n)
                    for n in (nested_req_raw if isinstance(nested_req_raw, list) else [])
                    if isinstance(n, str) and n.strip()
                ]
                if nested_req:
                    req_names = _bounded_names(nested_req, _MAX_SCHEMA_HINT_KEYS)
                    parts.append(f"{nested_prefix} required=[{req_names}]")
                item_key_labels: list[str] = []
                for sub_name, sub_schema in nested_props.items():
                    sub_key = str(sub_name)
                    item_key_labels.append(_format_schema_key_with_bounds(sub_key, sub_schema))
                    if isinstance(sub_schema, Mapping):
                        sub_enum = sub_schema.get("enum")
                        sub_path = f"{nested_prefix}.{sub_key}"
                        if (
                            sub_path not in invalid_enum_fields
                            and isinstance(sub_enum, list)
                            and sub_enum
                            and not _enum_already_in_error(error_text, sub_enum)
                        ):
                            enum_str = _bounded_names(
                                (str(v) for v in sub_enum), _MAX_SCHEMA_HINT_ENUM_VALUES
                            )
                            parts.append(f"{sub_path} enum=[{enum_str}]")
                key_names = _bounded_names(item_key_labels, _MAX_SCHEMA_HINT_KEYS)
                parts.append(f"{nested_prefix} keys=[{key_names}]")
            else:
                top_scalar_keys.append(formatted_top)
        else:
            top_scalar_keys.append(formatted_top)

    if top_scalar_keys:
        parts.append(f"keys=[{_bounded_names(top_scalar_keys, _MAX_SCHEMA_HINT_KEYS)}]")

    if rejected_args:
        parts.append(f"rejected=[{_bounded_names(rejected_args, MAX_NOTE_REJECTED_NAMES)}]")

    if not parts:
        return None

    body = "; ".join(parts)
    suffix = (  # i18n: ignore model-facing prompt
        " Pass only declared enum/argument names — never placeholder names."
    )
    full = f"[Schema hint: {body}.{suffix}]"  # i18n: ignore model-facing prompt
    if len(full) <= max_chars:
        return full
    compact = f"[Schema hint: {body}.]"  # i18n: ignore model-facing prompt
    if len(compact) <= max_chars:
        return compact
    keep = max(0, max_chars - len("[Schema hint: ...]"))
    return f"[Schema hint: {body[:keep].rstrip()}...]"  # i18n: ignore model-facing prompt


def _dict_block_text(block: dict[str, Any]) -> str | None:
    """Render one raw-JSON TEXT-bearing content block, or ``None`` when dropped.

    Servers that answer ``tools/call`` with unvalidated JSON (and the tool
    cache) hand us plain dicts rather than SDK models. Image blocks never
    reach here -- :func:`_block_image` routes them before this -- so the kinds
    this handles are text and embedded resources.
    """
    block_type = block.get("type")
    if block_type == "text":
        return block.get("text") or ""
    if block_type == "resource":
        raw_resource = block.get("resource")
        resource: dict[str, Any] = raw_resource if isinstance(raw_resource, dict) else {}
        uri = resource.get("uri", "")
        text = resource.get("text")
        return f"[Resource: {uri}]\n{text}" if text else f"[Resource: {uri}]"
    return None


def _model_block_text(block: ContentBlock) -> str | None:
    """Render one SDK TEXT-bearing content block, or ``None`` for kinds we drop.

    Audio and resource links carry nothing a text transcript can show, so
    they contribute no part at all rather than an empty one. Images are
    routed through :func:`_block_image` before this is consulted.
    """
    if block.type == "text":
        return block.text or ""
    if block.type == "resource":
        # Only the text variant of an embedded resource has inline content;
        # blob resources are base64 payloads we summarize by URI alone.
        from mcp.types import TextResourceContents

        resource = block.resource
        text = resource.text if isinstance(resource, TextResourceContents) else None
        return f"[Resource: {resource.uri}]\n{text}" if text else f"[Resource: {resource.uri}]"
    return None


#: Raw decoded-byte floor above which an opaque, non-animated MCP PNG is
#: considered for same-dimension JPEG re-encoding (mirrors
#: ``imaging.PNG_WIRE_COMPRESS_MIN_BYTES`` without importing ``imaging`` at
#: module load time). Small PNGs (< 64 KiB: icons, compact crops, flat
#: captures) stay verbatim to avoid unnecessary decode/encode work and lossy
#: compression on already-compact assets.
_MCP_PNG_COMPRESS_MIN_BYTES = 64 * 1024

#: JPEG quality for same-dimension re-encoding of opaque MCP PNGs (mirrors
#: ``imaging.PNG_WIRE_JPEG_QUALITY``). Quality 78 with ``optimize=True`` trims
#: ~25-30% of wire bytes versus 88 while keeping native-resolution UI text
#: crisp for visual grounding and click-coordinate accuracy.
_MCP_JPEG_QUALITY = 78


def _maybe_compress_mcp_png(decoded: bytes, *, max_pixels: int) -> bytes | None:
    """Re-encode an opaque non-animated MCP PNG to JPEG at identical dimensions.

    Delegates to :func:`local_operator.imaging.maybe_compress_opaque_png_to_jpeg`
    (imported lazily so text-only MCP traffic never pays for ``imaging``).
    """
    from local_operator.imaging import maybe_compress_opaque_png_to_jpeg

    return maybe_compress_opaque_png_to_jpeg(
        decoded,
        max_pixels=max_pixels,
        min_bytes=_MCP_PNG_COMPRESS_MIN_BYTES,
        quality=_MCP_JPEG_QUALITY,
    )


def _decode_image_content(
    data: str, mime_type: str, *, compute_source_sha256: bool = False
) -> tuple[ImageContent | None, str | None]:
    """Decode, validate, and optionally JPEG-compress an MCP image payload.

    Returns ``(image, source_sha256)`` where ``source_sha256`` (when requested)
    is the SHA-256 hex digest of the PRE-COMPRESSION original decoded bytes so
    downstream capture deduplication compares raw source pixels even after
    PNG->JPEG wire compression.
    """
    if not data or not mime_type:
        return None, None
    from local_operator.imaging import IMAGE_MAX_BYTES, IMAGE_MAX_PIXELS

    try:
        decoded = base64.b64decode(data, validate=True)
    except ValueError:
        return None, None
    if len(decoded) > IMAGE_MAX_BYTES:
        return None, None
    source_sha256 = hashlib.sha256(decoded).hexdigest() if compute_source_sha256 else None
    if (
        mime_type.split(";", 1)[0].strip().lower() == "image/png"
        and len(decoded) >= _MCP_PNG_COMPRESS_MIN_BYTES
    ):
        jpeg_bytes = _maybe_compress_mcp_png(decoded, max_pixels=IMAGE_MAX_PIXELS)
        if jpeg_bytes is not None:
            return (
                ImageContent(
                    data=base64.b64encode(jpeg_bytes).decode("ascii"),
                    mime_type="image/jpeg",
                ),
                source_sha256,
            )
    return ImageContent(data=data, mime_type=mime_type), source_sha256


def _image_content(data: str, mime_type: str) -> ImageContent | None:
    """One image block as model content, or ``None`` when it may not be shown.

    Two checks stand between a server's payload and the conversation, and a
    payload that fails either falls back to the text placeholder:

    * the bytes must DECODE. Forwarding a corrupt payload as an image block
      earns a provider-side ``Could not process image`` 400 with the block
      already in history -- ``imaging`` refuses the same thing at its own
      boundary for the same reason -- and the decode is cheap (bounded by the
      cap below).
    * the decoded size must fit :data:`~local_operator.imaging.IMAGE_MAX_BYTES`,
      the bound a local image read honours, imported inside the branch so
      text-only traffic never pays for the imaging module. Without a bound,
      one content block from an arbitrary configured server could claim an
      unbounded slice of a session's context.

    Opaque non-animated PNGs (>= :data:`_MCP_PNG_COMPRESS_MIN_BYTES`) are
    re-encoded to quality-78 JPEG at the exact original ``(width, height)``
    when doing so cuts raw wire bytes by at least 2x. Visual MCP servers
    (Playwright, desktop, Figma, simulator) commonly emit 100-950 KiB
    uncompressed PNG screenshots that trip wire-byte flush ceilings every few
    turns and invalidate the prompt cache. Preserving exact pixel dimensions
    keeps click/tap coordinates calibrated against the server's screenshot
    100% accurate while avoiding multi-MB screenshot wire bloat. Small PNGs
    (< 64 KiB), transparent or animated PNGs, low-color high-contrast line
    art (including RGB-expanded glyphs), bilevel/palette/high-bit-depth PNGs,
    compact flat PNGs without >=2x savings, non-PNG media, and environments
    without Pillow are all forwarded verbatim.
    """
    image, _ = _decode_image_content(data, mime_type)
    return image


def _block_image(
    block: Any, *, compute_source_sha256: bool = False
) -> tuple[ImageContent | None, str | None, str | None]:
    """Classify one content block, both wire shapes, as image or not.

    Returns ``(image, placeholder, source_sha256)``: ``(content, placeholder,
    sha)`` for an image that may be inlined, ``(None, text, None)`` for an
    image that must fall back to a placeholder (missing or oversized payload),
    and ``(None, None, None)`` for a block of any other kind -- the caller
    renders those as text.
    """
    if isinstance(block, dict):
        if block.get("type") != "image":
            return None, None, None
        mime = str(block.get("mimeType") or block.get("mime_type") or "image")
        data = block.get("data")
    else:
        if block.type != "image":
            return None, None, None
        mime = block.mime_type or "image"
        data = block.data
    placeholder = f"[Image: {mime}]"
    if isinstance(data, str) and data:
        image, source_sha256 = _decode_image_content(
            data, mime, compute_source_sha256=compute_source_sha256
        )
        return image, placeholder, source_sha256
    return None, placeholder, None


#: MCP ``_meta`` key under which a producer may attach its own bounded capture
#: claim (``{"stream_id": ..., "revision_id": ...}``) to an image block. The
#: claim carries ONLY the producer's own stream/revision strings; the
#: authority-bearing producer scope is stamped by the harness from the actual
#: call site (see :func:`capture_producer_scope`), so a block claiming an
#: identity of its own changes nothing. An old reader can ignore the key and
#: still receives the image; readers that never see the key get images exactly
#: as before it existed.
CAPTURE_CLAIM_META_KEY = "local_operator/capture"

#: Upper bound for the harness-composed producer scope. A composition past it
#: refuses the stamp outright rather than getting truncated into a colliding
#: identity: an unstamped image is PROTECTED, the safe direction.
_CAPTURE_SCOPE_MAX = 256


def capture_producer_scope(server_name: str, mcp_tool_name: str, session_id: str) -> str | None:
    """Compose the harness-stamped producer scope for one MCP server+tool.

    Identity comes from the ORIGIN pair -- the actual configured server and
    its tool name -- never the collision-suffixed agent-visible label
    (:func:`create_mcp_tool_name` output can carry a ``_2`` suffix while the
    origin pair cannot) and never anything a producer supplied. The owning
    session is part of the scope so a fork or a copied transcript can never
    let one conversation's producer supersede another's captures.

    Returns ``None`` when a component is missing or the result exceeds the
    bound: the caller then stamps nothing, which keeps images PROTECTED.
    """
    if not session_id or not server_name or not mcp_tool_name:
        return None
    scope = f"mcp:{session_id}:{server_name}:{mcp_tool_name}"
    if len(scope) > _CAPTURE_SCOPE_MAX:
        return None
    return scope


def _capture_claim_of(block: Any) -> tuple[str, str] | None:
    """One image block's producer claim, or ``None`` when it cannot be used.

    Both wire shapes are read: dict rows (``_meta``, with ``meta`` as the
    by-name dump spelling) and SDK models (``.meta``). Anything missing,
    mistyped or outside the id contract returns ``None`` and the caller
    stamps nothing -- malformed metadata means PROTECTED, not a guess. The
    ids are validated by constructing the value object itself so there is
    exactly ONE definition of the bounds.
    """
    if isinstance(block, dict):
        meta = block.get("_meta", block.get("meta"))
    else:
        meta = getattr(block, "meta", None)
    if not isinstance(meta, dict):
        return None
    claim = meta.get(CAPTURE_CLAIM_META_KEY)
    if not isinstance(claim, dict):
        return None
    stream_id = claim.get("stream_id")
    revision_id = claim.get("revision_id")
    if not isinstance(stream_id, str) or not isinstance(revision_id, str):
        return None
    try:
        # A probe scope: only the id bounds are under test here; identity is
        # the harness's to stamp, never the claim's to state.
        CapturedFrame(stream_id=stream_id, revision_id=revision_id, producer_scope="probe")
    except ValidationError:
        return None
    return stream_id, revision_id


def _with_capture_claim(
    image: ImageContent,
    block: Any,
    producer_scope: str | None,
    *,
    source_sha256: str | None = None,
) -> ImageContent:
    """Stamp harness-scoped capture provenance when the producer claimed one.

    No scope (the caller had no real producer identity) or no valid claim
    means the image keeps ``captured_frame=None`` -- exactly what compaction
    reads as PROTECTED, so every failure mode here degrades to retention.
    When ``source_sha256`` is provided (the SHA-256 of the pre-compression
    original bytes) and the image does not already carry one, it is stamped
    alongside ``captured_frame`` so ``Session`` can elide consecutive
    byte-identical frames on the same stream without losing canonical pixels.
    """
    if producer_scope is None:
        return image
    claim = _capture_claim_of(block)
    if claim is None:
        return image
    update: dict[str, Any] = {
        "captured_frame": CapturedFrame(
            stream_id=claim[0], revision_id=claim[1], producer_scope=producer_scope
        )
    }
    if source_sha256 is not None and image.source_sha256 is None:
        update["source_sha256"] = source_sha256
    return image.model_copy(update=update)


def _without_forwarded_image_data(
    server_result: dict[str, Any], forwarded_indices: set[int]
) -> dict[str, Any]:
    """Strip duplicate base64 image payloads already forwarded into ``ToolResult.content``.

    Why: MCP screenshot tools return raw base64 PNGs (~1.2 MB) inside
    ``server_result["content"][i]["data"]``. Once ``_block_image()`` has decoded,
    optionally JPEG-compressed, and forwarded the canonical ``ImageContent`` into
    ``ToolResult.content``, keeping the raw base64 duplicate in
    ``details["server_result"]`` wastes ~5x RAM/transcript storage and forces
    ``AgentLoop._redact_details`` to regex-scan megabytes of base64 on every
    screenshot. Unparseable/placeholder image blocks (``image is None``) are NOT
    in ``forwarded_indices`` and remain verbatim so error/metadata contracts hold.

    Matches ``harness/wire.py``'s descriptor schema (replacing ``"data"`` with
    ``"omitted_bytes": len(raw_data)``) while preserving ``type``, ``mimeType`` /
    ``mime_type``, ``_meta``, and all non-image blocks untouched without mutating
    the caller's dict.
    """
    sanitized = dict(server_result)
    raw_content = sanitized.get("content")
    if not isinstance(raw_content, list):
        return sanitized

    content: list[Any] = []
    for idx, block in enumerate(raw_content):
        if idx in forwarded_indices and isinstance(block, dict):
            raw_data = block.get("data")
            if isinstance(raw_data, str):
                stripped = {k: v for k, v in block.items() if k != "data"}
                stripped["omitted_bytes"] = len(raw_data)
                content.append(stripped)
                continue
        content.append(block)
    sanitized["content"] = content
    return sanitized


def _without_redundant_content_text(server_result: dict[str, Any]) -> dict[str, Any]:
    """Retain protocol metadata while dropping text already held by the spill.

    MCP content may mix text with images and embedded resources. Removing the
    whole ``content`` field would lose media and URI metadata, while retaining
    it unchanged would persist the oversized text a second time. Only an actual
    spill calls this helper, so ordinary payloads remain byte-for-byte stable.
    """
    sanitized = copy.deepcopy(server_result)
    raw_content = sanitized.get("content")
    if not isinstance(raw_content, list):
        return sanitized

    content: list[Any] = []
    for block in raw_content:
        if not isinstance(block, dict):
            content.append(block)
            continue
        if block.get("type") == "text":
            continue
        if block.get("type") == "resource" and isinstance(block.get("resource"), dict):
            block["resource"].pop("text", None)
        content.append(block)
    sanitized["content"] = content
    return sanitized


class SeenUrlLedger:
    """The URLs one session has already shown its model through MCP results.

    Why: a search hit whose URL the model already saw -- in a sibling search
    of the same turn, an earlier search or a fetched page -- re-sends a
    snippet the model already has, and every result is re-read from the
    cache on each later turn (``result_normalize.elide_seen_snippets``).

    Constraints:

    * **One per session**, owned by the ``McpManager`` and keyed by
      ``ToolContext.session_id``, so a subagent (its own session id) never
      loses a snippet because its parent saw the URL. In memory only: after a
      restart the ledger starts empty, which can only show a snippet again,
      never hide one the model did not see.
    * **Deterministic given call order.** ``format_mcp_result`` holds
      ``lock`` from the snapshot to the record, so results are formatted one
      at a time per session and each sees exactly the URLs of the results
      formatted before it. Parallel calls are ordered by completion -- the
      order their results are created and persisted in.
    * **Byte-stable on resume and replay**: the elided text is what the
      ``ToolResult`` persists; nothing re-normalizes it later, so the ledger
      never has to be rebuilt to reproduce a transcript.
    * Only URLs that reached the model are recorded: machine-read results and
      ``off`` never touch it, and a URL a spill cut off the inline text is not
      recorded (``format_mcp_result``).
    * **Only as long as the model still has the text.** A compaction drops
      the earlier results from the model's context while the session id
      stays the same, so the manager drops the ledger then
      (``McpManager.forget_seen_urls``, called from the session's compaction
      commit) and again when the session is disposed (PR #4540 review M1/m5).
    * **Bounded** to ``max_urls`` keys, least recently shown evicted first.
      Forgetting a URL can only show its snippet again; the bound exists so a
      host serving one session for days cannot grow without limit. POC run 2
      showed at most 233 URLs per session (184 hits + 49 fetches), so the
      5,000 default is ~20x the measured maximum and never evicts in practice.
    """

    #: See "Bounded" above.
    MAX_URLS_DEFAULT = 5_000

    def __init__(self, max_urls: int = MAX_URLS_DEFAULT) -> None:
        # A thread lock, not an asyncio one: MCP results are formatted in a
        # worker thread (``asyncio.to_thread``) by ``McpManager``.
        self.lock = threading.Lock()
        self._max_urls = max_urls
        # Insertion-ordered dict as an LRU: a re-shown URL moves to the end.
        self._keys: dict[str, None] = {}

    def snapshot(self) -> frozenset[str]:
        return frozenset(self._keys)

    def record(self, urls: Iterable[str]) -> None:
        for url in urls:
            key = seen_url_key(url)
            self._keys.pop(key, None)
            self._keys[key] = None
        while len(self._keys) > self._max_urls:
            del self._keys[next(iter(self._keys))]

    def __len__(self) -> int:
        return len(self._keys)


class SnapshotDiffLedger:
    """Most recent multi-line MCP snapshot lines already shown in one session's context.

    Mirrors :class:`SeenUrlLedger` for non-search, non-JSON structured snapshot
    tools (accessibility/UI trees, DOM listings, table dumps, status listings).
    Holding strictly the immediately preceding snapshot per tool
    (``MAX_HISTORY_PER_TOOL = 1``) avoids multi-view oscillation
    (``View A -> Dialog B -> View A``) hiding live controls/coordinates against
    a stale pre-dialog view, while still collapsing consecutive identical polls
    and same-view non-coordinate updates with zero cached-prefix invalidation.
    Dropped automatically on compaction and session disposal via
    :meth:`McpManager.forget_seen_urls`.
    """

    MAX_TOOLS_DEFAULT = 16
    MAX_HISTORY_PER_TOOL = 1
    MAX_LINES_PER_SNAPSHOT = 2_048

    def __init__(
        self,
        *,
        max_tools: int = MAX_TOOLS_DEFAULT,
        max_history: int = MAX_HISTORY_PER_TOOL,
        max_lines_per_snapshot: int = MAX_LINES_PER_SNAPSHOT,
    ) -> None:
        self.lock = threading.Lock()
        self._max_tools = max(1, int(max_tools))
        self._max_history = max(1, int(max_history))
        self._max_lines_per_snapshot = max(1, int(max_lines_per_snapshot))
        # LRU dict: tool_key -> (last_header, last_exact_hash, deque[frozenset[str]])
        self._entries: dict[str, tuple[str, str | None, deque[frozenset[str]]]] = {}

    def snapshot(
        self, tool_key: str
    ) -> tuple[str | None, frozenset[str], frozenset[str], str | None]:
        """Return ``(last_header, recent_union, prev_lines, last_exact_hash)``."""
        entry = self._entries.get(tool_key)
        if entry is None:
            return None, frozenset(), frozenset(), None
        last_header, last_exact_hash, history = entry
        if not history:
            return last_header, frozenset(), frozenset(), last_exact_hash
        merged: set[str] = set()
        for snap in history:
            merged.update(snap)
        return last_header, frozenset(merged), history[-1], last_exact_hash

    def record(
        self,
        tool_key: str,
        header: str,
        body_lines: Iterable[str],
        *,
        exact_hash: str | None = None,
    ) -> None:
        if not tool_key:
            return
        collected: set[str] = set()
        for line in body_lines:
            if line:
                collected.add(line)
                if len(collected) >= self._max_lines_per_snapshot:
                    break
        if not collected:
            return
        existing = self._entries.pop(tool_key, None)
        history = existing[2] if existing is not None else deque(maxlen=self._max_history)
        history.append(frozenset(collected))
        self._entries[tool_key] = (header, exact_hash, history)
        while len(self._entries) > self._max_tools:
            del self._entries[next(iter(self._entries))]

    def clear(self, tool_key: str) -> None:
        """Drop recorded history for ``tool_key`` when an intervening snapshot breaks adjacency."""
        if tool_key:
            self._entries.pop(tool_key, None)

    def __len__(self) -> int:
        return len(self._entries)


def format_mcp_result(
    result: CallToolResult | dict[str, Any],
    tool_call_id: str = "",
    tool_name: str = "",
    context: ToolContext | None = None,
    *,
    producer_scope: str | None = None,
    normalization: str = RESULT_NORMALIZATION_DEFAULT,
    mcp_tool_name: str = "",
    search_snippet_chars: int = 0,
    seen_urls: SeenUrlLedger | None = None,
    snapshot_diffs: SnapshotDiffLedger | None = None,
    text_rendering: bool = False,
    server_name: str = "",
    tool_ui_resource_uri: str | None = None,
    plugin_ui_views: Sequence[Any] | None = None,
    plugin_attribution: Mapping[str, Any] | None = None,
    allowed_ui_tools: Collection[str] | None = None,
) -> ToolResult:
    """Flatten an MCP ``tools/call`` result into a harness ``ToolResult``.

    See ``_format_mcp_result`` for the flattening. ``seen_urls`` is the
    session's ``SeenUrlLedger`` and ``snapshot_diffs`` is the session's
    ``SnapshotDiffLedger``: under a normalizing mode their snapshots drive
    seen-URL snippet elision and multi-line snapshot line-diff elision, and
    only content that actually reaches the model (non-error, non-spilled) is
    recorded back under lock. ``text_rendering`` is
    ``mcp.result_text_rendering`` (``result_normalize.render_result_text``).
    """
    kwargs: dict[str, Any] = {
        "producer_scope": producer_scope,
        "normalization": normalization,
        "mcp_tool_name": mcp_tool_name,
        "search_snippet_chars": search_snippet_chars,
        "text_rendering": text_rendering,
        "server_name": server_name,
        "tool_ui_resource_uri": tool_ui_resource_uri,
        "plugin_ui_views": plugin_ui_views,
        "plugin_attribution": plugin_attribution,
        "allowed_ui_tools": allowed_ui_tools,
    }
    if normalization == "off" or (seen_urls is None and snapshot_diffs is None):
        return _format_mcp_result(result, tool_call_id, tool_name, context, **kwargs)
    # Canonical lock order (seen_urls -> snapshot_diffs) avoids any deadlock.
    snapshot_key = tool_name or mcp_tool_name
    use_snapshot_diff = (
        snapshot_diffs is not None
        and bool(snapshot_key)
        and is_snapshot_tool(mcp_tool_name)
        and not is_search_tool(mcp_tool_name)
    )
    with ExitStack() as stack:
        if seen_urls is not None:
            stack.enter_context(seen_urls.lock)
        if use_snapshot_diff and snapshot_diffs is not None:
            stack.enter_context(snapshot_diffs.lock)
        shown: list[str] = []
        recorded_snapshots: list[tuple[str, tuple[str, ...], str]] = []
        truncation_flag: list[bool] = []
        prev_header: str | None = None
        prev_lines: frozenset[str] = frozenset()
        last_snap_lines: frozenset[str] = frozenset()
        last_exact_hash: str | None = None
        if use_snapshot_diff and snapshot_diffs is not None:
            prev_header, prev_lines, last_snap_lines, last_exact_hash = snapshot_diffs.snapshot(
                snapshot_key
            )
        formatted = _format_mcp_result(
            result,
            tool_call_id,
            tool_name,
            context,
            seen=seen_urls.snapshot() if seen_urls is not None else frozenset(),
            shown=shown if seen_urls is not None else None,
            prev_snapshot_header=prev_header,
            prev_snapshot_lines=prev_lines,
            last_snapshot_lines=last_snap_lines,
            last_snapshot_exact_hash=last_exact_hash,
            recorded_snapshots=recorded_snapshots if use_snapshot_diff else None,
            truncation_flag=truncation_flag if use_snapshot_diff else None,
            **kwargs,
        )
        if not formatted.is_error:
            text = formatted.text
            if seen_urls is not None:
                seen_urls.record(url for url in shown if url in text)
            if use_snapshot_diff and snapshot_diffs is not None:
                if len(recorded_snapshots) == 1:
                    was_truncated = bool(truncation_flag and truncation_flag[0])
                    snap_header, snap_lines, exact_hash = recorded_snapshots[0]
                    if not was_truncated:
                        snapshot_diffs.record(
                            snapshot_key,
                            snap_header,
                            snap_lines,
                            exact_hash=exact_hash,
                        )
                    else:
                        # Only record lines that actually survived inline before
                        # spill/truncation, and never allow truncated snapshots to
                        # match future exact-duplicate receipts.
                        visible = {line for line in text.splitlines() if line.strip()}
                        snapshot_diffs.record(
                            snapshot_key,
                            snap_header,
                            (line for line in snap_lines if line in visible),
                            exact_hash=None,
                        )
                else:
                    # An intervening non-error call to this snapshot tool produced an
                    # ineligible snapshot (e.g. a small modal dialog < 1,500 chars or
                    # < 20 lines). Evict the prior entry so the next call compares
                    # strictly against the immediately preceding result, never a stale
                    # pre-dialog snapshot.
                    snapshot_diffs.clear(snapshot_key)
        return formatted


def _format_mcp_result(
    result: CallToolResult | dict[str, Any],
    tool_call_id: str = "",
    tool_name: str = "",
    context: ToolContext | None = None,
    *,
    producer_scope: str | None = None,
    normalization: str = RESULT_NORMALIZATION_DEFAULT,
    mcp_tool_name: str = "",
    search_snippet_chars: int = 0,
    text_rendering: bool = False,
    seen: frozenset[str] = frozenset(),
    shown: list[str] | None = None,
    prev_snapshot_header: str | None = None,
    prev_snapshot_lines: frozenset[str] = frozenset(),
    last_snapshot_lines: frozenset[str] = frozenset(),
    last_snapshot_exact_hash: str | None = None,
    recorded_snapshots: list[tuple[str, tuple[str, ...], str]] | None = None,
    truncation_flag: list[bool] | None = None,
    server_name: str = "",
    tool_ui_resource_uri: str | None = None,
    plugin_ui_views: Sequence[Any] | None = None,
    plugin_attribution: Mapping[str, Any] | None = None,
    allowed_ui_tools: Collection[str] | None = None,
) -> ToolResult:
    """Flatten an MCP ``tools/call`` result into a harness ``ToolResult``.

    Content blocks are joined text with separators: text blocks pass through,
    image blocks become ``[Image: <mime>]`` placeholders ONLY when their payload
    is absent or over the inline cap; a payload that fits is forwarded as a
    real :class:`ImageContent` block the model can see. Embedded resources
    become ``[Resource: <uri>]`` plus their text when present. ``isError``
    maps to ``is_error`` (with an ``Error:`` prefix, matching the established behavior).

    ``result`` is the SDK model on every live call path; the raw-dict branch
    covers servers whose payload never went through SDK validation.

    ``normalization`` is the ``mcp.result_normalization`` mode applied to a
    non-error result's text (see :mod:`local_operator.tools.result_normalize`).
    The caller reads the setting; this module stays pure.

    ``mcp_tool_name`` is the tool's BARE name as its server lists it (not the
    ``mcp__<server>_<tool>`` label in ``tool_name``, which a server named
    ``research`` would make look like a search). When it names a search,
    ``search_snippet_chars`` (``mcp.search_snippet_chars``; 0 = off) clips the
    snippet fields of the JSON hit lists it returns, under the same gates as
    ``normalization`` -- see ``result_normalize.clip_search_hits``.

    ``producer_scope`` is the harness-stamped identity of the ACTUAL producer
    (server+tool origin plus owning session -- see
    :func:`capture_producer_scope`). When given, an image block carrying a
    valid bounded capture claim in its ``_meta`` is stamped with
    :class:`~local_operator.harness.types.CapturedFrame` provenance so
    compaction may later reclaim SUPERSEDED captures; without it, or without
    a claim, the image stays unannotated and therefore PROTECTED. The
    bookkeeping never reaches a provider: encoders build image parts from
    data/mime explicitly.
    """
    blocks: Sequence[ContentBlock] | Sequence[dict[str, Any]]
    server_result: dict[str, Any] | None
    if isinstance(result, dict):
        raw_blocks = result.get("content")
        blocks = raw_blocks if isinstance(raw_blocks, list) else []
        is_error = bool(result.get("is_error", result.get("isError")))
        server_result = result
    else:
        blocks = result.content
        is_error = bool(result.is_error)
        server_result = result.model_dump()

    parts: list[str] = []
    images: list[ImageContent] = []
    # Count non-resource text blocks up front so multi-block MCP results never
    # mix diffed/identical blocks or consume multiple history slots per call.
    non_resource_text_blocks = sum(
        1
        for blk in blocks
        if (
            (blk.get("type") if isinstance(blk, dict) else blk.type) not in {"image", "resource"}
            and (
                (_dict_block_text(blk) if isinstance(blk, dict) else _model_block_text(blk))
                is not None
            )
        )
    )
    single_text_block = non_resource_text_blocks == 1
    forwarded_image_indices: set[int] = set()
    for idx, block in enumerate(blocks):
        has_claim = producer_scope is not None and _capture_claim_of(block) is not None
        image, placeholder, source_sha256 = _block_image(block, compute_source_sha256=has_claim)
        if placeholder is not None:
            if image is not None:
                forwarded_image_indices.add(idx)
                images.append(
                    _with_capture_claim(image, block, producer_scope, source_sha256=source_sha256)
                )
            else:
                parts.append(placeholder)
            continue
        rendered = _dict_block_text(block) if isinstance(block, dict) else _model_block_text(block)
        if rendered is None:
            continue
        block_type = block.get("type") if isinstance(block, dict) else block.type
        if not is_error and block_type != "resource":
            # Normalize HERE, once, at creation: the persisted ToolResult
            # carries the normalized bytes, so resume/replay re-send them
            # unchanged and no cached prefix moves. It runs before the spill
            # cut so an oversized result's inline head carries more content
            # per byte. Per block, so one fetched page's link cannot pull a
            # sibling block through the markdown gate. Skipped: errors
            # (diagnostics, not payload) and an embedded ``resource`` (exact
            # file contents keyed by a URI, e.g. a GitHub-style file read --
            # a model may write it back). ``server_result`` below keeps the
            # raw text -- except when the result spills: then the spill holds
            # the normalized text and the raw copy is dropped as before,
            # because keeping it would persist every large result twice in
            # the transcript (the de-duplication below exists to stop exactly
            # that). Rationale and measurement:
            # ``local_operator.tools.result_normalize``.
            if shown is not None:
                shown.extend(shown_urls(rendered, tool_name=mcp_tool_name))
            raw_rendered = rendered
            rendered = normalize_tool_text(
                rendered,
                normalization,
                tool_name=mcp_tool_name,
                search_snippet_chars=search_snippet_chars,
                seen_urls=seen,
                text_rendering=text_rendering,
            )
            # Check raw pre-normalization text too so JSON payloads rewritten by
            # text_rendering (columnar tables, rendered web pages) are never
            # snapshot-diffed or stripped of their schema/URL boundaries.
            if (
                recorded_snapshots is not None
                and single_text_block
                and normalization != "off"
                and is_eligible_snapshot_text(raw_rendered)
                and is_eligible_snapshot_text(rendered)
            ):
                snap_header, snap_body = snapshot_header_and_body_lines(rendered)
                exact_hash = snapshot_exact_hash(rendered)
                recorded_snapshots.append((snap_header, snap_body, exact_hash))
                if prev_snapshot_lines:
                    rendered, _elided = elide_unchanged_snapshot_lines(
                        rendered,
                        previous_header=prev_snapshot_header,
                        previous_lines=prev_snapshot_lines,
                        last_snapshot_lines=last_snapshot_lines,
                        last_exact_hash=last_snapshot_exact_hash,
                        tool_name=mcp_tool_name or tool_name,
                    )
        parts.append(rendered)

    text = "\n\n".join(parts)
    if is_error:
        text = f"Error: {text}" if text else "Error"

    if server_result is not None and forwarded_image_indices:
        server_result = _without_forwarded_image_data(server_result, forwarded_image_indices)

    details: dict[str, Any] = {"server_result": server_result}
    if not is_error:
        plugin_ui = resolve_tool_plugin_ui(
            result,
            server_name=server_name,
            mcp_tool_name=mcp_tool_name or tool_name,
            tool_ui_resource_uri=tool_ui_resource_uri,
            ui_views=plugin_ui_views,
            attribution=plugin_attribution,
            allowed_tools=allowed_ui_tools,
        )
        if plugin_ui is not None:
            details["plugin_ui"] = plugin_ui
    if context is not None:
        # Keep the optional SDK isolated at this module boundary: importing the
        # established built-in spill path locally preserves config-only callers'
        # cheap ``tool_bridge`` import when MCP support is absent.
        from local_operator.tools.builtin import result_inline_limit, spill_truncate

        # A session without ``read`` cannot page a spill, so its MCP results are
        # inlined up to the larger bound instead of cut at 8 KiB behind a footer
        # it cannot follow (see ``UNREADABLE_SPILL_INLINE_LIMIT_CHARS``).
        pre_spill_text = text
        text, spill = spill_truncate(text, tool_name, context, result_inline_limit(context))
        was_truncated = spill is not None or text != pre_spill_text
        if truncation_flag is not None and was_truncated:
            truncation_flag.append(True)
        if spill is not None:
            details.update(spill)
            if server_result is not None:
                details["server_result"] = _without_redundant_content_text(server_result)

    content: list[Content] = []
    if text:
        content.append(TextContent(text=text))
    # Images ride AFTER the text: the text is their caption, the same order a
    # local image read uses. An image-only result carries no text block at all
    # -- every provider renderer here already anticipates that shape (the
    # OpenAI tool renderer exists in part to keep image-only results from
    # flattening to an empty string).
    content.extend(images)
    if not content:
        content.append(TextContent(text=text))
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        content=content,
        is_error=is_error,
        details=details,
    )


def is_retriable_connection_error(error: BaseException) -> bool:
    """Classify an exception as a stale-connection error worth one reconnect.

    Matches econnrefused/reset-class network failures, "transport closed"-style
    disconnects, and HTTP 404/502/503 (stale session after a server restart).
    """
    message = str(error).lower()
    return any(pattern in message for pattern in _RETRIABLE_PATTERNS)


def build_agent_tool(
    server_name: str,
    mcp_tool: Tool | dict[str, Any],
    call_fn: ToolExecuteFn,
    *,
    include_intent: bool = True,
) -> AgentTool:
    """Wrap one MCP tool as a harness ``AgentTool``.

    ``mcp_tool`` may be an SDK ``Tool`` model or a cached plain dict with
    ``name`` / ``description`` / ``inputSchema``. ``call_fn`` is the manager's
    execute coroutine — deferred vs live behavior lives there, so this
    wrapper is identical for both. ``include_intent=False`` skips injecting the
    TUI-only ``i`` narration field while preserving schema normalization, title
    stripping, and any server-declared ``i`` argument.
    """
    raw_name: str
    description: str
    input_schema: dict[str, Any] | None
    annotations: dict[str, Any] | None
    if isinstance(mcp_tool, dict):
        raw_name = mcp_tool.get("name", "")
        description = mcp_tool.get("description", "") or ""
        input_schema = mcp_tool.get("inputSchema") or mcp_tool.get("input_schema") or {}
        raw_annotations = mcp_tool.get("annotations")
    else:
        raw_name = mcp_tool.name
        description = mcp_tool.description or ""
        input_schema = mcp_tool.input_schema
        raw_annotations = getattr(mcp_tool, "annotations", None)
    # The annotations ride onto the AgentTool for ONE consumer: the monitor
    # read-only evaluator, whose rule is ``annotations.readOnlyHint is True``
    # (contract §6.5). The SDK model dumps by ALIAS — the wire spelling is
    # ``readOnlyHint``; its snake-case field name would read as "no hint" and
    # refuse every monitorable tool. Absent/false stays absent/false: nothing
    # else in the harness reads the hint, and the bridge's own exec tier for
    # MCP tools is unchanged.
    if raw_annotations is None:
        annotations = None
    elif isinstance(raw_annotations, dict):
        annotations = dict(raw_annotations)
    else:
        try:
            annotations = dict(raw_annotations.model_dump(by_alias=True, exclude_none=True))
        except Exception:  # noqa: BLE001 — an unreadable hint is "no hint"
            annotations = None

    mcp_meta = extract_tool_meta(mcp_tool)
    ui_resource_uri = extract_ui_resource_uri(mcp_meta)
    ui_visibility = extract_ui_visibility(mcp_meta)

    return AgentTool(
        name=create_mcp_tool_name(server_name, raw_name),
        label=f"{server_name}/{raw_name}",
        description=description,
        # MCP tools get `i` too (unless opted out for headless/SDK runs). Their
        # schemas are server-owned, so this is the one place where injection
        # could reach a foreign process — but the loop lifts the key before
        # `execute`, `prepare_outbound_args` drops it again against the
        # SERVER's schema (never this one), and a server that declares its own
        # `i` is left alone by `apply_intent_schema`. Skipping MCP in
        # interactive runs would put a hole in the narration exactly where the
        # user has least idea what is happening: a remote call whose name is
        # `mcp__linear_save_issue`.
        parameters=apply_intent_schema(
            normalize_input_schema(input_schema),
            include_intent=include_intent,
        ),
        approval_tier="exec",  # unknown external side effects default to exec
        interruptible=True,
        mcp_annotations=annotations,
        mcp_meta=mcp_meta,
        ui_resource_uri=ui_resource_uri,
        ui_visibility=ui_visibility,
        execute=call_fn,
    )


# ---------------------------------------------------------------------------
# MCP Tool `_meta`, `ui.visibility`, `ui://` Resources, and Plugin UI Resolution
# ---------------------------------------------------------------------------

DEFAULT_UI_VISIBILITY: tuple[str, ...] = ("model", "app")
MAX_MCP_UI_RESOURCE_BYTES = 10 * 1024 * 1024  # 10 MiB hard ceiling
PLUGIN_UI_META_KEY = "local_operator/ui"

_ALLOWED_VISIBILITY_VALUES = frozenset({"model", "app"})
_ALLOWED_DISPLAY_MODES = frozenset({"inline", "fullscreen", "pip", "canvas"})
_CSP_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_CSP_FORBIDDEN_TLDS = frozenset({"localhost", "local"})
_UI_URI_FORBIDDEN_CHARS = frozenset({"@", "\\", "'", '"', "`", "<", ">", ";"})
_UI_URI_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_STRUCTURED_TEXT_PARSE_BYTES = 512 * 1024


def _has_control_or_whitespace(text: str) -> bool:
    """True when ``text`` contains whitespace or any Unicode C0/C1 control char."""
    return any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in text)


class McpUiResourceError(ValueError):
    """Raised when an MCP ``ui://`` resource request or payload is invalid or oversized."""


class McpUiCsp(BaseModel):
    """Sanitized CSP allowlists extracted from ``_meta.ui.csp`` or ``openai/widgetCSP``."""

    model_config = ConfigDict(extra="forbid")

    connect_domains: list[str] = Field(default_factory=list)
    resource_domains: list[str] = Field(default_factory=list)
    frame_domains: list[str] = Field(default_factory=list)
    base_uri_domains: list[str] = Field(default_factory=list)


class McpUiResource(BaseModel):
    """Validated ``ui://`` MCP App resource ready for sandboxed rendering."""

    model_config = ConfigDict(extra="forbid")

    server_name: str
    uri: str
    mime_type: str = "text/html"
    text: str | None = None
    blob_base64: str | None = None
    size_bytes: int = 0
    csp: McpUiCsp = Field(default_factory=McpUiCsp)
    prefers_border: bool = True
    domain: str | None = None
    available_display_modes: list[str] = Field(default_factory=lambda: ["inline"])


def extract_tool_meta(mcp_tool: Tool | dict[str, Any]) -> dict[str, Any] | None:
    """Extract a plain-dict copy of ``_meta`` / ``.meta`` from a tool definition."""
    raw_meta: Any
    if isinstance(mcp_tool, dict):
        raw_meta = mcp_tool.get("_meta")
        if raw_meta is None:
            raw_meta = mcp_tool.get("meta")
    else:
        raw_meta = getattr(mcp_tool, "meta", None)
    if raw_meta is None:
        return None
    if isinstance(raw_meta, Mapping):
        copied = copy.deepcopy(dict(raw_meta))
        return copied or None
    dump = getattr(raw_meta, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump(by_alias=True, exclude_none=True, mode="json")
            if isinstance(dumped, dict) and dumped:
                return dumped
        except Exception:  # noqa: BLE001 — unreadable meta degrades cleanly
            return None
    return None


def validate_mcp_ui_uri(raw: object) -> str | None:
    """Validate that ``raw`` is a safe ``ui://`` URI without traversal or controls.

    Mirrors ``local_operator.plugins.ui_schema.validate_ui_resource_uri``
    without importing the plugins package so ``tool_bridge`` keeps its clean
    import graph.
    """
    if not isinstance(raw, str) or not raw or len(raw) > 2048:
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


def extract_ui_resource_uri(meta: Mapping[str, Any] | None) -> str | None:
    """Extract a validated ``ui://`` URI across SEP-1865, legacy, and OpenAI keys.

    Checks in priority order:
    1. ``_meta.ui.resourceUri``
    2. ``_meta["ui/resourceUri"]``
    3. ``_meta["openai/outputTemplate"]``
    """
    if not isinstance(meta, Mapping):
        return None
    candidates: list[object] = []
    ui_block = meta.get("ui")
    if isinstance(ui_block, Mapping):
        candidates.append(ui_block.get("resourceUri"))
        candidates.append(ui_block.get("resource_uri"))
    candidates.append(meta.get("ui/resourceUri"))
    candidates.append(meta.get("openai/outputTemplate"))
    for candidate in candidates:
        validated = validate_mcp_ui_uri(candidate)
        if validated is not None:
            return validated
    return None


def extract_ui_visibility(meta: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract ``_meta.ui.visibility`` (default ``("model", "app")``).

    Tools whose visibility omits ``"model"`` (e.g. ``["app"]``) are hidden from
    LLM tool lists while remaining callable via ``McpManager.call_app_tool``.
    """
    if not isinstance(meta, Mapping):
        return DEFAULT_UI_VISIBILITY
    ui_block = meta.get("ui")
    if not isinstance(ui_block, Mapping) or "visibility" not in ui_block:
        return DEFAULT_UI_VISIBILITY
    raw_vis = ui_block.get("visibility")
    if not isinstance(raw_vis, (list, tuple)):
        return DEFAULT_UI_VISIBILITY
    normalized: list[str] = []
    for item in raw_vis:
        if isinstance(item, str):
            val = item.strip().lower()
            if val in _ALLOWED_VISIBILITY_VALUES and val not in normalized:
                normalized.append(val)
    return tuple(normalized)


def sanitize_csp_origin(origin: object) -> str | None:
    """Allow ONLY bare public ``https:`` / ``wss:`` origins with optional leading ``*.``.

    Rejects ``http:``, ``ws:``, ``data:``, ``javascript:``, CSP keywords
    (``'unsafe-inline'``, ``'self'``), single-label / loopback / numeric-IP
    hosts, wildcards other than a leading ``*.`` over at least two DNS labels,
    userinfo (``user@host``), paths, queries, fragments, whitespace, quotes,
    semicolons, and C0/C1 control characters.
    """
    if not isinstance(origin, str):
        return None
    cleaned = origin.strip()
    if not cleaned or len(cleaned) > 270:
        return None
    if _has_control_or_whitespace(cleaned) or any(
        ch in ("'", '"', ";", ",", "\\", "@", "?", "#") for ch in cleaned
    ):
        return None
    if cleaned.count("://") != 1:
        return None
    scheme_raw, rest = cleaned.split("://", 1)
    scheme = scheme_raw.lower()
    if scheme not in ("https", "wss"):
        return None
    # Bare origin only: disallow any path separator after the authority.
    if "/" in rest or not rest:
        return None

    host_part = rest
    port_str: str | None = None
    if ":" in rest:
        if rest.count(":") != 1:
            return None
        host_part, port_raw = rest.rsplit(":", 1)
        if not port_raw.isdigit():
            return None
        port_num = int(port_raw)
        if not 1 <= port_num <= 65535:
            return None
        port_str = str(port_num)

    host_lower = host_part.lower()
    if not host_lower:
        return None

    is_wildcard = host_lower.startswith("*.")
    domain_body = host_lower[2:] if is_wildcard else host_lower
    if "*" in domain_body or not domain_body:
        return None

    labels = domain_body.split(".")
    # Require a multi-label public DNS host: blocks single-label hosts
    # (``https://localhost``, ``https://a``), overly broad ``*.com``,
    # ``*.localhost`` / ``*.local``, and numeric IPv4 literals (RFC 3696 §2:
    # valid DNS TLDs are never all-numeric).
    if len(labels) < 2:
        return None
    if labels[-1] in _CSP_FORBIDDEN_TLDS or labels[-1].isdigit():
        return None
    if any(not _CSP_HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
        return None

    normalized_host = f"*.{domain_body}" if is_wildcard else domain_body
    if port_str is not None:
        return f"{scheme}://{normalized_host}:{port_str}"
    return f"{scheme}://{normalized_host}"


def _sanitize_csp_origin_list(raw: object) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        origin = sanitize_csp_origin(item)
        if origin is not None and origin not in seen:
            seen.add(origin)
            out.append(origin)
    return out


def sanitize_mcp_ui_csp(meta: Mapping[str, Any] | None) -> McpUiCsp:
    """Extract and sanitize CSP allowlists from SEP-1865 and OpenAI metadata."""
    if not isinstance(meta, Mapping):
        return McpUiCsp()

    connect: list[str] = []
    resource: list[str] = []
    frame: list[str] = []
    base_uri: list[str] = []

    def _merge(target: list[str], additions: list[str]) -> None:
        for item in additions:
            if item not in target:
                target.append(item)

    ui_block = meta.get("ui")
    if isinstance(ui_block, Mapping) and isinstance(ui_block.get("csp"), Mapping):
        csp_raw = ui_block["csp"]
        _merge(
            connect,
            _sanitize_csp_origin_list(
                csp_raw.get("connectDomains") or csp_raw.get("connect_domains")
            ),
        )
        _merge(
            resource,
            _sanitize_csp_origin_list(
                csp_raw.get("resourceDomains") or csp_raw.get("resource_domains")
            ),
        )
        _merge(
            frame,
            _sanitize_csp_origin_list(csp_raw.get("frameDomains") or csp_raw.get("frame_domains")),
        )
        _merge(
            base_uri,
            _sanitize_csp_origin_list(
                csp_raw.get("baseUriDomains") or csp_raw.get("base_uri_domains")
            ),
        )

    oai_csp = meta.get("openai/widgetCSP")
    if isinstance(oai_csp, Mapping):
        _merge(
            connect,
            _sanitize_csp_origin_list(
                oai_csp.get("connect_domains") or oai_csp.get("connectDomains")
            ),
        )
        _merge(
            resource,
            _sanitize_csp_origin_list(
                oai_csp.get("resource_domains") or oai_csp.get("resourceDomains")
            ),
        )
        _merge(
            frame,
            _sanitize_csp_origin_list(oai_csp.get("frame_domains") or oai_csp.get("frameDomains")),
        )
        _merge(
            base_uri,
            _sanitize_csp_origin_list(
                oai_csp.get("base_uri_domains") or oai_csp.get("baseUriDomains")
            ),
        )

    return McpUiCsp(
        connect_domains=connect,
        resource_domains=resource,
        frame_domains=frame,
        base_uri_domains=base_uri,
    )


def _sanitize_widget_domain(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or "*" in cleaned or _has_control_or_whitespace(cleaned):
        return None
    # Accept either a bare non-wildcard https origin or a plain public DNS hostname.
    if "://" in cleaned:
        origin = sanitize_csp_origin(cleaned)
        return origin if origin and origin.startswith("https://") else None
    lower = cleaned.lower()
    if any(ch in ("/", "@", ":", "?", "#", "'", '"', ";", "\\", ",") for ch in lower):
        return None
    labels = lower.split(".")
    if (
        len(labels) < 2
        or labels[-1] in _CSP_FORBIDDEN_TLDS
        or labels[-1].isdigit()
        or any(not _CSP_HOSTNAME_LABEL_RE.fullmatch(label) for label in labels)
    ):
        return None
    return lower


def _merge_meta_dicts(primary: Any, secondary: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for source in (secondary, primary):
        if isinstance(source, Mapping):
            for k, v in source.items():
                if k == "ui" and isinstance(v, Mapping) and isinstance(merged.get("ui"), Mapping):
                    merged["ui"] = {**merged["ui"], **dict(v)}
                else:
                    merged[k] = v
    return merged


def parse_mcp_ui_resource(server_name: str, uri: str, raw_result: Any) -> McpUiResource:
    """Validate and normalize an MCP ``resources/read`` response into :class:`McpUiResource`.

    Enforces ``ui://`` URI validation, the 10 MiB payload ceiling, and strict
    CSP origin sanitization.
    """
    canonical_uri = validate_mcp_ui_uri(uri)
    if canonical_uri is None:
        raise McpUiResourceError(f"MCP UI resource URI must start with 'ui://', got {uri!r}")

    if isinstance(raw_result, Mapping):
        contents = raw_result.get("contents")
        top_meta = raw_result.get("_meta", raw_result.get("meta"))
    else:
        contents = getattr(raw_result, "contents", None)
        top_meta = getattr(raw_result, "meta", None)

    if not isinstance(contents, Sequence) or not contents:
        raise McpUiResourceError(f"MCP UI resource {canonical_uri!r} returned empty contents")

    item = contents[0]
    if isinstance(item, Mapping):
        mime_type = str(item.get("mimeType") or item.get("mime_type") or "text/html")
        text_val = item.get("text")
        blob_val = item.get("blob")
        item_meta = item.get("_meta", item.get("meta"))
    else:
        mime_type = str(getattr(item, "mime_type", None) or "text/html")
        text_val = getattr(item, "text", None)
        blob_val = getattr(item, "blob", None)
        item_meta = getattr(item, "meta", None)

    size_bytes = 0
    resolved_text: str | None = None
    resolved_blob: str | None = None

    if isinstance(text_val, str):
        encoded = text_val.encode("utf-8")
        size_bytes = len(encoded)
        if size_bytes > MAX_MCP_UI_RESOURCE_BYTES:
            raise McpUiResourceError(
                f"MCP UI resource {canonical_uri!r} exceeds 10 MiB limit ({size_bytes} bytes)"
            )
        resolved_text = text_val
    elif isinstance(blob_val, str):
        # Bound base64 string length before decoding to prevent OOM allocations.
        max_b64_chars = ((MAX_MCP_UI_RESOURCE_BYTES + 2) // 3) * 4 + 4
        if len(blob_val) > max_b64_chars:
            raise McpUiResourceError(
                f"MCP UI resource {canonical_uri!r} exceeds 10 MiB limit (blob)"
            )
        try:
            decoded = base64.b64decode(blob_val, validate=True)
        except ValueError as exc:
            raise McpUiResourceError(
                f"MCP UI resource {canonical_uri!r} returned invalid base64 blob"
            ) from exc
        size_bytes = len(decoded)
        if size_bytes > MAX_MCP_UI_RESOURCE_BYTES:
            raise McpUiResourceError(
                f"MCP UI resource {canonical_uri!r} exceeds 10 MiB limit ({size_bytes} bytes)"
            )
        resolved_blob = blob_val
    else:
        raise McpUiResourceError(
            f"MCP UI resource {canonical_uri!r} contains neither text nor blob content"
        )

    merged_meta = _merge_meta_dicts(item_meta, top_meta)
    csp = sanitize_mcp_ui_csp(merged_meta)
    raw_ui_block = merged_meta.get("ui")
    ui_block: Mapping[str, Any] = raw_ui_block if isinstance(raw_ui_block, Mapping) else {}

    prefers_border_raw = ui_block.get("prefersBorder")
    if prefers_border_raw is None:
        prefers_border_raw = merged_meta.get("openai/widgetPrefersBorder")
    prefers_border = bool(prefers_border_raw) if isinstance(prefers_border_raw, bool) else True

    domain_raw = ui_block.get("domain")
    if domain_raw is None:
        domain_raw = merged_meta.get("openai/widgetDomain")
    domain = _sanitize_widget_domain(domain_raw)

    raw_modes = ui_block.get("availableDisplayModes") or ui_block.get("displayModes")
    display_modes: list[str] = []
    if isinstance(raw_modes, (list, tuple)):
        for mode in raw_modes:
            if isinstance(mode, str):
                norm = mode.strip().lower()
                if norm in _ALLOWED_DISPLAY_MODES and norm not in display_modes:
                    display_modes.append(norm)
    if not display_modes:
        display_modes = ["inline"]

    return McpUiResource(
        server_name=server_name,
        uri=canonical_uri,
        mime_type=mime_type,
        text=resolved_text,
        blob_base64=resolved_blob,
        size_bytes=size_bytes,
        csp=csp,
        prefers_border=prefers_border,
        domain=domain,
        available_display_modes=display_modes,
    )


def _extract_result_meta_and_payload(
    result: CallToolResult | dict[str, Any],
) -> tuple[dict[str, Any] | None, Any]:
    """Read result-level ``_meta`` and structured JSON payload from ``CallToolResult``."""
    raw_meta: Any
    structured: Any
    blocks: Sequence[Any]
    if isinstance(result, dict):
        raw_meta = result.get("_meta", result.get("meta"))
        structured = result.get("structuredContent", result.get("structured_content"))
        raw_blocks = result.get("content")
        blocks = raw_blocks if isinstance(raw_blocks, list) else []
    else:
        raw_meta = getattr(result, "meta", None)
        structured = getattr(result, "structured_content", None)
        blocks = getattr(result, "content", None) or []

    meta: dict[str, Any] | None = None
    if isinstance(raw_meta, Mapping) and raw_meta:
        meta = dict(raw_meta)

    payload: Any = structured
    if payload is None:
        for block in blocks:
            text: str | None = None
            if isinstance(block, Mapping) and block.get("type") == "text":
                raw_text = block.get("text")
                text = raw_text if isinstance(raw_text, str) else None
            elif getattr(block, "type", None) == "text":
                raw_text = getattr(block, "text", None)
                text = raw_text if isinstance(raw_text, str) else None
            if not text:
                continue
            stripped = text.strip()
            if (
                not stripped
                or stripped[0] not in ("{", "[")
                or len(stripped.encode("utf-8")) > _MAX_STRUCTURED_TEXT_PARSE_BYTES
            ):
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, (dict, list)):
                payload = parsed
                break

    return meta, payload


def resolve_tool_plugin_ui(
    result: CallToolResult | dict[str, Any],
    *,
    server_name: str,
    mcp_tool_name: str,
    tool_ui_resource_uri: str | None = None,
    ui_views: Sequence[Any] | None = None,
    attribution: Mapping[str, Any] | None = None,
    allowed_tools: Collection[str] | None = None,
) -> dict[str, Any] | None:
    """Resolve bounded ``details["plugin_ui"]`` for an MCP tool call result.

    Fast-paths with ZERO ``local_operator.plugins`` imports whenever no manifest
    ``ui_views``, no result ``_meta["local_operator/ui"]``, and no ``ui://``
    resource URI are present. All failures and over-budget (> 256 KiB) payloads
    fail closed to ``None`` so model-facing tool output is never disrupted.
    """
    result_meta, payload = _extract_result_meta_and_payload(result)
    inline_ui_meta = (
        result_meta.get(PLUGIN_UI_META_KEY) if isinstance(result_meta, Mapping) else None
    )
    effective_app_uri = validate_mcp_ui_uri(
        extract_ui_resource_uri(result_meta) or tool_ui_resource_uri
    )
    has_views = bool(ui_views)

    if not has_views and inline_ui_meta is None and effective_app_uri is None:
        return None

    # Strictly lazy import so MCP callers without plugin UI never pay for
    # ``local_operator.plugins.ui_schema`` at import time.
    from local_operator.plugins.ui_schema import (
        MAX_PLUGIN_UI_BYTES,
        McpAppDescriptor,
        PluginUiAttribution,
        PluginUiBudgetError,
        PluginUiViewSpec,
        ResolvedPluginUi,
        UiExpressionError,
        evaluate_ui_view,
        match_ui_view,
    )

    attr_map = attribution if isinstance(attribution, Mapping) else {}
    plugin_id = str(attr_map.get("plugin_id") or server_name or "mcp").strip() or "mcp"
    plugin_name = str(attr_map.get("plugin_name") or server_name or plugin_id).strip() or plugin_id
    eff_server = str(attr_map.get("server_name") or server_name or plugin_id).strip() or plugin_id
    eff_tool = str(attr_map.get("tool_name") or mcp_tool_name or "tool").strip() or "tool"
    raw_verified = str(attr_map.get("verified") or "community").strip().lower()
    verified: Any = (
        raw_verified
        if raw_verified in ("builtin", "official", "community", "local")
        else "community"
    )

    # 1. Track A (manifest-declared ui_views matched by tool glob + optional when predicate).
    matched_spec: PluginUiViewSpec | None = None
    if has_views and ui_views is not None:
        for candidate in ui_views:
            try:
                spec = (
                    candidate
                    if isinstance(candidate, PluginUiViewSpec)
                    else PluginUiViewSpec.model_validate(candidate)
                )
                if match_ui_view(spec, mcp_tool_name, payload):
                    matched_spec = spec
                    break
            except (PluginUiBudgetError, UiExpressionError, ValidationError, ValueError, TypeError):
                continue

    # 2. Track A inline fallback via CallToolResult._meta["local_operator/ui"].
    if matched_spec is None and isinstance(inline_ui_meta, Mapping):
        spec_data = dict(inline_ui_meta)
        # Strip any server-supplied attribution so host attribution is unforgeable.
        spec_data.pop("attribution", None)
        spec_data.setdefault("schema_version", 1)
        # Truncate slug so ``inline-<slug>`` always satisfies the 64-char
        # ``_VIEW_ID_RE`` ceiling even for long MCP tool names.
        slug = (
            re.sub(r"[^a-z0-9._-]+", "-", eff_tool.lower()).strip(".-_")[:57].rstrip(".-_")
            or "view"
        )
        spec_data.setdefault("id", f"inline-{slug}")
        spec_data.setdefault("title", eff_tool)
        spec_data.setdefault("match", {"tools": [eff_tool]})
        try:
            matched_spec = PluginUiViewSpec.model_validate(spec_data)
        except (ValidationError, UiExpressionError, ValueError, TypeError):
            matched_spec = None

    if matched_spec is not None:
        try:
            resolved = evaluate_ui_view(
                matched_spec,
                payload if payload is not None else {},
                plugin_id=plugin_id,
                plugin_name=plugin_name,
                server_name=eff_server,
                tool_name=eff_tool,
                verified=verified,
                mcp_app_uri=effective_app_uri,
                allowed_tools=allowed_tools,
            )
            return resolved.model_dump(mode="json")
        except (PluginUiBudgetError, UiExpressionError, ValidationError, ValueError, TypeError):
            return None

    # 3. Track B pure MCP App descriptor when a validated ui:// resource URI is attached.
    if effective_app_uri is not None:
        resolved = ResolvedPluginUi(
            schema_version=1,
            view_id=f"mcp-app:{eff_tool}",
            title=eff_tool,
            surface="inline",
            mode="mcp_app",
            attribution=PluginUiAttribution(
                plugin_id=plugin_id,
                plugin_name=plugin_name,
                server_name=eff_server,
                tool_name=eff_tool,
                verified=verified,
            ),
            sections=[],
            mcp_app=McpAppDescriptor(
                resource_uri=effective_app_uri,
                server_name=eff_server,
                tool_name=eff_tool,
            ),
        )
        dumped = resolved.model_dump(mode="json")
        encoded = json.dumps(dumped, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_PLUGIN_UI_BYTES:
            return None
        return dumped

    return None
