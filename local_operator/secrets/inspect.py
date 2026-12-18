"""Value-free structural inspection for ``lop secret inspect``.

WHY THIS MODULE EXISTS
----------------------
When debugging a connection string, service-account JSON, PEM key, or ``.env``
blob, agents and operators often need to know *what shape* a secret has (scheme,
hostname, database name, JSON top-level keys, PEM block types, line count)
without ever printing raw credential bytes into the transcript. Reaching for
ad-hoc ``sed``/``awk``/``cut`` pipelines to extract those fields fails OPEN
whenever a pattern does not match, leaking raw credentials that output redaction
cannot recognize once truncated or stripped of scheme prefixes.

DESIGN & SECURITY INVARIANTS
----------------------------
- **100% stdlib-only:** imported by :mod:`local_operator.secrets.cli` for
  argument registration and the stdin fast-path, so it MUST NEVER import
  ``cryptography``, ``sqlite3``, ``handlers``, ``store``, ``keys``, or
  ``access`` (pinned by ``tests/unit/secrets/test_startup_cost.py``).
- **Fail-closed exception boundary:** :func:`inspect_bytes` catches every
  parsing fault and degrades to ``kind="opaque"`` with base metadata only —
  never echoing raw bytes or parser exception messages derived from raw bytes.
- **No unsalted digests on stdin:** unsalted SHA-256 of a short password is an
  offline dictionary-search oracle, so ``--fingerprint`` is refused on stdin
  and reserved for stored secrets (which use a master-keyed HMAC-SHA256).
- **Anti-leak rules per format:**
  - ``pem``: emits only allowlisted BEGIN/END label names and encryption flag,
    zero base64 body lines.
  - ``json``: emits only key names (filtered through a key-as-secret guard that
    masks long/token-like or non-identifier keys as ``<opaque-key>``) and value
    type summaries up to depth 2; zero scalar values.
  - ``dsn``: fails closed when an unencoded ``/``, ``?``, or ``#`` sits inside
    userinfo before ``@host`` (which would cause ``urlsplit`` to push password
    bytes into ``path``/``query``/``fragment``); emits only booleans for
    userinfo (never username text — protects Sentry/Stripe Basic Auth keys);
    validates every authority host member strictly; omits path text on non-DB
    schemes (protects webhook URLs); allowlists query key names only.
  - ``env``: in ``auto`` mode requires >= 2 matching uppercase assignment lines
    (or >= 1 explicit ``export KEY=...`` line) so a single-line password
    containing ``=`` fails closed to ``opaque`` rather than leaking its prefix.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

#: Hard upper bound on stdin payload size (1 MiB) so pathological pipes stay fast.
MAX_INSPECT_BYTES = 1 * 1024 * 1024

#: Accepted values for ``lop secret inspect --format``.
INSPECT_FORMATS = ("auto", "dsn", "json", "env", "pem")

#: Schemes for which a single safe path segment is treated as a database name.
#: Non-DB schemes (``http``, ``https``, ``ws``, ``wss``, etc.) NEVER emit path
#: text because webhook URLs and signed endpoints embed secret tokens in paths.
_DB_SCHEMES = frozenset(
    {
        "postgres",
        "postgresql",
        "mysql",
        "mariadb",
        "mongodb",
        "mongodb+srv",
        "mssql",
        "clickhouse",
        "redis",
        "rediss",
        "amqp",
        "amqps",
    }
)

_PEM_BEGIN_RE = re.compile(r"^-----BEGIN ([A-Z0-9 ]{1,64})-----\r?$")
_PEM_END_RE = re.compile(r"^-----END ([A-Z0-9 ]{1,64})-----\r?$")
_PEM_LABEL_RE = re.compile(r"^[A-Z0-9 ]{1,64}$")

_DSN_RE = re.compile(r"^(?:(jdbc):)?([A-Za-z][A-Za-z0-9+.-]{1,31})://(.+)$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,253}$")
_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_QUERY_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_JSON_KEY_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")

_ENV_AUTO_LINE_RE = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]{1,127})=(.*)$")
_ENV_AUTO_EXPORT_RE = re.compile(r"^export\s+([A-Z][A-Z0-9_]{1,127})=(.*)$")
_ENV_EXPLICIT_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]{0,127})=(.*)$")

_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_VENDOR_TOKEN_PREFIX_RE = re.compile(
    r"^(?:sk[-_](?:live|test|proj|ant|or)|gh[pousr]_|github_pat_|glpat-|"
    r"xox[baprs]-|AIza|AKIA|ASIA|eyJ|SG\.|npm_|hf_|dop_v1_|sbp_)"
)


def _shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    length = len(value)
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _looks_like_token(text: str, *, min_len: int = 24) -> bool:
    """Heuristic for opaque secret tokens embedded as keys or path segments."""
    if len(text) >= 16 and _VENDOR_TOKEN_PREFIX_RE.match(text):
        return True
    if len(text) < min_len:
        return False
    has_upper = any("A" <= ch <= "Z" for ch in text)
    has_lower = any("a" <= ch <= "z" for ch in text)
    has_digit = any("0" <= ch <= "9" for ch in text)
    if has_upper and has_lower and has_digit:
        return True
    if _HEX_RE.fullmatch(text) and has_digit and (has_upper or has_lower):
        return True
    return _shannon_entropy(text) >= 3.8


def _is_opaque_key_token(key: str, *, allow_delims: bool) -> bool:
    """True when ``key`` looks like an embedded secret token rather than a schema key.

    Shared by JSON object keys and DSN query parameter keys so both surfaces
    enforce identical thresholds for vendor prefixes, 24+-char hex digests
    (including 32-char MD5/hex tokens), 24+-char mixed upper+lower+digit
    tokens, and high-entropy opaque strings while preserving ordinary
    snake_case / camelCase / Kubernetes schema keys such as
    ``auth_provider_x509_cert_url``, ``retryWrites``, and ``replicaSet``.
    """
    if len(key) >= 16 and _VENDOR_TOKEN_PREFIX_RE.match(key):
        return True
    has_upper = any("A" <= ch <= "Z" for ch in key)
    has_lower = any("a" <= ch <= "z" for ch in key)
    has_digit = any("0" <= ch <= "9" for ch in key)
    has_alpha = has_upper or has_lower
    if len(key) >= 24 and _HEX_RE.fullmatch(key) and has_digit and has_alpha:
        return True
    if len(key) >= 24:
        if has_upper and has_lower and has_digit:
            return True
        has_word_delim = any(ch in "_./-" for ch in key)
        if not has_word_delim:
            entropy = _shannon_entropy(key)
            if entropy >= 4.3:
                return True
            if has_digit and entropy >= 4.1:
                return True
    if len(key) > 40:
        if allow_delims and any(ch in ":/" for ch in key):
            return True
        if _shannon_entropy(key) >= 3.6 and (has_digit or (has_upper and has_lower)):
            return True
    return False


def _is_safe_json_key(key: str) -> bool:
    """Allow ordinary schema keys; mask token-like or non-identifier keys.

    Some secret stores map ``{ "<api_key>": "service-name" }`` or embed opaque
    tokens as object keys. Filtering keys through a strict allowlist plus a
    token/entropy guard keeps those keys out of the report.
    """
    if not _JSON_KEY_RE.fullmatch(key):
        return False
    return not _is_opaque_key_token(key, allow_delims=True)


def _is_safe_query_key(key: str) -> bool:
    """Allow ordinary DSN query parameter names; reject token-like bare keys."""
    if not _QUERY_KEY_RE.fullmatch(key):
        return False
    return not _is_opaque_key_token(key, allow_delims=False)


def _json_scalar_or_container_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return f"array({len(value)})"
    if isinstance(value, dict):
        return f"object({len(value)})"
    return "unknown"


def _json_element_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "unknown"


@dataclass(frozen=True)
class InspectReport:
    """Value-free structural summary of a secret payload."""

    kind: str
    length_bytes: int
    line_count: int
    has_trailing_newline: bool
    is_utf8: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, fingerprint: str = "", name: str = "") -> dict[str, Any]:
        """Serialize as a flat JSON-safe mapping; contains no secret values."""
        data: dict[str, Any] = {}
        if name:
            data["name"] = name
        data["kind"] = self.kind
        data["length_bytes"] = self.length_bytes
        data["line_count"] = self.line_count
        data["has_trailing_newline"] = self.has_trailing_newline
        data["is_utf8"] = self.is_utf8
        data.update(self.details)
        if fingerprint:
            data["fingerprint"] = fingerprint
        return data

    def render_text(self, fingerprint: str = "", name: str = "") -> str:
        """Render aligned key-value text matching ``lop secret describe`` style."""
        rows: list[tuple[str, str]] = []
        if name:
            rows.append(("name", name))
        rows.append(("kind", self.kind))
        rows.append(("length", f"{self.length_bytes} bytes"))
        rows.append(("lines", str(self.line_count)))
        rows.append(("trailing newline", "yes" if self.has_trailing_newline else "no"))
        rows.append(("utf8", "yes" if self.is_utf8 else "no"))

        d = self.details
        if self.kind == "pem":
            rows.append(("blocks", str(d["block_count"])))
            rows.append(("block types", ", ".join(d["block_types"])))
            rows.append(("encrypted headers", "yes" if d["has_encrypted_headers"] else "no"))
        elif self.kind == "json":
            rows.append(("json type", str(d["json_type"])))
            if d["json_type"] == "object":
                rows.append(("key count", str(d["key_count"])))
                if d.get("keys"):
                    rows.append(("keys", ", ".join(d["keys"])))
                if d.get("opaque_key_count", 0):
                    rows.append(("opaque keys", str(d["opaque_key_count"])))
                if d.get("field_types"):
                    rows.append(("field types", _format_field_types(d["field_types"])))
            else:
                rows.append(("item count", str(d["item_count"])))
                if d.get("element_types"):
                    rows.append(("element types", ", ".join(d["element_types"])))
        elif self.kind == "dsn":
            rows.append(("scheme", str(d["scheme"])))
            if "has_userinfo" in d:
                rows.append(("has userinfo", "yes" if d["has_userinfo"] else "no"))
            if "has_username" in d:
                rows.append(("has username", "yes" if d["has_username"] else "no"))
            if "has_password" in d:
                rows.append(("has password", "yes" if d["has_password"] else "no"))
            if "host" in d:
                rows.append(("host", str(d["host"])))
            if "hosts" in d:
                rows.append(("hosts", ", ".join(d["hosts"])))
            if "port" in d:
                rows.append(("port", str(d["port"])))
            if "path_segments" in d:
                rows.append(("path segments", str(d["path_segments"])))
            if "database" in d:
                rows.append(("database", str(d["database"])))
            if d.get("query_keys"):
                rows.append(("query keys", ", ".join(d["query_keys"])))
            if d.get("opaque_query_key_count", 0):
                rows.append(("opaque query keys", str(d["opaque_query_key_count"])))
            if d.get("parse_warning"):
                rows.append(("parse warning", str(d["parse_warning"])))
        elif self.kind == "env":
            rows.append(("key count", str(d["key_count"])))
            if d.get("keys"):
                rows.append(("keys", ", ".join(d["keys"])))
            rows.append(("comment lines", str(d["comment_lines"])))
            rows.append(("blank lines", str(d["blank_lines"])))

        if fingerprint:
            rows.append(("fingerprint", fingerprint))

        width = max(len(label) for label, _ in rows) + 2
        return "\n".join(f"{label:<{width}}{value}" for label, value in rows)


def _format_field_types(field_types: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(field_types):
        val = field_types[key]
        if isinstance(val, dict):
            inner = ", ".join(f"{ik}: {val[ik]}" for ik in sorted(val))
            parts.append(f"{key}: {{{inner}}}")
        else:
            parts.append(f"{key}: {val}")
    return ", ".join(parts)


def _parse_pem(text: str) -> dict[str, Any] | None:
    """Parse PEM block headers only; never retain base64 body lines."""
    if "-----BEGIN " not in text:
        return None
    block_types: list[str] = []
    has_encrypted_headers = False
    current_label: str | None = None

    for line in text.splitlines():
        if current_label is None:
            match = _PEM_BEGIN_RE.match(line)
            if match is not None:
                label = match.group(1)
                if not label.strip() or not _PEM_LABEL_RE.fullmatch(label):
                    return None
                current_label = label
                if "ENCRYPTED" in label:
                    has_encrypted_headers = True
            continue

        end_match = _PEM_END_RE.match(line)
        if end_match is not None:
            if end_match.group(1) != current_label:
                return None
            block_types.append(current_label)
            current_label = None
            continue

        # Reject nested BEGIN before matching END.
        if _PEM_BEGIN_RE.match(line) is not None:
            return None

        stripped = line.strip()
        if stripped.startswith("DEK-Info:"):
            has_encrypted_headers = True
        elif stripped.startswith("Proc-Type:") and "ENCRYPTED" in stripped.upper():
            has_encrypted_headers = True

    if current_label is not None or not block_types:
        return None
    return {
        "block_count": len(block_types),
        "block_types": block_types,
        "has_encrypted_headers": has_encrypted_headers,
    }


def _record_field_type(mapping: dict[str, Any], key: str, val_type: str) -> None:
    """Record a field type, collapsing conflicting ``<opaque-key>`` types to ``mixed``."""
    if key in mapping and mapping[key] != val_type:
        mapping[key] = "mixed"
    else:
        mapping[key] = val_type


def _parse_json(text: str) -> dict[str, Any] | None:
    """Parse JSON object/array shape only; mask opaque keys, omit all scalar values."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        return None

    if isinstance(parsed, dict):
        opaque_key_count = 0
        display_keys: list[str] = []
        field_types: dict[str, Any] = {}
        for raw_key, raw_val in parsed.items():
            key_str = str(raw_key)
            if _is_safe_json_key(key_str):
                safe_key = key_str
                key_is_opaque = False
            else:
                safe_key = "<opaque-key>"
                opaque_key_count += 1
                key_is_opaque = True
            display_keys.append(safe_key)
            if isinstance(raw_val, dict) and raw_val and not key_is_opaque:
                nested: dict[str, str] = {}
                for sub_key, sub_val in raw_val.items():
                    sub_str = str(sub_key)
                    if _is_safe_json_key(sub_str):
                        safe_sub = sub_str
                    else:
                        safe_sub = "<opaque-key>"
                        opaque_key_count += 1
                    _record_field_type(nested, safe_sub, _json_scalar_or_container_type(sub_val))
                field_types[safe_key] = dict(sorted(nested.items()))
            else:
                _record_field_type(field_types, safe_key, _json_scalar_or_container_type(raw_val))
        return {
            "json_type": "object",
            "key_count": len(parsed),
            "keys": sorted(display_keys),
            "opaque_key_count": opaque_key_count,
            "field_types": dict(sorted(field_types.items())),
        }

    if isinstance(parsed, list):
        element_types = sorted({_json_element_type(item) for item in parsed})
        return {
            "json_type": "array",
            "item_count": len(parsed),
            "element_types": element_types,
        }

    return None


def _validate_authority_member(member: str) -> tuple[str, int | None] | None:
    """Validate one ``host[:port]`` or ``[ipv6][:port]`` authority member."""
    if not member:
        return None
    if member.startswith("["):
        close = member.find("]")
        if close < 0:
            return None
        ipv6_inner = member[1:close]
        rest = member[close + 1 :]
        try:
            ipaddress.IPv6Address(ipv6_inner)
        except ValueError:
            return None
        host = f"[{ipv6_inner}]"
        if not rest:
            return host, None
        if not rest.startswith(":"):
            return None
        port_text = rest[1:]
        if not port_text.isdigit():
            return None
        port = int(port_text)
        if not (1 <= port <= 65535):
            return None
        return host, port

    if ":" in member:
        host, _, port_text = member.partition(":")
        if ":" in port_text or not port_text.isdigit():
            return None
        port = int(port_text)
        if not (1 <= port <= 65535):
            return None
    else:
        host = member
        port = None

    if not _HOSTNAME_RE.fullmatch(host):
        return None
    if not any(ch.isalnum() for ch in host):
        return None
    return host, port


def _parse_dsn(text: str) -> dict[str, Any] | None:
    """Parse a single-line URI/DSN into metadata while failing closed on traps."""
    candidate = text
    if candidate.endswith("\r\n"):
        candidate = candidate[:-2]
    elif candidate.endswith("\n"):
        candidate = candidate[:-1]
    if "\n" in candidate or "\r" in candidate:
        return None

    match = _DSN_RE.fullmatch(candidate)
    if match is None:
        return None

    jdbc_prefix, base_scheme, after_scheme = match.group(1), match.group(2), match.group(3)
    lower_base = base_scheme.lower()
    full_scheme = f"jdbc:{lower_base}" if jdbc_prefix else lower_base
    inner_uri = f"{base_scheme}://{after_scheme}"

    try:
        parsed = urllib.parse.urlsplit(inner_uri)
    except ValueError:
        return {
            "scheme": full_scheme,
            "has_userinfo": "@" in after_scheme,
            "parse_warning": "malformed-authority",
        }

    # Fail-closed unencoded-delimiter trap: if an unencoded ``/``, ``?``, or ``#``
    # appears inside userinfo before ``@host``, ``urlsplit`` terminates ``netloc``
    # early and pushes password bytes into ``path``, ``query``, or ``fragment``
    # (or if two ``@`` exist, into ``hostport``). Refuse to emit any authority,
    # path, database, or query metadata whenever ``@`` leaks past ``netloc``.
    if ("@" in after_scheme and "@" not in parsed.netloc) or (
        "@" in parsed.netloc
        and ("@" in parsed.path or "@" in parsed.query or "@" in parsed.fragment)
    ):
        return {
            "scheme": full_scheme,
            "has_userinfo": True,
            "parse_warning": "unencoded-delimiter-in-userinfo",
        }

    userinfo, sep, hostport = parsed.netloc.rpartition("@")
    has_userinfo = bool(sep)
    if sep:
        user_part, colon, pass_part = userinfo.partition(":")
        has_username = bool(user_part)
        has_password = bool(colon and pass_part)
    else:
        has_username = False
        has_password = False

    details: dict[str, Any] = {
        "scheme": full_scheme,
        "has_userinfo": has_userinfo,
        "has_username": has_username,
        "has_password": has_password,
    }

    if hostport:
        members = hostport.split(",")
        validated: list[tuple[str, int | None]] = []
        authority_valid = True
        for member in members:
            checked = _validate_authority_member(member)
            if checked is None:
                authority_valid = False
                break
            validated.append(checked)
        if authority_valid and validated:
            if len(validated) == 1:
                details["host"] = validated[0][0]
                if validated[0][1] is not None:
                    details["port"] = validated[0][1]
            else:
                details["hosts"] = [
                    f"{host}:{port}" if port is not None else host for host, port in validated
                ]
        else:
            # Fail closed on malformed authority: omit path/database/query metadata
            # because unparsed authority bytes (e.g. missing `@` in user:pass/db?k=v)
            # can cause secret segments to land in `path` or `query`.
            details["parse_warning"] = "malformed-authority"
            return details

    segments = [seg for seg in parsed.path.split("/") if seg]
    details["path_segments"] = len(segments)
    if (
        lower_base in _DB_SCHEMES
        and len(segments) == 1
        and _DB_NAME_RE.fullmatch(segments[0])
        and not _looks_like_token(segments[0], min_len=24)
    ):
        details["database"] = segments[0]

    query_keys_set: set[str] = set()
    opaque_query_key_count = 0
    if parsed.query:
        for raw_key, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
            if _is_safe_query_key(raw_key):
                query_keys_set.add(raw_key)
            else:
                opaque_query_key_count += 1
    details["query_keys"] = sorted(query_keys_set)
    details["opaque_query_key_count"] = opaque_query_key_count
    return details


def _parse_env(text: str, *, explicit: bool) -> dict[str, Any] | None:
    """Parse ``KEY=VALUE`` env blocks into sorted key names only.

    In ``auto`` mode, require either >= 2 matching uppercase assignment lines or
    >= 1 explicit ``export KEY=...`` line so a single-line opaque password
    containing ``=`` (e.g. ``kX9pQ=zR2mL``) never leaks its prefix as an env key.
    """
    lines = text.splitlines()
    comment_lines = 0
    blank_lines = 0
    keys: set[str] = set()
    content_count = 0
    has_export_line = False
    line_re = _ENV_EXPLICIT_LINE_RE if explicit else _ENV_AUTO_LINE_RE

    for line in lines:
        stripped = line.strip()
        if not stripped:
            blank_lines += 1
            continue
        if stripped.startswith("#"):
            comment_lines += 1
            continue
        match = line_re.match(stripped)
        if match is None:
            return None
        content_count += 1
        keys.add(match.group(1))
        if not explicit and _ENV_AUTO_EXPORT_RE.match(stripped) is not None:
            has_export_line = True

    if content_count == 0:
        return None
    if not explicit and content_count < 2 and not has_export_line:
        return None

    return {
        "key_count": len(keys),
        "keys": sorted(keys),
        "comment_lines": comment_lines,
        "blank_lines": blank_lines,
    }


def _classify_utf8(
    text: str,
    *,
    fmt: str,
    length_bytes: int,
    line_count: int,
    has_trailing_newline: bool,
) -> InspectReport:
    if fmt not in INSPECT_FORMATS:
        return InspectReport(
            kind="opaque",
            length_bytes=length_bytes,
            line_count=line_count,
            has_trailing_newline=has_trailing_newline,
            is_utf8=True,
        )

    def _report(kind: str, details: dict[str, Any]) -> InspectReport:
        return InspectReport(
            kind=kind,
            length_bytes=length_bytes,
            line_count=line_count,
            has_trailing_newline=has_trailing_newline,
            is_utf8=True,
            details=details,
        )

    if fmt == "pem":
        pem = _parse_pem(text)
        if pem is not None:
            return _report("pem", pem)
    elif fmt == "json":
        js = _parse_json(text)
        if js is not None:
            return _report("json", js)
    elif fmt == "dsn":
        dsn = _parse_dsn(text)
        if dsn is not None:
            return _report("dsn", dsn)
    elif fmt == "env":
        env = _parse_env(text, explicit=True)
        if env is not None:
            return _report("env", env)
    else:
        # Auto-detection order: pem -> json -> dsn -> env -> opaque.
        pem = _parse_pem(text)
        if pem is not None:
            return _report("pem", pem)
        js = _parse_json(text)
        if js is not None:
            return _report("json", js)
        dsn = _parse_dsn(text)
        if dsn is not None:
            return _report("dsn", dsn)
        env = _parse_env(text, explicit=False)
        if env is not None:
            return _report("env", env)

    return InspectReport(
        kind="opaque",
        length_bytes=length_bytes,
        line_count=line_count,
        has_trailing_newline=has_trailing_newline,
        is_utf8=True,
    )


def inspect_bytes(raw: bytes, *, fmt: str = "auto") -> InspectReport:
    """Return a value-free :class:`InspectReport` for ``raw`` bytes.

    Fail-closed exception boundary: any unexpected parsing error degrades
    cleanly to ``kind="opaque"`` with base metadata only, and never echoes raw
    input bytes or exception text derived from them.
    """
    data = bytes(raw)
    length_bytes = len(data)
    has_trailing_newline = data.endswith(b"\n")
    line_count = len(data.splitlines()) if data else 0

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return InspectReport(
            kind="opaque",
            length_bytes=length_bytes,
            line_count=line_count,
            has_trailing_newline=has_trailing_newline,
            is_utf8=False,
        )

    try:
        return _classify_utf8(
            text,
            fmt=fmt,
            length_bytes=length_bytes,
            line_count=line_count,
            has_trailing_newline=has_trailing_newline,
        )
    except Exception:
        return InspectReport(
            kind="opaque",
            length_bytes=length_bytes,
            line_count=line_count,
            has_trailing_newline=has_trailing_newline,
            is_utf8=True,
        )


def inspect_stdin_cli(args: argparse.Namespace) -> int:
    """Fast-path CLI handler for ``lop secret inspect`` reading from stdin.

    Runs completely offline without opening the secret store or importing
    ``cryptography`` / ``sqlite3``.
    """
    if getattr(args, "fingerprint", False):
        print(
            "lop secret inspect: --fingerprint is only supported for stored secrets "
            "(keyed HMAC), not stdin",
            file=sys.stderr,
        )
        return 2

    if sys.stdin is None or sys.stdin.isatty():
        print(
            "lop secret inspect: pipe secret bytes on stdin or pass a stored secret NAME.\n"
            "  kubectl get secret NAME -o jsonpath='{.data.KEY}' | base64 -d | lop secret inspect\n"
            "  lop secret inspect NAME",
            file=sys.stderr,
        )
        return 2

    raw = sys.stdin.buffer.read(MAX_INSPECT_BYTES + 1)
    if len(raw) > MAX_INSPECT_BYTES:
        print(
            f"lop secret inspect: stdin exceeds maximum inspect size ({MAX_INSPECT_BYTES} bytes)",
            file=sys.stderr,
        )
        return 2

    fmt = getattr(args, "format", "auto") or "auto"
    report = inspect_bytes(raw, fmt=fmt)
    if getattr(args, "json", False):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.render_text())
    return 0
