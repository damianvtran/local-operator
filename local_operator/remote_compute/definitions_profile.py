"""Owner-side publisher for the references-only definitions profile (design §4.8).

The OWNER DEVICE (this laptop) publishes one profile describing WHAT the user's
cloud sessions should have — the user-scope MCP server definitions, skill names
and agent-definition names — over its own authenticated cloud route
(``PUT /v1/remote-compute/cloud/definitions-profile``). The runner receives it
as ``session_config.profile`` on bootstrap and writes ``mcp.json`` with
``${NAME}`` references; the values resolve from the lease-backed secret store.

REFERENCES ONLY, NEVER VALUES.
--------------------------------
Every ``env`` / ``headers`` binding in the profile is a ``ref:<NAME>`` state —
exactly the classification ``network.mcpdefs.environment_state`` already gives
a mesh definitions row. A literal on this device is first ADOPTED into the
encrypted secret store and rewritten to ``${NAME}`` in ``mcp.json`` by the
mesh's own adoption operation (:func:`adopt_literal_credentials`, the same
rules as ``mesh-mcp-credentials.md`` §2), and only then does its reference
travel. A literal that could not be adopted (a name collision with different
bytes, a non-text value) is never sent: the key is dropped from the profile
and the server's status says ``missing_source``.

No value, token or secret is ever returned, logged or put in the profile: the
builder reads ``mcp.json`` only through :func:`mcpdefs.server_row` (which turns
each value into ``ref:<NAME>`` or ``literal-held``) and the assembled profile is
re-validated by :func:`assert_references_only` before it can be published.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.remote_compute.errors import InvalidRequest

#: The reference-state prefix ``mcpdefs.environment_state`` writes.
REF_PREFIX = "ref:"


@dataclasses.dataclass(frozen=True)
class ProfileBuild:
    """One build: the profile plus what adopting literals did (names only)."""

    profile: dict[str, Any]
    adoption: dict[str, Any]
    #: ``{server: [dropped env/header keys]}`` — bindings that stayed literal
    #: after adoption and so are NOT in the profile.
    dropped: dict[str, list[str]]


def _resolve_root(config_dir: Path | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir()


def _read_mcp_document(root: Path) -> dict[str, Any]:
    """The user-scope ``mcp.json`` as a dict; ``{}`` when absent or unusable."""
    try:
        text = (root / "mcp.json").read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        document = json.loads(text)
    except ValueError:
        return {}
    return document if isinstance(document, dict) else {}


def _entries(document: Mapping[str, Any]) -> dict[str, Any]:
    entries = document.get("mcpServers")
    return dict(entries) if isinstance(entries, Mapping) else {}


def _refs_only(states: Any) -> tuple[dict[str, str], list[str]]:
    """``({key: "ref:NAME"}, [dropped keys])`` from mcpdefs' per-binding states."""
    refs: dict[str, str] = {}
    dropped: list[str] = []
    if not isinstance(states, Mapping):
        return refs, dropped
    for key, state in sorted(states.items(), key=lambda pair: str(pair[0])):
        text = str(state or "")
        if text.startswith(REF_PREFIX) and len(text) > len(REF_PREFIX):
            refs[str(key)] = text
        else:
            # ``literal-held`` (or anything this build cannot vouch for) is a
            # value that must not travel. The binding is left out; status names
            # the server as missing_source.
            dropped.append(str(key))
    return refs, dropped


def _profile_row(name: str, raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """One MCP server as the references-only profile row + dropped binding keys."""
    from local_operator.network import mcpdefs

    row = mcpdefs.server_row(name, raw)
    transport = str(row.get("transport") or "stdio")
    raw_fields = row.get("raw")
    fields: Mapping[str, Any] = raw_fields if isinstance(raw_fields, Mapping) else {}
    out: dict[str, Any] = {"name": name, "transport": transport}
    dropped: list[str] = []
    if transport == "stdio":
        out["command"] = str(fields.get("command") or "")
        out["args"] = [str(item) for item in (fields.get("args") or [])]
        env_refs, env_dropped = _refs_only(fields.get("env"))
        out["env"] = env_refs
        out["headers"] = {}
        dropped.extend(env_dropped)
    else:
        out["url"] = str(fields.get("url") or "")
        header_refs, header_dropped = _refs_only(fields.get("headers"))
        out["headers"] = header_refs
        out["env"] = {}
        dropped.extend(header_dropped)
    # ``_assemble_row`` re-packs a declared type as ``auth: {type: ...}``; read
    # that shape (and the assembled ``auth_type`` field) so both spellings work.
    auth_block = fields.get("auth")
    auth_type = fields.get("auth_type") or (
        auth_block.get("type") if isinstance(auth_block, Mapping) else None
    )
    out["oauth"] = str(auth_type or "") == "oauth"
    return out, dropped


def _skill_names(root: Path) -> list[str]:
    """User-scope skill names (``~/.local-operator/skills`` + this profile's store)."""
    try:
        from local_operator.skills.discovery import discover_skills
    except Exception:  # noqa: BLE001 — names are best-effort filler for the profile
        return []
    roots = [Path.home() / ".local-operator" / "skills"]
    managed = root / "skills"
    if managed not in roots:
        roots.append(managed)
    try:
        skills, _warnings = discover_skills(roots, config_dir=root)
    except Exception:  # noqa: BLE001
        return []
    return sorted({str(skill.name) for skill in skills if getattr(skill, "name", "")})


def _agent_names(root: Path) -> list[str]:
    """Registered agent-definition names (the user's own roster, never seeds)."""
    try:
        from local_operator.agents import AgentRegistry

        registry = AgentRegistry(root, initialize=False, migrate=False)
        return sorted({str(a.name) for a in registry.list_agents() if getattr(a, "name", "")})
    except Exception:  # noqa: BLE001 — a missing registry is an empty list, never an error
        return []


def assert_references_only(profile: Mapping[str, Any]) -> None:
    """Refuse a profile carrying anything but ``ref:<NAME>`` reference states.

    The last fence before the wire: the builder only ever emits ``ref:``
    states, so a violation here means a caller hand-built a profile with a
    value in it. Refusing is the only safe answer — never send the literal.
    """
    rows = profile.get("mcp")
    if not isinstance(rows, list):
        raise InvalidRequest("profile.mcp must be a list.", code="invalid_request", status=400)
    for row in rows:
        if not isinstance(row, Mapping):
            raise InvalidRequest(
                "profile.mcp rows must be objects.", code="invalid_request", status=400
            )
        for field in ("env", "headers"):
            bindings = row.get(field)
            if not isinstance(bindings, Mapping):
                raise InvalidRequest(
                    f"profile.mcp[{row.get('name', '')}].{field} must be an object.",
                    code="invalid_request",
                    status=400,
                )
            for key, state in bindings.items():
                if not (
                    isinstance(state, str)
                    and state.startswith(REF_PREFIX)
                    and len(state) > len(REF_PREFIX)
                ):
                    raise InvalidRequest(
                        f"profile.mcp[{row.get('name', '')}].{field}.{key} is not a reference; "
                        "only ref:NAME values may be published.",
                        code="invalid_request",
                        status=400,
                    )
    for field in ("skills", "agents"):
        names = profile.get(field, [])
        if not isinstance(names, list) or any(
            not isinstance(item, str) or not item.strip() for item in names
        ):
            raise InvalidRequest(
                f"profile.{field} must be a list of names.", code="invalid_request", status=400
            )


def build_definitions_profile(
    *,
    config_dir: Path | None = None,
    adopt: bool = True,
) -> ProfileBuild:
    """Build the references-only profile from this device's ``mcp.json``.

    With ``adopt=True`` the mesh's own adoption runs first: every literal
    ``env``/``headers`` value in the user-scope ``mcp.json`` is written to the
    encrypted secret store and the config rewritten to exactly ``${NAME}``.
    Whatever is still literal afterwards is dropped from the profile, never
    carried.
    """
    root = _resolve_root(config_dir)
    adoption: dict[str, Any] = {}
    if adopt:
        from local_operator.mcp.credential_sources import (
            CredentialAdoptionError,
            adopt_literal_credentials,
        )

        try:
            adoption = adopt_literal_credentials(root)
        except CredentialAdoptionError as exc:
            raise InvalidRequest(
                f"could not adopt the MCP config's literal credentials: {exc}",
                code="invalid_request",
                status=400,
            ) from None

    document = _read_mcp_document(root)
    rows: list[dict[str, Any]] = []
    dropped: dict[str, list[str]] = {}
    for name, raw in sorted(_entries(document).items(), key=lambda pair: str(pair[0])):
        if not isinstance(raw, Mapping):
            continue
        row, dropped_keys = _profile_row(str(name), raw)
        rows.append(row)
        if dropped_keys:
            dropped[str(name)] = dropped_keys

    profile: dict[str, Any] = {
        "mcp": rows,
        "skills": _skill_names(root),
        "agents": _agent_names(root),
    }
    assert_references_only(profile)
    return ProfileBuild(profile=profile, adoption=adoption, dropped=dropped)


def _device_source(root: Path) -> dict[str, Any]:
    from local_operator.remote_compute.credential_lease_publish import (
        _device_source as device_source,
    )

    return device_source(root)


async def sync_definitions_profile(
    client: CloudComputeClient,
    *,
    config_dir: Path | None = None,
    adopt: bool = True,
) -> ProfileBuild:
    """Build (adopting literals) and PUT the profile; returns the build only."""
    root = _resolve_root(config_dir)
    built = build_definitions_profile(config_dir=root, adopt=adopt)
    assert_references_only(built.profile)
    await client.put_definitions_profile(profile=built.profile, source=_device_source(root))
    return built


def definitions_status(
    *,
    config_dir: Path | None = None,
    published: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Per-server rows mirroring the mesh credential status table (§5).

    One row per MCP server known locally (user-scope ``mcp.json``) or in the
    published profile: ``{name, state, reason, published}`` where ``state`` is
    the mesh status word (``synced``/``expired``/``needs_operator_login``/
    ``not_yet_synced``/``missing_source``/``revoked``/``unknown``). Status is
    computed on THIS device with the mesh's own reader so a cloud rollout and
    a mesh rollout cannot disagree about what a server's state is called.
    """
    from local_operator.mcp.credential_status import server_states

    root = _resolve_root(config_dir)
    try:
        states = server_states(str(Path.cwd()), base=root)
    except Exception:  # noqa: BLE001 — a status read never fails the command
        states = {}
    published_names: set[str] = set()
    if isinstance(published, Mapping):
        for row in published.get("mcp") or []:
            if isinstance(row, Mapping) and row.get("name"):
                published_names.add(str(row["name"]))
    local_names = set(_entries(_read_mcp_document(root)))
    rows: list[dict[str, Any]] = []
    for name in sorted(local_names | published_names | set(states)):
        state = states.get(name) if isinstance(states, Mapping) else None
        state_map = state if isinstance(state, Mapping) else {}
        state_word = str(state_map.get("state") or "unknown")
        reason = str(state_map.get("reason") or "")
        rows.append(
            {
                "name": name,
                "state": state_word,
                "reason": reason,
                "published": name in published_names,
            }
        )
    return rows


def format_definitions_row(row: Mapping[str, Any]) -> str:
    """One status line: name / state / published / reason — never a value."""
    line = (
        f"server={row.get('name', '')} state={row.get('state', '')} "
        f"published={'yes' if row.get('published') else 'no'}"
    )
    reason = row.get("reason")
    if reason:
        line += f" reason={reason}"
    return line


def _summary_line(profile: Mapping[str, Any]) -> str:
    def _size(value: Any) -> int:
        return len(value) if isinstance(value, list) else 0

    return (
        f"mcp={_size(profile.get('mcp'))} skills={_size(profile.get('skills'))} "
        f"agents={_size(profile.get('agents'))}"
    )


def _reference_name(state: str) -> str | None:
    """``NAME`` from a ``ref:NAME`` state, when ``${NAME}`` is a legal reference."""
    from types import SimpleNamespace

    from local_operator.mcp.secret_refs import public_secret_refs

    if not isinstance(state, str) or not state.startswith(REF_PREFIX):
        return None
    name = state[len(REF_PREFIX) :]
    if not name or "${" in name or "}" in name:
        return None
    published = public_secret_refs(SimpleNamespace(env={"K": "${" + name + "}"}, headers={}))
    ids = [str(ref.get("id") or "") for ref in published]
    return name if ids == [name] else None


def materialise_mcp_json(config_dir: Path, profile: Mapping[str, Any]) -> list[str]:
    """Write ``mcp.json`` with ``${NAME}`` references from a bootstrap profile.

    Runner side of design §4.8: ``session_config.profile`` carries MCP server
    definitions whose env/headers bindings are ``ref:NAME`` states only. This
    turns each into exactly ``${NAME}`` — the value is resolved later from the
    lease-backed encrypted store, never here — and merges the servers into the
    runner's ``<config_dir>/mcp.json`` through the one MCP config write
    discipline (atomic, mode 0600).

    Fail closed on shape, never on value: a row that is not a known transport,
    a binding that is not a legal ``ref:NAME``, or a header the transport owns
    is skipped (never rewritten as a literal). Returns the server names written.
    """
    from local_operator.mcp.config import (
        SERVER_NAME_RE,
        TRANSPORT_OWNED_HEADERS,
        _write_json_atomic,
    )

    rows = profile.get("mcp") if isinstance(profile, Mapping) else None
    if not isinstance(rows, list):
        raise InvalidRequest("profile.mcp must be a list.", code="invalid_request", status=400)
    servers: dict[str, Any] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "")
        transport = str(row.get("transport") or "")
        if not SERVER_NAME_RE.fullmatch(name) or transport not in ("stdio", "http", "sse"):
            continue
        entry: dict[str, Any] = {"type": transport}
        if transport == "stdio":
            command = row.get("command")
            if not isinstance(command, str) or not command:
                continue
            entry["command"] = command
            args = row.get("args")
            if isinstance(args, list):
                entry["args"] = [str(a) for a in args]
            bindings = row.get("env")
            target = "env"
        else:
            url = row.get("url")
            if not isinstance(url, str) or not url:
                continue
            entry["url"] = url
            bindings = row.get("headers")
            target = "headers"
        resolved: dict[str, str] = {}
        if isinstance(bindings, Mapping):
            for key, state in bindings.items():
                if target == "headers" and str(key).lower() in TRANSPORT_OWNED_HEADERS:
                    continue
                secret = _reference_name(str(state))
                if secret is not None:
                    resolved[str(key)] = "${" + secret + "}"
        entry[target] = resolved
        if row.get("oauth") is True:
            entry["auth"] = {"type": "oauth"}
        servers[name] = entry
    if not servers:
        return []
    path = Path(config_dir) / "mcp.json"
    document: dict[str, Any] = {}
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            document = existing
    except (OSError, ValueError):
        document = {}
    current = document.get("mcpServers")
    merged = dict(current) if isinstance(current, Mapping) else {}
    merged.update(servers)
    document["mcpServers"] = merged
    _write_json_atomic(path, document)
    return sorted(servers)


def cloud_definitions_command(args: Any) -> int:
    """``lop cloud definitions show|sync [--dry-run]``."""
    import asyncio
    import sys

    from local_operator.remote_compute.cloud_client import has_radient_login

    sub = getattr(args, "cloud_definitions_command", None)
    if sub not in ("show", "sync"):
        print(
            "Usage: lop cloud definitions show|sync [--dry-run]",
            file=sys.stderr,
        )  # i18n: ignore CLI usage line
        return 2
    dry_run = bool(getattr(args, "dry_run", False))
    if sub == "sync" and dry_run:
        try:
            built = build_definitions_profile(adopt=False)
        except Exception as exc:  # noqa: BLE001 — mapped message, no traceback
            print(str(exc) or type(exc).__name__, file=sys.stderr)
            return 1
        print(_summary_line(built.profile))
        for row in built.profile.get("mcp", []):
            print(f"server={row.get('name', '')} transport={row.get('transport', '')}")
        print(json.dumps(built.profile, ensure_ascii=False, sort_keys=True))
        return 0
    if not has_radient_login():
        print(
            "Sign in with Radient to manage cloud definitions.", file=sys.stderr
        )  # i18n: ignore CLI status line
        return 1

    async def _go() -> tuple[int, list[str], list[str]]:
        client = CloudComputeClient()
        try:
            if sub == "sync":
                built = await sync_definitions_profile(
                    client, adopt=not bool(getattr(args, "no_adopt", False))
                )
                lines = [_summary_line(built.profile)]
                for server, keys in sorted(built.dropped.items()):
                    lines.append(
                        f"server={server} state=missing_source reason=literal not adopted: "
                        f"{', '.join(keys)}"
                    )
                return 0, lines, []
            payload = await client.get_definitions_profile()
        finally:
            await client.aclose()
        published = payload.get("profile") if isinstance(payload, Mapping) else None
        if not isinstance(published, Mapping):
            return 0, ["No definitions profile is published for this account."], []
        lines = [_summary_line(published)]
        for row in definitions_status(published=published):
            lines.append(format_definitions_row(row))
        return 0, lines, []

    try:
        code, lines, notes = asyncio.run(_go())
    except Exception as exc:  # noqa: BLE001 — mapped refusal message, never a traceback
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    for note in notes:
        print(note, file=sys.stderr)
    return code


__all__ = [
    "REF_PREFIX",
    "ProfileBuild",
    "assert_references_only",
    "build_definitions_profile",
    "cloud_definitions_command",
    "definitions_status",
    "format_definitions_row",
    "materialise_mcp_json",
    "sync_definitions_profile",
]
