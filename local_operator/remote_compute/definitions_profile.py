"""Owner-side publisher for the references-only definitions profile (design §4.8).

The OWNER DEVICE (this laptop) publishes one profile describing WHAT the user's
cloud sessions should have — the user-scope URL-based MCP server definitions
and the skill/agent names — over its own authenticated cloud route
(``PUT /v1/remote-compute/cloud/credential-profile``). The runner receives it as
``session_config.profile`` on bootstrap and writes ``mcp.json`` with ``${NAME}``
references; the values resolve from the lease-backed secret store.

REFERENCES ONLY, NEVER VALUES
-----------------------------
Every ``env`` / ``headers`` entry in the profile is a ``ref:<NAME>`` string —
exactly the classification ``network.mcpdefs.environment_state`` already gives
a mesh definitions row. A literal on this device is first ADOPTED into the
encrypted secret store and rewritten to ``${NAME}`` in ``mcp.json`` by the
mesh's own adoption operation (:func:`adopt_literal_credentials`, the same
rules as ``mesh-mcp-credentials.md`` §2), and only then does its reference
travel. A literal that could not be adopted (a name collision with different
bytes, a non-text value) is never sent: the binding is dropped from the profile
and the server's status says so.

SERVER SHAPE (agent-server ``CloudCredentialProfile``)
------------------------------------------------------
``{"mcp": [{name, url, env: ["ref:NAME"..], headers: ["ref:NAME"..], oauth}],
"skills": [names], "agents": [names]}``. The document is URL-based MCP servers
only: a stdio server has no URL and cannot be carried, so it is skipped and
reported. The server refuses (400) anything it does not expect — a literal,
a non-https URL, an unknown field — so the builder mirrors the same validation
locally (:func:`assert_references_only`) and never sends a row the route would
refuse whole.

A ref's NAME is both the store name and the binding key on the runner: the
runner writes a ``headers`` entry ``ref:Authorization`` as header
``Authorization: ${Authorization}`` so the value resolves from the lease-backed
store under exactly the name the ref carries. Only ``env``/``headers`` entries
are ref-classified: a token embedded in an MCP server URL's query or path is
carried VERBATIM in the row's ``url`` — move it to a header reference instead.
The URL itself must still be a clean https URL with no userinfo or fragment.

Ref names are constrained to the RUNNER RESOLVER's own grammar
(``^[A-Za-z_][A-Za-z0-9_]*$``, ≤64 chars — ``mcp/secret_refs.py``'s
``_NAME_RE`` + the server's name bound), narrower than the server's:
a name the resolver cannot substitute can never resolve, so it is refused here.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.remote_compute.errors import InvalidRequest

#: The reference-state prefix ``mcpdefs.environment_state`` writes.
REF_PREFIX = "ref:"

#: Server bounds (agent-server CloudCredentialProfile*): mirrored so a profile
#: is refused here rather than by a 400 that stores nothing.
MAX_MCP_SERVERS = 50
MAX_REFS = 50
MAX_SKILLS = 200
MAX_AGENTS = 200
MAX_NAME_CHARS = 64
MAX_URL_BYTES = 2048
MAX_PROFILE_BYTES = 64 << 10

#: ``[A-Za-z0-9][A-Za-z0-9._-]*`` — the server's plain-identifier rule for a
#: server name, a ref name and a skill/agent name.
_PLAIN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: The runner resolver's own ref-name grammar (``mcp/secret_refs.py``
#: ``_NAME_RE``): a ref outside it lands in ``mcp.json`` as ``${NAME}`` that
#: the daemon never substitutes. Narrower on purpose than the server's
#: plain-identifier rule.
_REF_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclasses.dataclass(frozen=True)
class ProfileBuild:
    """One build: the profile plus what adopting literals did (names only)."""

    profile: dict[str, Any]
    adoption: dict[str, Any]
    #: ``{server: [unadopted env/header keys]}`` — bindings that stayed literal
    #: after adoption and so are NOT in the profile.
    dropped: dict[str, list[str]]
    #: Rows the server shape cannot carry: ``{"kind", "name", "reason"}``.
    skipped: list[dict[str, str]]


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


def _plain_name(value: str, *, limit: int = MAX_NAME_CHARS) -> bool:
    return bool(value) and len(value) <= limit and _PLAIN_NAME_RE.fullmatch(value) is not None


def _ref_name(state: str) -> str | None:
    """``NAME`` from a ``ref:NAME`` state, when NAME is a RESOLVABLE ref.

    Constrained to the runner resolver's grammar (``secret_refs._NAME_RE``) and
    the server's 64-char name bound: a name outside it would be accepted by the
    server yet could never be substituted into ``${NAME}`` on the runner.
    """
    if not isinstance(state, str) or not state.startswith(REF_PREFIX):
        return None
    name = state[len(REF_PREFIX) :]
    if not name or len(name) > MAX_NAME_CHARS or _REF_NAME_RE.fullmatch(name) is None:
        return None
    return name


def _valid_url(raw: str) -> bool:
    """The server's URL rule: absolute https, host, no userinfo, no fragment."""
    if not raw or len(raw) > MAX_URL_BYTES or any(ch.isspace() for ch in raw):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return False
    try:
        parts = urlsplit(raw)
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and bool(parts.netloc)
        and "@" not in parts.netloc
        and (not parts.fragment)
    )


def _refs_from_states(states: Any) -> tuple[list[str], list[str]]:
    """``([ref:NAME, ...], [dropped keys])`` from mcpdefs' per-binding states."""
    refs: list[str] = []
    dropped: list[str] = []
    if not isinstance(states, Mapping):
        return refs, dropped
    for key, state in sorted(states.items(), key=lambda pair: str(pair[0])):
        name = _ref_name(str(state or ""))
        if name is None:
            # ``literal-held`` (or anything this build cannot vouch for) never
            # travels. The binding is left out and reported.
            dropped.append(str(key))
        elif f"{REF_PREFIX}{name}" not in refs:
            refs.append(f"{REF_PREFIX}{name}")
    return refs, dropped


def _profile_row(name: str, raw: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str], str]:
    """One MCP server as a profile row, or ``(None, [], reason)`` when uncarryable."""
    from local_operator.network import mcpdefs

    if not _plain_name(name):
        return None, [], "invalid_name"
    row = mcpdefs.server_row(name, raw)
    transport = str(row.get("transport") or "stdio")
    if transport == "stdio":
        # The server profile is URL-based MCP servers only: a stdio server has
        # no URL to publish (its command/args cannot be carried).
        return None, [], "stdio"
    raw_fields = row.get("raw")
    fields: Mapping[str, Any] = raw_fields if isinstance(raw_fields, Mapping) else {}
    url = str(fields.get("url") or "")
    if not _valid_url(url):
        return None, [], "invalid_url"
    headers, dropped = _refs_from_states(fields.get("headers"))
    auth_block = fields.get("auth")
    auth_type = fields.get("auth_type") or (
        auth_block.get("type") if isinstance(auth_block, Mapping) else None
    )
    profile_row: dict[str, Any] = {
        "name": name,
        "url": url,
        "env": [],
        "headers": headers[:MAX_REFS],
        "oauth": str(auth_type or "") == "oauth",
    }
    return profile_row, dropped, ""


def _name_list(
    names: list[str], *, limit: int, kind: str, skipped: list[dict[str, str]]
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        name = str(raw).strip()
        if not _plain_name(name):
            skipped.append({"kind": kind, "name": name[:MAX_NAME_CHARS], "reason": "invalid_name"})
            continue
        if name in seen:
            continue
        if len(out) >= limit:
            skipped.append({"kind": kind, "name": name, "reason": "too_many"})
            continue
        seen.add(name)
        out.append(name)
    return out


def assert_references_only(profile: Mapping[str, Any]) -> None:
    """Refuse a profile the server route would refuse — and anything with a value.

    The last fence before the wire: the builder only ever emits ``ref:NAME``
    states and server-legal rows, so a violation here means a caller hand-built
    a profile with a value in it (or a shape the strict decoder rejects). The
    rules mirror agent-server's ``normalizeCloudCredentialProfile`` so a build
    that passes is a PUT that stores.
    """
    if not isinstance(profile, Mapping):
        raise InvalidRequest("profile must be an object.", code="invalid_request", status=400)
    for key in ("mcp", "skills", "agents"):
        if not isinstance(profile.get(key), list):
            raise InvalidRequest(
                f"profile.{key} must be a list.", code="invalid_request", status=400
            )
    rows = profile["mcp"]
    if len(rows) > MAX_MCP_SERVERS:
        raise InvalidRequest(
            "profile has too many mcp servers.", code="invalid_request", status=400
        )
    names: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise InvalidRequest(
                "profile.mcp rows must be objects.", code="invalid_request", status=400
            )
        if set(row) - {"name", "url", "env", "headers", "oauth"}:
            raise InvalidRequest(
                "profile.mcp rows carry unknown fields.", code="invalid_request", status=400
            )
        name = row.get("name")
        if not isinstance(name, str) or not _plain_name(name) or name in names:
            raise InvalidRequest(
                "profile.mcp server names must be unique plain identifiers.",
                code="invalid_request",
                status=400,
            )
        names.add(name)
        url = row.get("url")
        if not isinstance(url, str) or not _valid_url(url):
            raise InvalidRequest(
                "profile.mcp server url must be an https URL without userinfo or fragment.",
                code="invalid_request",
                status=400,
            )
        for field in ("env", "headers"):
            refs = row.get(field)
            if not isinstance(refs, list) or len(refs) > MAX_REFS:
                raise InvalidRequest(
                    f"profile.mcp[{name}].{field} must be a bounded list.",
                    code="invalid_request",
                    status=400,
                )
            seen: set[str] = set()
            for ref in refs:
                if not isinstance(ref, str) or _ref_name(ref) is None or ref in seen:
                    raise InvalidRequest(
                        f"profile.mcp[{name}].{field} accepts only unique ref:NAME references.",
                        code="invalid_request",
                        status=400,
                    )
                seen.add(ref)
        if not isinstance(row.get("oauth"), bool):
            raise InvalidRequest(
                f"profile.mcp[{name}].oauth must be a boolean.", code="invalid_request", status=400
            )
    if len(profile["skills"]) > MAX_SKILLS or len(profile["agents"]) > MAX_AGENTS:
        raise InvalidRequest(
            "profile has too many skill or agent names.", code="invalid_request", status=400
        )
    for field in ("skills", "agents"):
        for item in profile[field]:
            if not isinstance(item, str) or not _plain_name(item):
                raise InvalidRequest(
                    f"profile.{field} names must be plain identifiers.",
                    code="invalid_request",
                    status=400,
                )
    encoded = json.dumps(profile, ensure_ascii=False).encode("utf-8")
    if len(encoded) > MAX_PROFILE_BYTES:
        raise InvalidRequest("profile is too large.", code="invalid_request", status=400)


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
    carried. Rows the server's URL-based shape cannot carry (stdio servers, a
    non-https URL, an illegal name) are skipped and reported.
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
    skipped: list[dict[str, str]] = []
    for name, raw in sorted(_entries(document).items(), key=lambda pair: str(pair[0])):
        if not isinstance(raw, Mapping):
            continue
        row, dropped_keys, reason = _profile_row(str(name), raw)
        if row is None:
            skipped.append({"kind": "mcp", "name": str(name), "reason": reason})
            continue
        if len(rows) >= MAX_MCP_SERVERS:
            skipped.append({"kind": "mcp", "name": str(name), "reason": "too_many_servers"})
            continue
        rows.append(row)
        if dropped_keys:
            dropped[str(name)] = dropped_keys

    profile: dict[str, Any] = {
        "mcp": rows,
        "skills": _name_list(_skill_names(root), limit=MAX_SKILLS, kind="skill", skipped=skipped),
        "agents": _name_list(_agent_names(root), limit=MAX_AGENTS, kind="agent", skipped=skipped),
    }
    assert_references_only(profile)
    return ProfileBuild(profile=profile, adoption=adoption, dropped=dropped, skipped=skipped)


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
    await client.put_credential_profile(profile=built.profile)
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


def is_published_profile(payload: Mapping[str, Any]) -> bool:
    """Whether a GET body is a published profile (an empty one has no ``updated_at``)."""
    return bool(payload.get("updated_at")) or any(
        payload.get(field) for field in ("mcp", "skills", "agents")
    )


def materialise_mcp_json(config_dir: Path, profile: Mapping[str, Any]) -> list[str]:
    """Write ``mcp.json`` with ``${NAME}`` references from a bootstrap profile.

    Runner side of design §4.8: ``session_config.profile`` arrives in the
    server's URL-based shape — ``{name, url, env: ["ref:NAME"..], headers:
    ["ref:NAME"..], oauth}``. A ref's NAME is both the store name and the
    binding key: ``ref:Authorization`` becomes header ``Authorization:
    ${Authorization}`` (``ref:FOO`` → env ``FOO=${FOO}``). The value is resolved
    later from the lease-backed encrypted store, never here.

    Every URL server is written as a streamable-HTTP entry ``{type: "http",
    url, headers, auth?}``. Only ``headers`` refs are materialised: a URL-based
    server has no env binding in ``mcp.json``, and the builder emits ``env: []``
    for every row (a profile row that carries env refs still has them
    validated on the wire, but they are not written into the entry). Fail
    closed on shape, never on value: a name or url the server would refuse
    (``_plain_name`` / ``_valid_url`` re-applied here, defence in depth), a ref
    that is not a resolvable ``ref:NAME``, or a transport-owned header is
    skipped (never rewritten as a literal). Merges into any existing
    ``mcp.json`` through the one MCP config write discipline (atomic, mode
    0600). Returns the server names written.
    """
    from local_operator.mcp.config import TRANSPORT_OWNED_HEADERS, _write_json_atomic

    rows = profile.get("mcp") if isinstance(profile, Mapping) else None
    if not isinstance(rows, list):
        raise InvalidRequest("profile.mcp must be a list.", code="invalid_request", status=400)
    servers: dict[str, Any] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "")
        url = row.get("url")
        if not _plain_name(name) or not isinstance(url, str) or not _valid_url(url):
            continue
        headers: dict[str, str] = {}
        raw_headers = row.get("headers")
        if isinstance(raw_headers, list):
            for state in raw_headers:
                secret = _ref_name(str(state))
                if secret is None or secret.lower() in TRANSPORT_OWNED_HEADERS:
                    continue
                headers[secret] = "${" + secret + "}"
        entry: dict[str, Any] = {"type": "http", "url": url, "headers": headers}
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
    """``lop cloud definitions show|sync [--dry-run] [--no-adopt]``."""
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
            print(f"server={row.get('name', '')} url={row.get('url', '')}")
        for server, keys in sorted(built.dropped.items()):
            print(
                f"server={server} state=missing_source reason=literal not adopted: "
                f"{', '.join(keys)}"
            )
        for item in built.skipped:
            print(
                f"skipped={item.get('name', '')} kind={item.get('kind', '')} "
                f"reason={item.get('reason', '')}"
            )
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
                for item in built.skipped:
                    lines.append(
                        f"skipped={item.get('name', '')} kind={item.get('kind', '')} "
                        f"reason={item.get('reason', '')}"
                    )
                return 0, lines, []
            payload = await client.get_credential_profile()
        finally:
            await client.aclose()
        if not is_published_profile(payload):
            return 0, ["No definitions profile is published for this account."], []
        lines = [_summary_line(payload)]
        for row in definitions_status(published=payload):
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
    "is_published_profile",
    "materialise_mcp_json",
    "sync_definitions_profile",
]
