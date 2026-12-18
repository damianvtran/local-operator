"""Resolve just the missing roster dependencies of new private teams.

The wire roster names roles and nested teams, not IDs. Resolve exact names
within the selected tenant, never a fuzzy name or a public fallback. A locally
usable role/team is the runtime's first choice and is never replaced.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from local_operator.hub_org.catalogue import CatalogueItem, list_catalogue

# The existing desktop Radient request budget also bounds each pull read.
REQUEST_TIMEOUT = 30.0


def requirements(document: Mapping[str, Any]) -> set[tuple[str, str]]:
    names = {("agent", str(document.get("manager") or "manager").strip() or "manager")}
    slots = document.get("members")
    for slot in slots if isinstance(slots, list) else ():
        if isinstance(slot, Mapping) and (name := str(slot.get("role") or "").strip()):
            names.add(("team" if slot.get("kind") == "team" else "agent", name))
    return names


def present(kind: str, name: str, agents: Any, teams: Any) -> bool:
    if kind == "team":
        return teams.get_team_by_name(name) is not None
    from local_operator.agent_profiles import resolve_profile_or_specialist

    return resolve_profile_or_specialist(name, registry=agents)[0] is not None


def team_revision(document: Mapping[str, Any]) -> str:
    # The exact path already reads the document for its roster. Older hubs
    # without an opaque revision can still bind the ask to those same bytes.
    revision = document.get("revision")
    if isinstance(revision, str) and revision:
        return revision
    payload = json.dumps(dict(document), sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(payload.encode()).hexdigest()}"


@dataclass
class PreparedTeams:
    # Dependencies first; execute only this closure, never pull a whole kind.
    items: list[CatalogueItem] = field(default_factory=list)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def prepare_teams(
    config_dir: Path,
    tenant: str,
    client: Any,
    targets: Iterable[CatalogueItem],
    teams: Sequence[CatalogueItem],
    *,
    agent_registry: Any = None,
    agent_catalogue: Callable[[], Sequence[CatalogueItem]] | None = None,
    dependency_allowed: Callable[[CatalogueItem], bool] | None = None,
    admit: Callable[[], bool] | None = None,
) -> PreparedTeams:
    from local_operator.agents import AgentRegistry
    from local_operator.teams import MAX_ORG_DEPTH, TeamRegistry

    local_agents = agent_registry if agent_registry is not None else AgentRegistry(config_dir)
    local_teams = TeamRegistry(config_dir)
    result = PreparedTeams()
    remote: dict[str, Sequence[CatalogueItem]] = {"team": teams}
    staged: dict[str, tuple[CatalogueItem, ...]] = {}
    errors: dict[str, str] = {}
    visited: set[tuple[str, str]] = set()

    def visit(item: CatalogueItem, path: frozenset[str]) -> tuple[CatalogueItem, ...]:
        if item.kind != "team" or item.local != "absent":
            # Linking an authored local team keeps its own roster, not the hub's.
            return (item,)
        if item.hub_id in path or len(path) > MAX_ORG_DEPTH:
            raise ValueError(f"unresolvable nested team roster at {item.name!r}")
        if item.hub_id in staged:
            return staged[item.hub_id]
        if item.hub_id in errors:
            raise ValueError(errors[item.hub_id])
        if admit is not None and not admit():
            raise PermissionError("team auto-import is no longer enabled")
        try:
            document = client.get_team(item.hub_id, timeout=REQUEST_TIMEOUT)
            if (
                document.get("tenant_id") != tenant
                or document.get("id") != item.hub_id
                or document.get("visibility") not in (None, "org")
            ):
                raise ValueError("team detail did not match the selected organization and id")
            dependencies: list[CatalogueItem] = []
            for kind, name in sorted(requirements(document)):
                if present(kind, name, local_agents, local_teams):
                    continue
                if kind not in remote:
                    # One org agent listing only when a selected roster needs
                    # a role that cannot be resolved locally or from a seed.
                    remote[kind] = (
                        agent_catalogue()
                        if agent_catalogue is not None
                        else list_catalogue(
                            client,
                            tenant,
                            (kind,),
                            config_dir=config_dir,
                            agent_registry=local_agents,
                        )
                    )
                candidates = [row for row in remote[kind] if row.name.casefold() == name.casefold()]
                if len(candidates) != 1 or candidates[0].local != "absent":
                    raise ValueError(f"missing or ambiguous {kind} dependency {name!r}")
                # A newly published team cannot undo a removal of a previously
                # seen dependency, or bypass a failed import's retry deadline.
                if dependency_allowed is not None and not dependency_allowed(candidates[0]):
                    raise ValueError(f"unavailable {kind} dependency {name!r}")
                dependencies.extend(visit(candidates[0], path | {item.hub_id}))
        except Exception as exc:  # noqa: BLE001 - one incomplete roster doesn't hide healthy teams
            errors[item.hub_id] = str(exc)[:300]
            raise
        result.documents[item.hub_id] = document
        closure = tuple(
            dict.fromkeys([*dependencies, replace(item, revision=team_revision(document))])
        )
        staged[item.hub_id] = closure
        return closure

    for item in targets:
        try:
            closure = visit(item, frozenset())
        except Exception as exc:  # noqa: BLE001 - retry only the failed targets
            result.errors[item.hub_id] = str(exc)[:300]
            continue
        for dependency in closure:
            key = dependency.kind, dependency.hub_id
            if key not in visited:
                visited.add(key)
                result.items.append(dependency)
    return result
