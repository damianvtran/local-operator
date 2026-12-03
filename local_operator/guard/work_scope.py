"""C4 work-only authority, per-org team picker, and pause/resume policy store.

WHY THIS STORE EXISTS. Under C4 work-only Guard, sharing is NEVER install-wide
and NEVER fans out across organizations. Every member starts with ZERO teams
selected (unshared by default) and explicitly picks which teams belong to which
organization. This durable host-owned SQLite store at
``<config_dir>/guard/work_scope.sqlite3`` holds:

1. Per-org selected team IDs (``org_team_selections``), keyed by stable team ID
   from ``TeamRegistry`` (never by mutable display name/label).
2. Per-org ``work_paused`` state and monotonic ``policy_gen`` counter
   (``org_work_policy``). Pause/Resume and selection changes bump ``policy_gen``
   under a serialized handoff lock so prior session permits cannot race transport
   or resume retroactively.
3. Optional loopback-only local checker configuration (``local_checker_config``),
   strictly restricted to ``http://127.0.0.1:<port>`` or ``http://localhost:<port>``.

NEVER EDITABLE BY MODEL TOOLS OR GENERIC SETTINGS. Like ``consent.sqlite3``,
this store has its own file (0700 dir, 0600 file), creates nothing on
construction (zero cost for non-Team installs), and refuses unknown schema
generations rather than overwriting data.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from ._sqlite import open_store

logger = logging.getLogger(__name__)

WORK_SCOPE_SCHEMA_VERSION: Final = 2

TEAM_SOURCE_ORG: Final = "org"
TEAM_SOURCE_LOCAL: Final = "local"
TEAM_SOURCES: Final = frozenset({TEAM_SOURCE_ORG, TEAM_SOURCE_LOCAL})

AGENT_SOURCE_ORG: Final = "org"
AGENT_SOURCE_LOCAL: Final = "local"
AGENT_SOURCES: Final = frozenset({AGENT_SOURCE_ORG, AGENT_SOURCE_LOCAL})

TEAM_SCOPE_NONE: Final = "none"
TEAM_SCOPE_SELECTED: Final = "selected"
TEAM_SCOPE_ALL_ORG: Final = "all_org_teams"
TEAM_SCOPE_ALL: Final = "all_teams"
TEAM_SCOPE_MODES: Final = frozenset(
    {TEAM_SCOPE_NONE, TEAM_SCOPE_SELECTED, TEAM_SCOPE_ALL_ORG, TEAM_SCOPE_ALL}
)

AGENT_SCOPE_NONE: Final = "none"
AGENT_SCOPE_SELECTED: Final = "selected"
AGENT_SCOPE_ALL: Final = "all"
AGENT_SCOPE_MODES: Final = frozenset({AGENT_SCOPE_NONE, AGENT_SCOPE_SELECTED, AGENT_SCOPE_ALL})

#: Synthetic local-only scope keys for non-team bindings in ``GuardV2Queue`` and buffers.
#: Real team IDs match ``[A-Za-z0-9._-]`` and can never contain ``:``, so these never collide.
AGENT_SCOPE_PREFIX: Final = "agent:"
CHIEF_OF_STAFF_SCOPE_KEY: Final = "chief_of_staff:aida"


def agent_scope_key(agent_id: str) -> str:
    """Stable local queue/buffer key for a standalone agent session."""

    return f"{AGENT_SCOPE_PREFIX}{agent_id}"


_DDL: Final = (
    "CREATE TABLE org_team_selections ("
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " team_id TEXT NOT NULL,"
    " team_source TEXT NOT NULL CHECK (team_source IN ('org', 'local')),"
    " team_name_snapshot TEXT NOT NULL,"
    " selected_at REAL NOT NULL,"
    " policy_gen INTEGER NOT NULL,"
    " PRIMARY KEY (account_id, tenant_id, team_id)"
    ")",
    "CREATE INDEX org_team_selections_team" " ON org_team_selections (account_id, team_id)",
    "CREATE TABLE org_agent_selections ("
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " agent_id TEXT NOT NULL,"
    " agent_source TEXT NOT NULL CHECK (agent_source IN ('org', 'local')),"
    " agent_name_snapshot TEXT NOT NULL,"
    " selected_at REAL NOT NULL,"
    " policy_gen INTEGER NOT NULL,"
    " PRIMARY KEY (account_id, tenant_id, agent_id)"
    ")",
    "CREATE INDEX org_agent_selections_agent" " ON org_agent_selections (account_id, agent_id)",
    "CREATE TABLE org_work_policy ("
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " work_paused INTEGER NOT NULL DEFAULT 0 CHECK (work_paused IN (0, 1)),"
    " policy_gen INTEGER NOT NULL DEFAULT 1,"
    " updated_at REAL NOT NULL,"
    " team_scope_mode TEXT NOT NULL DEFAULT 'selected'"
    "  CHECK (team_scope_mode IN ('none', 'selected', 'all_org_teams', 'all_teams')),"
    " agent_scope_mode TEXT NOT NULL DEFAULT 'none'"
    "  CHECK (agent_scope_mode IN ('none', 'selected', 'all')),"
    " include_chief_of_staff INTEGER NOT NULL DEFAULT 0 CHECK (include_chief_of_staff IN (0, 1)),"
    " PRIMARY KEY (account_id, tenant_id)"
    ")",
    "CREATE TABLE local_checker_config ("
    " id INTEGER PRIMARY KEY CHECK (id = 1),"
    " ollama_url TEXT NOT NULL DEFAULT '',"
    " model TEXT NOT NULL DEFAULT '',"
    " strict_mode INTEGER NOT NULL DEFAULT 0 CHECK (strict_mode IN (0, 1)),"
    " updated_at REAL NOT NULL"
    ")",
)

_MIGRATIONS: Final[dict[int, tuple[str, ...]]] = {
    1: (
        "ALTER TABLE org_work_policy ADD COLUMN team_scope_mode TEXT NOT NULL DEFAULT 'selected'"
        " CHECK (team_scope_mode IN ('none', 'selected', 'all_org_teams', 'all_teams'))",
        "ALTER TABLE org_work_policy ADD COLUMN agent_scope_mode TEXT NOT NULL DEFAULT 'none'"
        " CHECK (agent_scope_mode IN ('none', 'selected', 'all'))",
        "ALTER TABLE org_work_policy ADD COLUMN include_chief_of_staff INTEGER NOT NULL DEFAULT 0"
        " CHECK (include_chief_of_staff IN (0, 1))",
        "CREATE TABLE org_agent_selections ("
        " account_id TEXT NOT NULL,"
        " tenant_id TEXT NOT NULL,"
        " agent_id TEXT NOT NULL,"
        " agent_source TEXT NOT NULL CHECK (agent_source IN ('org', 'local')),"
        " agent_name_snapshot TEXT NOT NULL,"
        " selected_at REAL NOT NULL,"
        " policy_gen INTEGER NOT NULL,"
        " PRIMARY KEY (account_id, tenant_id, agent_id)"
        ")",
        "CREATE INDEX org_agent_selections_agent" " ON org_agent_selections (account_id, agent_id)",
    ),
}


class WorkScopeRefused(Exception):
    """A work-scope policy operation was refused; nothing was widened or sent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class OrgWorkPolicy:
    account_id: str
    tenant_id: str
    paused: bool
    policy_gen: int
    selected_team_ids: tuple[str, ...]
    team_scope_mode: str = TEAM_SCOPE_SELECTED
    agent_scope_mode: str = AGENT_SCOPE_NONE
    selected_agent_ids: tuple[str, ...] = ()
    include_chief_of_staff: bool = False


@dataclass(frozen=True)
class TeamChoice:
    id: str
    name: str
    source: str  # "org" | "local"
    assigned_tenant_id: str | None
    needs_reselect: bool


@dataclass(frozen=True)
class AgentChoice:
    id: str
    name: str
    source: str  # "org" | "local"
    assigned_tenant_id: str | None
    needs_reselect: bool = False


@dataclass(frozen=True)
class LocalCheckerConfig:
    ollama_url: str = ""
    model: str = ""
    strict_mode: bool = False


def work_scope_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guard" / "work_scope.sqlite3"


def _handoff_lock_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guard" / "work_handoff.lock"


_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.RLock] = {}


def _process_lock(config_dir: Path | str) -> threading.RLock:
    key = str(Path(config_dir).resolve())
    with _LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def handoff_lock(config_dir: Path | str) -> Iterator[None]:
    """Serialize pause/resume, privacy vetoes, promotion, and pre-transport handoff.

    Acquires an in-process reentrant lock plus a cross-process advisory file
    lock (when POSIX ``fcntl`` is available) so a Pause/Stop/private gesture in
    one process cannot race an upload handoff in another.
    """

    proc_lock = _process_lock(config_dir)
    with proc_lock:
        lock_file = _handoff_lock_path(config_dir)
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(lock_file.parent, 0o700)
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.chmod(lock_file, 0o600)
            try:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            except (ImportError, OSError):
                # Windows or non-flock filesystem: process lock still holds.
                pass
            try:
                yield
            finally:
                try:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
                except (ImportError, OSError):
                    pass
        finally:
            os.close(fd)


def validate_loopback_ollama_url(url: str) -> str:
    """Strictly validate an optional local-checker URL to pinned loopback HTTP only.

    Accepts empty string (auto-detect loopback Ollama) or strictly
    ``http://127.0.0.1:<port>``, ``http://[::1]:<port>``, or
    ``http://localhost:<port>`` with no userinfo, no path beyond ``/``, no
    query, and no fragment. When ``localhost`` is supplied, resolves it via the
    OS resolver, verifies EVERY returned address is loopback, and returns a
    pinned IP-literal URL so a poisoned ``/etc/hosts`` entry or DNS rebinding
    cannot cause egress.
    """

    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "http":
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL must use http://127.0.0.1:<port>, "
            "http://[::1]:<port>, or http://localhost:<port>",
        )
    if parsed.username is not None or parsed.password is not None:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL must not include credentials",
        )
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL must target 127.0.0.1, ::1, or localhost only",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL has an invalid port",
        ) from exc
    if port is None or not 1 <= port <= 65535:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL must specify an explicit loopback port",
        )
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "local checker URL must not include a path, query, or fragment",
        )
    if host == "127.0.0.1":
        return f"http://127.0.0.1:{port}"
    if host == "::1":
        return f"http://[::1]:{port}"
    # Resolve localhost and require EVERY address to be strictly loopback.
    try:
        infos = socket.getaddrinfo("localhost", port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "localhost could not be resolved to a loopback address",
        ) from exc
    resolved_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for _family, _socktype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise WorkScopeRefused(
                "invalid_local_checker_url",
                "localhost resolved to an invalid address",
            ) from exc
        if not addr.is_loopback:
            raise WorkScopeRefused(
                "invalid_local_checker_url",
                "localhost resolved to a non-loopback address; refusing egress",
            )
        resolved_ips.append(addr)
    if not resolved_ips:
        raise WorkScopeRefused(
            "invalid_local_checker_url",
            "localhost resolved to no addresses",
        )
    # Prefer IPv4 loopback when both 127.0.0.1 and ::1 are present.
    chosen = next(
        (a for a in resolved_ips if isinstance(a, ipaddress.IPv4Address)), resolved_ips[0]
    )
    if isinstance(chosen, ipaddress.IPv6Address):
        return f"http://[{chosen}]:{port}"
    return f"http://{chosen}:{port}"


def account_id_for_config(config_dir: Path | str) -> str:
    """Read the signed-in account id from the zero-network org-hub record (or ``""``)."""

    from local_operator.hub_org import eligibility

    try:
        record = eligibility.read_record(Path(config_dir))
    except Exception:  # noqa: BLE001 -- fail closed to empty
        return ""
    account = record.get("account_id") if isinstance(record, dict) else None
    return account.strip() if isinstance(account, str) and account.strip() else ""


def _load_verified_org_owners(config_dir: Path, kind: str) -> tuple[dict[str, str], set[str], bool]:
    """Inspect durable hub baselines fail-closed for ``kind`` (``"team"`` or ``"agent"``).

    Returns ``(owners, unreadable_ids, damaged)``:
    - ``owners``: ``{local_id: owning_tenant_id}`` for org-managed items whose
      baseline parsed cleanly with ``identity.visibility == "org"``.
    - ``unreadable_ids``: item IDs whose ``<kind>-<id>.json`` baseline exists on
      disk (including symlinks) but failed validation/parsing. Those items MUST
      fail closed and NEVER degrade to ``local``.
    - ``damaged``: ``True`` if the baselines directory itself is a symlink or
      cannot be scanned safely; every provenance check must fail closed.
    """

    from local_operator.hub_sync import provenance as prov

    owners: dict[str, str] = {}
    unreadable_ids: set[str] = set()
    directory = prov.baselines_dir(config_dir)
    if directory.is_symlink():
        return owners, unreadable_ids, True
    if not directory.exists():
        return owners, unreadable_ids, False
    if not directory.is_dir():
        return owners, unreadable_ids, True
    try:
        entries = list(directory.iterdir())
    except OSError:
        return owners, unreadable_ids, True

    prefix = f"{kind}-"
    for path in entries:
        name = path.name
        if not (name.startswith(prefix) and name.endswith(".json")):
            continue
        local_id = name[len(prefix) : -len(".json")]
        if not local_id:
            continue
        if path.is_symlink() or not path.is_file():
            unreadable_ids.add(local_id)
            continue
        try:
            record = prov.read_baseline(config_dir, kind, local_id)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001 -- corrupt/unreadable baseline fails closed
            unreadable_ids.add(local_id)
            continue
        if record is None or record.kind != kind or record.local_id != local_id:
            unreadable_ids.add(local_id)
            continue
        ident = record.identity
        if ident is not None:
            if ident.visibility == "org" and ident.tenant_id:
                owners[local_id] = ident.tenant_id
        elif record.tenant_id:
            owners[local_id] = record.tenant_id
    return owners, unreadable_ids, False


def _load_verified_team_org_owners(
    config_dir: Path,
) -> tuple[dict[str, str], set[str], bool]:
    """Inspect durable hub team baselines fail-closed."""

    return _load_verified_org_owners(config_dir, "team")


def _load_verified_agent_org_owners(
    config_dir: Path,
) -> tuple[dict[str, str], set[str], bool]:
    """Inspect durable hub agent baselines fail-closed."""

    return _load_verified_org_owners(config_dir, "agent")


def _verified_team_org_owners(config_dir: Path) -> dict[str, str]:
    """Return ``{local_team_id: owning_tenant_id}`` from durable hub baselines."""

    owners, _unreadable, _damaged = _load_verified_team_org_owners(config_dir)
    return owners


def _is_chief_of_staff_agent(agent: Any) -> bool:
    """True when ``agent`` is the built-in Chief of Staff (Aida) role."""

    name = str(getattr(agent, "name", "") or "").strip().casefold()
    if name == "aida":
        return True
    try:
        from local_operator.agent_profiles import seed_origin

        return seed_origin(agent) == "aida"
    except Exception:  # noqa: BLE001
        return False


def _local_teams(config_dir: Path) -> list[Any]:
    from local_operator.teams import TeamRegistry

    try:
        return list(TeamRegistry(config_dir).list_teams())
    except Exception:  # noqa: BLE001
        return []


def _local_agents(config_dir: Path) -> list[Any]:
    """Standalone agents in ``AgentRegistry``, excluding built-in Chief of Staff (Aida)."""

    if not (config_dir / "agents").is_dir():
        return []
    from local_operator.agents import AgentRegistry

    try:
        return [
            agent
            for agent in AgentRegistry(config_dir, initialize=False, migrate=False).list_agents()
            if not _is_chief_of_staff_agent(agent)
        ]
    except Exception:  # noqa: BLE001
        return []


class WorkScopeStore:
    """Host-owned durable store for C4 work-only org/team/agent/Chief-of-Staff policy."""

    def __init__(
        self,
        config_dir: Path | str,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        # Zero I/O on construction: non-Team installs create no Guard files.
        self._config_dir = Path(config_dir)
        self._path = work_scope_path(config_dir)
        self._clock = clock

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def _connect(self):  # -> sqlite3.Connection
        return open_store(
            self._path,
            version=WORK_SCOPE_SCHEMA_VERSION,
            ddl=_DDL,
            migrations=_MIGRATIONS,
        )

    # -- reads (zero file creation when store does not exist) -----------------

    def policy(self, account_id: str, tenant_id: str) -> OrgWorkPolicy:
        """Current policy for ``(account_id, tenant_id)``.

        Safe C4 defaults on fresh enroll: ``team_scope_mode="selected"``,
        0 selected teams (unshared), ``agent_scope_mode="none"``, 0 selected
        agents, ``include_chief_of_staff=False``, unpaused, gen 1.
        """

        if not self.exists() or not account_id or not tenant_id:
            return OrgWorkPolicy(
                account_id=account_id,
                tenant_id=tenant_id,
                paused=False,
                policy_gen=1,
                selected_team_ids=(),
                team_scope_mode=TEAM_SCOPE_SELECTED,
                agent_scope_mode=AGENT_SCOPE_NONE,
                selected_agent_ids=(),
                include_chief_of_staff=False,
            )
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT work_paused, policy_gen, team_scope_mode,"
                " agent_scope_mode, include_chief_of_staff"
                " FROM org_work_policy"
                " WHERE account_id = ? AND tenant_id = ?",
                (account_id, tenant_id),
            ).fetchone()
            paused = bool(row["work_paused"]) if row is not None else False
            policy_gen = int(row["policy_gen"]) if row is not None else 1
            team_scope_mode = (
                str(row["team_scope_mode"])
                if row is not None and row["team_scope_mode"] in TEAM_SCOPE_MODES
                else TEAM_SCOPE_SELECTED
            )
            agent_scope_mode = (
                str(row["agent_scope_mode"])
                if row is not None and row["agent_scope_mode"] in AGENT_SCOPE_MODES
                else AGENT_SCOPE_NONE
            )
            include_cos = bool(row["include_chief_of_staff"]) if row is not None else False
            teams = tuple(
                str(r["team_id"])
                for r in conn.execute(
                    "SELECT team_id FROM org_team_selections"
                    " WHERE account_id = ? AND tenant_id = ? ORDER BY team_id",
                    (account_id, tenant_id),
                ).fetchall()
            )
            agents = tuple(
                str(r["agent_id"])
                for r in conn.execute(
                    "SELECT agent_id FROM org_agent_selections"
                    " WHERE account_id = ? AND tenant_id = ? ORDER BY agent_id",
                    (account_id, tenant_id),
                ).fetchall()
            )
            return OrgWorkPolicy(
                account_id=account_id,
                tenant_id=tenant_id,
                paused=paused,
                policy_gen=policy_gen,
                selected_team_ids=teams,
                team_scope_mode=team_scope_mode,
                agent_scope_mode=agent_scope_mode,
                selected_agent_ids=agents,
                include_chief_of_staff=include_cos,
            )
        finally:
            conn.close()

    def all_selections(self, account_id: str) -> dict[str, list[dict[str, Any]]]:
        """All saved team selections for ``account_id``, grouped by ``tenant_id``."""

        if not self.exists() or not account_id:
            return {}
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT tenant_id, team_id, team_source, team_name_snapshot,"
                " selected_at, policy_gen"
                " FROM org_team_selections WHERE account_id = ? ORDER BY tenant_id, team_id",
                (account_id,),
            ).fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                grouped.setdefault(str(r["tenant_id"]), []).append(dict(r))
            return grouped
        finally:
            conn.close()

    def all_agent_selections(self, account_id: str) -> dict[str, list[dict[str, Any]]]:
        """All saved standalone agent selections for ``account_id``, grouped by ``tenant_id``."""

        if not self.exists() or not account_id:
            return {}
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT tenant_id, agent_id, agent_source, agent_name_snapshot,"
                " selected_at, policy_gen"
                " FROM org_agent_selections WHERE account_id = ? ORDER BY tenant_id, agent_id",
                (account_id,),
            ).fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                grouped.setdefault(str(r["tenant_id"]), []).append(dict(r))
            return grouped
        finally:
            conn.close()

    def local_team_assignments(self, account_id: str) -> dict[str, str]:
        """``{team_id: tenant_id}`` for every local-only team assigned to an org."""

        if not self.exists() or not account_id:
            return {}
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT team_id, tenant_id FROM org_team_selections"
                " WHERE account_id = ? AND team_source = ?",
                (account_id, TEAM_SOURCE_LOCAL),
            ).fetchall()
            return {str(r["team_id"]): str(r["tenant_id"]) for r in rows}
        finally:
            conn.close()

    def local_agent_assignments(self, account_id: str) -> dict[str, str]:
        """``{agent_id: tenant_id}`` for every local-only agent assigned to an org."""

        if not self.exists() or not account_id:
            return {}
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT agent_id, tenant_id FROM org_agent_selections"
                " WHERE account_id = ? AND agent_source = ?",
                (account_id, AGENT_SOURCE_LOCAL),
            ).fetchall()
            return {str(r["agent_id"]): str(r["tenant_id"]) for r in rows}
        finally:
            conn.close()

    def _tenants_with_mode(self, account_id: str, column: str, value: Any) -> list[str]:
        if not self.exists() or not account_id:
            return []
        if column not in ("team_scope_mode", "agent_scope_mode", "include_chief_of_staff"):
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT tenant_id FROM org_work_policy WHERE account_id = ? AND {column} = ?",
                (account_id, value),
            ).fetchall()
            return [str(r["tenant_id"]) for r in rows]
        finally:
            conn.close()

    def resolve_teams(self, account_id: str, tenant_id: str) -> list[TeamChoice]:
        """Teams visible to ``tenant_id`` with verified provenance and reselect flags.

        - Org-managed teams appear ONLY for their verified owning ``tenant_id``.
        - Local-only teams appear with ``assigned_tenant_id`` indicating which
          org (if any) currently claims them (single-destination rule).
        - Previously selected teams that disappeared or changed org provenance
          appear with ``needs_reselect=True`` so the member sees the drift and
          cannot silently share under an unrelated team that reused the name.
        """

        owners, unreadable_ids, damaged = _load_verified_team_org_owners(self._config_dir)
        local_assignments = self.local_team_assignments(account_id)
        live_teams = _local_teams(self._config_dir)
        live_by_id = {t.id: t for t in live_teams}

        choices: list[TeamChoice] = []
        seen_ids: set[str] = set()

        if not damaged:
            for team in sorted(live_teams, key=lambda t: (t.name.casefold(), t.id)):
                if team.id in unreadable_ids:
                    # Corrupt/unreadable provenance baseline fails closed: never treat as local.
                    continue
                owner = owners.get(team.id)
                if owner is not None:
                    if owner != tenant_id:
                        # Org-managed team owned by a DIFFERENT org: never selectable here.
                        continue
                    choices.append(
                        TeamChoice(
                            id=team.id,
                            name=team.label or team.name,
                            source=TEAM_SOURCE_ORG,
                            assigned_tenant_id=owner,
                            needs_reselect=False,
                        )
                    )
                else:
                    choices.append(
                        TeamChoice(
                            id=team.id,
                            name=team.label or team.name,
                            source=TEAM_SOURCE_LOCAL,
                            assigned_tenant_id=local_assignments.get(team.id),
                            needs_reselect=False,
                        )
                    )
                seen_ids.add(team.id)

        # Surface any previously selected team that no longer resolves cleanly.
        for saved in self.all_selections(account_id).get(tenant_id, ()):
            tid = str(saved["team_id"])
            if tid in seen_ids:
                continue
            owner = owners.get(tid)
            live = live_by_id.get(tid)
            source = str(saved["team_source"])
            if owner is not None and owner != tenant_id:
                assigned: str | None = owner
                source = TEAM_SOURCE_ORG
            else:
                assigned = tenant_id
            choices.append(
                TeamChoice(
                    id=tid,
                    name=(
                        (live.label or live.name)
                        if live is not None
                        else str(saved["team_name_snapshot"])
                    ),
                    source=source if source in TEAM_SOURCES else TEAM_SOURCE_LOCAL,
                    assigned_tenant_id=assigned,
                    needs_reselect=True,
                )
            )
            seen_ids.add(tid)

        return choices

    def resolve_agents(self, account_id: str, tenant_id: str) -> list[AgentChoice]:
        """Standalone agents visible to ``tenant_id`` (excludes built-in Chief of Staff).

        - Org-managed agents appear ONLY for their verified owning ``tenant_id``.
        - Local-only agents appear with ``assigned_tenant_id`` indicating which
          org (if any) currently claims them (single-destination rule).
        - Previously selected agents that disappeared or changed provenance
          appear with ``needs_reselect=True``.
        """

        owners, unreadable_ids, damaged = _load_verified_agent_org_owners(self._config_dir)
        local_assignments = self.local_agent_assignments(account_id)
        live_agents = _local_agents(self._config_dir)
        live_by_id = {a.id: a for a in live_agents}

        choices: list[AgentChoice] = []
        seen_ids: set[str] = set()

        if not damaged:
            for agent in sorted(live_agents, key=lambda a: (a.name.casefold(), a.id)):
                if agent.id in unreadable_ids:
                    continue
                owner = owners.get(agent.id)
                if owner is not None:
                    if owner != tenant_id:
                        continue
                    choices.append(
                        AgentChoice(
                            id=agent.id,
                            name=agent.label or agent.name,
                            source=AGENT_SOURCE_ORG,
                            assigned_tenant_id=owner,
                            needs_reselect=False,
                        )
                    )
                else:
                    choices.append(
                        AgentChoice(
                            id=agent.id,
                            name=agent.label or agent.name,
                            source=AGENT_SOURCE_LOCAL,
                            assigned_tenant_id=local_assignments.get(agent.id),
                            needs_reselect=False,
                        )
                    )
                seen_ids.add(agent.id)

        for saved in self.all_agent_selections(account_id).get(tenant_id, ()):
            aid = str(saved["agent_id"])
            if aid in seen_ids:
                continue
            owner = owners.get(aid)
            live = live_by_id.get(aid)
            source = str(saved["agent_source"])
            if owner is not None and owner != tenant_id:
                assigned: str | None = owner
                source = AGENT_SOURCE_ORG
            else:
                assigned = tenant_id
            choices.append(
                AgentChoice(
                    id=aid,
                    name=(
                        (live.label or live.name)
                        if live is not None
                        else str(saved["agent_name_snapshot"])
                    ),
                    source=source if source in AGENT_SOURCES else AGENT_SOURCE_LOCAL,
                    assigned_tenant_id=assigned,
                    needs_reselect=True,
                )
            )
            seen_ids.add(aid)

        return choices

    def is_team_eligible(
        self,
        account_id: str,
        tenant_id: str,
        team_id: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int, str]:
        """Check whether ``team_id`` is currently eligible for ``(account_id, tenant_id)``.

        Returns ``(eligible, current_policy_gen, team_name)``.
        Honors ``team_scope_mode`` (``none`` / ``selected`` / ``all_org_teams`` /
        ``all_teams``), verified org provenance (fail-closed on damaged baselines),
        single-destination local-team ownership, pause state, and ``policy_gen``.
        """

        if not account_id or not tenant_id or not team_id:
            return False, 0, ""
        pol = self.policy(account_id, tenant_id)
        if pol.paused:
            return False, pol.policy_gen, ""
        if expected_policy_gen is not None and pol.policy_gen != expected_policy_gen:
            return False, pol.policy_gen, ""
        if pol.team_scope_mode == TEAM_SCOPE_NONE:
            return False, pol.policy_gen, ""

        live_by_id = {t.id: t for t in _local_teams(self._config_dir)}
        team = live_by_id.get(team_id)
        if team is None:
            return False, pol.policy_gen, ""
        owners, unreadable_ids, damaged = _load_verified_team_org_owners(self._config_dir)
        if damaged or team_id in unreadable_ids:
            return False, pol.policy_gen, ""
        owner = owners.get(team_id)
        team_name = team.label or team.name

        if pol.team_scope_mode == TEAM_SCOPE_ALL_ORG:
            if owner != tenant_id:
                return False, pol.policy_gen, ""
            return True, pol.policy_gen, team_name

        if pol.team_scope_mode == TEAM_SCOPE_ALL:
            if owner is not None:
                if owner != tenant_id:
                    return False, pol.policy_gen, ""
                return True, pol.policy_gen, team_name
            # Local team: single-destination check — must not belong to another org
            # explicitly, and at most this org may hold ``all_teams``.
            local_assignments = self.local_team_assignments(account_id)
            assigned = local_assignments.get(team_id)
            if assigned is not None and assigned != tenant_id:
                return False, pol.policy_gen, ""
            all_holders = self._tenants_with_mode(account_id, "team_scope_mode", TEAM_SCOPE_ALL)
            if any(other != tenant_id for other in all_holders):
                return False, pol.policy_gen, ""
            return True, pol.policy_gen, team_name

        # TEAM_SCOPE_SELECTED
        if team_id not in pol.selected_team_ids:
            return False, pol.policy_gen, ""
        saved_source: str | None = None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT team_source FROM org_team_selections"
                " WHERE account_id = ? AND tenant_id = ? AND team_id = ?",
                (account_id, tenant_id, team_id),
            ).fetchone()
            if row is not None:
                saved_source = str(row["team_source"])
        finally:
            conn.close()
        if saved_source not in TEAM_SOURCES:
            return False, pol.policy_gen, ""
        if saved_source == TEAM_SOURCE_ORG:
            if owner != tenant_id:
                return False, pol.policy_gen, ""
        else:
            # Local-only selection must not silently remain bound if an org claimed it.
            if owner is not None:
                return False, pol.policy_gen, ""
        return True, pol.policy_gen, team_name

    def is_agent_eligible(
        self,
        account_id: str,
        tenant_id: str,
        agent_id: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int, str]:
        """Check whether standalone ``agent_id`` is eligible for ``(account_id, tenant_id)``.

        Returns ``(eligible, current_policy_gen, agent_name)``.
        Chief of Staff (Aida) is excluded here and governed solely by
        :meth:`is_chief_of_staff_eligible`.
        """

        if not account_id or not tenant_id or not agent_id:
            return False, 0, ""
        pol = self.policy(account_id, tenant_id)
        if pol.paused:
            return False, pol.policy_gen, ""
        if expected_policy_gen is not None and pol.policy_gen != expected_policy_gen:
            return False, pol.policy_gen, ""
        if pol.agent_scope_mode == AGENT_SCOPE_NONE:
            return False, pol.policy_gen, ""

        live_by_id = {a.id: a for a in _local_agents(self._config_dir)}
        agent = live_by_id.get(agent_id)
        if agent is None:
            return False, pol.policy_gen, ""
        owners, unreadable_ids, damaged = _load_verified_agent_org_owners(self._config_dir)
        if damaged or agent_id in unreadable_ids:
            return False, pol.policy_gen, ""
        owner = owners.get(agent_id)
        agent_name = agent.label or agent.name

        if pol.agent_scope_mode == AGENT_SCOPE_ALL:
            if owner is not None:
                if owner != tenant_id:
                    return False, pol.policy_gen, ""
                return True, pol.policy_gen, agent_name
            local_assignments = self.local_agent_assignments(account_id)
            assigned = local_assignments.get(agent_id)
            if assigned is not None and assigned != tenant_id:
                return False, pol.policy_gen, ""
            all_holders = self._tenants_with_mode(account_id, "agent_scope_mode", AGENT_SCOPE_ALL)
            if any(other != tenant_id for other in all_holders):
                return False, pol.policy_gen, ""
            return True, pol.policy_gen, agent_name

        # AGENT_SCOPE_SELECTED
        if agent_id not in pol.selected_agent_ids:
            return False, pol.policy_gen, ""
        saved_source: str | None = None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT agent_source FROM org_agent_selections"
                " WHERE account_id = ? AND tenant_id = ? AND agent_id = ?",
                (account_id, tenant_id, agent_id),
            ).fetchone()
            if row is not None:
                saved_source = str(row["agent_source"])
        finally:
            conn.close()
        if saved_source not in AGENT_SOURCES:
            return False, pol.policy_gen, ""
        if saved_source == AGENT_SOURCE_ORG:
            if owner != tenant_id:
                return False, pol.policy_gen, ""
        else:
            if owner is not None:
                return False, pol.policy_gen, ""
        return True, pol.policy_gen, agent_name

    def is_chief_of_staff_eligible(
        self,
        account_id: str,
        tenant_id: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int]:
        """Check whether Chief of Staff (Aida) is eligible for ``(account_id, tenant_id)``."""

        if not account_id or not tenant_id:
            return False, 0
        pol = self.policy(account_id, tenant_id)
        if pol.paused or not pol.include_chief_of_staff:
            return False, pol.policy_gen
        if expected_policy_gen is not None and pol.policy_gen != expected_policy_gen:
            return False, pol.policy_gen
        holders = self._tenants_with_mode(account_id, "include_chief_of_staff", 1)
        if any(other != tenant_id for other in holders):
            return False, pol.policy_gen
        return True, pol.policy_gen

    def is_scope_key_eligible(
        self,
        account_id: str,
        tenant_id: str,
        scope_key: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int, str]:
        """Dispatch eligibility for any ``scope_key`` (team, agent, or Chief of Staff)."""

        if scope_key == CHIEF_OF_STAFF_SCOPE_KEY:
            ok, gen = self.is_chief_of_staff_eligible(
                account_id, tenant_id, expected_policy_gen=expected_policy_gen
            )
            return ok, gen, "Chief of Staff" if ok else ""
        if scope_key.startswith(AGENT_SCOPE_PREFIX):
            agent_id = scope_key[len(AGENT_SCOPE_PREFIX) :]
            return self.is_agent_eligible(
                account_id, tenant_id, agent_id, expected_policy_gen=expected_policy_gen
            )
        return self.is_team_eligible(
            account_id, tenant_id, scope_key, expected_policy_gen=expected_policy_gen
        )

    def local_checker_config(self) -> LocalCheckerConfig:
        if not self.exists():
            return LocalCheckerConfig()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT ollama_url, model, strict_mode FROM local_checker_config WHERE id = 1"
            ).fetchone()
            if row is None:
                return LocalCheckerConfig()
            return LocalCheckerConfig(
                ollama_url=str(row["ollama_url"] or ""),
                model=str(row["model"] or ""),
                strict_mode=bool(row["strict_mode"]),
            )
        finally:
            conn.close()

    # -- host-owned writes (serialized under handoff_lock) --------------------

    def set_local_checker_config(
        self,
        *,
        ollama_url: str = "",
        model: str = "",
        strict_mode: bool = False,
    ) -> LocalCheckerConfig:
        validated_url = validate_loopback_ollama_url(ollama_url)
        clean_model = (model or "").strip()[:128]
        now = self._clock()
        with handoff_lock(self._config_dir):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO local_checker_config"
                    " (id, ollama_url, model, strict_mode, updated_at)"
                    " VALUES (1, ?, ?, ?, ?)"
                    " ON CONFLICT (id) DO UPDATE SET"
                    " ollama_url = excluded.ollama_url,"
                    " model = excluded.model,"
                    " strict_mode = excluded.strict_mode,"
                    " updated_at = excluded.updated_at",
                    (validated_url, clean_model, int(bool(strict_mode)), now),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return LocalCheckerConfig(
            ollama_url=validated_url,
            model=clean_model,
            strict_mode=bool(strict_mode),
        )

    def set_work_scope(
        self,
        account_id: str,
        tenant_id: str,
        *,
        team_scope_mode: str | None = None,
        team_ids: Sequence[str] | None = None,
        agent_scope_mode: str | None = None,
        agent_ids: Sequence[str] | None = None,
        include_chief_of_staff: bool | None = None,
        on_detach: Callable[[str, str], None] | None = None,
    ) -> OrgWorkPolicy:
        """Atomically update team, standalone agent, and Chief of Staff scope for one org.

        Enforces single-destination invariants under :func:`handoff_lock`:
        - Local-only teams/agents moved to ``tenant_id`` are detached from their
          prior org first (bumping its ``policy_gen`` and discarding unsent work).
        - At most one org holds ``team_scope_mode="all_teams"`` (prior holder is
          downgraded to ``all_org_teams`` and its unsent work is discarded).
        - At most one org holds ``agent_scope_mode="all"`` (prior holder is
          downgraded to ``selected`` and its unsent work is discarded).
        - At most one org holds ``include_chief_of_staff=True`` (prior holder is
          cleared and its unsent Chief-of-Staff work is discarded).
        """

        if not account_id:
            raise WorkScopeRefused("guard_account_required", "Sign in to Radient first.")
        if not tenant_id:
            raise WorkScopeRefused("guard_tenant_required", "An organization id is required.")
        if team_scope_mode is not None and team_scope_mode not in TEAM_SCOPE_MODES:
            raise WorkScopeRefused(
                "guard_invalid_team_scope_mode",
                f"Unknown team scope mode {team_scope_mode!r}.",
            )
        if agent_scope_mode is not None and agent_scope_mode not in AGENT_SCOPE_MODES:
            raise WorkScopeRefused(
                "guard_invalid_agent_scope_mode",
                f"Unknown agent scope mode {agent_scope_mode!r}.",
            )

        def _dedupe(items: Sequence[str] | None) -> list[str] | None:
            if items is None:
                return None
            out: list[str] = []
            seen: set[str] = set()
            for raw_id in items:
                val = str(raw_id or "").strip()
                if not val or val in seen:
                    continue
                seen.add(val)
                out.append(val)
            return out

        requested_teams = _dedupe(team_ids)
        requested_agents = _dedupe(agent_ids)

        now = self._clock()
        detached_teams: list[tuple[str, str]] = []  # (old_tenant, team_id)
        detached_scope_keys: list[tuple[str, str]] = []  # (old_tenant, scope_key)
        discard_orgs: list[str] = []  # tenants whose wildcard mode downgraded

        with handoff_lock(self._config_dir):
            current = self.policy(account_id, tenant_id)
            # Legacy compatibility: omitted team_scope_mode + team_ids implies "selected".
            eff_team_mode = (
                team_scope_mode
                if team_scope_mode is not None
                else (
                    TEAM_SCOPE_SELECTED if requested_teams is not None else current.team_scope_mode
                )
            )
            eff_agent_mode = (
                agent_scope_mode
                if agent_scope_mode is not None
                else (
                    AGENT_SCOPE_SELECTED
                    if requested_agents is not None
                    else current.agent_scope_mode
                )
            )
            eff_cos = (
                bool(include_chief_of_staff)
                if include_chief_of_staff is not None
                else current.include_chief_of_staff
            )

            # Validate requested teams when updating the selected set.
            replace_teams = requested_teams is not None or eff_team_mode in (
                TEAM_SCOPE_NONE,
                TEAM_SCOPE_ALL_ORG,
                TEAM_SCOPE_ALL,
            )
            effective_team_ids = (
                requested_teams
                if requested_teams is not None and eff_team_mode == TEAM_SCOPE_SELECTED
                else ([] if replace_teams else list(current.selected_team_ids))
            )
            resolved_teams: list[tuple[str, str, str]] = []
            if effective_team_ids:
                live_by_id = {t.id: t for t in _local_teams(self._config_dir)}
                owners, unreadable_ids, damaged = _load_verified_team_org_owners(self._config_dir)
                if damaged:
                    raise WorkScopeRefused(
                        "guard_team_provenance_unverified",
                        "Team provenance baselines could not be verified.",
                    )
                for tid in effective_team_ids:
                    team = live_by_id.get(tid)
                    if team is None:
                        raise WorkScopeRefused(
                            "guard_team_unknown", f"No local team exists with id {tid!r}."
                        )
                    if tid in unreadable_ids:
                        raise WorkScopeRefused(
                            "guard_team_provenance_unverified",
                            "Team provenance baseline could not be verified; selection refused.",
                        )
                    owner = owners.get(tid)
                    if owner is not None:
                        if owner != tenant_id:
                            raise WorkScopeRefused(
                                "guard_team_wrong_org",
                                "That org-managed team belongs to a different organization.",
                            )
                        source = TEAM_SOURCE_ORG
                    else:
                        source = TEAM_SOURCE_LOCAL
                    resolved_teams.append((tid, source, (team.label or team.name)[:128]))

            # Validate requested standalone agents when updating the selected set.
            replace_agents = requested_agents is not None or eff_agent_mode in (
                AGENT_SCOPE_NONE,
                AGENT_SCOPE_ALL,
            )
            effective_agent_ids = (
                requested_agents
                if requested_agents is not None and eff_agent_mode == AGENT_SCOPE_SELECTED
                else ([] if replace_agents else list(current.selected_agent_ids))
            )
            resolved_agents: list[tuple[str, str, str]] = []
            if effective_agent_ids:
                live_agents = _local_agents(self._config_dir)
                live_agent_by_id = {a.id: a for a in live_agents}
                agent_owners, unreadable_agents, damaged_agents = _load_verified_agent_org_owners(
                    self._config_dir
                )
                if damaged_agents:
                    raise WorkScopeRefused(
                        "guard_agent_provenance_unverified",
                        "Agent provenance baselines could not be verified.",
                    )
                for aid in effective_agent_ids:
                    agent = live_agent_by_id.get(aid)
                    if agent is None:
                        raise WorkScopeRefused(
                            "guard_agent_unknown",
                            f"No selectable standalone agent exists with id {aid!r}.",
                        )
                    if aid in unreadable_agents:
                        raise WorkScopeRefused(
                            "guard_agent_provenance_unverified",
                            "Agent provenance baseline could not be verified; selection refused.",
                        )
                    owner = agent_owners.get(aid)
                    if owner is not None:
                        if owner != tenant_id:
                            raise WorkScopeRefused(
                                "guard_agent_wrong_org",
                                "That org-managed agent belongs to a different organization.",
                            )
                        source = AGENT_SOURCE_ORG
                    else:
                        source = AGENT_SOURCE_LOCAL
                    resolved_agents.append((aid, source, (agent.label or agent.name)[:128]))

            removed_teams_here: list[str] = []
            removed_agents_here: list[str] = []
            cos_removed_here = current.include_chief_of_staff and not eff_cos
            team_mode_narrowed_here = (
                current.team_scope_mode in (TEAM_SCOPE_ALL, TEAM_SCOPE_ALL_ORG)
                and eff_team_mode != current.team_scope_mode
            )
            agent_mode_narrowed_here = (
                current.agent_scope_mode == AGENT_SCOPE_ALL and eff_agent_mode != AGENT_SCOPE_ALL
            )

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")

                # 1. Single-destination rule for local-only teams: detach old org FIRST.
                for tid, source, _name in resolved_teams:
                    if source != TEAM_SOURCE_LOCAL:
                        continue
                    prior_rows = conn.execute(
                        "SELECT tenant_id FROM org_team_selections"
                        " WHERE account_id = ? AND team_id = ? AND tenant_id != ?",
                        (account_id, tid, tenant_id),
                    ).fetchall()
                    for prior in prior_rows:
                        old_tenant = str(prior["tenant_id"])
                        conn.execute(
                            "DELETE FROM org_team_selections"
                            " WHERE account_id = ? AND tenant_id = ? AND team_id = ?",
                            (account_id, old_tenant, tid),
                        )
                        self._bump_policy_gen_locked(conn, account_id, old_tenant, now)
                        detached_teams.append((old_tenant, tid))
                        detached_scope_keys.append((old_tenant, tid))

                # 2. Single-destination rule for local-only agents: detach old org FIRST.
                for aid, source, _name in resolved_agents:
                    if source != AGENT_SOURCE_LOCAL:
                        continue
                    prior_rows = conn.execute(
                        "SELECT tenant_id FROM org_agent_selections"
                        " WHERE account_id = ? AND agent_id = ? AND tenant_id != ?",
                        (account_id, aid, tenant_id),
                    ).fetchall()
                    for prior in prior_rows:
                        old_tenant = str(prior["tenant_id"])
                        conn.execute(
                            "DELETE FROM org_agent_selections"
                            " WHERE account_id = ? AND tenant_id = ? AND agent_id = ?",
                            (account_id, old_tenant, aid),
                        )
                        self._bump_policy_gen_locked(conn, account_id, old_tenant, now)
                        detached_scope_keys.append((old_tenant, agent_scope_key(aid)))

                # 3. Single-destination rule for ``all_teams``: downgrade other holders to
                # ``all_org_teams`` so unassigned local teams never fan out to two orgs.
                if eff_team_mode == TEAM_SCOPE_ALL:
                    other_all_teams = conn.execute(
                        "SELECT tenant_id FROM org_work_policy"
                        " WHERE account_id = ? AND tenant_id != ? AND team_scope_mode = ?",
                        (account_id, tenant_id, TEAM_SCOPE_ALL),
                    ).fetchall()
                    for other in other_all_teams:
                        old_tenant = str(other["tenant_id"])
                        conn.execute(
                            "UPDATE org_work_policy SET team_scope_mode = ?"
                            " WHERE account_id = ? AND tenant_id = ?",
                            (TEAM_SCOPE_ALL_ORG, account_id, old_tenant),
                        )
                        self._bump_policy_gen_locked(conn, account_id, old_tenant, now)
                        discard_orgs.append(old_tenant)

                # 4. Single-destination rule for ``agent_scope_mode == "all"``.
                if eff_agent_mode == AGENT_SCOPE_ALL:
                    other_all_agents = conn.execute(
                        "SELECT tenant_id FROM org_work_policy"
                        " WHERE account_id = ? AND tenant_id != ? AND agent_scope_mode = ?",
                        (account_id, tenant_id, AGENT_SCOPE_ALL),
                    ).fetchall()
                    for other in other_all_agents:
                        old_tenant = str(other["tenant_id"])
                        conn.execute(
                            "UPDATE org_work_policy SET agent_scope_mode = ?"
                            " WHERE account_id = ? AND tenant_id = ?",
                            (AGENT_SCOPE_SELECTED, account_id, old_tenant),
                        )
                        self._bump_policy_gen_locked(conn, account_id, old_tenant, now)
                        discard_orgs.append(old_tenant)

                # 5. Single-destination rule for Chief of Staff: clear other holders FIRST.
                if eff_cos:
                    other_cos = conn.execute(
                        "SELECT tenant_id FROM org_work_policy"
                        " WHERE account_id = ? AND tenant_id != ? AND include_chief_of_staff = 1",
                        (account_id, tenant_id),
                    ).fetchall()
                    for other in other_cos:
                        old_tenant = str(other["tenant_id"])
                        conn.execute(
                            "UPDATE org_work_policy SET include_chief_of_staff = 0"
                            " WHERE account_id = ? AND tenant_id = ?",
                            (account_id, old_tenant),
                        )
                        self._bump_policy_gen_locked(conn, account_id, old_tenant, now)
                        detached_scope_keys.append((old_tenant, CHIEF_OF_STAFF_SCOPE_KEY))

                # 6. Identify deselected teams/agents on this org.
                if replace_teams:
                    prior_teams_here = {
                        str(r["team_id"])
                        for r in conn.execute(
                            "SELECT team_id FROM org_team_selections"
                            " WHERE account_id = ? AND tenant_id = ?",
                            (account_id, tenant_id),
                        ).fetchall()
                    }
                    removed_teams_here = sorted(prior_teams_here - set(effective_team_ids))

                if replace_agents:
                    prior_agents_here = {
                        str(r["agent_id"])
                        for r in conn.execute(
                            "SELECT agent_id FROM org_agent_selections"
                            " WHERE account_id = ? AND tenant_id = ?",
                            (account_id, tenant_id),
                        ).fetchall()
                    }
                    removed_agents_here = sorted(prior_agents_here - set(effective_agent_ids))

                # 7. Bump policy_gen and upsert mode columns on this org.
                new_gen = self._bump_policy_gen_locked(conn, account_id, tenant_id, now)
                conn.execute(
                    "UPDATE org_work_policy"
                    " SET team_scope_mode = ?, agent_scope_mode = ?,"
                    "     include_chief_of_staff = ?, updated_at = ?"
                    " WHERE account_id = ? AND tenant_id = ?",
                    (
                        eff_team_mode,
                        eff_agent_mode,
                        int(eff_cos),
                        now,
                        account_id,
                        tenant_id,
                    ),
                )

                if replace_teams:
                    conn.execute(
                        "DELETE FROM org_team_selections" " WHERE account_id = ? AND tenant_id = ?",
                        (account_id, tenant_id),
                    )
                    for tid, source, name_snap in resolved_teams:
                        conn.execute(
                            "INSERT INTO org_team_selections"
                            " (account_id, tenant_id, team_id, team_source, team_name_snapshot,"
                            "  selected_at, policy_gen)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (account_id, tenant_id, tid, source, name_snap, now, new_gen),
                        )

                if replace_agents:
                    conn.execute(
                        "DELETE FROM org_agent_selections"
                        " WHERE account_id = ? AND tenant_id = ?",
                        (account_id, tenant_id),
                    )
                    for aid, source, name_snap in resolved_agents:
                        conn.execute(
                            "INSERT INTO org_agent_selections"
                            " (account_id, tenant_id, agent_id, agent_source, agent_name_snapshot,"
                            "  selected_at, policy_gen)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (account_id, tenant_id, aid, source, name_snap, now, new_gen),
                        )

                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

            # Discard unsent work for every detached, deselected, or downgraded scope while
            # still holding handoff_lock so nothing in flight can promote/send for the old org.
            for old_tenant in sorted(set(discard_orgs)):
                self._discard_work_for_org(account_id, old_tenant)
            self._discard_work_for_teams(account_id, detached_scope_keys)
            if team_mode_narrowed_here or agent_mode_narrowed_here:
                self._discard_work_for_org(account_id, tenant_id)
            else:
                for tid in removed_teams_here:
                    self._discard_work_for_teams(account_id, [(tenant_id, tid)])
                for aid in removed_agents_here:
                    self._discard_work_for_teams(account_id, [(tenant_id, agent_scope_key(aid))])
                if cos_removed_here:
                    self._discard_work_for_teams(
                        account_id, [(tenant_id, CHIEF_OF_STAFF_SCOPE_KEY)]
                    )
            if on_detach is not None:
                for old_tenant, tid in detached_teams:
                    on_detach(old_tenant, tid)

        return self.policy(account_id, tenant_id)

    def set_selected_teams(
        self,
        account_id: str,
        tenant_id: str,
        team_ids: Sequence[str],
        *,
        on_detach: Callable[[str, str], None] | None = None,
    ) -> OrgWorkPolicy:
        """Replace the selected team IDs for ``(account_id, tenant_id)`` (``selected`` mode)."""

        return self.set_work_scope(
            account_id,
            tenant_id,
            team_scope_mode=TEAM_SCOPE_SELECTED,
            team_ids=team_ids,
            on_detach=on_detach,
        )

    def pause_sharing(self, account_id: str, tenant_id: str) -> OrgWorkPolicy:
        """Pause work-session sharing for ``(account_id, tenant_id)``.

        Serialized cutoff: bumps ``policy_gen``, invalidates live buffers, and
        discards pending un-handed-off queue items for this org immediately.
        """

        if not account_id or not tenant_id:
            raise WorkScopeRefused(
                "guard_tenant_required", "Account and organization are required."
            )
        now = self._clock()
        with handoff_lock(self._config_dir):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT policy_gen FROM org_work_policy"
                    " WHERE account_id = ? AND tenant_id = ?",
                    (account_id, tenant_id),
                ).fetchone()
                new_gen = (int(row["policy_gen"]) if row is not None else 1) + 1
                conn.execute(
                    "INSERT INTO org_work_policy"
                    " (account_id, tenant_id, work_paused, policy_gen, updated_at)"
                    " VALUES (?, ?, 1, ?, ?)"
                    " ON CONFLICT (account_id, tenant_id) DO UPDATE SET"
                    " work_paused = 1, policy_gen = excluded.policy_gen,"
                    " updated_at = excluded.updated_at",
                    (account_id, tenant_id, new_gen, now),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
            self._discard_work_for_org(account_id, tenant_id)
        return self.policy(account_id, tenant_id)

    def resume_sharing(self, account_id: str, tenant_id: str) -> OrgWorkPolicy:
        """Resume work-session sharing for ``(account_id, tenant_id)`` (fresh sessions only).

        Bumps ``policy_gen`` so previously bound or paused sessions never
        retroactively regain eligibility.
        """

        if not account_id or not tenant_id:
            raise WorkScopeRefused(
                "guard_tenant_required", "Account and organization are required."
            )
        now = self._clock()
        with handoff_lock(self._config_dir):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT policy_gen FROM org_work_policy"
                    " WHERE account_id = ? AND tenant_id = ?",
                    (account_id, tenant_id),
                ).fetchone()
                new_gen = (int(row["policy_gen"]) if row is not None else 1) + 1
                conn.execute(
                    "INSERT INTO org_work_policy"
                    " (account_id, tenant_id, work_paused, policy_gen, updated_at)"
                    " VALUES (?, ?, 0, ?, ?)"
                    " ON CONFLICT (account_id, tenant_id) DO UPDATE SET"
                    " work_paused = 0, policy_gen = excluded.policy_gen,"
                    " updated_at = excluded.updated_at",
                    (account_id, tenant_id, new_gen, now),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return self.policy(account_id, tenant_id)

    def bump_all_policy_gens(self) -> None:
        """Invalidate every prior policy_gen (used on G6 ``namespace_reset``)."""

        if not self.exists():
            return
        now = self._clock()
        with handoff_lock(self._config_dir):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE org_work_policy SET policy_gen = policy_gen + 1, updated_at = ?",
                    (now,),
                )
                conn.execute(
                    "UPDATE org_team_selections SET policy_gen = policy_gen + 1",
                )
                conn.execute(
                    "UPDATE org_agent_selections SET policy_gen = policy_gen + 1",
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    @staticmethod
    def _bump_policy_gen_locked(conn: Any, account_id: str, tenant_id: str, now: float) -> int:
        row = conn.execute(
            "SELECT work_paused, policy_gen FROM org_work_policy"
            " WHERE account_id = ? AND tenant_id = ?",
            (account_id, tenant_id),
        ).fetchone()
        paused = int(row["work_paused"]) if row is not None else 0
        new_gen = (int(row["policy_gen"]) if row is not None else 1) + 1
        conn.execute(
            "INSERT INTO org_work_policy"
            " (account_id, tenant_id, work_paused, policy_gen, updated_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (account_id, tenant_id) DO UPDATE SET"
            " policy_gen = excluded.policy_gen, updated_at = excluded.updated_at",
            (account_id, tenant_id, paused, new_gen, now),
        )
        return new_gen

    def _discard_work_for_org(self, account_id: str, tenant_id: str) -> None:
        from .v2_queue import GuardV2Queue

        GuardV2Queue(self._config_dir).purge_destination(account_id, tenant_id)
        try:
            from .work_runtime import discard_buffers_for_org

            discard_buffers_for_org(self._config_dir, account_id, tenant_id)
        except ImportError:
            pass

    def _discard_work_for_teams(self, account_id: str, detached: Sequence[tuple[str, str]]) -> None:
        if not detached:
            return
        from .v2_queue import GuardV2Queue

        queue = GuardV2Queue(self._config_dir)
        for tenant_id, team_id in detached:
            queue.purge_destination(account_id, tenant_id, team_id=team_id)
            try:
                from .work_runtime import discard_buffers_for_team

                discard_buffers_for_team(self._config_dir, account_id, tenant_id, team_id)
            except ImportError:
                pass


__all__ = [
    "AGENT_SCOPE_ALL",
    "AGENT_SCOPE_MODES",
    "AGENT_SCOPE_NONE",
    "AGENT_SCOPE_PREFIX",
    "AGENT_SCOPE_SELECTED",
    "AGENT_SOURCE_LOCAL",
    "AGENT_SOURCE_ORG",
    "AGENT_SOURCES",
    "AgentChoice",
    "CHIEF_OF_STAFF_SCOPE_KEY",
    "LocalCheckerConfig",
    "OrgWorkPolicy",
    "TEAM_SCOPE_ALL",
    "TEAM_SCOPE_ALL_ORG",
    "TEAM_SCOPE_MODES",
    "TEAM_SCOPE_NONE",
    "TEAM_SCOPE_SELECTED",
    "TEAM_SOURCE_LOCAL",
    "TEAM_SOURCE_ORG",
    "TEAM_SOURCES",
    "TeamChoice",
    "WORK_SCOPE_SCHEMA_VERSION",
    "WorkScopeRefused",
    "WorkScopeStore",
    "account_id_for_config",
    "agent_scope_key",
    "handoff_lock",
    "validate_loopback_ollama_url",
    "work_scope_path",
]
