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

from local_operator.atomic_files import is_link

from ._sqlite import open_store

logger = logging.getLogger(__name__)

WORK_SCOPE_SCHEMA_VERSION: Final = 1

TEAM_SOURCE_ORG: Final = "org"
TEAM_SOURCE_LOCAL: Final = "local"
TEAM_SOURCES: Final = frozenset({TEAM_SOURCE_ORG, TEAM_SOURCE_LOCAL})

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
    "CREATE TABLE org_work_policy ("
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " work_paused INTEGER NOT NULL DEFAULT 0 CHECK (work_paused IN (0, 1)),"
    " policy_gen INTEGER NOT NULL DEFAULT 1,"
    " updated_at REAL NOT NULL,"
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


@dataclass(frozen=True)
class TeamChoice:
    id: str
    name: str
    source: str  # "org" | "local"
    assigned_tenant_id: str | None
    needs_reselect: bool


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
def handoff_lock(config_dir: Path | str, *, require_process: bool = False) -> Iterator[None]:
    """Serialize pause/resume, privacy vetoes, promotion, and pre-transport handoff.

    Acquires an in-process reentrant lock plus a cross-process advisory file
    lock (when POSIX ``fcntl`` is available) so a Pause/Stop/private gesture in
    one process cannot race an upload handoff in another.
    """

    proc_lock = _process_lock(config_dir)
    with proc_lock:
        lock_file = _handoff_lock_path(config_dir)
        if require_process and (not hasattr(os, "O_NOFOLLOW") or is_link(lock_file.parent)):
            raise OSError("cannot verify handoff root")
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(lock_file.parent, 0o700)
        flags = os.O_CREAT | os.O_RDWR
        if require_process:
            flags |= os.O_NOFOLLOW
        fd = os.open(str(lock_file), flags, 0o600)
        try:
            if require_process:
                import stat

                info = os.fstat(fd)
                if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
                    raise OSError("cannot verify handoff lock")
                os.fchmod(fd, 0o600)
            else:
                os.chmod(lock_file, 0o600)
            try:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
                if require_process and not os.path.samestat(os.fstat(fd), lock_file.lstat()):
                    raise OSError("handoff lock was replaced")
            except (ImportError, OSError):
                # Existing Finish queues can still use their process lock. An
                # immediate report must prove cross-process ordering instead.
                if require_process:
                    raise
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


def _load_verified_team_org_owners(
    config_dir: Path,
) -> tuple[dict[str, str], set[str], bool]:
    """Inspect durable hub baselines fail-closed.

    Returns ``(owners, unreadable_team_ids, damaged)``:
    - ``owners``: ``{local_team_id: owning_tenant_id}`` for org-managed teams
      whose baseline parsed cleanly with ``identity.visibility == "org"``.
    - ``unreadable_team_ids``: team IDs whose ``team-<id>.json`` baseline
      exists on disk (including symlinks) but failed validation/parsing. Those
      teams MUST fail closed and NEVER degrade to ``TEAM_SOURCE_LOCAL``.
    - ``damaged``: ``True`` if the baselines directory itself is a symlink or
      cannot be scanned safely; every team provenance check must fail closed.
    """

    from local_operator.hub_sync import provenance as prov

    owners: dict[str, str] = {}
    unreadable_ids: set[str] = set()
    directory = prov.baselines_dir(config_dir)
    if is_link(directory):
        return owners, unreadable_ids, True
    if not directory.exists():
        return owners, unreadable_ids, False
    if not directory.is_dir():
        return owners, unreadable_ids, True
    try:
        entries = list(directory.iterdir())
    except OSError:
        return owners, unreadable_ids, True

    for path in entries:
        name = path.name
        if not (name.startswith("team-") and name.endswith(".json")):
            continue
        local_id = name[len("team-") : -len(".json")]
        if not local_id:
            continue
        if is_link(path) or not path.is_file():
            unreadable_ids.add(local_id)
            continue
        try:
            record = prov.read_baseline(config_dir, "team", local_id)
        except Exception:  # noqa: BLE001 -- corrupt/unreadable baseline fails closed
            unreadable_ids.add(local_id)
            continue
        if record is None or record.kind != "team" or record.local_id != local_id:
            unreadable_ids.add(local_id)
            continue
        ident = record.identity
        if ident is not None:
            if ident.visibility == "org" and ident.tenant_id:
                owners[local_id] = ident.tenant_id
        elif record.tenant_id:
            owners[local_id] = record.tenant_id
    return owners, unreadable_ids, False


def _verified_team_org_owners(config_dir: Path) -> dict[str, str]:
    """Return ``{local_team_id: owning_tenant_id}`` from durable hub baselines."""

    owners, _unreadable, _damaged = _load_verified_team_org_owners(config_dir)
    return owners


def _local_teams(config_dir: Path) -> list[Any]:
    from local_operator.teams import TeamRegistry

    try:
        return list(TeamRegistry(config_dir).list_teams())
    except Exception:  # noqa: BLE001
        return []


class WorkScopeStore:
    """Host-owned durable store for C4 work-only org/team policy."""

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
        return open_store(self._path, version=WORK_SCOPE_SCHEMA_VERSION, ddl=_DDL)

    # -- reads (zero file creation when store does not exist) -----------------

    def policy(self, account_id: str, tenant_id: str) -> OrgWorkPolicy:
        """Current policy for ``(account_id, tenant_id)``. Defaults to 0 teams, unpaused, gen 1."""

        if not self.exists() or not account_id or not tenant_id:
            return OrgWorkPolicy(
                account_id=account_id,
                tenant_id=tenant_id,
                paused=False,
                policy_gen=1,
                selected_team_ids=(),
            )
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT work_paused, policy_gen FROM org_work_policy"
                " WHERE account_id = ? AND tenant_id = ?",
                (account_id, tenant_id),
            ).fetchone()
            paused = bool(row["work_paused"]) if row is not None else False
            policy_gen = int(row["policy_gen"]) if row is not None else 1
            teams = tuple(
                str(r["team_id"])
                for r in conn.execute(
                    "SELECT team_id FROM org_team_selections"
                    " WHERE account_id = ? AND tenant_id = ? ORDER BY team_id",
                    (account_id, tenant_id),
                ).fetchall()
            )
            return OrgWorkPolicy(
                account_id=account_id,
                tenant_id=tenant_id,
                paused=paused,
                policy_gen=policy_gen,
                selected_team_ids=teams,
            )
        finally:
            conn.close()

    def all_selections(self, account_id: str) -> dict[str, list[dict[str, Any]]]:
        """All saved selections for ``account_id``, grouped by ``tenant_id``."""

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
        Verifies: not paused, ``team_id`` selected for this org, exists in
        ``TeamRegistry``, verified org provenance matches the saved source
        (neither moved nor degraded on corrupt baseline), and ``policy_gen``
        matches ``expected_policy_gen`` when supplied.

        The arity is frozen: its callers unpack exactly these three values.
        Anything that needs the verified source too uses :meth:`team_binding`.
        """

        eligible, gen, name, _source = self._team_eligibility(
            account_id, tenant_id, team_id, expected_policy_gen=expected_policy_gen
        )
        return eligible, gen, name

    def team_binding(
        self,
        account_id: str,
        tenant_id: str,
        team_id: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int, str, str]:
        """Sibling of :meth:`is_team_eligible` returning ``(eligible, gen, name, source)``.

        ``source`` is the VERIFIED provenance (``TEAM_SOURCE_ORG`` only when the
        signed owner record says this org owns the team), empty when ineligible.
        Team-name attribution needs the source because a local-only team is never
        eligible for a name. It shares one implementation with
        :meth:`is_team_eligible` so the two can never disagree about eligibility.
        """

        return self._team_eligibility(
            account_id, tenant_id, team_id, expected_policy_gen=expected_policy_gen
        )

    def _team_eligibility(
        self,
        account_id: str,
        tenant_id: str,
        team_id: str,
        *,
        expected_policy_gen: int | None = None,
    ) -> tuple[bool, int, str, str]:
        if not account_id or not tenant_id or not team_id:
            return False, 0, "", ""
        pol = self.policy(account_id, tenant_id)
        if pol.paused:
            return False, pol.policy_gen, "", ""
        if expected_policy_gen is not None and pol.policy_gen != expected_policy_gen:
            return False, pol.policy_gen, "", ""
        if team_id not in pol.selected_team_ids:
            return False, pol.policy_gen, "", ""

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
            return False, pol.policy_gen, "", ""

        live_by_id = {t.id: t for t in _local_teams(self._config_dir)}
        team = live_by_id.get(team_id)
        if team is None:
            return False, pol.policy_gen, "", ""
        owners, unreadable_ids, damaged = _load_verified_team_org_owners(self._config_dir)
        if damaged or team_id in unreadable_ids:
            return False, pol.policy_gen, "", ""
        owner = owners.get(team_id)
        if saved_source == TEAM_SOURCE_ORG:
            if owner != tenant_id:
                return False, pol.policy_gen, "", ""
        else:
            # Local-only selection must not silently remain bound if an org claimed it.
            if owner is not None:
                return False, pol.policy_gen, "", ""
        return True, pol.policy_gen, (team.label or team.name), saved_source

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

    def set_selected_teams(
        self,
        account_id: str,
        tenant_id: str,
        team_ids: Sequence[str],
        *,
        on_detach: Callable[[str, str], None] | None = None,
    ) -> OrgWorkPolicy:
        """Replace the selected team IDs for ``(account_id, tenant_id)``.

        Enforces:
        - Every selected ``team_id`` must exist in ``TeamRegistry``.
        - Org-managed teams may only be selected for their verified owning org.
        - Local-only teams obey the single-destination rule: moving a local team
          from org A to org B detaches org A FIRST, bumps org A's ``policy_gen``,
          and discards unsent work for org A/team before attaching to org B.
        """

        if not account_id:
            raise WorkScopeRefused("guard_account_required", "Sign in to Radient first.")
        if not tenant_id:
            raise WorkScopeRefused("guard_tenant_required", "An organization id is required.")
        requested: list[str] = []
        seen: set[str] = set()
        for raw_id in team_ids:
            tid = str(raw_id or "").strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            requested.append(tid)

        now = self._clock()
        detached: list[tuple[str, str]] = []  # (old_tenant, team_id)
        removed_from_this_org: list[str] = []

        with handoff_lock(self._config_dir):
            resolved: list[tuple[str, str, str]] = []  # (team_id, source, name_snapshot)
            if requested:
                live_by_id = {t.id: t for t in _local_teams(self._config_dir)}
                owners, unreadable_ids, damaged = _load_verified_team_org_owners(self._config_dir)
                if damaged:
                    raise WorkScopeRefused(
                        "guard_team_provenance_unverified",
                        "Team provenance baselines could not be verified.",
                    )
                for tid in requested:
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
                    resolved.append((tid, source, (team.label or team.name)[:128]))

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                # 1. Single-destination rule for local-only teams: detach old org FIRST.
                for tid, source, _name in resolved:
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
                        detached.append((old_tenant, tid))

                # 2. Identify deselected teams on this org.
                prior_here = {
                    str(r["team_id"])
                    for r in conn.execute(
                        "SELECT team_id FROM org_team_selections"
                        " WHERE account_id = ? AND tenant_id = ?",
                        (account_id, tenant_id),
                    ).fetchall()
                }
                removed_from_this_org = sorted(prior_here - set(requested))

                # 3. Bump policy_gen on this org and replace its selection set.
                new_gen = self._bump_policy_gen_locked(conn, account_id, tenant_id, now)
                conn.execute(
                    "DELETE FROM org_team_selections WHERE account_id = ? AND tenant_id = ?",
                    (account_id, tenant_id),
                )
                for tid, source, name_snap in resolved:
                    conn.execute(
                        "INSERT INTO org_team_selections"
                        " (account_id, tenant_id, team_id, team_source, team_name_snapshot,"
                        "  selected_at, policy_gen)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (account_id, tenant_id, tid, source, name_snap, now, new_gen),
                    )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

            # Discard unsent work for every detached or deselected team while still holding
            # the handoff lock so nothing in flight can promote/send for the old org.
            self._discard_work_for_teams(account_id, detached)
            for tid in removed_from_this_org:
                self._discard_work_for_teams(account_id, [(tenant_id, tid)])
            if on_detach is not None:
                for old_tenant, tid in detached:
                    on_detach(old_tenant, tid)

        return self.policy(account_id, tenant_id)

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
    "LocalCheckerConfig",
    "OrgWorkPolicy",
    "TEAM_SOURCE_LOCAL",
    "TEAM_SOURCE_ORG",
    "TEAM_SOURCES",
    "TeamChoice",
    "WORK_SCOPE_SCHEMA_VERSION",
    "WorkScopeRefused",
    "WorkScopeStore",
    "account_id_for_config",
    "handoff_lock",
    "validate_loopback_ollama_url",
    "work_scope_path",
]
