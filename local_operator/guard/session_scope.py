"""Per-session C4 work-only binding, durable one-way Finish seal, and privacy vetoes.

WHAT THIS MODULE OWNS.
Every session starts **Unshared** by default. Only an explicit host-admitted
start action binds a fresh session to ONE ``(account_id, install_id, tenant_id,
team_id, policy_gen)`` tuple via ``.guard-work-scope.json``.

* ``.guard-work-scope.json`` (mode 0600, atomic write + fsync): the host-only
  work binding and local share state (never read or trusted without re-checking
  ``guard_privacy_markers_absent`` and current ``WorkScopeStore`` authority).
* ``.guard-sealed`` (mode 0600, atomic ``O_CREAT | O_EXCL | O_NOFOLLOW`` +
  fsync on file and parent directory): the durable one-way **Finish work
  session** seal. Once present, the session is permanently read-only across
  reopen, CLI/bulk resume, wake, peer/child input, and server routes.
* ``.guard-private`` (written via :func:`session.temporary.mark_guard_private`):
  the irreversible privacy veto. Accepting it discards buffered and queued
  candidates BEFORE doing marker I/O, serialized under :func:`handoff_lock`.

CONTINUE IN NEW SESSION. :func:`continue_in_new_session` creates a brand-new
fresh unshared session root with no transcript history and no inherited Guard
eligibility, giving the user a clean path forward after finishing a work
session.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from local_operator.session import temporary as _temp

from .work_scope import (
    CHIEF_OF_STAFF_SCOPE_KEY,
    WorkScopeStore,
    account_id_for_config,
    agent_scope_key,
    handoff_lock,
)

logger = logging.getLogger(__name__)

WORK_SCOPE_FILENAME: Final = ".guard-work-scope.json"
GUARD_SEALED_FILENAME: Final = ".guard-sealed"
GUARD_PRIVATE_FILENAME: Final = _temp._GUARD_PRIVATE_MARK_NAME  # ".guard-private"
WORK_SCOPE_VERSION: Final = 1

SCOPE_KIND_TEAM: Final = "team"
SCOPE_KIND_AGENT: Final = "agent"
SCOPE_KIND_CHIEF_OF_STAFF: Final = "chief_of_staff"
SCOPE_KINDS: Final = frozenset({SCOPE_KIND_TEAM, SCOPE_KIND_AGENT, SCOPE_KIND_CHIEF_OF_STAFF})

SHARE_STATE_UNSHARED: Final = "unshared"
SHARE_STATE_ELIGIBLE: Final = "eligible"
SHARE_STATE_CHECKING: Final = "checking"
SHARE_STATE_QUEUED: Final = "queued"
SHARE_STATE_SHARED: Final = "shared"
SHARE_STATE_NOT_SHARED: Final = "not_shared"
SHARE_STATE_PRIVATE: Final = "private"

SHARE_STATES: Final = frozenset(
    {
        SHARE_STATE_UNSHARED,
        SHARE_STATE_ELIGIBLE,
        SHARE_STATE_CHECKING,
        SHARE_STATE_QUEUED,
        SHARE_STATE_SHARED,
        SHARE_STATE_NOT_SHARED,
        SHARE_STATE_PRIVATE,
    }
)

_MAX_TRANSCRIPT_BYTES: Final = 2 * 1024 * 1024  # 2 MiB hard read cap


class SessionScopeError(Exception):
    """A session-level Guard scope action was refused."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class SessionSealedError(SessionScopeError):
    """The session was finished and sealed read-only; no further turns may enter."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            "session_guard_sealed",
            f"Work session {session_id} is finished and read-only. "
            "Start a new session to continue.",
        )
        self.session_id = session_id


@dataclass(frozen=True)
class WorkSessionBinding:
    session_id: str
    account_id: str
    install_id: str
    tenant_id: str
    org_name: str
    team_id: str
    team_name: str
    policy_gen: int
    bound_at: float
    share_state: str
    reason_code: str = ""
    scope_kind: str = SCOPE_KIND_TEAM
    agent_id: str = ""
    agent_name: str = ""
    chief_of_staff: bool = False

    @property
    def scope_key(self) -> str:
        """Stable local-only scope identifier for buffers and ``guard_v2_queue``."""

        if self.scope_kind == SCOPE_KIND_CHIEF_OF_STAFF or self.chief_of_staff:
            return CHIEF_OF_STAFF_SCOPE_KEY
        if self.scope_kind == SCOPE_KIND_AGENT and self.agent_id:
            return agent_scope_key(self.agent_id)
        return self.team_id


@dataclass(frozen=True)
class ResolvedWorkScope:
    """Single-destination org work-scope match for a session selector."""

    account_id: str
    tenant_id: str
    org_name: str
    policy_gen: int
    scope_kind: str  # "team" | "agent" | "chief_of_staff"
    team_id: str = ""
    team_name: str = ""
    agent_id: str = ""
    agent_name: str = ""
    chief_of_staff: bool = False


def _session_dir(config_dir: Path | str, session_id: str) -> Path | None:
    if not _temp._plain_id(session_id):
        return None
    return Path(config_dir) / "sessions" / session_id


def _has_entry_fail_closed(config_dir: Path | str, session_id: str, filename: str) -> bool | None:
    """Return True if ``filename`` exists, False if confirmed absent, None if unverifiable.

    S-2: On POSIX platforms with ``O_NOFOLLOW`` + ``dir_fd`` support, NEVER fall
    back to symlink-following ``os.lstat(directory / filename)`` when
    ``_open_guard_root`` fails (e.g. ``ELOOP`` or swapped parent): return ``None``
    so callers fail closed.
    """

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return None
    has_nofollow = bool(getattr(os, "O_NOFOLLOW", 0))
    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is None:
                if has_nofollow:
                    # POSIX host: root walk failed (symlink/ELOOP/unreadable) -> fail closed.
                    return None
                # Non-POSIX fallback (Windows lacks O_NOFOLLOW/dir_fd).
                try:
                    os.lstat(directory / filename)
                except OSError as exc:
                    return False if exc.errno == errno.ENOENT else None
                return True
            fd, chain = opened_root
            try:
                os.stat(filename, dir_fd=fd, follow_symlinks=False)
            except OSError as exc:
                if exc.errno != errno.ENOENT:
                    return None
                return False if _temp._guard_root_still_bound(chain) else None
            return True if _temp._guard_root_still_bound(chain) else None
    except (OSError, NotImplementedError, ValueError):
        return None


def is_session_sealed(config_dir: Path | str, session_id: str) -> bool:
    """True when ``.guard-sealed`` exists in ``sessions/<session_id>`` or root is unverifiable.

    S-2: Fails closed whenever the session entry exists (including symlinks or
    unverifiable parent chains). Returns False ONLY when the session directory
    genuinely does not exist (``ENOENT`` on ``lstat``) or when the root-walked
    check confirms ``.guard-sealed`` is absent.
    """

    directory = _session_dir(config_dir, session_id)
    if directory is None:
        return False
    try:
        info = os.lstat(directory)
    except OSError as exc:
        return exc.errno != errno.ENOENT
    if stat.S_ISLNK(info.st_mode):
        # Symlinked session directory: fail closed (read-only).
        return True
    if not stat.S_ISDIR(info.st_mode):
        return False
    present = _has_entry_fail_closed(config_dir, session_id, GUARD_SEALED_FILENAME)
    return True if present is None else present


def require_session_writable(config_dir: Path | str, session_id: str) -> None:
    """Raise :class:`SessionSealedError` if ``session_id`` has been sealed read-only."""

    if is_session_sealed(config_dir, session_id):
        raise SessionSealedError(session_id)


def _valid_sealed_marker(info: os.stat_result) -> bool:
    geteuid = getattr(os, "geteuid", None)
    return (
        geteuid is not None
        and stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == geteuid()
        and info.st_nlink == 1
        and info.st_size == 0
    )


def seal_work_session(config_dir: Path | str, session_id: str) -> bool:
    """Durably seal ``session_id`` one-way read-only via atomic ``.guard-sealed`` + fsync.

    Mirrors :func:`session.temporary.mark_guard_private`'s root-walked descriptor
    discipline: creates ``.guard-sealed`` with ``O_CREAT | O_EXCL | O_NOFOLLOW``,
    mode ``0600``, and calls ``os.fsync`` on both the marker fd and the session
    directory fd. Never removes an existing entry on failure and refuses a
    pre-existing non-standard/symlink entry rather than treating it as a valid
    host seal.
    """

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        return False
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not (nonblocking and nofollow and hasattr(os, "fsync") and hasattr(os, "geteuid")):
        return False
    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is None:
                return False
            fd, chain = opened_root
            if not _temp._guard_root_still_bound(chain):
                return False
            flags = os.O_WRONLY | nofollow | nonblocking
            existing = None
            try:
                marker_fd = os.open(
                    GUARD_SEALED_FILENAME, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd
                )
            except FileExistsError:
                existing = os.stat(GUARD_SEALED_FILENAME, dir_fd=fd, follow_symlinks=False)
                if not _valid_sealed_marker(existing):
                    # S-2: pre-existing non-standard/symlink entry is NOT a verified
                    # host seal (is_session_sealed still treats it as read-only).
                    return False
                marker_fd = os.open(GUARD_SEALED_FILENAME, flags, dir_fd=fd)
            opened.callback(os.close, marker_fd)
            held = os.fstat(marker_fd)
            if not _valid_sealed_marker(held) or (
                existing is not None and not os.path.samestat(existing, held)
            ):
                return False
            os.fsync(marker_fd)
            os.fsync(fd)
            current = os.stat(GUARD_SEALED_FILENAME, dir_fd=fd, follow_symlinks=False)
            return (
                _valid_sealed_marker(current)
                and os.path.samestat(current, held)
                and _temp._guard_root_still_bound(chain)
            )
    except (OSError, NotImplementedError, ValueError):
        return False


def _session_has_messages(config_dir: Path | str, session_id: str) -> bool:
    """True when ``session_id`` has any transcript rows (archive-aware, fail-closed)."""

    from local_operator.session import compression

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return True
    state = compression.transcript_state(directory)
    if state == compression.TRANSCRIPT_UNREADABLE:
        return True
    if state == compression.TRANSCRIPT_ABSENT:
        # Check for a dangling symlink or non-regular transcript entry via dir_fd.
        for name in (
            compression.PLAIN_FILENAME,
            *compression.ARCHIVE_FILENAMES,
        ):
            present = _has_entry_fail_closed(root, session_id, name)
            if present is not False:
                return True
        return False
    try:
        for line in compression.iter_lines(directory):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError:
                return True
            if isinstance(row, Mapping):
                kind = str(row.get("type") or "")
                if kind in ("message", "compaction"):
                    return True
                payload = row.get("payload")
                raw_msg = row.get("message")
                if isinstance(payload, Mapping):
                    msg: Mapping[str, Any] = payload
                elif isinstance(raw_msg, Mapping):
                    msg = raw_msg
                else:
                    msg = row
                role = str(msg.get("role") or "")
                if role in ("user", "assistant", "tool", "tool_result", "toolResult", "custom"):
                    return True
    except (OSError, compression.ArchiveError, ValueError):
        return True
    return False


def _atomic_write_binding(
    config_dir: Path | str, session_id: str, payload: Mapping[str, Any]
) -> None:
    """Write ``.guard-work-scope.json`` atomically (0600 + fsync), verified against symlinks."""

    root = Path(config_dir)
    session_dir = _session_dir(root, session_id)
    if session_dir is None:
        raise OSError(errno.EINVAL, "invalid session id")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    with ExitStack() as opened:
        opened_root = _temp._open_guard_root(opened, root, session_id, session_dir)
        if nofollow and opened_root is None:
            raise OSError(errno.ELOOP, "cannot verify session directory root")
        previous_mtime: float | None = None
        if opened_root is not None:
            dir_fd, chain = opened_root
            with contextlib.suppress(OSError):
                previous_mtime = os.fstat(dir_fd).st_mtime
        else:
            dir_fd, chain = -1, None
            with contextlib.suppress(OSError):
                previous_mtime = session_dir.stat().st_mtime
        fd, tmp_path = tempfile.mkstemp(dir=session_dir, prefix=".guard-work-scope-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(dict(payload), handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_path, 0o600)
            if chain is not None and not _temp._guard_root_still_bound(chain):
                raise OSError(errno.ELOOP, "session directory changed during binding write")
            os.replace(tmp_path, session_dir / WORK_SCOPE_FILENAME)
            if dir_fd >= 0:
                os.fsync(dir_fd)
            else:
                sync_fd = os.open(str(session_dir), os.O_RDONLY)
                try:
                    os.fsync(sync_fd)
                finally:
                    os.close(sync_fd)
            if previous_mtime is not None:
                with contextlib.suppress(OSError):
                    os.utime(session_dir, (previous_mtime, previous_mtime))
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise


def read_work_binding(config_dir: Path | str, session_id: str) -> WorkSessionBinding | None:
    """Read and validate ``.guard-work-scope.json`` via ``dir_fd`` + ``O_NOFOLLOW`` + ``fstat``."""

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return None
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    geteuid = getattr(os, "geteuid", None)
    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is not None:
                dir_fd, chain = opened_root
                file_fd = os.open(WORK_SCOPE_FILENAME, os.O_RDONLY | nofollow, dir_fd=dir_fd)
                opened.callback(os.close, file_fd)
                info = os.fstat(file_fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 65_536:
                    return None
                if geteuid is not None and info.st_uid != geteuid():
                    return None
                raw_bytes = os.read(file_fd, 65_537)
                if len(raw_bytes) > 65_536 or not _temp._guard_root_still_bound(chain):
                    return None
                data = json.loads(raw_bytes.decode("utf-8", errors="strict"))
            elif nofollow:
                # POSIX host where root walk failed (symlink/unreadable) -> fail closed.
                return None
            else:
                path = directory / WORK_SCOPE_FILENAME
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 65_536:
                    return None
                data = json.loads(path.read_text(encoding="utf-8", errors="strict"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("v") != WORK_SCOPE_VERSION:
        return None
    if data.get("session_id") != session_id:
        # Binding copied from another session directory never counts.
        return None
    share_state = str(data.get("share_state") or "")
    if share_state not in SHARE_STATES:
        return None
    policy_gen = data.get("policy_gen")
    if type(policy_gen) is not int or policy_gen < 1:
        return None
    account_id = data.get("account_id")
    install_id = data.get("install_id")
    tenant_id = data.get("tenant_id")
    raw_scope_kind = str(data.get("scope_kind") or SCOPE_KIND_TEAM)
    if raw_scope_kind not in SCOPE_KINDS:
        return None
    team_id = str(data.get("team_id") or "")
    agent_id = str(data.get("agent_id") or "")
    chief_of_staff = bool(data.get("chief_of_staff", False))
    if raw_scope_kind == SCOPE_KIND_CHIEF_OF_STAFF:
        chief_of_staff = True
    bound_at = data.get("bound_at")
    if not all(isinstance(v, str) and v for v in (account_id, install_id, tenant_id)):
        return None
    if raw_scope_kind == SCOPE_KIND_TEAM and not team_id:
        return None
    if raw_scope_kind == SCOPE_KIND_AGENT and not agent_id:
        return None
    if isinstance(bound_at, bool) or not isinstance(bound_at, (int, float)):
        return None
    return WorkSessionBinding(
        session_id=session_id,
        account_id=str(account_id),
        install_id=str(install_id),
        tenant_id=str(tenant_id),
        org_name=str(data.get("org_name") or ""),
        team_id=team_id,
        team_name=str(data.get("team_name") or ""),
        policy_gen=policy_gen,
        bound_at=float(bound_at),
        share_state=share_state,
        reason_code=str(data.get("reason_code") or ""),
        scope_kind=raw_scope_kind,
        agent_id=agent_id,
        agent_name=str(data.get("agent_name") or ""),
        chief_of_staff=chief_of_staff,
    )


def update_binding_state(
    config_dir: Path | str,
    session_id: str,
    *,
    share_state: str,
    reason_code: str = "",
) -> WorkSessionBinding | None:
    """Update the local ``share_state`` (and local-only ``reason_code``) on a bound session."""

    if share_state not in SHARE_STATES:
        raise ValueError(f"unknown guard share state: {share_state!r}")
    directory = _session_dir(config_dir, session_id)
    if directory is None:
        return None
    binding = read_work_binding(config_dir, session_id)
    if binding is None:
        return None
    payload = {
        "v": WORK_SCOPE_VERSION,
        "session_id": binding.session_id,
        "account_id": binding.account_id,
        "install_id": binding.install_id,
        "tenant_id": binding.tenant_id,
        "org_name": binding.org_name,
        "scope_kind": binding.scope_kind,
        "team_id": binding.team_id,
        "team_name": binding.team_name,
        "agent_id": binding.agent_id,
        "agent_name": binding.agent_name,
        "chief_of_staff": binding.chief_of_staff,
        "policy_gen": binding.policy_gen,
        "bound_at": binding.bound_at,
        "share_state": share_state,
        "reason_code": reason_code[:64],
    }
    _atomic_write_binding(config_dir, session_id, payload)
    return read_work_binding(config_dir, session_id)


def resolve_work_scope_for_session(
    config_dir: Path | str,
    *,
    team_id: str | None = None,
    agent_id: str | None = None,
    is_chief_of_staff: bool = False,
    tenant_id: str | None = None,
    account_id: str | None = None,
) -> ResolvedWorkScope | None:
    """Resolve whether a session matches ONE active, unpaused Guard sharing org.

    Matches in priority order:
    1. ``team_id`` (honors ``all_teams`` / ``all_org_teams`` / ``selected``);
    2. ``is_chief_of_staff=True`` (honors ``include_chief_of_staff``);
    3. ``agent_id`` (standalone non-team agent; honors ``all`` / ``selected``).

    Enforces the single-destination invariant: returns ``None`` if zero or more
    than one active unpaused org matches. Zero network; zero files created.
    """

    from . import surface
    from .consent import GuardConsentHost, guard_consent_path

    root = Path(config_dir)
    if not guard_consent_path(root).is_file():
        return None
    host = GuardConsentHost(root, transport=None, mirror=False)
    if host.namespace_reset_pending():
        return None
    live = host.live_consents()
    if not live:
        return None

    acct = (account_id or "").strip() or account_id_for_config(root)
    if not acct:
        inst = host.install_id()
        acct = f"install:{inst}" if inst else ""
    if not acct:
        return None

    org_names = {state.tenant: state.org for state in surface.org_states(root)}
    store = WorkScopeStore(root)
    candidates = [c["tenant"] for c in live if tenant_id is None or c["tenant"] == tenant_id]
    matches: list[ResolvedWorkScope] = []
    for tid in candidates:
        if team_id:
            ok, gen, tname = store.is_team_eligible(acct, tid, team_id)
            if ok:
                matches.append(
                    ResolvedWorkScope(
                        account_id=acct,
                        tenant_id=tid,
                        org_name=org_names.get(tid, ""),
                        policy_gen=gen,
                        scope_kind=SCOPE_KIND_TEAM,
                        team_id=team_id,
                        team_name=tname,
                    )
                )
        elif is_chief_of_staff:
            ok, gen = store.is_chief_of_staff_eligible(acct, tid)
            if ok:
                matches.append(
                    ResolvedWorkScope(
                        account_id=acct,
                        tenant_id=tid,
                        org_name=org_names.get(tid, ""),
                        policy_gen=gen,
                        scope_kind=SCOPE_KIND_CHIEF_OF_STAFF,
                        chief_of_staff=True,
                    )
                )
        elif agent_id:
            ok, gen, aname = store.is_agent_eligible(acct, tid, agent_id)
            if ok:
                matches.append(
                    ResolvedWorkScope(
                        account_id=acct,
                        tenant_id=tid,
                        org_name=org_names.get(tid, ""),
                        policy_gen=gen,
                        scope_kind=SCOPE_KIND_AGENT,
                        agent_id=agent_id,
                        agent_name=aname,
                    )
                )

    if len(matches) != 1:
        return None
    return matches[0]


def bind_work_session(
    config_dir: Path | str,
    session_id: str,
    *,
    account_id: str,
    install_id: str,
    tenant_id: str,
    team_id: str | None = None,
    agent_id: str | None = None,
    chief_of_staff: bool = False,
    policy_gen: int | None = None,
    org_name: str = "",
    team_name: str = "",
    agent_name: str = "",
    require_fresh: bool = True,
    clock: Callable[[], float] = time.time,
) -> WorkSessionBinding:
    """Bind a fresh session at start to ONE ``(account, install, tenant, scope, policy_gen)``.

    Supports team sessions (``team_id``), standalone agent sessions (``agent_id``),
    and Chief of Staff sessions (``chief_of_staff=True``).

    Refuses if:
    - session directory does not exist;
    - session is already sealed (``.guard-sealed``);
    - session carries ``.guard-private`` OR ``temporary.json`` (even after Keep!);
    - ``require_fresh`` is True and the session already has messages or a binding;
    - selector is missing or ambiguous;
    - ``WorkScopeStore`` does not authorize the target for ``(account_id, tenant_id)``
      (paused, deselected, missing, or wrong org provenance);
    - Guard consent is not live for ``tenant_id``.
    """

    from .consent import GuardConsentHost

    selectors = sum([bool(team_id), bool(agent_id), bool(chief_of_staff)])
    if selectors != 1:
        raise SessionScopeError(
            "guard_scope_selector_invalid",
            "Specify exactly one of team_id, agent_id, or chief_of_staff=True.",
        )

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        raise SessionScopeError("session_not_found", "Session does not exist.")
    if is_session_sealed(root, session_id):
        raise SessionSealedError(session_id)
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=directory):
        raise SessionScopeError(
            "session_privacy_vetoed",
            "Private or temporary sessions can never be bound as Guard work sessions.",
        )
    if require_fresh:
        if read_work_binding(root, session_id) is not None:
            raise SessionScopeError(
                "session_already_bound", "This session already has a Guard work binding."
            )
        if _session_has_messages(root, session_id):
            raise SessionScopeError(
                "session_not_fresh",
                "Only a fresh, unstarted session can be bound as a Guard work session.",
            )

    host = GuardConsentHost(root, transport=None, mirror=False)
    live = {c["tenant"]: c for c in host.live_consents()}
    if tenant_id not in live:
        raise SessionScopeError(
            "guard_not_sharing",
            "Guard sharing is not active for that organization on this computer.",
        )

    store = WorkScopeStore(root)
    resolved_team_id = ""
    resolved_team_name = ""
    resolved_agent_id = ""
    resolved_agent_name = ""
    scope_kind = SCOPE_KIND_TEAM

    if team_id:
        scope_kind = SCOPE_KIND_TEAM
        eligible, current_gen, r_tname = store.is_team_eligible(
            account_id, tenant_id, team_id, expected_policy_gen=policy_gen
        )
        if not eligible:
            pol = store.policy(account_id, tenant_id)
            if pol.paused:
                raise SessionScopeError(
                    "guard_work_paused",
                    "Work-session sharing is paused for this organization.",
                )
            raise SessionScopeError(
                "guard_team_not_selected",
                "That team is not selected for Guard work sharing under this organization.",
            )
        resolved_team_id = team_id
        resolved_team_name = team_name or r_tname
    elif chief_of_staff:
        scope_kind = SCOPE_KIND_CHIEF_OF_STAFF
        eligible, current_gen = store.is_chief_of_staff_eligible(
            account_id, tenant_id, expected_policy_gen=policy_gen
        )
        if not eligible:
            pol = store.policy(account_id, tenant_id)
            if pol.paused:
                raise SessionScopeError(
                    "guard_work_paused",
                    "Work-session sharing is paused for this organization.",
                )
            raise SessionScopeError(
                "guard_chief_of_staff_not_enabled",
                "Chief of Staff sharing is not enabled for this organization.",
            )
    else:
        assert agent_id is not None
        scope_kind = SCOPE_KIND_AGENT
        eligible, current_gen, r_aname = store.is_agent_eligible(
            account_id, tenant_id, agent_id, expected_policy_gen=policy_gen
        )
        if not eligible:
            pol = store.policy(account_id, tenant_id)
            if pol.paused:
                raise SessionScopeError(
                    "guard_work_paused",
                    "Work-session sharing is paused for this organization.",
                )
            raise SessionScopeError(
                "guard_agent_not_selected",
                "That agent is not selected for Guard work sharing under this organization.",
            )
        resolved_agent_id = agent_id
        resolved_agent_name = agent_name or r_aname

    if not org_name:
        from . import surface

        for state in surface.org_states(root):
            if state.tenant == tenant_id:
                org_name = state.org
                break

    payload = {
        "v": WORK_SCOPE_VERSION,
        "session_id": session_id,
        "account_id": account_id,
        "install_id": install_id,
        "tenant_id": tenant_id,
        "org_name": org_name[:128],
        "scope_kind": scope_kind,
        "team_id": resolved_team_id,
        "team_name": resolved_team_name[:128],
        "agent_id": resolved_agent_id,
        "agent_name": resolved_agent_name[:128],
        "chief_of_staff": scope_kind == SCOPE_KIND_CHIEF_OF_STAFF,
        "policy_gen": current_gen,
        "bound_at": float(clock()),
        "share_state": SHARE_STATE_ELIGIBLE,
        "reason_code": "",
    }
    with handoff_lock(root):
        # Recheck privacy markers & seal right before writing the binding.
        if is_session_sealed(root, session_id):
            raise SessionSealedError(session_id)
        if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=directory):
            raise SessionScopeError(
                "session_privacy_vetoed",
                "Private or temporary sessions can never be bound as Guard work sessions.",
            )
        _atomic_write_binding(root, session_id, payload)
    binding = read_work_binding(root, session_id)
    assert binding is not None
    return binding


def mark_session_private(config_dir: Path | str, session_id: str) -> bool:
    """Irreversibly mark ``session_id`` private and immediately discard pending candidates.

    Serialized under :func:`handoff_lock`: invalidates live buffers and purges
    any un-sent v2 queue rows BEFORE writing ``.guard-private``, so a racing
    upload or Finish cannot transmit records for a session the user marked
    private. Failure never restores eligibility.
    """

    from .v2_queue import GuardV2Queue

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        raise SessionScopeError("session_not_found", "Session does not exist.")
    with handoff_lock(root):
        try:
            from .work_runtime import discard_session_buffer

            discard_session_buffer(root, session_id)
        except ImportError:
            pass
        GuardV2Queue(root).purge_session(session_id)
        if read_work_binding(root, session_id) is not None:
            with contextlib.suppress(OSError):
                update_binding_state(
                    root, session_id, share_state=SHARE_STATE_PRIVATE, reason_code="marked_private"
                )
        return _temp.mark_guard_private(root, session_id, expected_session_dir=directory)


def continue_in_new_session(
    config_dir: Path | str,
    source_session_id: str | None = None,
    *,
    now: float | None = None,
) -> str:
    """Create a fresh **Unshared** session root with NO history or inherited Guard eligibility.

    Used after a work session is finished and sealed read-only. Deliberately
    copies NOTHING from ``source_session_id`` (no transcript, no work binding,
    no seal, no temporary mark).
    """

    del source_session_id  # intentionally not read or copied: zero inherited lineage
    from local_operator.session.creation import ensure_session_created_at

    root = Path(config_dir)
    sessions_root = root / "sessions"
    sessions_root.mkdir(parents=True, exist_ok=True)
    new_id = uuid.uuid4().hex
    directory = sessions_root / new_id
    directory.mkdir(parents=True, exist_ok=False)
    ensure_session_created_at(directory, time.time() if now is None else float(now))
    return new_id


def get_session_guard_status(config_dir: Path | str, session_id: str) -> dict[str, Any]:
    """Current Guard status for ``session_id`` (frozen ``GET .../sessions/{id}`` contract)."""

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        raise SessionScopeError("session_not_found", "Session does not exist.")

    sealed = is_session_sealed(root, session_id)
    temp_absent = _temp.guard_temporary_marker_absent(
        root, session_id, expected_session_dir=directory
    )
    privacy_absent = _temp.guard_privacy_markers_absent(
        root, session_id, expected_session_dir=directory
    )
    private_entry = _has_entry_fail_closed(root, session_id, GUARD_PRIVATE_FILENAME)
    is_private = bool(private_entry) or (temp_absent and not privacy_absent)
    is_temporary = not temp_absent

    binding = read_work_binding(root, session_id)
    if binding is None:
        share_state = SHARE_STATE_PRIVATE if is_private else SHARE_STATE_UNSHARED
        return {
            "session_id": session_id,
            "bound": False,
            "tenant_id": None,
            "org_name": None,
            "scope_kind": None,
            "team_id": None,
            "team_name": None,
            "agent_id": None,
            "agent_name": None,
            "chief_of_staff": False,
            "private": is_private,
            "temporary": is_temporary,
            "sealed": sealed,
            "share_state": share_state,
        }

    # Recompute authoritative share_state against privacy/temporary vetoes and live policy.
    share_state = binding.share_state
    if is_private:
        share_state = SHARE_STATE_PRIVATE
    elif is_temporary:
        share_state = SHARE_STATE_NOT_SHARED if sealed else SHARE_STATE_UNSHARED
    elif share_state == SHARE_STATE_QUEUED:
        from .v2_queue import GuardV2Queue

        queue = GuardV2Queue(root)
        if queue.pending_count_for_session(session_id) == 0:
            if queue.sent_count_for_session(session_id) > 0:
                share_state = SHARE_STATE_SHARED
            elif sealed:
                # Queue rows were purged (e.g., Pause/Stop/reset) before upload.
                share_state = SHARE_STATE_NOT_SHARED
    elif share_state == SHARE_STATE_ELIGIBLE:
        # Verify policy_gen and scope selection are still live.
        store = WorkScopeStore(root)
        active_account = account_id_for_config(root)
        if active_account and active_account != binding.account_id:
            share_state = SHARE_STATE_NOT_SHARED
        else:
            eligible, _gen, _tname = store.is_scope_key_eligible(
                binding.account_id,
                binding.tenant_id,
                binding.scope_key,
                expected_policy_gen=binding.policy_gen,
            )
            if not eligible:
                share_state = SHARE_STATE_NOT_SHARED

    return {
        "session_id": session_id,
        "bound": True,
        "tenant_id": binding.tenant_id,
        "org_name": binding.org_name or None,
        "scope_kind": binding.scope_kind,
        "team_id": binding.team_id or None,
        "team_name": binding.team_name or None,
        "agent_id": binding.agent_id or None,
        "agent_name": binding.agent_name or None,
        "chief_of_staff": bool(binding.chief_of_staff),
        "private": is_private,
        "temporary": is_temporary,
        "sealed": sealed,
        "share_state": share_state,
    }


def _resolve_team_ref(config_dir: Path, team_ref: str) -> str | None:
    """Resolve a team ID, slug/name, display label, or alias to its stable ``TeamRegistry`` ID."""

    ref = (team_ref or "").strip()
    if not ref:
        return None
    from .work_scope import _local_teams

    teams = _local_teams(config_dir)
    for team in teams:
        if team.id == ref:
            return str(team.id)
    folded = ref.casefold()
    for team in teams:
        if str(getattr(team, "name", "") or "").strip().casefold() == folded:
            return str(team.id)
    for team in teams:
        if str(getattr(team, "label", "") or "").strip().casefold() == folded:
            return str(team.id)
        aliases = getattr(team, "aliases", None) or ()
        if any(str(a or "").strip().casefold() == folded for a in aliases):
            return str(team.id)
    return None


def _resolve_agent_ref(config_dir: Path, agent_ref: str) -> tuple[str | None, bool]:
    """Resolve an agent ID or name/label to ``(agent_id, is_chief_of_staff)``."""

    ref = (agent_ref or "").strip()
    if not ref:
        return None, False
    folded = ref.casefold()
    if folded in ("aida", "chief_of_staff", "chief of staff"):
        return None, True
    from .work_scope import _is_chief_of_staff_agent, _local_agents

    agents_dir = config_dir / "agents"
    if agents_dir.is_dir():
        try:
            from local_operator.agents import AgentRegistry

            reg = AgentRegistry(config_dir, initialize=False, migrate=False)
            for raw_agent in reg.list_agents():
                if _is_chief_of_staff_agent(raw_agent):
                    if (
                        str(getattr(raw_agent, "id", "") or "") == ref
                        or str(getattr(raw_agent, "name", "") or "").strip().casefold() == folded
                        or str(getattr(raw_agent, "label", "") or "").strip().casefold() == folded
                    ):
                        return None, True
        except Exception:  # noqa: BLE001
            pass

    agents = _local_agents(config_dir)
    for agent in agents:
        if agent.id == ref:
            return str(agent.id), False
    for agent in agents:
        if str(getattr(agent, "name", "") or "").strip().casefold() == folded:
            return str(agent.id), False
    for agent in agents:
        if str(getattr(agent, "label", "") or "").strip().casefold() == folded:
            return str(agent.id), False
    return None, False


def _is_aida_session(config_dir: Path, session_id: str) -> bool:
    """True when ``session_id`` is recorded as Aida's Chief of Staff conversation."""

    state_file = config_dir / "aida" / "state.json"
    if not state_file.is_file():
        return False
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, Mapping) and str(data.get("session_id") or "") == session_id


def auto_bind_work_session(
    config_dir: Path | str,
    session_id: str,
    *,
    team_id: str | None = None,
    team_name: str | None = None,
    agent_id: str | None = None,
    agent_name: str | None = None,
    is_chief_of_staff: bool = False,
    require_fresh: bool = True,
) -> WorkSessionBinding | None:
    """Automatically bind an eligible fresh session to ONE active, unpaused Guard org.

    O(1) no-op when Guard is not enrolled on this computer (zero network, zero
    file writes). Honors ``.guard-private``, ``temporary.json``, ``.guard-sealed``,
    Work Pause, single-destination invariants, and team/agent slug-to-ID
    resolution (e.g. ``--team lopdev`` -> stable ``TeamRegistry`` UUID).
    Never raises.
    """

    from .consent import GuardConsentHost, guard_consent_path
    from .work_scope import work_scope_path

    root = Path(config_dir)
    if not session_id or not guard_consent_path(root).is_file():
        return None
    if not work_scope_path(root).is_file():
        return None
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        return None

    existing = read_work_binding(root, session_id)
    if existing is not None:
        return existing

    if is_session_sealed(root, session_id):
        return None
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=directory):
        return None
    if require_fresh and _session_has_messages(root, session_id):
        return None

    resolved_team: str | None = None
    if team_id:
        resolved_team = _resolve_team_ref(root, team_id) or team_id
    elif team_name:
        resolved_team = _resolve_team_ref(root, team_name)

    resolved_cos = bool(is_chief_of_staff) or _is_aida_session(root, session_id)
    resolved_agent: str | None = None
    if not resolved_team and not resolved_cos:
        if agent_id:
            aid, cos_hit = _resolve_agent_ref(root, agent_id)
            if cos_hit:
                resolved_cos = True
            else:
                resolved_agent = aid or agent_id
        elif agent_name:
            aid, cos_hit = _resolve_agent_ref(root, agent_name)
            if cos_hit:
                resolved_cos = True
            else:
                resolved_agent = aid

    if not resolved_team and not resolved_agent and not resolved_cos:
        return None

    try:
        match = resolve_work_scope_for_session(
            root,
            team_id=resolved_team,
            agent_id=resolved_agent if not resolved_team else None,
            is_chief_of_staff=resolved_cos if not resolved_team else False,
        )
        if match is None:
            return None
        host = GuardConsentHost(root, transport=None, mirror=False)
        install_id = host.enrolled_install_id() or host.install_id()
        if not install_id:
            return None
        return bind_work_session(
            root,
            session_id,
            account_id=match.account_id,
            install_id=install_id,
            tenant_id=match.tenant_id,
            team_id=match.team_id or None,
            agent_id=match.agent_id or None,
            chief_of_staff=match.chief_of_staff,
            policy_gen=match.policy_gen,
            org_name=match.org_name,
            team_name=match.team_name,
            agent_name=match.agent_name,
            require_fresh=require_fresh,
        )
    except Exception:  # noqa: BLE001 -- auto-bind must never break session startup
        logger.debug("guard auto-bind skipped for session %s", session_id, exc_info=True)
        return None


_BINARY_BLOCK_TYPES: Final = frozenset(
    {"image", "image_url", "audio", "file", "document", "binary", "attachment"}
)
_TEXT_BLOCK_TYPES: Final = frozenset(
    {"text", "output_text", "input_text", "thinking", "tool_call", "tool_use"}
)
_BINARY_BLOCK_KEYS: Final = frozenset(
    {"attachment", "digest", "data", "mime_type", "image_url", "file_id", "audio"}
)


def _extract_block_text_and_binary(part: Mapping[str, Any]) -> tuple[list[str], bool]:
    """Extract inspectable text and binary-attachment signal from one content block.

    Handles ``Transcript.append_message`` slim rows written with
    ``exclude_defaults=True``, where ``TextContent`` omits ``"type": "text"``
    and ``ImageContent`` / ``AudioContent`` / ``DocumentContent`` /
    ``AttachmentContent`` omit their default ``"type"`` key.
    """

    texts: list[str] = []
    has_binary = False
    ptype = str(part.get("type") or "")
    if ptype in _BINARY_BLOCK_TYPES:
        has_binary = True
    elif ptype not in _TEXT_BLOCK_TYPES and any(k in part for k in _BINARY_BLOCK_KEYS):
        has_binary = True
    txt = part.get("text")
    if isinstance(txt, str):
        texts.append(txt)
    thinking = part.get("thinking")
    if isinstance(thinking, str):
        texts.append(thinking)
    raw_args = part.get("raw_arguments")
    if isinstance(raw_args, str):
        texts.append(raw_args)
    elif "arguments" in part and part["arguments"] is not None:
        with contextlib.suppress(TypeError, ValueError):
            texts.append(json.dumps(part["arguments"], sort_keys=True, separators=(",", ":")))
    output = part.get("output")
    if isinstance(output, str):
        texts.append(output)
    return texts, has_binary


def load_bounded_session_messages(
    config_dir: Path | str, session_id: str
) -> tuple[list[dict[str, Any]] | None, bool]:
    """Load bounded session messages through the archive-aware transcript resolver.

    Returns ``(messages, has_uninspected_binary)``.
    ``messages`` is ``None`` if the session directory or transcript cannot be
    verified/read cleanly (symlink, dangling symlink, unreadable archive,
    corrupt JSON, or size bound exceeded) — strictly fail-closed (BLOCKER-1 / S-1).
    """

    from local_operator.session import compression

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return None, False
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    messages: list[dict[str, Any]] = []
    has_binary = False

    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is None and nofollow:
                return None, False
            state = compression.transcript_state(directory)
            if state == compression.TRANSCRIPT_UNREADABLE:
                return None, False
            if state == compression.TRANSCRIPT_ABSENT:
                # Confirm no dangling symlink or non-regular transcript entry exists.
                if opened_root is not None:
                    dir_fd, chain = opened_root
                    for name in (
                        compression.PLAIN_FILENAME,
                        *compression.ARCHIVE_FILENAMES,
                    ):
                        try:
                            os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                        except OSError as exc:
                            if exc.errno != errno.ENOENT:
                                return None, False
                        else:
                            # An entry exists (e.g. dangling symlink) -> fail closed!
                            return None, False
                    if not _temp._guard_root_still_bound(chain):
                        return None, False
                return [], False

            src_path, _codec = compression.transcript_source(directory)
            if opened_root is not None:
                dir_fd, chain = opened_root
                info = os.stat(src_path.name, dir_fd=dir_fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_TRANSCRIPT_BYTES:
                    return None, False
            else:
                info = os.lstat(src_path)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_TRANSCRIPT_BYTES:
                    return None, False

            decoded_bytes = 0
            for line in compression.iter_lines(directory):
                decoded_bytes += len(line.encode("utf-8", errors="replace")) + 1
                if decoded_bytes > _MAX_TRANSCRIPT_BYTES:
                    return None, False
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except ValueError:
                    return None, False
                if not isinstance(row, Mapping):
                    return None, False

                row_type = str(row.get("type") or "")
                raw_payload = row.get("payload")
                if row_type == "compaction":
                    if isinstance(raw_payload, Mapping):
                        summary = raw_payload.get("summary")
                        if isinstance(summary, str) and summary:
                            messages.append({"role": "compaction", "text": summary})
                    continue

                if row_type == "custom":
                    if isinstance(raw_payload, Mapping):
                        custom_texts: list[str] = []
                        for key in ("content", "text", "summary"):
                            val = raw_payload.get(key)
                            if isinstance(val, str) and val:
                                custom_texts.append(val)
                        details = raw_payload.get("details")
                        if isinstance(details, Mapping):
                            for key in ("text", "content", "message"):
                                val = details.get(key)
                                if isinstance(val, str) and val:
                                    custom_texts.append(val)
                        if custom_texts:
                            messages.append({"role": "custom", "text": "\n".join(custom_texts)})
                    continue

                if isinstance(raw_payload, Mapping):
                    msg: Mapping[str, Any] = raw_payload
                elif isinstance(row.get("message"), Mapping):
                    msg = row["message"]
                else:
                    msg = row

                role = str(msg.get("role") or "")
                if not role:
                    continue
                text_parts: list[str] = []
                content = msg.get("content")
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, Mapping):
                            has_binary = True
                            continue
                        part_texts, part_binary = _extract_block_text_and_binary(part)
                        text_parts.extend(part_texts)
                        if part_binary:
                            has_binary = True
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if isinstance(tc, Mapping):
                            tc_texts, tc_binary = _extract_block_text_and_binary(tc)
                            text_parts.extend(tc_texts)
                            if tc_binary:
                                has_binary = True
                if (
                    msg.get("images")
                    or msg.get("audio")
                    or msg.get("documents")
                    or msg.get("attachments")
                ):
                    has_binary = True
                messages.append({"role": role, "text": "\n".join(text_parts)})

            if opened_root is not None and not _temp._guard_root_still_bound(opened_root[1]):
                return None, False
    except (OSError, compression.ArchiveError, UnicodeDecodeError, ValueError):
        return None, False

    return messages, has_binary


__all__ = [
    "GUARD_PRIVATE_FILENAME",
    "GUARD_SEALED_FILENAME",
    "ResolvedWorkScope",
    "SCOPE_KINDS",
    "SCOPE_KIND_AGENT",
    "SCOPE_KIND_CHIEF_OF_STAFF",
    "SCOPE_KIND_TEAM",
    "SHARE_STATES",
    "SHARE_STATE_CHECKING",
    "SHARE_STATE_ELIGIBLE",
    "SHARE_STATE_NOT_SHARED",
    "SHARE_STATE_PRIVATE",
    "SHARE_STATE_QUEUED",
    "SHARE_STATE_SHARED",
    "SHARE_STATE_UNSHARED",
    "WORK_SCOPE_FILENAME",
    "WORK_SCOPE_VERSION",
    "SessionScopeError",
    "SessionSealedError",
    "WorkSessionBinding",
    "auto_bind_work_session",
    "bind_work_session",
    "continue_in_new_session",
    "get_session_guard_status",
    "is_session_sealed",
    "load_bounded_session_messages",
    "mark_session_private",
    "read_work_binding",
    "require_session_writable",
    "resolve_work_scope_for_session",
    "seal_work_session",
    "update_binding_state",
]
