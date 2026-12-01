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

from .work_scope import WorkScopeStore, account_id_for_config, handoff_lock

logger = logging.getLogger(__name__)

WORK_SCOPE_FILENAME: Final = ".guard-work-scope.json"
GUARD_SEALED_FILENAME: Final = ".guard-sealed"
GUARD_PRIVATE_FILENAME: Final = _temp._GUARD_PRIVATE_MARK_NAME  # ".guard-private"
WORK_SCOPE_VERSION: Final = 1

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


def _session_dir(config_dir: Path | str, session_id: str) -> Path | None:
    if not _temp._plain_id(session_id):
        return None
    return Path(config_dir) / "sessions" / session_id


def _has_entry_fail_closed(config_dir: Path | str, session_id: str, filename: str) -> bool | None:
    """Return True if ``filename`` exists, False if confirmed absent, None if unverifiable."""

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None:
        return None
    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is None:
                # Fallback when root is not absolute or platform lacks dir_fd (still lstat).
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
    """True when ``.guard-sealed`` exists in ``sessions/<session_id>``.

    Fails closed ONLY when the session directory itself exists and a ``.guard-sealed``
    entry is present (any file type, symlink, or unreadable entry counts as sealed).
    Returns False for nonexistent sessions so normal 404 paths remain unaffected.
    """

    directory = _session_dir(config_dir, session_id)
    if directory is None or not directory.is_dir():
        return False
    present = _has_entry_fail_closed(config_dir, session_id, GUARD_SEALED_FILENAME)
    if present is not None:
        return present
    # Unverifiable entry inside an existing session dir: fail closed (read-only).
    try:
        os.lstat(directory / GUARD_SEALED_FILENAME)
        return True
    except OSError as exc:
        return exc.errno != errno.ENOENT


def require_session_writable(config_dir: Path | str, session_id: str) -> None:
    """Raise :class:`SessionSealedError` if ``session_id`` has been sealed read-only."""

    if is_session_sealed(config_dir, session_id):
        raise SessionSealedError(session_id)


def _valid_sealed_marker(info: os.stat_result) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
        and info.st_size == 0
    )


def seal_work_session(config_dir: Path | str, session_id: str) -> bool:
    """Durably seal ``session_id`` one-way read-only via atomic ``.guard-sealed`` + fsync.

    Mirrors :func:`session.temporary.mark_guard_private`'s root-walked descriptor
    discipline: creates ``.guard-sealed`` with ``O_CREAT | O_EXCL | O_NOFOLLOW``,
    mode ``0600``, and calls ``os.fsync`` on both the marker fd and the session
    directory fd. Never removes an existing entry on failure.
    """

    root = Path(config_dir)
    directory = _session_dir(root, session_id)
    if directory is None or not directory.is_dir():
        return False
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    if not (nonblocking and hasattr(os, "fsync") and hasattr(os, "geteuid")):
        return False
    try:
        with ExitStack() as opened:
            opened_root = _temp._open_guard_root(opened, root, session_id, directory)
            if opened_root is None:
                return False
            fd, chain = opened_root
            if not _temp._guard_root_still_bound(chain):
                return False
            flags = os.O_WRONLY | os.O_NOFOLLOW | nonblocking
            existing = None
            try:
                marker_fd = os.open(
                    GUARD_SEALED_FILENAME, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd
                )
            except FileExistsError:
                existing = os.stat(GUARD_SEALED_FILENAME, dir_fd=fd, follow_symlinks=False)
                if not _valid_sealed_marker(existing):
                    # Already sealed by a non-standard entry: remains sealed!
                    return True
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


def _session_has_messages(session_dir: Path) -> bool:
    """True when ``session_dir`` already contains any user/assistant transcript rows."""

    for candidate in ("transcript.jsonl", "session.jsonl"):
        path = session_dir / candidate
        if not path.is_file():
            continue
        try:
            if path.stat().st_size == 0:
                continue
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        # Unparseable non-empty transcript -> treat as started (fail closed).
                        return True
                    if isinstance(row, Mapping):
                        role = str(row.get("role") or "")
                        kind = str(row.get("type") or "")
                        if role in ("user", "assistant", "tool") or kind == "message":
                            return True
        except OSError:
            # Unreadable existing transcript -> fail closed (treat as already started).
            return True
    return False


def _atomic_write_binding(session_dir: Path, payload: Mapping[str, Any]) -> None:
    """Write ``.guard-work-scope.json`` atomically (0600 + fsync), preserving dir mtime."""

    previous_mtime: float | None = None
    with contextlib.suppress(OSError):
        previous_mtime = session_dir.stat().st_mtime
    fd, tmp_path = tempfile.mkstemp(dir=session_dir, prefix=".guard-work-scope-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, session_dir / WORK_SCOPE_FILENAME)
        dir_fd = os.open(str(session_dir), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        if previous_mtime is not None:
            with contextlib.suppress(OSError):
                os.utime(session_dir, (previous_mtime, previous_mtime))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def read_work_binding(config_dir: Path | str, session_id: str) -> WorkSessionBinding | None:
    """Read and validate ``.guard-work-scope.json``, or ``None`` when unbound or malformed."""

    directory = _session_dir(config_dir, session_id)
    if directory is None:
        return None
    path = directory / WORK_SCOPE_FILENAME
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode):
            return None
        raw = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw)
    except (OSError, ValueError):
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
    team_id = data.get("team_id")
    bound_at = data.get("bound_at")
    if not all(isinstance(v, str) and v for v in (account_id, install_id, tenant_id, team_id)):
        return None
    if isinstance(bound_at, bool) or not isinstance(bound_at, (int, float)):
        return None
    return WorkSessionBinding(
        session_id=session_id,
        account_id=str(account_id),
        install_id=str(install_id),
        tenant_id=str(tenant_id),
        org_name=str(data.get("org_name") or ""),
        team_id=str(team_id),
        team_name=str(data.get("team_name") or ""),
        policy_gen=policy_gen,
        bound_at=float(bound_at),
        share_state=share_state,
        reason_code=str(data.get("reason_code") or ""),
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
        "team_id": binding.team_id,
        "team_name": binding.team_name,
        "policy_gen": binding.policy_gen,
        "bound_at": binding.bound_at,
        "share_state": share_state,
        "reason_code": reason_code[:64],
    }
    _atomic_write_binding(directory, payload)
    return read_work_binding(config_dir, session_id)


def bind_work_session(
    config_dir: Path | str,
    session_id: str,
    *,
    account_id: str,
    install_id: str,
    tenant_id: str,
    team_id: str,
    policy_gen: int | None = None,
    org_name: str = "",
    team_name: str = "",
    require_fresh: bool = True,
    clock: Callable[[], float] = time.time,
) -> WorkSessionBinding:
    """Bind a fresh session at start to one ``(account, install, tenant, team, policy_gen)``.

    Refuses if:
    - session directory does not exist;
    - session is already sealed (``.guard-sealed``);
    - session carries ``.guard-private`` OR ``temporary.json`` (even after Keep!);
    - ``require_fresh`` is True and the session already has messages or a binding;
    - ``WorkScopeStore`` does not authorize ``team_id`` for ``(account_id, tenant_id)``
      (paused, deselected, missing, or wrong org provenance);
    - Guard consent is not live for ``tenant_id``.
    """

    from .consent import GuardConsentHost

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
        if _session_has_messages(directory):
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
    eligible, current_gen, resolved_team_name = store.is_team_eligible(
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
        "team_id": team_id,
        "team_name": (team_name or resolved_team_name)[:128],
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
        _atomic_write_binding(directory, payload)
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
            "team_id": None,
            "team_name": None,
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
        # Verify policy_gen and team selection are still live.
        store = WorkScopeStore(root)
        active_account = account_id_for_config(root)
        if active_account and active_account != binding.account_id:
            share_state = SHARE_STATE_NOT_SHARED
        else:
            eligible, _gen, _tname = store.is_team_eligible(
                binding.account_id,
                binding.tenant_id,
                binding.team_id,
                expected_policy_gen=binding.policy_gen,
            )
            if not eligible:
                share_state = SHARE_STATE_NOT_SHARED

    return {
        "session_id": session_id,
        "bound": True,
        "tenant_id": binding.tenant_id,
        "org_name": binding.org_name or None,
        "team_id": binding.team_id,
        "team_name": binding.team_name or None,
        "private": is_private,
        "temporary": is_temporary,
        "sealed": sealed,
        "share_state": share_state,
    }


def load_bounded_session_messages(
    config_dir: Path | str, session_id: str
) -> tuple[list[dict[str, Any]] | None, bool]:
    """Load bounded user-visible messages from ``sessions/<id>/transcript.jsonl``.

    Returns ``(messages, has_uninspected_binary)``.
    ``messages`` is ``None`` if the transcript cannot be read cleanly (fail-closed!).
    Never follows symlinks and never reads files outside the session directory.
    """

    directory = _session_dir(config_dir, session_id)
    if directory is None or not directory.is_dir():
        return None, False
    messages: list[dict[str, Any]] = []
    has_binary = False
    path = directory / "transcript.jsonl"
    if not path.exists():
        # Empty/unstarted or in-memory session with no transcript file yet.
        return [], False
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode):
            return None, False
        if info.st_size > _MAX_TRANSCRIPT_BYTES:
            return None, False
        raw = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None, False

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return None, False
        if not isinstance(row, Mapping):
            continue
        # Handle both flat Message rows and {"type":"message","message":{...}} envelopes.
        raw_msg = row.get("message")
        msg: Mapping[str, Any] = raw_msg if isinstance(raw_msg, Mapping) else row
        role = str(msg.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content")
        text_parts: list[str] = []
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                ptype = str(part.get("type") or "")
                if ptype in ("text", "output_text", "input_text"):
                    txt = part.get("text")
                    if isinstance(txt, str):
                        text_parts.append(txt)
                elif ptype in ("image", "image_url", "audio", "file", "document", "binary"):
                    # Any binary/media attachment cannot be deterministically inspected.
                    has_binary = True
        if msg.get("images") or msg.get("audio") or msg.get("documents") or msg.get("attachments"):
            has_binary = True
        messages.append({"role": role, "text": "\n".join(text_parts)})
    return messages, has_binary


__all__ = [
    "GUARD_PRIVATE_FILENAME",
    "GUARD_SEALED_FILENAME",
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
    "bind_work_session",
    "continue_in_new_session",
    "get_session_guard_status",
    "is_session_sealed",
    "load_bounded_session_messages",
    "mark_session_private",
    "read_work_binding",
    "require_session_writable",
    "seal_work_session",
    "update_binding_state",
]
