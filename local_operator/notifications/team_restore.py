"""Unattended team-restore notices: durable owner write and local rendering."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from local_operator.i18n.keys import session_attachment as copy
from local_operator.notification_claims import (
    TeamNotAttached,
    TeamRestoreCode,
    TeamRestoreSource,
    is_team_restore_session_id,
    mirrored_team_restore_issuer,
    team_restore_source,
)
from local_operator.notifications.store import TITLE_MAX, NotificationStore, excerpt

if TYPE_CHECKING:
    from local_operator.i18n.messages import Msg
    from local_operator.network.move_team import (
        TeamIdentityRefused,
        TeamRestoreReason,
        TeamRestoreRevision,
    )
    from local_operator.network.types import NetworkRecord
    from local_operator.session.peer_rows import TeamRestoreView


type TeamRestoreCause = TeamRestoreReason | Literal[
    "team_restore_unverified", "profile_registry_unavailable"
]


@dataclass(frozen=True)
class TeamRestoreRefusal:
    fingerprint: str
    code: TeamRestoreCode
    team_id: str
    # Local diagnosis only. Never added to the persisted peer claim or used as
    # evidence for authority, placement, or a new notification episode.
    cause: TeamRestoreCause | None = field(default=None, compare=False)
    recorded_name: str = field(default="", compare=False)
    updated_here_on: str | None = field(default=None, compare=False)

    @classmethod
    def capture(
        cls,
        directory: Path,
        name: str,
        cause: TeamRestoreCause,
        *,
        root: Path | None = None,
        revision: TeamRestoreRevision | None = None,
    ) -> TeamRestoreRefusal:
        from local_operator.network.move_team import (
            recorded_team_restore_id,
            team_restore_applied_at,
        )

        team_id = recorded_team_restore_id(directory, name)
        code: TeamRestoreCode = (
            "changed" if team_id and cause == "team_definition_changed" else "unverified"
        )
        # A legacy hint distinguishes local episodes, but must never appear in
        # an inbox notice or masquerade as an ID. Diagnostic prose isn't a cause key.
        identity = ("id", team_id) if team_id else ("hint", name)
        fingerprint = hashlib.sha256(repr((cause, identity)).encode()).hexdigest()
        recorded_name = _vetted_team_name(name) if team_id else ""
        updated = None
        if (
            root is not None
            and code == "changed"
            and revision is not None
            and (revision.team_id, revision.name) == (team_id, recorded_name)
        ):
            updated = team_restore_applied_at(root, directory, revision)
        return cls(fingerprint, code, team_id, cause, recorded_name, updated)

    def owner_copy(self, team: str) -> Msg | None:
        # Even a safe current name is not evidence that the *renamed* team was
        # updated on this date. Only name the date with the captured identity.
        updated = self.updated_here_on if team == self.recorded_name else None
        cause = self.cause or ("team_definition_changed" if self.code == "changed" else None)
        return restore_copy(team, cause, updated_here_on=updated)


def restore_copy(
    team: str, cause: TeamRestoreCause | None, *, updated_here_on: str | None = None
) -> Msg | None:
    """Select copy only after the caller has vetted the command token."""
    if not team:
        return None
    if cause == "team_definition_changed":
        if updated_here_on is not None:
            return copy.team_definition_changed_here(team=team, updated_at=updated_here_on)
        return copy.team_definition_changed(team=team)
    if cause == "team_definition_missing":
        return copy.team_definition_missing(team=team)
    if cause == "team_authority_missing":
        return copy.team_authority_missing(team=team)
    return None


def refusal_cause(refusal: TeamIdentityRefused) -> TeamRestoreCause:
    """Select only typed evidence; do not infer change from exception prose."""
    if refusal.restore_reason:
        return refusal.restore_reason
    if refusal.widening:
        # The existing check proved widening of an authenticated local
        # definition. This only changes the description, never the grant.
        return "team_definition_changed"
    # A wait can also mean no registry was available to look at. Only an
    # explicit missing-definition reason proves absence, not the wait type.
    return "team_restore_unverified"


def _vetted_team_name(name: str) -> str:
    from local_operator.teams import validate_team_name

    try:
        if name.casefold() not in {"clear", "none"} and validate_team_name(name) == name:
            return name
    except ValueError:
        pass
    return ""


def _team_command_name(root: Path, team_id: str) -> str:
    from local_operator.teams import read_team_snapshot

    if not team_id:
        return ""
    try:
        # Reading a notice must not run the registry's interrupted-save
        # recovery or make a previously unavailable definition attachable.
        team = read_team_snapshot(root / "teams", team_id)
        return _vetted_team_name(team.name) if team is not None else ""
    except Exception:  # noqa: BLE001 — unreadable local definitions can only choose neutral copy
        return ""


def render_notice(root: Path, claim: TeamNotAttached, *, reporter: str = "") -> tuple[str, str]:
    """Render a peer claim locally; never infer a date from the receiver's mirror."""
    name = _team_command_name(root, claim.team_id) if claim.code == "changed" else ""
    message = copy.team_definition_changed(team=name) if name else copy.team_restore_unverified()
    return _render_notice(root, message, reporter=reporter)


def _render_notice(root: Path, message: Msg, *, reporter: str = "") -> tuple[str, str]:
    from local_operator.config import read_config_values
    from local_operator.i18n.messages import render
    from local_operator.i18n.resolve import (
        CONFIG_KEY,
        DEFAULT_LANGUAGE,
        resolve_language,
    )

    # A process can serve roots other than the process's default config. Read
    # the receiving root's language, without constructing or mutating config.
    values = read_config_values(root) or {}
    configured = values.get(CONFIG_KEY, DEFAULT_LANGUAGE)
    locale = resolve_language(configured if isinstance(configured, str) else DEFAULT_LANGUAGE)
    text = render(message.code, message.params, locale=locale)
    # The inbox title is bounded. Preserve the entire localized remedy in the
    # ordinary details body when a translation doesn't fit on the face.
    body = text if len(text) > TITLE_MAX else ""
    if reporter:
        from local_operator.i18n.keys import tui_chrome_remote_park

        # Keep the authenticated name inert on both plain-text and Markdown
        # surfaces. Neutral glyphs avoid displaying Markdown escapes in the TUI.
        label = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069]", " ", reporter)
        label = label.translate(str.maketrans("[]<>`*_~\\", "［］‹›｀＊＿～＼"))
        label = label.replace("://", "：//")
        where = tui_chrome_remote_park.ask_hint_floor(device=label)
        location = render(where.code, where.params, locale=locale)
        body = f"{body}\n\n{location}" if body else location
    return excerpt(text, TITLE_MAX), body


def current_team_restore_record(
    root: Path, source: TeamRestoreSource, self_id: str
) -> NetworkRecord | None:
    """Check exact live membership, not an advertised role or a rotated alias."""
    from local_operator.network import store
    from local_operator.network.types import ROLES

    if team_restore_source(vars(source)) is None or not self_id or self_id == source.device_id:
        return None
    try:
        record = store.load(source.network_id, root)
        if (
            record.network_id != source.network_id
            or record.trust != "active"
            or record.stale
            or record.epoch != source.epoch
            or record.self_device_id != self_id
        ):
            return None
        for device_id in (self_id, source.device_id):
            members = [m for m in record.members if m.device_id == device_id]
            if (
                len(members) != 1
                or not members[0].active
                or members[0].kind != "device"
                or members[0].role not in ROLES
                or record.is_burned(device_id)
            ):
                return None
        return record
    except Exception:  # noqa: BLE001 — no readable record means no typed authority
        return None


def current_team_restore_member(root: Path, source: TeamRestoreSource, self_id: str) -> bool:
    return current_team_restore_record(root, source, self_id) is not None


def receives_team_restore_from(root: Path, source: TeamRestoreSource, self_id: str) -> bool:
    from local_operator.network.operator_binding import has_current_own_proof

    # The holder checks unique recipient + VIEW at emission. The receiving side
    # independently checks its *own* signer and retained proof; a peer ACK or
    # a presentable record by itself isn't proof of either.
    return current_team_restore_member(root, source, self_id) and has_current_own_proof(
        root, source.network_id, for_device=source.device_id, self_id=self_id
    )


def _native_path(root: Path, path: Path, *, directory: bool = False) -> bool:
    """Distinguish true absence from symlinks, wrong types and unreadable paths."""
    parts = path.relative_to(root).parts
    for index, component in enumerate(parts):
        root /= component
        try:
            info = root.lstat()
        except FileNotFoundError:
            return False
        is_dir = directory or index < len(parts) - 1
        kind = stat.S_ISDIR if is_dir else stat.S_ISREG
        if (
            not kind(info.st_mode)
            or not info.st_mode & 0o444
            or (is_dir and not info.st_mode & 0o111)
        ):
            raise ValueError("unreadable native team-restore evidence")
    return True


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate native team-restore evidence key")
    return obj


def _native_json(root: Path, path: Path) -> dict[str, Any] | None:
    if not _native_path(root, path):
        return None
    # Don't turn a disappearing/replaced record into legacy absence between
    # lstat and read. O_NONBLOCK also refuses a swapped-in special file safely.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, encoding="utf-8") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("native team-restore evidence is not a file")
        value = json.load(handle, object_pairs_hook=_object_pairs)
    if not isinstance(value, dict):
        raise ValueError("invalid native team-restore evidence")
    return value


def native_user_origin(root: Path, directory: Path) -> bool:
    """A material origin marker must be valid and top-level, not just falsy."""
    from local_operator.resume import ORIGIN_NAME, is_user_session_origin

    marker = _native_json(root, directory / ORIGIN_NAME)
    if marker is None:
        return True
    origin = marker.get("origin")
    return isinstance(origin, str) and bool(origin) and is_user_session_origin(origin)


@dataclass(frozen=True)
class TeamRestoreCustody:
    """The native move indexes, read once per emission or inbox transaction."""

    root: Path
    tombstones: dict[str, Any]
    handoffs: dict[str, Any]

    @classmethod
    def read(cls, root: Path) -> TeamRestoreCustody:
        from local_operator.network.projection import tombstones_path
        from local_operator.session.placement import handoff_journal_path

        tombstones = _native_json(root, tombstones_path(root))
        if tombstones is None:
            entries = {}
        elif "version" in tombstones or "sessions" in tombstones:
            entries = tombstones.get("sessions")
            if type(tombstones.get("version")) is not int or tombstones["version"] != 1:
                raise ValueError("unknown tombstones version")
        else:
            entries = tombstones  # Native pre-envelope map.
        handoffs = _native_json(root, handoff_journal_path(root))
        pending = handoffs.get("entries") if handoffs is not None else {}
        if handoffs is not None and (
            type(handoffs.get("version")) is not int or handoffs["version"] != 1
        ):
            raise ValueError("unknown handoff journal version")
        if (
            not isinstance(entries, dict)
            or not isinstance(pending, dict)
            or any(not isinstance(row, dict) for row in entries.values())
            or any(not isinstance(row, dict) for row in pending.values())
        ):
            raise ValueError("invalid native move index")
        return cls(root, entries, pending)

    def matches(self, session_id: str, holder: str, *, sending: bool) -> bool:
        from local_operator.network.sync import (
            REPLICA_CURSOR_NAME,
            replica_dir,
            staging_dir,
        )
        from local_operator.notifications.remote_attention import (
            is_team_restore_session,
        )
        from local_operator.session import compression
        from local_operator.session.placement import MESH_STAMP_VERSION, stamp_path

        if not is_team_restore_session_id(session_id):
            return False
        root = self.root
        if session_id in self.handoffs or _native_path(
            root, staging_dir(root, session_id), directory=True
        ):
            return False  # A malformed entry also fails; no phase or sender can bless it.
        if session_id in self.tombstones:
            entry = self.tombstones[session_id]
            if sending or not isinstance(entry, dict) or entry.get("device_id") != holder:
                return False
        replica = replica_dir(root, session_id)
        if _native_path(root, replica, directory=True):
            cursor = _native_json(root, replica / REPLICA_CURSOR_NAME)
            if (
                cursor is None
                or cursor.get("owner_device") != holder
                or not native_user_origin(root, replica)
            ):
                return False
        directory = root / "sessions" / session_id
        if not is_team_restore_session(root, session_id):
            return False  # Protected local lineage can still name an absent directory.
        if not _native_path(root, directory, directory=True):
            return not sending  # An owner needs its own positive, native session evidence.
        stamp = _native_json(root, stamp_path(root, session_id))
        if stamp is None:
            if not sending:
                return False  # A local legacy conversation is ours, not the peer's.
        else:
            placement = stamp.get("placement")
            if (
                type(stamp.get("version")) is not int
                or stamp["version"] != MESH_STAMP_VERSION
                or stamp.get("session_id") != session_id
                or stamp.get("home_device") != holder
                or not isinstance(placement, dict)
                or placement.get("home_device") != holder
                or placement.get("mode") not in ("local", "peer", "pool")
                or not isinstance(stamp.get("network_id"), str)
                or placement.get("network_id") != stamp["network_id"]
            ):
                return False
        if not sending:
            return True
        # A real transcript (including a stopped, empty or compressed one) is
        # positive native evidence; a directory or a symlink to one isn't.
        return any(
            _native_path(root, path)
            for path in (
                compression.plain_path(directory),
                *(directory / name for name in compression.ARCHIVE_FILENAMES),
            )
        )


def team_restore_reporter(root: Path, source: TeamRestoreSource, self_id: str) -> str:
    """The authenticated membership label, never the row's title or label."""
    record = current_team_restore_record(root, source, self_id)
    if record is None:
        return ""
    member = next(m for m in record.members if m.device_id == source.device_id)
    return member.name.strip() or member.device_id


def _remote_custody(root: Path, session_id: str, issuer: str) -> bool:
    """A local runtime or conflicting native index vetoes even a metadata refresh."""
    from local_operator.session.runtime import registry

    if not TeamRestoreCustody.read(root).matches(session_id, issuer, sending=False):
        return False
    return not (
        _native_path(root, registry.run_dir(root), directory=True)
        and any(
            rec.session_id == session_id for rec, _ in registry.scan(root, reap=False, strict=True)
        )
    )


def may_admit_team_restore(root: Path, session_id: str, source: TeamRestoreSource) -> bool:
    """Read the head's native conflicts and live authority inside SQLite."""
    from local_operator.network.projection import self_device_id

    if not is_team_restore_session_id(session_id):
        return False
    try:
        return _remote_custody(root, session_id, source.device_id) and receives_team_restore_from(
            root, source, self_device_id(root)
        )
    except Exception:  # noqa: BLE001 — an unreadable authority grants nothing
        return False


@dataclass(frozen=True)
class TeamRestoreOpen:
    session_id: str
    issuer: str
    # None means native, completed custody on this HEAD, never a peer miss.
    view: TeamRestoreView | None = None


def _moved_here(custody: TeamRestoreCustody, session_id: str, issuer: str, self_id: str) -> bool:
    from local_operator.resume import ORIGIN_FORK, ORIGIN_NAME
    from local_operator.session import peer_rows
    from local_operator.session.placement import stamp_path

    root = custody.root
    # A destination's own promoted stamp is more than a remote row saying
    # "moved". Mobility writes it from the authenticated source before promote
    # and removes the handoff journal only after commit. Neither an ordinary
    # same-ID local directory nor a fork can satisfy this proof.
    if not self_id or not custody.matches(session_id, self_id, sending=True):
        return False
    stamp = _native_json(root, stamp_path(root, session_id))
    origin = stamp.get("origin") if stamp is not None else None
    if not isinstance(origin, dict) or (
        origin.get("kind") != "moved"
        or origin.get("source_device") != issuer
        or origin.get("source_session_id") != session_id
    ):
        return False
    marker = _native_json(root, root / "sessions" / session_id / ORIGIN_NAME)
    if marker != {"origin": ORIGIN_FORK, "parent": session_id, "source_device": issuer}:
        return False
    moved_at = origin.get("moved_at")
    if type(moved_at) is not float or not math.isfinite(moved_at) or moved_at <= 0:
        return False
    cached = peer_rows.cached_listing(root)
    if cached is not None:
        read_at_ms = peer_rows.listing_read_at_ms(root, cached[0])
        for row in cached[0]:
            if row.id == session_id and (
                row.owner_device != issuer or not read_at_ms or read_at_ms >= moved_at * 1000
            ):
                return False  # Only the issuer's pre-move row can be superseded.
    return True


TeamRestoreOpenCheck = (
    TeamRestoreOpen | Literal["unverified", "remote_forbidden", "remote_unreachable"]
)


def _has_view_grant(root: Path, source: TeamRestoreSource, self_id: str) -> bool:
    record = current_team_restore_record(root, source, self_id)
    own = record.member(self_id) if record is not None else None
    return (
        own is not None
        and "view" in own.capabilities
        and receives_team_restore_from(root, source, self_id)
    )


def _could_verify_issuer(root: Path, issuer: str, self_id: str) -> bool:
    """Preflight only: a local grant does not establish membership on the wire."""
    from local_operator.network import store

    if not self_id or issuer == self_id:
        return False
    # list_networks can quarantine damaged files. Detail may only inspect disk.
    for path in store.networks_dir(root).glob("n_*.json"):
        if not re.fullmatch(r"n_[a-f0-9]{24}", path.stem):
            continue
        try:
            record = store.load(path.stem, root)
        except (OSError, ValueError, TypeError):
            continue
        if _has_view_grant(root, TeamRestoreSource(issuer, path.stem, record.epoch), self_id):
            return True
    return False


def check_team_restore_open(root: Path, session_id: str, issuer: str) -> TeamRestoreOpenCheck:
    """Read only. Cold proof can invite an explicit check, never authorize content."""
    from local_operator.network import store
    from local_operator.network.projection import self_device_id
    from local_operator.session.peer_rows import held_team_restore_view

    if not is_team_restore_session_id(session_id):
        return "remote_forbidden"
    try:
        self_id = self_device_id(root)
        if _native_path(root, root / "sessions" / session_id, directory=True):
            if _moved_here(TeamRestoreCustody.read(root), session_id, issuer, self_id):
                return TeamRestoreOpen(session_id, issuer)
            return "remote_forbidden"  # A local collision cannot fall back to a peer.
        held = held_team_restore_view(root, session_id, issuer)
        if held.denied or not _remote_custody(root, session_id, issuer):
            return "remote_forbidden"
        if held.source is not None:
            if not _has_view_grant(root, held.source, self_id):
                return "remote_forbidden"
        elif not _could_verify_issuer(root, issuer, self_id):
            return "remote_forbidden"
        if held.view is not None:
            if store.find_own_relay(root) is None:
                return "remote_unreachable"  # A fresh slot does not need a new listing.
            return TeamRestoreOpen(session_id, issuer, held.view)
    except Exception:  # noqa: BLE001 — unreadable custody or authority grants nothing
        return "remote_forbidden"
    return "unverified"


def check_team_restore_item(
    root: Path, item_id: str, *, refresh: bool = False
) -> TeamRestoreOpenCheck:
    """Re-read the durable receipt; only an explicit phone action may refresh."""
    store = NotificationStore(root)
    item = store.get(item_id)
    if item is None:
        return "remote_forbidden"
    session_id = str(item.get("session_id") or "")
    issuer = mirrored_team_restore_issuer(item.get("key"), session_id)
    if issuer is None:
        return "remote_forbidden"
    checked = check_team_restore_open(root, session_id, issuer)
    if checked != "unverified" or not refresh:
        return checked

    from local_operator.session.peer_rows import read_listing

    # One existing bounded metadata read, only after the exact persisted item
    # and local preflight. Nobody here resolves another holder or retries.
    read_listing(root, ttl_s=0)
    current = store.get(item_id)
    if (
        current is None
        or current.get("key") != item.get("key")
        or current.get("session_id") != session_id
    ):
        return "remote_forbidden"
    return check_team_restore_open(root, session_id, issuer)


def team_restore_open_item(root: Path, item_id: str) -> TeamRestoreOpen | None:
    """The TUI keeps its existing held-proof-only Open path."""
    checked = check_team_restore_item(root, item_id)
    return checked if isinstance(checked, TeamRestoreOpen) else None


def write_owner_notice(
    root: Path,
    session_id: str,
    refusal: TeamRestoreRefusal,
    *,
    session_title: str,
    after_reattach: bool,
) -> bool:
    """Publish on the owner even if it has no authorized forwarding route."""
    from local_operator.network.projection import self_device_id
    from local_operator.notifications.remote_attention import is_team_restore_session
    from local_operator.session.placement import read_stamp

    stamp = read_stamp(root, session_id)
    if stamp is not None and stamp.home_device and stamp.home_device != self_device_id(root):
        return False
    # A top-level workstream can be agent-started. The owner's protected
    # lineage and local marker, not the placement's origin label, exclude children.
    if not is_team_restore_session(root, session_id):
        return False
    name = _team_command_name(root, refusal.team_id)
    if refusal.cause == "team_definition_missing" and not name:
        # A validated binding can identify the missing team without a live row.
        # This copy asks to wait for sync, not to run a command on a carried hint.
        name = refusal.recorded_name
    message = refusal.owner_copy(name) or copy.team_restore_unverified()
    title, body = _render_notice(root, message)
    result = NotificationStore(root).record_team_restore_refusal(
        session_id,
        cause=refusal.fingerprint,
        code=refusal.code,
        team_id=refusal.team_id,
        title=title,
        body_md=body,
        session_title=session_title,
        after_reattach=after_reattach,
    )
    return result is not None
