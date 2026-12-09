"""Unattended team-restore notices: durable owner write and local rendering."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from local_operator.notification_claims import TeamNotAttached, TeamRestoreCode
from local_operator.notifications.store import TITLE_MAX, NotificationStore, excerpt

if TYPE_CHECKING:
    from local_operator.network.move_team import TeamIdentityRefused


@dataclass(frozen=True)
class TeamRestoreRefusal:
    fingerprint: str
    code: TeamRestoreCode
    team_id: str

    @classmethod
    def capture(cls, directory: Path, name: str, cause: str) -> TeamRestoreRefusal:
        from local_operator.network.move_team import recorded_team_restore_id

        team_id = recorded_team_restore_id(directory, name)
        code: TeamRestoreCode = (
            "changed" if team_id and cause == "team_definition_changed" else "unverified"
        )
        # A legacy hint distinguishes local episodes, but must never appear in
        # a notice or masquerade as an ID. Diagnostic prose isn't a cause key.
        identity = ("id", team_id) if team_id else ("hint", name)
        fingerprint = hashlib.sha256(repr((cause, identity)).encode()).hexdigest()
        return cls(fingerprint, code, team_id)


def refusal_cause(refusal: TeamIdentityRefused) -> str:
    """Select only typed evidence; do not infer change from exception prose."""
    from local_operator.network.move_team import is_pending_definition

    if refusal.restore_reason:
        return refusal.restore_reason
    if refusal.widening:
        # The existing check proved widening of an authenticated local
        # definition. This only changes the description, never the grant.
        return "team_definition_changed"
    if is_pending_definition(refusal):
        return "team_definition_missing"
    return "team_restore_unverified"


def _team_command_name(root: Path, team_id: str) -> str:
    from local_operator.teams import read_team_snapshot, validate_team_name

    if not team_id:
        return ""
    try:
        # Reading a notice must not run the registry's interrupted-save
        # recovery or make a previously unavailable definition attachable.
        team = read_team_snapshot(root / "teams", team_id)
        if (
            team is not None
            and team.name.casefold() not in {"clear", "none"}
            and validate_team_name(team.name) == team.name
        ):
            return team.name
    except Exception:  # noqa: BLE001 — unreadable local definitions can only choose neutral copy
        pass
    return ""


def render_notice(root: Path, claim: TeamNotAttached) -> tuple[str, str]:
    """Local copy only; a wire ID or carried name is never a command token."""
    from local_operator.config import read_config_values
    from local_operator.i18n.keys import session_attachment as copy
    from local_operator.i18n.messages import render
    from local_operator.i18n.resolve import (
        CONFIG_KEY,
        DEFAULT_LANGUAGE,
        resolve_language,
    )

    name = _team_command_name(root, claim.team_id) if claim.code == "changed" else ""
    message = copy.team_definition_changed(team=name) if name else copy.team_restore_unverified()
    # A process can serve roots other than the process's default config. Read
    # the receiving root's language, without constructing or mutating config.
    values = read_config_values(root) or {}
    configured = values.get(CONFIG_KEY, DEFAULT_LANGUAGE)
    locale = resolve_language(configured if isinstance(configured, str) else DEFAULT_LANGUAGE)
    text = render(message.code, message.params, locale=locale)
    # The inbox title is bounded. Preserve the entire localized remedy in the
    # ordinary details body when a translation doesn't fit on the face.
    return excerpt(text, TITLE_MAX), text if len(text) > TITLE_MAX else ""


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
    from local_operator.notifications.remote_attention import is_non_agent_session
    from local_operator.session.placement import read_stamp

    stamp = read_stamp(root, session_id)
    if stamp is not None and stamp.home_device and stamp.home_device != self_device_id(root):
        return False
    # An agent may ask a peer to host a top-level session. That stamp denies
    # forwarding; only actual child provenance denies the owner-local notice.
    if not is_non_agent_session(root, session_id, None, started_here=True):
        return False
    title, body = render_notice(root, TeamNotAttached(refusal.code, refusal.team_id))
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
