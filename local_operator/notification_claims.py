"""Closed catalogue notification claims, shared without importing the inbox."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

TEAM_NOT_ATTACHED_KIND = "team_not_attached"
TEAM_NOT_ATTACHED_FIELD = "team_restore_notice"
# Receiver-local relay output only; never accept this field from a peer frame.
TEAM_NOT_ATTACHED_SOURCE_FIELD = "_team_restore_source"
TEAM_NOT_ATTACHED_KEY_PREFIX = "team-not-attached:"
# The v0.118.36 generic exporter already excludes team-bridge- keys. Use a
# dedicated subnamespace so an older owner cannot export the local prose, without
# inheriting gate delivery or remote-mirror cleanup semantics.
TEAM_NOT_ATTACHED_STORAGE_PREFIX = "team-bridge-team-restore:"
TeamRestoreCode = Literal["changed", "unverified"]


@dataclass(frozen=True)
class TeamNotAttached:
    code: TeamRestoreCode
    team_id: str


@dataclass(frozen=True)
class TeamRestoreSource:
    device_id: str
    network_id: str
    epoch: int


@dataclass(frozen=True)
class RemoteTeamRestore:
    claim: TeamNotAttached
    source: TeamRestoreSource


# V2 typed claims have their own slot. They never share the ordinary title list.
NoticeClaim = tuple[str, int, str, str, int]


def is_team_not_attached_key(key: str) -> bool:
    """The reserved namespace, including what ordinary notify would normalize."""
    return key.strip().startswith(TEAM_NOT_ATTACHED_KEY_PREFIX)


def is_team_restore_session_id(value: object) -> bool:
    # The native predicate is imported lazily: resume imports this wire leaf.
    from local_operator.session_files.family import SESSION_ID

    return isinstance(value, str) and SESSION_ID.fullmatch(value) is not None


def mirrored_team_restore_issuer(key: object, session_id: str) -> str | None:
    """Use the issuer in the persisted receipt, never the displayed source."""
    if not isinstance(key, str):
        return None
    parts = key.split(":", 3)
    if len(parts) != 4:
        return None
    prefix, device, session, tag = parts
    if (
        prefix == "remote-notice"
        and re.fullmatch(r"d_[a-f0-9]{32}", device) is not None
        and session == session_id
        and is_team_restore_session_id(session)
        and tag.startswith(TEAM_NOT_ATTACHED_KEY_PREFIX)
        and re.fullmatch(r"[a-f0-9]{32}", tag.removeprefix(TEAM_NOT_ATTACHED_KEY_PREFIX))
        is not None
    ):
        return device
    return None


def team_not_attached_block(value: object) -> TeamNotAttached | None:
    """One closed slot: no owner-controlled title, key, time, or priority."""
    if (
        not isinstance(value, dict)
        or value.keys() != {"kind", "code", "team_id"}
        or value["kind"] != TEAM_NOT_ATTACHED_KIND
    ):
        return None
    return team_not_attached(value["code"], value["team_id"])


def team_restore_source(value: object) -> TeamRestoreSource | None:
    if not isinstance(value, dict):
        return None
    device, network, epoch = (value.get(k) for k in ("device_id", "network_id", "epoch"))
    if (
        not isinstance(device, str)
        or re.fullmatch(r"d_[a-f0-9]{32}", device) is None
        or not isinstance(network, str)
        or re.fullmatch(r"n_[a-f0-9]{24}", network) is None
        or type(epoch) is not int
        or epoch < 1
    ):
        return None
    return TeamRestoreSource(device, network, epoch)


def team_not_attached(code: object, team_id: object) -> TeamNotAttached | None:
    """The two closed codes and the existing Team.id validation, never a name."""
    if not isinstance(code, str) or (code != "changed" and code != "unverified"):
        return None
    if not isinstance(team_id, str):
        return None
    from local_operator.teams import validate_team_id

    try:
        return TeamNotAttached(code, validate_team_id(team_id))
    except ValueError:
        return None
