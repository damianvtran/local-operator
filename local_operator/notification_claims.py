"""Closed catalogue notification claims, shared without importing the inbox."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

TEAM_NOT_ATTACHED_KIND = "team_not_attached"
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


# The ordinary five-tuple is unchanged. A typed claim has data, not a title,
# in the corresponding slot so it can never be handed to a prose renderer.
NoticeClaim = tuple[str, int, str, str | TeamNotAttached, int]


def is_team_not_attached_key(key: str) -> bool:
    """The reserved namespace, including what ordinary notify would normalize."""
    return key.strip().startswith(TEAM_NOT_ATTACHED_KEY_PREFIX)


def is_team_not_attached_item_key(key: str) -> bool:
    """Only an opaque item token, not cause, id, or prose in the key suffix."""
    return key.startswith(TEAM_NOT_ATTACHED_KEY_PREFIX) and bool(
        re.fullmatch(r"n_[a-z2-7]{16}", key[len(TEAM_NOT_ATTACHED_KEY_PREFIX) :])
    )


def team_not_attached_wire_key(storage_key: str) -> str | None:
    """Translate the opaque token; the caller must still verify typed metadata."""
    if not storage_key.startswith(TEAM_NOT_ATTACHED_STORAGE_PREFIX):
        return None
    key = TEAM_NOT_ATTACHED_KEY_PREFIX + storage_key[len(TEAM_NOT_ATTACHED_STORAGE_PREFIX) :]
    return key if is_team_not_attached_item_key(key) else None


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
