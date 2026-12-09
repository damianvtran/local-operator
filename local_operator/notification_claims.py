"""Closed catalogue notification claims, shared without importing the inbox."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

TEAM_NOT_ATTACHED_KIND = "team_not_attached"
TEAM_NOT_ATTACHED_KEY_PREFIX = "team-not-attached:"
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
