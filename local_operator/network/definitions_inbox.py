"""One Notifications item for definitions another device will not take.

WHY: a team or agent stuck on a node was retried for weeks, and the only places that
said so were a log and a command nobody had a reason to run. What it costs is concrete
(no new session can start there with that team), so it goes where the operator looks.

ONE ITEM PER EPISODE. ``definitions.note_refusals`` keeps each stuck row on disk with
the key of the item that told it, so a retry or a relay restart adds nothing. Rows that
get stuck in the same pass share one item, a changed reason updates it, and one device
causes at most one new item an hour. When none of an item's rows is stuck any more the
item is dismissed, and the same row getting stuck later is a new episode with a new key:
updating a dismissed item would leave it dismissed.

COPY. Plain English, like the other notices the relay writes (``renewal.notify_returned``):
the inbox stores finished text, and these writers have no catalogue. Built from each
row's code, never from the peer's sentence. The body is Markdown, so every device, team
and agent name goes in as code (:func:`_code`) and is shown exactly as it is spelled.

It names the command and not the desktop app, because the app's Agents tab can edit a
team or an agent but has no way to delete one.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The row's subtitle, and where to read the full list.
SESSION_TITLE = "lop network definitions"
DISMISSED_VIA = "definitions-synced"
#: Rows spelled out in one item; the rest are counted.
LISTED_ROWS = 8


def tell(
    root: Path,
    device_id: str,
    *,
    peer_label: str,
    rows: Mapping[str, Mapping[str, Any]],
    item: str = "",
) -> str:
    """Raise ONE item for ``rows``; its key, or ``""`` when nothing was written.

    ``item`` names one that is already there, to say its rows' current reasons instead.

    Only on a device the operator works from. A node that verifies against someone
    else's key has an inbox nobody reads, and the operator's device hears about its own
    rows itself. Never raises: a notice is not a reason to fail a sync.
    """
    from local_operator.network import mirror_authority

    try:
        mine = mirror_authority.local_authority(root)
        if mine.key_id and not mine.signs:
            return ""
        from local_operator.notifications.store import (
            NETWORK_CREDENTIALS_SESSION_ID,
            NotificationStore,
        )

        if not item:
            episode = sorted(f"{key}|{row.get('at')}" for key, row in rows.items())
            token = hashlib.sha256("\n".join([device_id, *episode]).encode("utf-8")).hexdigest()
            item = f"definitions-refused:{token[:32]}"
        title, body = notice(list(rows.values()), peer_label=peer_label)
        NotificationStore(root).notify(
            # The relay's one inbox conversation. Its id is an allowlist the apps share, so
            # a second one would need a release of each of them.
            NETWORK_CREDENTIALS_SESSION_ID,
            title=title,
            body_md=body,
            priority="normal",
            key=item,
            session_title=SESSION_TITLE,
        )
        return item
    except Exception:  # noqa: BLE001 — see above; the next sync tries again
        logger.debug("definitions: the stuck-row notice could not be written", exc_info=True)
        return ""


def clear(root: Path, item: str) -> None:
    """Dismiss ``item``: every row it named is in step again."""
    try:
        from local_operator.notifications.store import (
            NETWORK_CREDENTIALS_SESSION_ID,
            NotificationStore,
        )

        store = NotificationStore(root)
        row = store.get_by_key(NETWORK_CREDENTIALS_SESSION_ID, item)
        if row is not None:
            store.apply("dismiss", ids=[(str(row["id"]), int(row["revision"]))], via=DISMISSED_VIA)
    except Exception:  # noqa: BLE001 — a stale notice is never a gate
        logger.debug("definitions: the stuck-row notice could not be cleared", exc_info=True)


def notice(rows: list[Mapping[str, Any]], *, peer_label: str) -> tuple[str, str]:
    """``(title, body)`` for rows ``peer_label`` will not take."""
    device = _code(peer_label)
    rows = sorted(rows, key=lambda row: (str(row.get("kind")), str(row.get("name"))))
    if len(rows) == 1:
        what = f"{rows[0].get('kind')} {rows[0].get('name')}"
        cost = f"New sessions on {device} that use it can't start until this is fixed."
    else:
        kinds = {str(row.get("kind")) for row in rows}
        noun = f"{kinds.pop()}s" if len(kinds) == 1 else "agents and teams"
        what = f"{len(rows)} {noun}"
        cost = f"New sessions on {device} that use any of them can't start until this is fixed."
    lines = [f"- {_line(row, device=device)}" for row in rows[:LISTED_ROWS]]
    if len(rows) > LISTED_ROWS:
        lines.append(
            f"- And {len(rows) - LISTED_ROWS} more. Run `lop network definitions state` "
            "on this device to see them all."
        )
    return f"{peer_label} can't use your latest {what}", "\n".join([cost, "", *lines])


def _code(text: str) -> str:
    """``text`` as one Markdown code span, whatever it contains.

    Backslash escapes would also be read literally wherever the body is shown as plain
    text (the inbox list). The fence is one backtick longer than any run inside.
    """
    flat = " ".join(str(text).split()) or "?"
    runs = [len(run) for run in re.findall("`+", flat)]
    fence = "`" * (max(runs, default=0) + 1)
    pad = " " if runs else ""
    return f"{fence}{pad}{flat}{pad}{fence}"


def _line(row: Mapping[str, Any], *, device: str) -> str:
    from local_operator.network import definitions

    kind, name, code = (str(row.get(key) or "") for key in ("kind", "name", "code"))
    subject = f"{_code(name)} ({kind}):"
    if code == definitions.CONFLICT_BACKUP_FAILED or code == definitions.REFUSED_WRITE_FAILED:
        return (
            f"{subject} {device} couldn't save it. Check its free disk space and file "
            "permissions. It tries again by itself."
        )
    if code == definitions.REFUSED_SHAPE:
        return (
            f"{subject} it looks like it contains a password or key. Remove that from the "
            f"{kind} on this device."
        )
    if code or row.get("local_id"):
        command = _code(f"lop {kind}s delete --name {shlex.quote(name)}")
        return (
            f"{subject} {device} has its own version. To use yours, run {command} on "
            f"{device}. That deletes its version."
        )
    return (
        f"{subject} {device} refused it. Run `lop network definitions state` on this "
        "device to see why."
    )
