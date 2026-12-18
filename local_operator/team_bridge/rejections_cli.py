"""``lop team-bridge rejections``: teammates' messages screening turned away, READ-ONLY.

WHY THIS EXISTS (operator report 2026-12-18). A teammate's chief of staff relayed
an approval; the owner's screening rejected it as social engineering. The reject
was defensible, but nobody found out: no inbox item, nothing in
``lop team-bridge holds`` (a reject is not a hold), and the owner's own chief of
staff reported the message as never received. This lists the rejects the owner
is told about (``store.screening_teammate_rejects``: teammates only, kept seven
days), next to the inbox item each burst raises.

WHY THERE IS NO DELIVER. This list has no deliver, release or review verb, by
design:

* the hub's reject is TERMINAL: a recorded reject admission is never reopened;
* a committed reject receipt cannot be superseded locally: only an allow may
  replace a receipt head (``Store`` write-once rule), and only a
  ``new_work_request``-only reject may ever become a releasable hold
  (``hold_release.RELEASABLE_CATEGORIES``);
* any local reject-to-deliverable path would let one click turn a screener
  reject into an allow, which loosens screening for exactly the agent-relayed
  approvals this incident was about.

THE PATH INSTEAD. Ask the person to send it to you directly
(``resend_to_account_id`` is the sender's account: for a chief of staff, its
member). You then instruct your own chief of staff, so the authority stays
human. The desktop app shows the rejected text to the owner in its owner-audit
view.

HUMAN-ONLY DETAIL, FAIL-CLOSED. The sender's name and the coarse refusal class
are moderation detail; in an agent tool, the app's console pane or a session
with no terminal they print as ``withheld`` (the same gate as
:func:`holds_cli._withheld_reason`). IDs, times and counts always print.

Terminal copy is developer-facing CLI output, plain English like
``holds_cli.py``, pending the CLI copy-extraction tranche.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SINCE = re.compile(r"(\d+)([mhd])")
_SINCE_UNITS = {"m": 60.0, "h": 3600.0, "d": 86400.0}


def _config_dir() -> Path:
    """The config root this command reads. A named seam: tests inject one."""

    from local_operator.team_bridge import holds_cli

    return holds_cli._config_dir()


def parse_since(value: str | None) -> float | None:
    """``30m`` / ``24h`` / ``7d`` as seconds; ``None`` for no bound. Raises ``ValueError``."""

    if value is None or value == "":
        return None
    match = _SINCE.fullmatch(value.strip())
    if match is None:
        raise ValueError(value)
    return int(match.group(1)) * _SINCE_UNITS[match.group(2)]


def collect(
    root: Path, *, since_s: float | None = None, now: float | None = None
) -> dict[str, Any]:
    """The whole answer as data: what ``--json`` prints and the table renders."""

    from local_operator.team_bridge import holds_cli
    from local_operator.team_bridge.store import Store

    at = time.time() if now is None else float(now)
    store = Store(root)
    owner = store.active_owner_readonly()
    if owner is None:
        return {"enrolled": False, "detail": "no_owner", "count": 0, "items": []}
    rows = store.teammate_rejects_readonly(
        owner, since=None if since_s is None else at - since_s, now=at
    )
    withheld = holds_cli._withheld_reason()
    items = []
    for row in rows:
        item = {
            "id": row["message_id"],
            "conversation_id": row["conversation_id"],
            "rejected_at": datetime.fromtimestamp(row["rejected_at"], tz=timezone.utc).isoformat(),
            "sender_account_id": row["sender_account_id"],
            "sender_kind": row["sender_kind"],
            "resend_to_account_id": row["resend_to_account_id"],
            "notified": row["notified"],
        }
        if withheld is None:
            item["sender_name"] = holds_cli._printable(row["sender_name"])
            item["conversation_name"] = holds_cli._printable(row["conversation_name"])
            item["resend_to_name"] = holds_cli._printable(row["resend_to_name"])
            item["refusal_class"] = row["refusal_class"]
        items.append(item)
    return {
        "enrolled": True,
        "detail": withheld,
        "count": len(items),
        "items": items,
    }


def render(answer: dict[str, Any]) -> str:
    if not answer["enrolled"]:
        return "No agent-messages owner is enrolled on this machine; nothing was turned away here."
    items = answer["items"]
    if not items:
        return "No teammate's message was turned away by screening in the period shown."
    withheld = answer.get("detail")
    lines = [
        f"{answer['count']} teammate message(s) turned away by screening"
        f"{' (sender and reason withheld: ' + withheld + ')' if withheld else ''}."
    ]
    for item in items:
        lines.append("")
        lines.append(f"{item['id']}  {item['rejected_at']}")  # i18n: ignore developer CLI output
        sender = (
            f"{item['sender_name'] or '?'} ({item['sender_kind']})"
            if "sender_name" in item
            else f"withheld ({item['sender_kind']})"
        )
        lines.append(f"  from:          {sender}")  # i18n: ignore developer CLI output
        room = item.get("conversation_name") or ""
        lines.append(  # i18n: ignore developer CLI output
            f"  conversation:  {room + ' ' if room else ''}{item['conversation_id']}"
        )
        if "refusal_class" in item:
            lines.append(  # i18n: ignore developer CLI output
                f"  reason:        {item['refusal_class'] or 'unspecified'}"
            )
        # An agent row names the PERSON behind the agent (review round 1,
        # MAJOR-1): asking the agent again would be screened the same way.
        person = item.get("resend_to_name") or ""
        if not person and item["sender_kind"] == "agent":
            person = "the person behind this agent"
        lines.append(  # i18n: ignore developer CLI output
            f"  ask to resend: {person + ' ' if person else ''}{item['resend_to_account_id']}"
        )
    lines.append("")
    lines.append(  # i18n: ignore developer CLI output
        "A turned-away message cannot be delivered from here: the reject is final. "
        "If one mattered, ask the person who sent it (for an agent, the person "
        "behind it) to send it to you directly."
    )
    return "\n".join(lines)


def main(args: argparse.Namespace) -> int:
    """Print the list. Exit 0 when it was read, 1 when the store could not be, 2 on bad input."""

    from local_operator.team_bridge.store import StoreRefused

    try:
        since_s = parse_since(getattr(args, "since", None))
    except ValueError:
        print(  # i18n: ignore developer CLI output
            "team-bridge rejections: --since takes a number and m, h or d (e.g. 24h)"
        )
        return 2
    try:
        answer = collect(_config_dir(), since_s=since_s)
    except StoreRefused as refusal:
        print(  # i18n: ignore developer CLI output
            f"team-bridge rejections: the local bridge store could not be read ({refusal.code})"
        )
        return 1
    if getattr(args, "json", False):
        print(json.dumps(answer, ensure_ascii=False, indent=2))
    else:
        print(render(answer))
    return 0
