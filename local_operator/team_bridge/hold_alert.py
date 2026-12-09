"""The long-hold alert: tell the owner, once, that held messages have waited too long.

WHY. A conversation message that is held (in screening, or admitted and waiting
for delivery) is silent to everyone it concerns: the agent reads ``body: null``
and the owner sees nothing. When screening is down the holds pile up for hours.
``tick`` — called from the connector loop — counts the conversation holds older
than ``team_bridge.hold_alert_after_minutes`` and keeps ONE keyed notification
in the designated session's inbox in step with that count.

WHY IT RUNS IN ``run_forever`` AND NOT IN THE ITERATION. ``_run_iteration_inner``
is skipped while the hub is unreachable, which is exactly when holds age.

CONTENT LAW. The notification carries a count and the owner's own threshold:
no message id, sender, conversation, body, hold code or age. The age is left
out on purpose so the notification's content hash moves only when the count
does; a growing age would write a new revision (and re-notify) on every tick.

CLEARING. Token-bound ``dismiss`` (``NotificationStore.apply`` with
``via=HOLD_CLEARED_VIA``) for every live standing alert across ALL sessions
(``NotificationStore.find_by_key``), and only while that keyed item still
exists: a pruned row is not re-created, and clearing never bumps ``revision``
into an unread self-receipt. Looking across all sessions ensures a restart, a
moved designation, or a threshold of ``0`` cannot leave a stale alert up. One
limit: with no designated session and nothing recorded by this process, a run
with the alert enabled returns ``no_session`` without looking, so an alert
stranded in an old session waits for a designation (a threshold of ``0`` clears
it regardless). When a genuinely new long-hold episode opens later and an
existing row was cleared by this module (``dismissed_via == HOLD_CLEARED_VIA``),
``NotificationStore.reopen(..., expect_via=HOLD_CLEARED_VIA)`` brings it back
before ``notify`` updates it, while operator manual dismissals stay respected.

Every outcome is a closed code, and nothing here raises: a notification is
chrome, and a bug here must never stop the receiver.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

#: Minimum gap between runs per endpoint. The loop spins every few seconds; the
#: alert needs minutes-level resolution, and each run is a few SQLite reads.
THROTTLE_S = 300.0

#: ``dismissed_via`` on a long-hold alert this module retired once holds cleared
#: or the alert was disabled. Distinguishes system clear from operator manual
#: dismissal so a later episode can reopen cleared rows without overriding a
#: person's own dismissal.
HOLD_CLEARED_VIA = "team_bridge_hold_cleared"

#: ``endpoint_id`` -> monotonic stamp of the last run that got past the throttle.
_last_tick: dict[str, float] = {}

#: ``endpoint_id`` -> the session whose inbox THIS process raised the alert in, until
#: it clears it. The session is kept because the designated session can change
#: while an alert stands, and the clear must reach the inbox that shows it.
_raised: dict[str, str] = {}


def _key(endpoint_id: str) -> str:
    return f"team-bridge-long-hold:{endpoint_id}"


def _threshold_minutes(config_dir: Path) -> int | None:
    """The threshold read fresh from disk, or ``None`` when the file cannot be read now.

    Read per run, never cached: the owner can change or disable the alert and it
    must follow without a restart. The same ``read_config_values`` the wake
    fence uses, so a torn read is ``None`` (skip this run), not "unset".
    """

    from local_operator.config import read_config_values
    from local_operator.team_bridge.settings import TeamBridgeSettings

    values = read_config_values(config_dir)
    if values is None:
        return None
    return TeamBridgeSettings.from_values(values).hold_alert_after_minutes


async def tick(
    owner: Any,
    config_dir: Path | str,
    *,
    now: float | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> str:
    """Bring the long-hold notification in line with the store; return a closed outcome.

    ``throttled`` | ``disabled`` | ``no_session`` | ``none_held`` | ``raised`` |
    ``updated`` | ``unchanged`` | ``cleared`` | ``failed``. ``now`` (wall clock)
    and ``monotonic`` are injectable for tests.
    """

    endpoint_id = str(getattr(owner, "endpoint_id", ""))
    stamp = monotonic()
    last = _last_tick.get(endpoint_id)
    if last is not None and 0 <= stamp - last < THROTTLE_S:
        return "throttled"
    _last_tick[endpoint_id] = stamp
    try:
        return await asyncio.to_thread(_run, owner, Path(config_dir), now)
    except Exception:  # noqa: BLE001 — a notification is chrome; the receiver goes on
        logger.info("bridge: long-hold alert skipped code=failed")
        return "failed"


def _run(owner: Any, config_dir: Path, now: float | None) -> str:
    """The synchronous body of :func:`tick` (store and notification I/O)."""

    from local_operator.i18n.keys import cli_team_bridge_alert as keys
    from local_operator.i18n.text import tr
    from local_operator.notifications.store import NotificationStore
    from local_operator.team_bridge.store import Store

    minutes = _threshold_minutes(config_dir)
    if minutes is None:  # a torn config read: skip this run, do not guess
        return "failed"
    endpoint_id = str(owner.endpoint_id)
    recorded = _raised.get(endpoint_id)
    store = Store(config_dir)
    session_id = store.designated_session_for_readonly(owner)
    notifications = NotificationStore(config_dir)
    t = tr("cli.team_bridge_alert")

    def clear_standing(*, keep: str | None = None) -> bool:
        """Dismiss every live standing alert across all sessions except ``keep``.

        Looked up across ALL sessions, not guessed from this process's memory or
        the current designation: either can be wrong after a restart that follows
        a designation change. Token-bound ``dismiss`` retires live rows without
        bumping ``revision`` into an unread self-receipt and never re-creates a
        pruned row.

        On a full drain / disable (``keep is None``), any already-dismissed row
        whose ``dismissed_via`` is not :data:`HOLD_CLEARED_VIA` (e.g. an operator
        manual dismissal of the previous incident) is atomically refiled to
        :data:`HOLD_CLEARED_VIA` via ``refile_dismissal`` — staying dismissed and
        unread-free now, while allowing a genuinely new future outage to reopen
        cleanly instead of staying muted forever (mirroring ``repair_inbox``).
        While holds remain active (``keep is not None``), manual dismissals are
        never refiled.
        """

        rows = notifications.find_by_key(_key(endpoint_id))
        live = [
            (str(item["id"]), int(item["revision"]))
            for item in rows
            if item["session_id"] != keep and not item.get("dismissed")
        ]
        cleared_live = False
        if live:
            applied = notifications.apply("dismiss", ids=live, via=HOLD_CLEARED_VIA)
            cleared_live = bool(applied.changed)
        if keep is None:
            for item in rows:
                if (
                    item.get("dismissed")
                    and str(item.get("dismissed_via") or "") != HOLD_CLEARED_VIA
                ):
                    notifications.refile_dismissal(
                        str(item["id"]), int(item["revision"]), HOLD_CLEARED_VIA
                    )
        return cleared_live

    if minutes == 0:
        # Disabled: a standing alert would otherwise outlive the setting.
        clear_standing()
        _raised.pop(endpoint_id, None)
        return "disabled"

    if not session_id and recorded is None:
        # Nothing to raise into and nothing this process raised: no inbox to keep
        # in step. (Only a threshold of ``0`` looks for a stranded alert here.)
        return "no_session"

    found = store.long_holds_readonly(owner, older_than_s=minutes * 60.0, now=now)
    count = int(found["count"])

    if count > 0:
        if not session_id:
            return "no_session"
        # An alert left in any other inbox (the designation moved, here or before
        # a restart) must not stay up beside the new one.
        if clear_standing(keep=session_id) or (recorded is not None and recorded != session_id):
            _raised.pop(endpoint_id, None)
        # Reopen a row THIS module cleared on an earlier episode so same-priority
        # ``normal`` updates resurface instead of being absorbed silently into the
        # dismissed row. A row the operator dismissed manually keeps its dismissal
        # because ``expect_via`` refuses any other ``dismissed_via``.
        existing = notifications.get_by_key(session_id, _key(endpoint_id))
        reopened = False
        if (
            existing is not None
            and existing.get("dismissed")
            and str(existing.get("dismissed_via") or "") == HOLD_CLEARED_VIA
        ):
            reopened = notifications.reopen(
                str(existing["id"]), int(existing["revision"]), expect_via=HOLD_CLEARED_VIA
            )
        outcome = notifications.notify(
            session_id,
            title=t(keys.long_hold_title()),
            body_md=t(keys.long_hold_body(count=count, minutes=minutes)),
            priority="normal",
            key=_key(endpoint_id),
        )
        # ``_raised`` also records an alert this process found already in place
        # (``unchanged`` after a restart): it asserted it, so it clears it.
        newly = endpoint_id not in _raised
        _raised[endpoint_id] = session_id
        if reopened:
            return "raised"
        if outcome.action in ("unchanged", "absorbed"):
            return "unchanged"
        if outcome.action in ("created", "revived") or newly:
            return "raised"
        return "updated"

    # Nothing is held: clear what is standing, in the inbox that shows it.
    _raised.pop(endpoint_id, None)
    return "cleared" if clear_standing() else "none_held"
