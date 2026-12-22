"""Route-level voice spend: the §4.2 fallback's emission seam.

WHAT THIS MODULE IS FOR. The speech and transcription routes run in the
DAEMON, while a session's journal is owned by its runtime process. Handing a
record over live would need a new attach-protocol operation (the design note's
§4.2 spike: no daemon-side journal append exists, and the transcript's writer
is an in-process lock with no cross-process counterpart), so until that
operation lands these routes emit the way the design's fallback says:

1. the record goes to the ANALYTICS mirror — best-effort, not a guarantee:
   the recorder drops silently when its queue is full or it is closing
   (design review round 1 / review MINOR 5). It is queryable by session,
   provider, model and time for the analytics retention window;
2. when the session id names a LOCAL session directory, a marker line is
   appended to that directory's ``channel_pending.jsonl`` sidecar, which the
   session's own fold reads when it publishes ``spend_channels``. Desktop
   composer STT includes the canonical record for the runtime to journal.
   Legacy markers and TTS remain pending; they carry no recoverable amount.

One module rather than a copy per route, because a second entry point that
diverged on the marker rule would make voice money visible on one route and
silent on the other; the routes pass what they know and this file keeps the
rules.

NEVER RAISES and never blocks meaningfully: a bookkeeping failure must not
fail a paid request whose audio or transcript the caller has already been
served, and every step here is best-effort by contract.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Optional

from local_operator.analytics import enqueue_channel_record
from local_operator.atomic_files import is_link
from local_operator.clients.radient_cost import RadientCost, channel_record_from_cost
from local_operator.config import ConfigManager
from local_operator.session.channel_spend import (
    BASIS_ESTIMATED,
    BASIS_SUBSCRIPTION,
    COST_SOURCE_CATALOGUE,
    ChannelSpendRecord,
    new_record_id,
    now_ms,
    write_pending_record,
)

logger = logging.getLogger("local_operator.server.utils.voice_spend")


def session_spend_dir(config_manager: ConfigManager, session_id: str) -> Optional[Path]:
    """The LOCAL session directory a pending marker may be written into, or ``None``.

    Only a session that exists as a local directory gets a marker: the id also
    travels for conversations that live on another device (the desktop's mesh),
    and creating a spurious directory for a foreign id would be worse than the
    marker the local fold loses. ``session_directory_name`` is the shared rule
    for ids that may name a directory at all — discovery metadata must never
    redirect a write outside ``sessions/``.
    """
    if not session_id:
        return None
    from local_operator.session.catalog import session_directory_name

    if not session_directory_name(session_id):
        return None
    directory = Path(str(config_manager.config_dir)) / "sessions" / session_id
    return directory if directory.is_dir() and not is_link(directory) else None


def composer_session_dir(root: Path, session_id: str) -> Path | None:
    """Only a materialised local desktop session may receive an owner append."""
    from local_operator.server.utils.desktop_sessions import _door_may_open
    from local_operator.session.catalog import session_directory_name
    from local_operator.session.retention import DESKTOP_MARKER_NAME, session_activity

    if not session_directory_name(session_id):
        return None
    directory = root / "sessions" / session_id
    if not directory.is_dir() or is_link(directory) or not _door_may_open(directory):
        return None
    # Match DesktopSessions._locate without opening a bridge or dialing a
    # peer: a speculative lease can outlive the daemon's draft registry.
    if not (directory / DESKTOP_MARKER_NAME).exists() and session_activity(directory) is None:
        return None
    return directory


def handoff_stt(directory: Path, bound: ChannelSpendRecord) -> bool:
    """Transfer the receipt store's winning revision to its owner and analytics."""
    if bound.channel != "stt" or bound.session_id != directory.name:
        return False
    if not write_pending_record(directory, bound, handoff=True):
        return False
    try:
        enqueue_channel_record(bound)
    except Exception:  # noqa: BLE001 — the durable handoff already succeeded
        logger.debug("draft STT analytics update failed", exc_info=True)
    return True


def _composer_record(
    record: ChannelSpendRecord, *, radient: bool, model: str, cost: RadientCost | None
) -> ChannelSpendRecord:
    """Payer is the route, NOT the upstream vendor in a Radient receipt."""
    funding = "usage_based" if radient else "api_key"
    # Missing money normalises the ledger basis to not_tracked, but does
    # not revoke an explicit indication that the subscription funded it.
    if cost is not None and cost.basis == BASIS_SUBSCRIPTION:
        funding = "subscription"
    record = replace(record, model=record.model or model, funding=funding)
    if radient or record.amount_micro is not None or record.units <= 0:
        # The hub owns its tariff. In particular, an older hub naming
        # ElevenLabs is not evidence of a purchase at ElevenLabs' BYOK rate.
        return record
    # Published batch list prices, verified 2026-12-15. An API key does not
    # reveal discounts or included credits. These are estimates, not invoices.
    # https://elevenlabs.io/pricing/api (Scribe v2 & v3: $0.20/hour; diarize $0)
    # https://developers.openai.com/api/docs/pricing ($0.006/min estimated)
    # https://console.groq.com/docs/speech-to-text ($0.04/hour, 10 s minimum)
    rates = {
        ("elevenlabs", "scribe_v2"): (200_000, 3600),
        ("elevenlabs", "scribe_v3"): (200_000, 3600),
        ("openai", "gpt-4o-transcribe"): (6_000, 60),
        ("openai", "whisper-1"): (6_000, 60),
        ("groq", "whisper-large-v3-turbo"): (40_000, 3600),
    }
    rate = rates.get((record.provider, record.model))
    if rate is None:
        return record
    units = max(10.0, record.units) if record.provider == "groq" else record.units
    micros = units * rate[0] / rate[1]
    # Don't publish an unrepresentable amount (SQLite INTEGER), or make a
    # sub-micro estimate look like the vendor explicitly reported a free call.
    if not math.isfinite(micros) or not 0 < round(micros) < 2**63:
        return record
    return replace(
        record,
        units=units,
        amount_micro=round(micros),
        billing_basis=BASIS_ESTIMATED,
        cost_source=COST_SOURCE_CATALOGUE,
        price_version="stt-api-list@2026-12-15",
    )


def emit_voice_spend(
    *,
    config_manager: ConfigManager,
    channel: str,
    provider: str,
    units: Optional[float],
    unit: str,
    cost: Optional[RadientCost],
    session_id: str,
    request_id: str,
    composer_radient: bool | None = None,
    model: str = "",
) -> ChannelSpendRecord | None:
    """Record ONE successful voice call: analytics always, pending marker if owned.

    ``channel`` is ``tts`` or ``stt``; ``cost`` is the parsed hub object (or
    ``None`` when the leg reported none — an older hub, or a BYO vendor);
    ``units``/``unit`` are the CLIENT's fallback count, upgraded by the
    server-counted values the cost object carries. ``session_id`` may be empty
    (a caller that named none): the record is still made — the money is real —
    it simply has no session to be pending against, and none is guessed.

    The record id is derived from the usage-record id when the server gave one
    (so a retry of the same admitted call dedups), else from ``request_id``.
    """
    try:
        correlation = (cost.usage_record_id if cost is not None else "") or request_id
        record = channel_record_from_cost(
            cost,
            channel=channel,
            record_id=new_record_id(channel, correlation),
            # Both drafts and current-chat takes start unassigned. Only the
            # durable receipt store can decide which chat owns a usage ID.
            session_id="" if composer_radient is not None else session_id,
            units=units,
            unit=unit,
            provider=provider,
            request_id=request_id,
            ts_ms=now_ms(),
        )
        if composer_radient is not None:
            record = _composer_record(record, radient=composer_radient, model=model, cost=cost)
    except Exception:  # noqa: BLE001 — bookkeeping never fails a paid call
        logger.debug("voice spend construction failed", exc_info=True)
        return None
    # A failed analytics mirror must not discard the owner's copy, or vice versa.
    try:
        enqueue_channel_record(record)
    except Exception:  # noqa: BLE001
        logger.debug("voice spend analytics failed", exc_info=True)
    try:
        if record.session_id:
            directory = session_spend_dir(config_manager, record.session_id)
            if directory is not None:
                write_pending_record(directory, record)
    except Exception:  # noqa: BLE001
        logger.debug("voice spend handoff failed", exc_info=True)
    return record
