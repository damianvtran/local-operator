"""The durable mesh send queue: mailbox messages for a member that is not answering.

WHY THIS EXISTS (2026-12-07). ``send(peer=…, session=<exact id>)`` to a session on
an overloaded Mac failed with "<peer> is unreachable (asked, and it did not
answer) …" and the message was simply LOST: the pilot act is one attempt, and a
member that is alive but too busy to answer one catalogue read in time got
nothing at all. A local ``send`` to a session that is not running spools the
message to its inbox; the mesh had no equivalent. This module is that
equivalent, sender-side.

WHAT IT IS. One file per message under ``<config>/network/mailqueue/<device_id>/
<message_id>.json`` (0600, written with the durable writer), and one flusher
thread per relay that REPLAYS the very same view-free mailbox dial the CLI makes
(``cli.deliver_queued`` → ``_pilot_mailbox_direct``) with the STORED message id
and sender. The receiver already dedupes a known ``message_id``
(``Session.receive_peer_message`` answers ``duplicate``), so a frame that landed
while its ack was lost is delivered exactly once however often it is replayed.

WHAT IT IS NOT. No new wire op, no owner-side change and no capability table
change: delivery is still ``net_stream`` (view) plus ``peer_message`` (prompt),
checked by the owner's authoriser exactly as a live send is. The sender-side
check here (:func:`send_authority`) is a stricter PRE-filter on top, run at
enqueue AND before every flush attempt, so a member removed or narrowed while a
message waits is sent nothing.

WHEN IT QUEUES. Only on silence — a peer that did not answer, a dial that timed
out, an ack that did not come back. A peer that ANSWERED with a refusal is never
queued: retrying a "no" is not delivery, it is nagging (the CLI decides which is
which; see ``cli._queue_worthy``).

BOUNDS, all reused rather than invented (each refusal names the one it hit):

* message size ≤ ``peer_send.PEER_MESSAGE_MAX_BYTES`` (256 KiB) — the receiver's
  own body cap, so nothing is queued that the owner would refuse anyway;
* pending per peer ≤ ``inbox.MAX_INBOX_ROWS`` (500) — the receiver's own
  per-session spool cap;
* age ≤ ``projection.ROW_TTL_S`` (24 h) — the mesh's "a peer fact older than this
  is stale" fence. Measured on this host's mesh audit (2026-10-23..12-07):
  link_closed→link_opened gaps n=898, median 2 s, p99 ≈ 1.2 h, max 7.23 h, so
  24 h is above every observed outage and a member gone for days expires.

An expired, refused or no-longer-authorised message is dropped and its SENDER
session is told on its next turn (a quiet mailbox row, ``wake=False``), with a
message id derived from the queued id so a retried notice dedupes too.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.network import store
from local_operator.network.identity import ensure_network_root, network_root
from local_operator.network.types import INNER_OP_CAPABILITY, OP_CAPABILITY, MeshRefusal

if TYPE_CHECKING:
    from local_operator.network.relay import PeerLink, RelayServer

logger = logging.getLogger(__name__)

QUEUE_DIRNAME = "mailqueue"

#: Names the relay instance whose flusher is running. The CLI queues ONLY when
#: this matches the live relay's ``instance_id``: an older relay (no flusher)
#: would otherwise strand a message the receipt promised to deliver.
FLUSHER_MARKER = ".flusher"

#: The two capabilities a queued delivery spends at the owner: the view-free
#: dial is a ``net_stream`` (peer op) and the message itself a ``peer_message``
#: written down that pipe (an INNER op). Read from the authoriser's own tables
#: so this check cannot drift from them.
NEEDED_CAPABILITIES = frozenset(
    {str(OP_CAPABILITY["net_stream"]), str(INNER_OP_CAPABILITY["peer_message"])}
)

#: Refusal codes the flusher treats as "still not answering": keep and back off.
#: Mirrors the CLI's enqueue rule (``cli._QUEUE_SILENT_CODES``).
_SILENT_CODES = frozenset({"peer_unreachable", "session_unreachable", "session.relay_unavailable"})


def _bounds() -> tuple[int, int, float]:
    """The three bounds, read from their owners (imported lazily: heavy modules)."""
    from local_operator.mobile.peer_send import PEER_MESSAGE_MAX_BYTES
    from local_operator.network.projection import ROW_TTL_S
    from local_operator.session.runtime.inbox import MAX_INBOX_ROWS

    return PEER_MESSAGE_MAX_BYTES, MAX_INBOX_ROWS, ROW_TTL_S


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def queue_dir(root: Path | None = None) -> Path:
    """``<config>/network/mailqueue`` — the path; a reader never creates it."""
    return network_root(root) / QUEUE_DIRNAME


def peer_queue_dir(device_id: str, root: Path | None = None) -> Path:
    return queue_dir(root) / store.safe_component(device_id)


def _ensure_queue_dir(root: Path | None = None) -> Path:
    ensure_network_root(root)
    path = queue_dir(root)
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


# ---------------------------------------------------------------------------
# Who may be queued for
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueueTarget:
    """The one member a queued message is for, resolved from local records only."""

    device_id: str
    device_name: str
    network_id: str


def send_authority(root: Path | None, peer: str) -> tuple[QueueTarget | None, str]:
    """``(target, "")`` when this device may queue for ``peer``, else ``(None, why)``.

    LOCAL RECORDS ONLY, because the whole point is a peer that is not answering:
    no question here may need it. The rule (stricter than the owner's own, which
    still runs on delivery):

    * ``peer`` resolves to exactly ONE device, by id or by a unique member name;
    * only networks this device trusts count (``trust == "active"``, not
      ``stale``, and this device's own row neither burned nor tombstoned);
    * a device burned or tombstoned in ANY such network is refused — a removal
      is a decision about the device, not about one network;
    * this device must hold ``prompt`` and ``view`` there, read from ITS OWN
      member row (``self_capabilities`` is written only at create/join, so it
      misses a later narrowing; it is the fallback for a record with no row).
    """
    needle = str(peer or "").strip()
    if not needle:
        return None, "no peer was named"
    matches: list[tuple[Any, Any]] = []
    for record in store.list_networks(root):
        if record.trust != "active" or record.stale:
            continue
        own = record.self_member()
        if record.is_burned(record.self_device_id) or (own is not None and not own.active):
            continue
        for member in record.members:
            if member.device_id == record.self_device_id:
                continue
            if needle == member.device_id or needle in member.previous_ids or needle == member.name:
                matches.append((record, member))
    if not matches:
        return None, (
            f"{needle} is not a member of any network this device trusts "
            "(`lop network peers` lists them)"
        )
    device_ids = {member.device_id for _record, member in matches}
    if len(device_ids) > 1:
        return None, (
            f"{needle} names {len(device_ids)} different devices; name one by its device id"
        )
    (device_id,) = device_ids
    if any(record.is_burned(device_id) or not member.active for record, member in matches):
        return None, f"{needle} is no longer an active member (it was removed or expired)"
    missing: set[str] = set(NEEDED_CAPABILITIES)
    for record, member in matches:
        own = record.self_member()
        held = set(own.capabilities if own is not None else record.self_capabilities)
        lacking = NEEDED_CAPABILITIES - held
        if not lacking:
            return QueueTarget(device_id, member.name or device_id, record.network_id), ""
        missing &= lacking
    return None, (
        f"this device does not hold {', '.join(sorted(missing))} in the network it shares "
        f"with {needle}, so it may not send there"
    )


# ---------------------------------------------------------------------------
# The records
# ---------------------------------------------------------------------------


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: The fields a queued record's ``binding`` digest covers: everything that
#: decides WHO it is from, WHERE it goes and WHAT it says. A record whose
#: digest, path or shape disagrees is dropped unsent (:func:`verify_entry`).
_BOUND_FIELDS = (
    "message_id",
    "session_id",
    "device_id",
    "network_id",
    "text_sha256",
    "wake",
    "sender",
    "queued_at",
)

#: The only sender fields a queued record may carry (``cli._MESH_SENDER_FIELDS``):
#: advisory identity, never a pid, cwd or device — the owner stamps the sending
#: device from the authenticated link, so a replay cannot claim another device.
_SENDER_FIELDS = frozenset({"session_id", "conversation_name", "model_label"})


def _binding(entry: dict[str, Any]) -> str:
    bound = {key: entry.get(key) for key in _BOUND_FIELDS}
    return hashlib.sha256(
        json.dumps(bound, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def verify_entry(path: Path, entry: dict[str, Any]) -> str:
    """``""`` when a stored record may be replayed as written, else why not.

    WHY: a replay must deliver exactly what was queued — the same words, from the
    same sender session, to the same session on the same device, as a mailbox
    row (never a steer: :func:`cli.deliver_queued` hard-codes ``now=False``). So
    the record is checked against its own location (``<device_id>/<message_id>``)
    and against the digest written with it; an edited, swapped or torn record is
    dropped unsent rather than delivered under a name it was not queued with.
    """
    from local_operator.mobile.peer_send import valid_peer_message_id

    message_id = str(entry.get("message_id") or "")
    if not valid_peer_message_id(message_id) or path.stem != message_id:
        return "its message id does not match its file"
    if path.parent.name != str(entry.get("device_id") or ""):
        return "its target device does not match its queue"
    if _text_digest(str(entry.get("text") or "")) != entry.get("text_sha256"):
        return "its text does not match its digest"
    sender = entry.get("sender")
    if not isinstance(sender, dict) or set(sender) - _SENDER_FIELDS:
        return "its sender carries fields a queued message may not"
    if entry.get("binding") != _binding(entry):
        return "its sender, target or words changed after it was queued"
    return ""


def expires_at(entry: dict[str, Any]) -> float:
    return float(entry.get("queued_at") or 0.0) + _bounds()[2]


def pending(
    root: Path | None = None, device_id: str | None = None
) -> list[tuple[Path, dict[str, Any]]]:
    """Queued records, oldest first; a torn file is deleted (it carries no decision).

    Same rule as ``store.queued_frames``: a queue a torn file could block forever
    is a queue that never drains.
    """
    base = queue_dir(root)
    if device_id is not None:
        directories = [peer_queue_dir(device_id, root)]
    else:
        try:
            directories = sorted(p for p in base.iterdir() if p.is_dir())
        except OSError:
            return []
    found: list[tuple[Path, dict[str, Any]]] = []
    for directory in directories:
        try:
            paths = sorted(directory.glob("*.json"))
        except OSError:
            continue
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                path.unlink(missing_ok=True)
                continue
            if not isinstance(data, dict) or not data.get("message_id"):
                path.unlink(missing_ok=True)
                continue
            found.append((path, data))
    found.sort(key=lambda item: float(item[1].get("queued_at") or 0.0))
    return found


def find_identical(
    root: Path | None, *, device_id: str, session_id: str, text: str, sender: dict[str, Any]
) -> tuple[Path, dict[str, Any]] | None:
    """A pending record for the same sender, target and words, if one is waiting.

    WHY: an agent told "not delivered" retries. The CLI reuses this record's
    message id for the retry, so a retry that lands now makes the later flush a
    ``duplicate``, and a retry that is queued again returns this id instead of a
    second message.
    """
    digest = _text_digest(text)
    sender_sid = str((sender or {}).get("session_id") or "")
    for path, entry in pending(root, device_id):
        if (
            entry.get("session_id") == session_id
            and entry.get("text_sha256") == digest
            and str((entry.get("sender") or {}).get("session_id") or "") == sender_sid
        ):
            return path, entry
    return None


def enqueue(
    root: Path | None,
    *,
    target: QueueTarget,
    session_id: str,
    text: str,
    wake: bool,
    sender: dict[str, Any],
    message_id: str,
    now: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Write one queued message; ``(entry, already_queued)``.

    Raises :class:`MeshRefusal` naming the bound that refused it. Identical
    pending sends return the existing record (``already_queued=True``).
    """
    max_bytes, max_rows, _ttl = _bounds()
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise MeshRefusal(
            "queue_message_too_large",
            f"the message is {size} bytes; the queue holds at most {max_bytes} bytes "
            "(PEER_MESSAGE_MAX_BYTES, the receiver's own cap)",
        )
    existing = find_identical(
        root, device_id=target.device_id, session_id=session_id, text=text, sender=sender
    )
    if existing is not None:
        return existing[1], True
    if len(pending(root, target.device_id)) >= max_rows:
        raise MeshRefusal(
            "queue_full",
            f"{max_rows} messages are already waiting for {target.device_name} "
            "(MAX_INBOX_ROWS, the receiver's own spool cap)",
        )
    entry: dict[str, Any] = {
        "message_id": message_id,
        "session_id": session_id,
        "device_id": target.device_id,
        "device_name": target.device_name,
        "network_id": target.network_id,
        "text": text,
        "text_sha256": _text_digest(text),
        "wake": bool(wake),
        "sender": dict(sender or {}),
        "queued_at": time.time() if now is None else float(now),
    }
    entry["sender"] = {k: v for k, v in entry["sender"].items() if k in _SENDER_FIELDS}
    entry["binding"] = _binding(entry)
    _ensure_queue_dir(root)
    directory = peer_queue_dir(target.device_id, root)
    store._write_private_json_durable(  # noqa: SLF001 — the package's durable writer
        directory / f"{store.safe_component(message_id)}.json", entry
    )
    return entry, False


def drop(path: Path) -> None:
    path.unlink(missing_ok=True)


def drop_message(root: Path | None, device_id: str, message_id: str) -> None:
    """Drop one queued id (a CLI retry that reused it was just delivered)."""
    try:
        drop(peer_queue_dir(device_id, root) / f"{store.safe_component(message_id)}.json")
    except MeshRefusal:
        pass


def write_flusher_marker(root: Path | None, instance_id: str) -> None:
    _ensure_queue_dir(root)
    store._write_private_json(  # noqa: SLF001 — one 0600 staged write
        queue_dir(root) / FLUSHER_MARKER, {"instance_id": instance_id, "at": time.time()}
    )


def flusher_live(root: Path | None) -> bool:
    """Whether THIS device's live relay runs a flusher (the version-skew guard)."""
    try:
        marker = json.loads((queue_dir(root) / FLUSHER_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    relay = store.find_own_relay(root)
    return (
        relay is not None
        and isinstance(marker, dict)
        and bool(relay.instance_id)
        and marker.get("instance_id") == relay.instance_id
    )


# ---------------------------------------------------------------------------
# The sender notice
# ---------------------------------------------------------------------------


def notice_message_id(message_id: str) -> str:
    """Deterministic, so a notice retried after a crash is a duplicate there."""
    return "peer-" + hashlib.sha256(f"mesh-queue:{message_id}".encode()).hexdigest()[:32]


def notice_text(entry: dict[str, Any], why: str) -> str:
    # Model-facing English, like the mobility arrival note: it is read by the
    # sending AGENT on its next turn, and names the id it was given.
    return (
        f"[mesh send queue] your message to {entry.get('session_id')} on "
        f"{entry.get('device_name') or entry.get('device_id')} (id {entry.get('message_id')}) "
        f"was NOT delivered and has been dropped: {why}. Send it again if it still matters."
    )


def notify_sender(entry: dict[str, Any], why: str) -> str:
    """Tell the sending session, quietly; returns the outcome word (never raises).

    The local ``send`` path, so a live sender gets a mailbox row and a cold one a
    spooled quiet note. With no sender session there is nobody to tell: logged.
    """
    import asyncio

    sender_sid = str((entry.get("sender") or {}).get("session_id") or "")
    if not sender_sid:
        logger.warning("mesh send queue: dropped %s (%s); no sender to tell", entry, why)
        return "no_sender"
    try:
        from local_operator.mobile.peer_send import (
            deliver_peer_message_outcome,
            resolve_cold_session,
            resolve_peer_target,
        )

        record, _candidates, _error = resolve_peer_target(session=sender_sid, include_wedged=True)
        if record is None and resolve_cold_session(sender_sid) is None:
            logger.warning("mesh send queue: sender %s is gone; %s", sender_sid, why)
            return "no_sender"
        outcome = asyncio.run(
            deliver_peer_message_outcome(
                record,
                session_id=sender_sid,
                text=notice_text(entry, why),
                mode="mailbox",
                wake=False,
                sender={"conversation_name": "mesh send queue"},
                message_id=notice_message_id(str(entry.get("message_id") or "")),
            )
        )
        return str(outcome.state)
    except Exception:  # noqa: BLE001 — the drop has happened; report, never raise
        logger.warning("mesh send queue: could not tell %s (%s)", sender_sid, why, exc_info=True)
        return "failed"


# ---------------------------------------------------------------------------
# The flusher
# ---------------------------------------------------------------------------


def _attempt(server: RelayServer, entry: dict[str, Any]) -> tuple[str, str]:
    """ONE replay of one queued message: ``(verdict, why)``.

    ``delivered`` (drop), ``silent`` (keep, back off) or ``refused`` (drop and
    tell the sender why).
    """
    import asyncio

    from local_operator.network import cli

    device_id = str(entry.get("device_id") or "")
    try:
        result = asyncio.run(
            asyncio.wait_for(
                cli.deliver_queued(entry, Path(server.root)),
                timeout=cli.PILOT_ACT_TIMEOUT_S,
            )
        )
    except TimeoutError:
        return "silent", "the delivery attempt timed out"
    except MeshRefusal as refusal:
        if refusal.code in _SILENT_CODES:
            return "silent", refusal.sentence
        if (
            refusal.code == "session.peer_refused" and server._link_for(device_id) is None
        ):  # noqa: SLF001
            # The local relay folds "no link, so it was not asked" into the same
            # projection code as a real refusal; with no link up, it was not asked.
            return "silent", refusal.sentence
        return "refused", f"{entry.get('device_name') or device_id} refused it: {refusal.sentence}"
    except Exception as exc:  # noqa: BLE001 — an unexpected fault retries until expiry
        logger.warning("mesh send queue: attempt failed", exc_info=True)
        return "silent", f"{type(exc).__name__}: {exc}"
    if result is None:
        return "refused", (
            f"{entry.get('device_name') or device_id}'s build has no mesh mailbox, so a queued "
            "message cannot be delivered there"
        )
    payload, _lines = result
    if payload.get("outcome") in ("delivered", "duplicate"):
        return "delivered", str(payload.get("outcome"))
    return "refused", json.dumps(payload, sort_keys=True)[:300]


def flush_device(
    server: RelayServer, device_id: str, *, now: float | None = None
) -> tuple[int, bool]:
    """Replay every pending message for one device, oldest first.

    Returns ``(dropped, still_silent)``. Stops at the FIRST silent attempt: a
    peer that did not answer one message will not answer the next one either, and
    hammering an overloaded device is what made it overloaded.
    """
    root = Path(server.root)
    dropped = 0
    for path, entry in pending(root, device_id):
        moment = time.time() if now is None else now
        broken = verify_entry(path, entry)
        if broken:
            # Not told to the "sender": the sender is one of the fields that
            # cannot be trusted any more. Dropped unsent, and logged.
            drop(path)
            dropped += 1
            logger.warning("mesh send queue: dropped %s unsent: %s", path.name, broken)
            continue
        if moment >= expires_at(entry):
            drop(path)
            dropped += 1
            hours = _bounds()[2] / 3600.0
            notify_sender(
                entry,
                f"{entry.get('device_name') or device_id} did not answer within {hours:.0f} h "
                "(ROW_TTL_S, the mesh's staleness fence), so it expired",
            )
            continue
        target, why = send_authority(root, device_id)
        if target is None:
            # SECURITY: re-checked before EVERY attempt, so a member removed or
            # narrowed while the message waited is sent nothing.
            drop(path)
            dropped += 1
            notify_sender(entry, f"it may no longer be sent there: {why}")
            continue
        verdict, why = _attempt(server, entry)
        if verdict == "silent":
            logger.info("mesh send queue: %s still silent (%s)", device_id, why)
            return dropped, True
        drop(path)
        dropped += 1
        logger.info(
            "mesh send queue: %s for %s %s (%s)", entry.get("message_id"), device_id, verdict, why
        )
        if verdict == "refused":
            notify_sender(entry, why)
    return dropped, False


class _Flusher(threading.Thread):
    """One worker per relay: wakes on link-up, on its retry clock, or on stop."""

    def __init__(self, server: RelayServer) -> None:
        super().__init__(name="mesh-send-queue", daemon=True)
        self.server = server
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()  # serialises passes (thread vs. flush_once)
        self._attempts: dict[str, int] = {}
        self._due: dict[str, float] = {}

    def stop(self) -> None:
        self._stop_event.set()
        self._wake.set()

    def link_up(self, device_id: str) -> None:
        # Inline on the admitting thread: record and signal only.
        self._attempts[device_id] = 0
        self._due[device_id] = 0.0
        self._wake.set()

    def pass_once(self, *, force: bool = False, now: float | None = None) -> None:
        from local_operator.network import redial

        with self._lock:
            moment = time.time() if now is None else now
            devices = sorted({str(e.get("device_id") or "") for _p, e in pending(self.server.root)})
            # A schedule for a device with nothing queued (a link-up for a peer we
            # owe nothing) would hold the sleep at zero: forget it.
            for stale in set(self._due) - set(devices):
                self._due.pop(stale, None)
                self._attempts.pop(stale, None)
            for device_id in devices:
                if self._stop_event.is_set():
                    return
                if not device_id:
                    continue
                due = self._due.get(device_id)
                if due is None:
                    # First sight: the CLI's own attempt was the first failure.
                    self._attempts[device_id] = 1
                    due = moment + redial.backoff_s(0)
                    self._due[device_id] = due
                if not force and due > moment:
                    continue
                _dropped, silent = flush_device(self.server, device_id, now=now)
                if silent:
                    attempt = self._attempts.get(device_id, 0)
                    self._attempts[device_id] = attempt + 1
                    self._due[device_id] = time.time() + redial.backoff_s(attempt)
                else:
                    self._attempts.pop(device_id, None)
                    self._due.pop(device_id, None)

    def _sleep_s(self) -> float:
        from local_operator.network import wire

        # Discovery of a file another process (the CLI) wrote is a poll, at the
        # retry clock's own ceiling: a link-up signals at once, so the poll only
        # matters for a link that stays up while the peer stays silent.
        horizon = wire.RECONNECT_MAX_S
        if self._due:
            horizon = min(horizon, max(0.0, min(self._due.values()) - time.time()))
        return horizon

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.pass_once()
            except Exception:  # noqa: BLE001 — a bad pass must not end the worker
                logger.warning("mesh send queue: flush pass failed", exc_info=True)
            self._wake.wait(self._sleep_s())
            self._wake.clear()


_FLUSHERS: dict[int, _Flusher] = {}
_FLUSHERS_LOCK = threading.Lock()

#: How long ``stop`` waits for the worker; an attempt mid-dial cannot be
#: interrupted, and the thread is a daemon, so this is promptness, not a leak.
STOP_JOIN_S = 5.0


def _start(server: RelayServer) -> _Flusher | None:
    with _FLUSHERS_LOCK:
        stop = getattr(server, "_stop", None)
        if stop is not None and stop.is_set():
            return None
        existing = _FLUSHERS.get(id(server))
        if existing is not None and existing.is_alive():
            return existing
        flusher = _Flusher(server)
        _FLUSHERS[id(server)] = flusher
    # The marker AFTER the worker exists: a CLI that reads it may queue, and
    # the queue must have a reader by then.
    flusher.start()
    write_flusher_marker(server.root, str(server.instance_id))
    return flusher


def _stop(server: RelayServer) -> None:
    with _FLUSHERS_LOCK:
        flusher = _FLUSHERS.pop(id(server), None)
    if flusher is None:
        return
    flusher.stop()
    flusher.join(timeout=STOP_JOIN_S)


def _link_up(server: RelayServer, link: PeerLink) -> None:
    flusher = _FLUSHERS.get(id(server))
    if flusher is not None:
        flusher.link_up(str(link.device_id))


def flush_once(server: RelayServer, *, now: float | None = None) -> None:
    """Run one forced pass now (tests and diagnostics), serialised with the worker."""
    flusher = _FLUSHERS.get(id(server))
    if flusher is None:
        flusher = _Flusher(server)  # not started: only its pass is used
    flusher.pass_once(force=True, now=now)


def install(server: RelayServer) -> None:
    """Register the flusher's start/stop/link-up hooks. This slice serves no ops."""
    server.register_ops(
        {},
        on_start={"mesh-send-queue": lambda: _start(server)},
        on_stop={"mesh-send-queue": lambda: _stop(server)},
        on_link_up={"mesh-send-queue": lambda link: _link_up(server, link)},
    )
