"""The durable mesh send queue: mailbox messages for a member that is not answering.

WHY THIS EXISTS (2026-12-07). ``send(peer=…, session=<exact id>)`` to a session on
an overloaded Mac failed with "<peer> is unreachable (asked, and it did not
answer) …" and the message was simply LOST: the pilot act is one attempt, and a
member that is alive but too busy to answer one catalogue read in time got
nothing at all. A local ``send`` to a session that is not running spools the
message to its inbox; the mesh had no equivalent. This module is that
equivalent, sender-side.

WHAT IT IS. One file per message under ``<config>/network/mailqueue/<device_id>/
peer-<32 hex>.json`` (0600), and one flusher thread per relay that REPLAYS the
very same view-free mailbox dial the CLI makes (``cli.deliver_queued`` →
``_pilot_mailbox_direct``) with the STORED message id and sender. The receiver
already dedupes a known ``message_id`` (``Session.receive_peer_message`` answers
``duplicate``), so a frame that landed while its ack was lost is delivered
exactly once however often it is replayed.

WHAT IT IS NOT. No new wire op, no owner-side change and no capability table
change: delivery is still ``net_stream`` (view) plus ``peer_message`` (prompt),
checked by the owner's authoriser exactly as a live send is. The sender-side
check here (:func:`send_authority`) is a stricter PRE-filter on top, run at
enqueue AND before every flush attempt, so a member removed or narrowed while a
message waits is sent nothing. The owner's own check stays authoritative: when
it says no, the message is dropped and the sender told (:func:`classify_refusal`).

WHEN IT QUEUES. Only on silence — a peer that did not answer, a dial that timed
out, an ack that did not come back. A peer that ANSWERED with a refusal is never
queued: retrying a "no" is not delivery, it is nagging. ONE function decides
which is which for the CLI (``cli._queue_worthy``) and the flusher
(:func:`_attempt`): :func:`classify_refusal`.

FILE CONFINEMENT (PR #4956 review S2). Every read, write and unlink here goes
through a directory fd opened ``O_NOFOLLOW`` from ``<config>/network``: the
``mailqueue`` directory and each ``<device>`` directory must be real directories
(a symlink is refused, never followed or chmod-ed through), and the only entries
this module ever touches are regular files named ``peer-<32 hex>.json`` (plus the
flusher marker). Anything else in those directories is skipped and never deleted,
so no queue state — however it was edited — can reach ``sessions/`` or a file
outside the queue.

CHEAP ENUMERATION (review m3). A record is two lines: a small header
(``queued_at`` and a dedupe key, read with a bounded read) and the full record.
Counting, ordering, dedupe and the flusher's device scan read names and headers
only; a record's body is read when THAT record is attempted, so the relay's
working set does not grow with peers × queued records.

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
import os
import re
import secrets
import stat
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

#: Why nothing is queued where :func:`queue_supported` is false, for the person
#: whose message was not held.
QUEUE_UNSUPPORTED = (
    "holding a message for a device that is offline is not supported on this platform yet; "
    "send it again when the device is back"
)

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


# ---------------------------------------------------------------------------
# Silence or an answer: ONE classifier for the CLI and the flusher
# ---------------------------------------------------------------------------

#: The PEER did not answer: a link with no reply, a dial or wait that timed out,
#: an ack that never came back. ``session.peer_unreachable`` is the projection's
#: spelling of the relay hop's ``peer_unreachable`` (``projection`` engage).
SILENT_CODES = frozenset({"peer_unreachable", "session_unreachable", "session.peer_unreachable"})

#: THIS device's relay did not answer (or is not running). Never a reason to
#: QUEUE (nothing would deliver it), but a queued message keeps waiting through
#: it: the flusher lives in that relay, so a slow hop there is a retry, not an
#: answer from the owner.
LOCAL_CODES = frozenset({"relay_unavailable", "session.relay_unavailable"})

#: THIS device's relay handed the message on and the owner relay never answered
#: (``cli._deliver_mailbox`` from the relay's own ``mesh_no_reply`` marker, which
#: it strips from every peer push). The owner MAY already hold it (review W2-M1).
CODE_PEER_NO_REPLY = "peer_no_reply"

#: Neither silence nor an answer: the message may have landed. Never queued by
#: the CLI (a live send is told "not confirmed", as before), but a QUEUED copy is
#: kept and replayed under its stored id, which the owner's duplicate gate makes
#: one row however often it lands.
AMBIGUOUS_CODES = frozenset({CODE_PEER_NO_REPLY})


def handed_over_cause(device: str) -> str:
    """The unconfirmed record's cause once the frame was handed to ``device``.

    THIS device's own words (review S4), never the attempt's refusal sentence:
    after a handover that sentence can carry connection text from the far side.
    """
    return f"it was handed to {device}, which did not confirm it before the attempt ended"


def classify_refusal(code: str) -> str:
    """``"silent"``, ``"local"``, ``"ambiguous"`` or ``"answered"`` for one code.

    WHY ONE FUNCTION (PR #4956 review B1 + S1): the CLI and the flusher used to
    decide separately, and both got it wrong in opposite directions — the
    flusher dropped a message whose peer had merely not replied (the relay's
    no-reply arrived as ``session.peer_refused``), and the CLI queued an owner's
    ``not_authorised`` as "isn't answering". Every code that is not silence or
    this device's own relay is the OWNER'S ANSWER: never queued, and a queued
    copy that meets one is dropped with the sender told why.

    ``"ambiguous"`` comes ONLY from a positive marker this device's relay sets
    (:data:`AMBIGUOUS_CODES`), never from prose or an exception type: an owner
    runtime's own uncoded error push arrives in the same shape and must stay an
    answer. An unknown code is an answer too — failing safe means not retrying.
    """
    if code in SILENT_CODES:
        return "silent"
    if code in LOCAL_CODES:
        return "local"
    if code in AMBIGUOUS_CODES:
        return "ambiguous"
    return "answered"


def _bounds() -> tuple[int, int, float]:
    """The three bounds, read from their owners (imported lazily: heavy modules)."""
    from local_operator.mobile.peer_send import PEER_MESSAGE_MAX_BYTES
    from local_operator.network.projection import ROW_TTL_S
    from local_operator.session.runtime.inbox import MAX_INBOX_ROWS

    return PEER_MESSAGE_MAX_BYTES, MAX_INBOX_ROWS, ROW_TTL_S


# ---------------------------------------------------------------------------
# Layout and confinement
# ---------------------------------------------------------------------------

#: The ONLY entries a device directory may hold that this module reads, rewrites
#: or deletes: the message id's own shape (``peer_send.PEER_MESSAGE_ID_PATTERN``)
#: plus ``.json``. Everything else is skipped and left alone.
_RECORD_NAME = re.compile(r"^peer-[0-9a-f]{32}\.json$")

#: ``_write_file``'s stage for a record. Every record write in a device directory
#: runs under its :class:`_DeviceLock`, so a stage seen while HOLDING the lock is
#: a crash's leftover, never a live write (review W2-n1).
_STAGE_NAME = re.compile(r"^\.peer-[0-9a-f]{32}\.json\.[0-9a-f]{16}\.tmp$")

#: The header line's read bound: it holds ``v``, ``queued_at`` and a 64-hex
#: dedupe key (~130 bytes as written), so 512 bytes is ample and still constant.
_HEADER_MAX_BYTES = 512

#: A marker file is one small JSON object (an instance id and a time).
_MARKER_MAX_BYTES = 4096

_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)  # a FIFO named like a record must not block a read
    | getattr(os, "O_CLOEXEC", 0)
)


def _record_max_bytes() -> int:
    """The body read bound: the text cap at JSON's worst escaping, plus an envelope.

    ``json.dumps`` writes a control character as ``\\u00XX`` (6 bytes), so a
    text inside the receiver's cap serialises to at most 6× its size; the
    envelope (ids, sender, digests) is a few hundred bytes, given 64 KiB.
    """
    return 6 * _bounds()[0] + 64 * 1024


def queue_dir(root: Path | None = None) -> Path:
    """``<config>/network/mailqueue`` — the path only (no filesystem access)."""
    return network_root(root) / QUEUE_DIRNAME


def _device_dirname(device_id: str) -> str:
    """The device directory's name: one safe component, never a dot-file."""
    name = store.safe_component(device_id)
    if name.startswith("."):
        raise MeshRefusal("unsafe_storage_id", "a device directory may not be a dot-file")
    return name


def peer_queue_dir(device_id: str, root: Path | None = None) -> Path:
    """``<config>/network/mailqueue/<device>`` — the path only (no filesystem access)."""
    return queue_dir(root) / _device_dirname(device_id)


def queue_supported() -> bool:
    """Whether this platform can hold messages for an offline device (not Windows).

    Every access here is confined by an open DIRECTORY descriptor (``dir_fd``), which
    Windows does not offer: opening a directory there raises ``PermissionError``,
    and that escaped from the look-up every ``lop send --peer`` makes first. A path-based
    version would drop the symlink confinement (review S2), so the queue says it is
    unsupported instead. A send to a device that answers is not affected.
    """
    return os.open in os.supports_dir_fd


def _open_subdir(parent_fd: int, name: str, *, create: bool) -> int:
    """A REAL directory ``name`` under ``parent_fd``, opened without following a link.

    ``O_NOFOLLOW`` refuses a symlink at the open itself (``ELOOP``/``ENOTDIR``),
    and the mode is set on the fd (``fchmod``), so nothing here can chmod, list or
    write through a link to another tree (review S2: C1, C2, C5).
    """
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
    fd = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise NotADirectoryError(name)
        if create:
            os.fchmod(fd, 0o700)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_queue(root: Path | None, *, create: bool) -> int | None:
    """The ``mailqueue`` directory fd, or ``None`` when a reader finds none.

    A writer (``create``) raises :class:`MeshRefusal` when the directory cannot
    be made safely (a symlink in its place); a reader treats every failure as
    "nothing queued" and logs the unsafe case.
    """
    if not queue_supported():
        if create:
            raise MeshRefusal("queue_unsupported", QUEUE_UNSUPPORTED)
        return None
    if create:
        ensure_network_root(root)
    try:
        parent = os.open(network_root(root), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except FileNotFoundError:
        return None
    try:
        return _open_subdir(parent, QUEUE_DIRNAME, create=create)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if create:
            raise MeshRefusal(
                "queue_unsafe",
                f"the send queue directory {queue_dir(root)} is not a plain directory "
                f"({exc.strerror or exc}), so nothing was written there",
            ) from exc
        logger.warning("mesh send queue: %s is not a plain directory; ignored", queue_dir(root))
        return None
    finally:
        os.close(parent)


def _open_device(qfd: int, device_id: str, *, create: bool) -> int | None:
    """One device directory fd under the queue fd (``None``: absent or unsafe)."""
    name = _device_dirname(device_id)
    try:
        return _open_subdir(qfd, name, create=create)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if create:
            raise MeshRefusal(
                "queue_unsafe",
                f"the send queue directory for {device_id} is not a plain directory "
                f"({exc.strerror or exc}), so nothing was written there",
            ) from exc
        logger.warning("mesh send queue: the directory for %s is not plain; ignored", device_id)
        return None


def _read_regular(dir_fd: int, name: str, limit: int) -> bytes | None:
    """At most ``limit + 1`` bytes of a REGULAR file, or ``None`` (absent, link, not a file)."""
    try:
        fd = os.open(name, _READ_FLAGS, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks: list[bytes] = []
        size = 0
        while size <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)


def _write_file(dir_fd: int, name: str, data: bytes) -> None:
    """Stage ``data`` 0600 beside ``name`` and rename it into place, all via ``dir_fd``.

    The stage is ``O_EXCL|O_NOFOLLOW`` under a random dot-name, so it can neither
    follow a planted link nor collide with a concurrent writer; the rename
    replaces a directory ENTRY (a link planted at ``name`` is replaced, never
    followed). File and directory are fsynced: the receipt promises durability.
    """
    stage = f".{name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(
        stage,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
        dir_fd=dir_fd,
    )
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(stage, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(stage, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    os.fsync(dir_fd)


def _unlink_record(dir_fd: int, name: str) -> bool:
    """Remove ONE regular ``peer-<32 hex>.json`` entry of ``dir_fd``; anything else stays.

    The directory is the fd the record was READ through, so a directory swapped
    at its path meanwhile cannot redirect this (review S2: C6). A link or a
    directory with a record's name is skipped, never deleted (C3, C4); a regular
    file swapped for either after the check fails the unlink or removes only the
    link itself — never its target.
    """
    if not _RECORD_NAME.match(name):
        return False
    try:
        if not stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
            return False
        os.unlink(name, dir_fd=dir_fd)
    except OSError:
        return False
    return True


def _sweep_stages(dir_fd: int) -> int:
    """Remove stale record stages from ``dir_fd``; CALLER HOLDS its :class:`_DeviceLock`.

    WHY (review W2-n1): a crash between ``_write_file``'s stage and its rename
    left a ``.peer-<hex>.json.<hex>.tmp`` nothing ever swept. Every record write
    here runs under the device lock, so with the lock held a stage is a leftover,
    not a write in flight. Confined like :func:`_unlink_record`: only regular
    files with exactly the stage's name, through the directory fd.
    """
    swept = 0
    try:
        names = os.listdir(dir_fd)
    except OSError:
        return 0
    for name in names:
        if not _STAGE_NAME.match(name):
            continue
        try:
            if not stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
                continue
            os.unlink(name, dir_fd=dir_fd)
        except OSError:
            continue
        swept += 1
    return swept


#: How much of a cause an UNCONFIRMED record keeps for its expiry notice.
_CAUSE_MAX_CHARS = 200


def _mark_unconfirmed(dir_fd: int, name: str, entry: dict[str, Any], cause: str) -> bool:
    """Record on the stored copy that an attempt may have delivered it.

    WHY (review W2-M1): after an ambiguous attempt the owner may hold the
    message, and the expiry notice says so (UNCONFIRMED, with the last cause).
    INFORMATIONAL ONLY (review W3-M1): it is written after the attempt and may
    fail, so no notice ever treats its ABSENCE as proof of non-delivery
    (:func:`notice_text`); a failure here is logged, never raised. The fact has to survive a
    relay restart, so it is written into the record itself — OUTSIDE
    ``_BOUND_FIELDS``, because it changes nothing about who sent what where (a
    hand-edit could only change the notice's wording). Under the device lock, and
    only while the record is still there: a record the CLI or the flusher dropped
    meanwhile is not brought back.
    """
    with _DeviceLock(dir_fd):
        _sweep_stages(dir_fd)
        try:
            if not stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
                return False
        except OSError:
            return False
        marked = dict(entry)
        stored = entry.get("unconfirmed")
        previous: dict[str, Any] = stored if isinstance(stored, dict) else {}
        try:
            attempts = max(0, int(previous.get("attempts") or 0))
        except (TypeError, ValueError):
            attempts = 0
        marked["unconfirmed"] = {
            "attempts": attempts + 1,
            "last_cause": str(cause)[:_CAUSE_MAX_CHARS],
            "at": time.time(),
        }
        try:
            _write_file(dir_fd, name, _encode(marked))
        except OSError:
            logger.warning("mesh send queue: could not mark %s unconfirmed", name, exc_info=True)
            return False
    return True


class _DeviceLock:
    """An exclusive ``flock`` on one device directory's own fd, across processes.

    WHY (review S5): the per-peer bound is a count-then-write, and the CLI (one
    process per send) and the flusher (in the relay) both write here; without a
    lock two concurrent sends could both pass the count. The DIRECTORY fd is the
    lock object, so no lock file is created that a scan would have to skip.
    """

    def __init__(self, dir_fd: int) -> None:
        self.dir_fd = dir_fd

    def __enter__(self) -> _DeviceLock:
        import fcntl

        fcntl.flock(self.dir_fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *_exc: object) -> None:
        import fcntl

        fcntl.flock(self.dir_fd, fcntl.LOCK_UN)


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
#:
#: WHAT THE DIGEST IS AND IS NOT (review S5): it detects ACCIDENTAL corruption —
#: a torn or hand-edited record, a record copied into another device's
#: directory. It is NOT authentication: any process running as this user can
#: rewrite a record and recompute it. The real attribution is the owner's: it
#: stamps the sending device from the authenticated link, so a rewritten record
#: can only ever speak as THIS device, which that same user already controls.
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


def _dedupe_key(session_id: str, text_sha256: str, sender_session: str) -> str:
    """What makes two sends "the same message": target session, words, sender session."""
    return hashlib.sha256(
        json.dumps([session_id, text_sha256, sender_session]).encode("utf-8")
    ).hexdigest()


def _entry_dedupe_key(entry: dict[str, Any]) -> str:
    return _dedupe_key(
        str(entry.get("session_id") or ""),
        str(entry.get("text_sha256") or ""),
        str((entry.get("sender") or {}).get("session_id") or ""),
    )


@dataclass(frozen=True)
class _Slot:
    """One record as the cheap scan sees it: its name and its header line."""

    name: str
    queued_at: float
    dedupe: str


def verify_entry(path: Path, entry: dict[str, Any], header: _Slot | None = None) -> str:
    """``""`` when a stored record may be replayed as written, else why not.

    WHY: a replay must deliver exactly what was queued — the same words, from the
    same sender session, to the same session on the same device, as a mailbox
    row (never a steer: :func:`cli.deliver_queued` hard-codes ``now=False``). So
    the record is checked against its own location (``<device_id>/<message_id>``),
    against its header line (``header``) and against the digest written with it;
    an edited, swapped or torn record is dropped unsent rather than delivered
    under a name it was not queued with. ``path`` is only read for its NAMES.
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
    if header is not None and (
        header.queued_at != entry.get("queued_at") or header.dedupe != _entry_dedupe_key(entry)
    ):
        return "its header does not match its record"
    return ""


def expires_at(entry: dict[str, Any]) -> float:
    return float(entry.get("queued_at") or 0.0) + _bounds()[2]


def _encode(entry: dict[str, Any]) -> bytes:
    """Two lines: the bounded header the scan reads, then the record itself."""
    head = {"v": 1, "queued_at": entry["queued_at"], "dedupe": _entry_dedupe_key(entry)}
    return (
        json.dumps(head).encode("utf-8")
        + b"\n"
        + json.dumps(entry, ensure_ascii=False).encode("utf-8")
        + b"\n"
    )


def _read_slot(dir_fd: int, name: str) -> _Slot | str:
    """A record's header (``_Slot``), or ``"torn"`` (drop it) or ``"skip"`` (not ours)."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError:
        return "skip"
    if not stat.S_ISREG(st.st_mode):
        return "skip"  # a link, a directory, a FIFO wearing a record's name
    raw = _read_regular(dir_fd, name, _HEADER_MAX_BYTES)
    if raw is None:
        return "skip"
    line = raw.split(b"\n", 1)[0]
    try:
        head = json.loads(line.decode("utf-8"))
        queued_at = float(head["queued_at"])
        dedupe = str(head["dedupe"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return "torn"
    if (
        not isinstance(head, dict)
        or head.get("v") != 1
        or not re.fullmatch(r"[0-9a-f]{64}", dedupe)
    ):
        return "torn"
    return _Slot(name, queued_at, dedupe)


def _read_entry(dir_fd: int, name: str) -> dict[str, Any] | None:
    """ONE record's body (bounded), or ``None`` when it is torn, oversized or not ours."""
    limit = _record_max_bytes() + _HEADER_MAX_BYTES
    raw = _read_regular(dir_fd, name, limit)
    if raw is None or len(raw) > limit:
        return None
    parts = raw.split(b"\n", 2)
    if len(parts) < 2:
        return None
    try:
        entry = json.loads(parts[1].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return entry if isinstance(entry, dict) else None


def _slots(dir_fd: int) -> list[_Slot]:
    """The device directory's records, oldest first, from names and headers only.

    A TORN record of ours (a regular ``peer-<hex>.json`` whose header does not
    parse) is deleted — it carries no decision, and a queue a torn file could
    block forever is a queue that never drains (``store.queued_frames``'s rule).
    Nothing else is ever deleted (review S2).
    """
    found: list[_Slot] = []
    try:
        names = sorted(os.listdir(dir_fd))
    except OSError:
        return found
    for name in names:
        if not _RECORD_NAME.match(name):
            continue
        slot = _read_slot(dir_fd, name)
        if slot == "torn":
            _unlink_record(dir_fd, name)
        elif isinstance(slot, _Slot):
            found.append(slot)
    found.sort(key=lambda item: (item.queued_at, item.name))
    return found


def _device_names(qfd: int) -> list[str]:
    """Device directories that hold at least one record: names and ``lstat`` only."""
    devices: list[str] = []
    try:
        names = sorted(os.listdir(qfd))
    except OSError:
        return devices
    for name in names:
        try:
            if _device_dirname(name) != name:
                continue
            if not stat.S_ISDIR(os.stat(name, dir_fd=qfd, follow_symlinks=False).st_mode):
                continue  # a link is never followed into, a file is not a queue
        except (MeshRefusal, OSError):
            continue
        dfd = _open_device(qfd, name, create=False)
        if dfd is None:
            continue
        try:
            if any(_RECORD_NAME.match(entry) for entry in os.listdir(dfd)):
                devices.append(name)
        except OSError:
            continue
        finally:
            os.close(dfd)
    return devices


def pending(
    root: Path | None = None, device_id: str | None = None
) -> list[tuple[Path, dict[str, Any]]]:
    """Every queued record WITH its body, oldest first — diagnostics and tests only.

    The flusher never calls this (it reads one body per attempt, review m3).
    Torn records are dropped as :func:`_slots` drops them; a record whose body
    cannot be read is left out, never deleted here.
    """
    qfd = _open_queue(root, create=False)
    if qfd is None:
        return []
    found: list[tuple[Path, dict[str, Any]]] = []
    try:
        devices = [device_id] if device_id is not None else _device_names(qfd)
        for device in devices:
            try:
                dfd = _open_device(qfd, device, create=False)
            except MeshRefusal:
                continue
            if dfd is None:
                continue
            try:
                for slot in _slots(dfd):
                    entry = _read_entry(dfd, slot.name)
                    if entry is not None:
                        found.append((peer_queue_dir(device, root) / slot.name, entry))
            finally:
                os.close(dfd)
    finally:
        os.close(qfd)
    return found


def _find_identical_in(
    dir_fd: int, *, session_id: str, text: str, sender: dict[str, Any], now: float
) -> tuple[_Slot, dict[str, Any]] | None:
    """The live (unexpired) record for the same send, reading at most ONE body."""
    text_sha = _text_digest(text)
    sender_sid = str((sender or {}).get("session_id") or "")
    key = _dedupe_key(session_id, text_sha, sender_sid)
    ttl = _bounds()[2]
    for slot in _slots(dir_fd):
        # N1: a record past its expiry is the flusher's to drop and report; a
        # retry must not borrow its id (it would be told "already waiting").
        if slot.dedupe != key or now >= slot.queued_at + ttl:
            continue
        entry = _read_entry(dir_fd, slot.name)
        if (
            entry is not None
            and entry.get("session_id") == session_id
            and entry.get("text_sha256") == text_sha
            and str((entry.get("sender") or {}).get("session_id") or "") == sender_sid
        ):
            return slot, entry
    return None


def find_identical(
    root: Path | None,
    *,
    device_id: str,
    session_id: str,
    text: str,
    sender: dict[str, Any],
    now: float | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    """A pending, unexpired record for the same sender, target and words, if one waits.

    WHY: an agent told "not delivered" retries. The CLI reuses this record's
    message id for the retry, so a retry that lands now makes the later flush a
    ``duplicate``, and a retry that is queued again returns this id instead of a
    second message. Headers only, plus the one matching body (review m3).
    """
    moment = time.time() if now is None else now
    qfd = _open_queue(root, create=False)
    if qfd is None:
        return None
    try:
        dfd = _open_device(qfd, device_id, create=False)
        if dfd is None:
            return None
        try:
            found = _find_identical_in(
                dfd, session_id=session_id, text=text, sender=sender, now=moment
            )
        finally:
            os.close(dfd)
    finally:
        os.close(qfd)
    if found is None:
        return None
    return peer_queue_dir(device_id, root) / found[0].name, found[1]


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
    pending sends return the existing record (``already_queued=True``). The
    identical-check, the count and the write run under the device lock.
    """
    from local_operator.mobile.peer_send import valid_peer_message_id

    if not valid_peer_message_id(message_id):
        raise MeshRefusal("queue_bad_id", "a queued message needs a peer-<32 hex> message id")
    max_bytes, max_rows, _ttl = _bounds()
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise MeshRefusal(
            "queue_message_too_large",
            f"the message is {size} bytes; the queue holds at most {max_bytes} bytes "
            "(PEER_MESSAGE_MAX_BYTES, the receiver's own cap)",
        )
    moment = time.time() if now is None else float(now)
    entry: dict[str, Any] = {
        "message_id": message_id,
        "session_id": session_id,
        "device_id": target.device_id,
        "device_name": target.device_name,
        "network_id": target.network_id,
        "text": text,
        "text_sha256": _text_digest(text),
        "wake": bool(wake),
        "sender": {k: v for k, v in dict(sender or {}).items() if k in _SENDER_FIELDS},
        "queued_at": moment,
    }
    entry["binding"] = _binding(entry)
    qfd = _open_queue(root, create=True)
    if qfd is None:  # pragma: no cover — create=True either opens or raises
        raise MeshRefusal("queue_unsafe", "the send queue directory could not be opened")
    try:
        dfd = _open_device(qfd, target.device_id, create=True)
        if dfd is None:  # pragma: no cover — as above
            raise MeshRefusal("queue_unsafe", "the device's queue directory could not be opened")
        try:
            with _DeviceLock(dfd):
                _sweep_stages(dfd)
                existing = _find_identical_in(
                    dfd, session_id=session_id, text=text, sender=sender, now=time.time()
                )
                if existing is not None:
                    return existing[1], True
                if len(_slots(dfd)) >= max_rows:
                    raise MeshRefusal(
                        "queue_full",
                        f"{max_rows} messages are already waiting for {target.device_name} "
                        "(MAX_INBOX_ROWS, the receiver's own spool cap)",
                    )
                _write_file(dfd, f"{message_id}.json", _encode(entry))
        finally:
            os.close(dfd)
    finally:
        os.close(qfd)
    return entry, False


def mark_unconfirmed(root: Path | None, device_id: str, message_id: str, cause: str) -> bool:
    """Mark one queued id unconfirmed (the CLI's own attempt may have landed it).

    The ``--queue`` path's twin of the flusher's mark: a live attempt that handed
    the frame over and then went unanswered queues a copy the owner may already
    hold. Never raises — the message is queued either way, and a mark that could
    not be written only costs the expiry notice its "may already have it".
    """
    try:
        qfd = _open_queue(root, create=False)
        if qfd is None:
            return False
        try:
            dfd = _open_device(qfd, device_id, create=False)
            if dfd is None:
                return False
            try:
                name = f"{message_id}.json"
                entry = _read_entry(dfd, name)
                return entry is not None and _mark_unconfirmed(dfd, name, entry, cause)
            finally:
                os.close(dfd)
        finally:
            os.close(qfd)
    except (MeshRefusal, OSError):
        logger.warning("mesh send queue: could not mark %s unconfirmed", message_id, exc_info=True)
        return False


def drop_message(root: Path | None, device_id: str, message_id: str) -> None:
    """Drop one queued id (a CLI retry that reused it was just delivered)."""
    try:
        qfd = _open_queue(root, create=False)
    except MeshRefusal:
        return
    if qfd is None:
        return
    try:
        try:
            dfd = _open_device(qfd, device_id, create=False)
        except MeshRefusal:
            return
        if dfd is None:
            return
        try:
            # Under the lock, so it cannot interleave with ``_mark_unconfirmed``'s
            # check-then-rewrite and leave the dropped record resurrected.
            with _DeviceLock(dfd):
                _unlink_record(dfd, f"{message_id}.json")
        finally:
            os.close(dfd)
    finally:
        os.close(qfd)


def write_flusher_marker(root: Path | None, instance_id: str) -> None:
    """Name the relay instance whose flusher reads this queue (via the queue fd)."""
    qfd = _open_queue(root, create=True)
    if qfd is None:  # pragma: no cover — create=True either opens or raises
        raise MeshRefusal("queue_unsafe", "the send queue directory could not be opened")
    try:
        payload = {"instance_id": instance_id, "at": time.time()}
        _write_file(qfd, FLUSHER_MARKER, json.dumps(payload).encode("utf-8"))
    finally:
        os.close(qfd)


def flusher_live(root: Path | None) -> bool:
    """Whether THIS device's live relay runs a flusher (the version-skew guard)."""
    qfd = _open_queue(root, create=False)
    if qfd is None:
        return False
    try:
        raw = _read_regular(qfd, FLUSHER_MARKER, _MARKER_MAX_BYTES)
    finally:
        os.close(qfd)
    try:
        marker = json.loads((raw or b"").decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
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


def _unconfirmed(entry: dict[str, Any]) -> dict[str, Any] | None:
    """The stored "an attempt may have delivered it" fact, if any (``_mark_unconfirmed``)."""
    mark = entry.get("unconfirmed")
    if not isinstance(mark, dict):
        return None
    try:
        attempts = int(mark.get("attempts") or 0)
    except (TypeError, ValueError):
        return None
    return mark if attempts >= 1 else None


def _peek_advice(device: object, session_id: object) -> str:
    return (
        f"Check `lop network sessions --peer {device} --peek {session_id}` "
        "before sending it again."
    )


def notice_text(entry: dict[str, Any], why: str, *, refused: bool = False) -> str:
    """The sender's notice for a queued message the queue has stopped trying.

    NO TERMINAL NOTICE CLAIMS NON-DELIVERY (PR #4956 review W3-M1/W3-M2). The
    "unconfirmed" mark is best effort and written AFTER an attempt: a failed
    write, a crash between the handover and the mark, or an identical ``--queue``
    retry that reused this id and went unanswered all leave a record the owner
    may hold with no mark on it. Absence of a mark is therefore not evidence the
    message never arrived, so every notice says "no confirmed delivery" and asks
    the agent to LOOK before resending — never "NOT delivered … send it again",
    which is how one message becomes two. A mark, when present, still earns the
    stronger UNCONFIRMED wording (an attempt is KNOWN to have been handed over).

    ``refused`` is the owner's own answer at flush time: the notice states the
    refusal (``why`` already attributes it and quotes only the peer's words) and
    that this device has no confirmation about EARLIER attempts — the owner's
    duplicate gate does not run before every refusal, so a copy from an earlier
    attempt may exist there all the same.
    """
    # Model-facing English, like the mobility arrival note: it is read by the
    # sending AGENT on its next turn, and names the id it was given.
    session_id = entry.get("session_id")
    device = entry.get("device_name") or entry.get("device_id")
    message_id = entry.get("message_id")
    mark = _unconfirmed(entry)
    if refused:
        earlier = ""
        if mark is not None:
            from local_operator.ansi import sanitize_prompt_line

            cause = sanitize_prompt_line(str(mark.get("last_cause") or ""), limit=_CAUSE_MAX_CHARS)
            earlier = f" (an earlier attempt is UNCONFIRMED; last cause: {cause})"
        return (
            f"[mesh send queue] your message to {session_id} on {device} (id {message_id}) "
            f"was refused and the queue has stopped trying: {why}. This device has no "
            f"confirmation about earlier attempts, so {device} may already have it"
            f"{earlier}. {_peek_advice(device, session_id)}"
        )
    if mark is not None:
        # UNCONFIRMED IS NOT "NOT DELIVERED" (review W2-M1): at least one attempt
        # was handed over and never answered, so the owner may hold it. Telling
        # the agent to send it again is how one message becomes two; it is told
        # to look first. ``last_cause`` is this device's own sentence (S4).
        from local_operator.ansi import sanitize_prompt_line

        cause = sanitize_prompt_line(str(mark.get("last_cause") or ""), limit=_CAUSE_MAX_CHARS)
        return (
            f"[mesh send queue] your message to {session_id} on {device} "
            f"(id {message_id}) is UNCONFIRMED and the queue has stopped "
            f"trying: {why}. {device} may already have it (last cause: {cause}). "
            f"{_peek_advice(device, session_id)}"
        )
    return (
        f"[mesh send queue] your message to {session_id} on {device} (id {message_id}) "
        f"has no confirmed delivery and the queue has stopped trying: {why}. This device "
        f"has no confirmation about earlier attempts, so {device} may already have it. "
        f"{_peek_advice(device, session_id)}"
    )


#: How much of a PEER-WRITTEN refusal sentence a sender notice quotes (review S4):
#: enough for the owner's reason, short enough that a peer cannot fill the
#: sender's transcript, and quoted so it cannot pass for this device's words.
PEER_REASON_MAX_CHARS = 200


def peer_said(device: str, sentence: str) -> str:
    """``<device> said: "…"`` — a peer's own words, sanitised, bounded and attributed."""
    from local_operator.ansi import sanitize_prompt_line

    quoted = sanitize_prompt_line(str(sentence or ""), limit=PEER_REASON_MAX_CHARS)
    return f'{device} said: "{quoted}"'


def _role_words() -> dict[str, tuple[str, ...]]:
    """The installed-team role vocabulary (``local_operator.cli._role_words``'s read)."""
    from local_operator.paths import config_dir
    from local_operator.teams import TeamRegistry, role_word_set

    return role_word_set(TeamRegistry(config_dir()))


def notify_sender(entry: dict[str, Any], why: str, *, refused: bool = False) -> str:
    """Tell the sending session, quietly; returns the outcome word (never raises).

    The local ``send`` path, so a live sender gets a mailbox row and a cold one a
    spooled quiet note. With no sender session there is nobody to tell: logged.
    ``refused`` selects :func:`notice_text`'s owner-refusal wording.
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

        # The live role vocabulary, like every other resolver caller (``cli._role_words``):
        # an exact id cannot hit a role word, but the guard is pinned at every call
        # site so a later edit cannot quietly open the wrong-recipient path (W2-M2).
        record, _candidates, _error = resolve_peer_target(
            session=sender_sid, include_wedged=True, role_words=_role_words()
        )
        if record is None and resolve_cold_session(sender_sid) is None:
            logger.warning("mesh send queue: sender %s is gone; %s", sender_sid, why)
            return "no_sender"
        outcome = asyncio.run(
            deliver_peer_message_outcome(
                record,
                session_id=sender_sid,
                text=notice_text(entry, why, refused=refused),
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

    ``delivered`` (drop), ``silent`` (keep, back off), ``ambiguous`` (keep, mark
    it unconfirmed, back off: the owner may hold it) or ``refused`` (drop and
    tell the sender why). Silence or an answer is :func:`classify_refusal`'s
    call, the same one the CLI makes before queueing: a peer that did not reply
    on a live link stays queued (review B1); an owner that said no is final
    (review S1) and its words reach the sender quoted and bounded (S4).
    """
    import asyncio

    from local_operator.network import cli

    device_id = str(entry.get("device_id") or "")
    device = str(entry.get("device_name") or device_id)
    # BEFORE OR AFTER THE SEND. A timeout during engage/locate/connect and one
    # waiting for the owner's admission reply raise the same code, but only the
    # second can leave a row on the owner. ``deliver_queued`` says when the frame
    # was handed over; from then on any outcome that is not an answer is
    # AMBIGUOUS (kept, same id, marked unconfirmed), never plain silence — so it
    # is replayed under its stored id (the owner's duplicate gate makes it one
    # row) and an expiry names the handover as its last cause.
    handed: list[bool] = []
    try:
        result = asyncio.run(
            asyncio.wait_for(
                cli.deliver_queued(
                    entry, Path(server.root), on_handover=lambda: handed.append(True)
                ),
                timeout=cli.PILOT_ACT_TIMEOUT_S,
            )
        )
    except TimeoutError:
        if handed:
            return "ambiguous", handed_over_cause(device)
        return "silent", "the delivery attempt timed out"
    except MeshRefusal as refusal:
        kind = classify_refusal(refusal.code)
        if kind == "ambiguous":
            # Replayed later under the SAME stored id (``deliver_queued``): the
            # owner's duplicate gate makes a landed copy one row. The cause is
            # this device's own words, not the relay's prose as the peer's (S4).
            return "ambiguous", (f"this device's relay handed it to {device} and got no reply")
        if kind != "answered":
            if handed:
                return "ambiguous", handed_over_cause(device)
            return "silent", refusal.sentence
        # Quote ONLY the peer's own words when the refusal carries them (review
        # n1): ``refusal.sentence`` is this device's "<peer> refused the message:
        # …" framing, which inside the quote read as the peer's speech.
        words = getattr(refusal, "peer_words", None)
        quoted = words if isinstance(words, str) else refusal.sentence
        return (
            "refused",
            f"{device} refused it ({refusal.code}): {peer_said(device, quoted)}",
        )
    except Exception as exc:  # noqa: BLE001 — an unexpected fault retries until expiry
        logger.warning("mesh send queue: attempt failed", exc_info=True)
        if handed:
            return "ambiguous", handed_over_cause(device)
        return "silent", f"{type(exc).__name__}: {exc}"
    if result is None:
        return "refused", (
            f"{device}'s build has no mesh mailbox, so a queued message cannot be "
            "delivered there"
        )
    payload, _lines = result
    if payload.get("outcome") in ("delivered", "duplicate"):
        return "delivered", str(payload.get("outcome"))
    return "refused", f"{device} did not take it: outcome {str(payload.get('outcome'))[:40]!r}"


def _prepare(
    root: Path, dir_fd: int, device_id: str, slot: _Slot, moment: float
) -> tuple[dict[str, Any] | None, str]:
    """Read and judge ONE record: ``(entry, "")`` to attempt, else ``(entry|None, why)``.

    Everything that can be wrong with THIS record is decided here, so the caller
    can drop exactly it and carry on (review S3). ``why`` starting ``"expired:"``
    tells the sender; any other drop is unsent and untold (its sender field is one
    of the things that cannot be trusted).
    """
    entry = _read_entry(dir_fd, slot.name)
    if entry is None:
        return None, "its body could not be read"
    broken = verify_entry(peer_queue_dir(device_id, root) / slot.name, entry, header=slot)
    if broken:
        return None, broken
    if moment >= expires_at(entry):
        hours = _bounds()[2] / 3600.0
        return entry, (
            f"expired:{entry.get('device_name') or device_id} did not answer within "
            f"{hours:.0f} h (ROW_TTL_S, the mesh's staleness fence), so it expired"
        )
    return entry, ""


def flush_device(
    server: RelayServer,
    device_id: str,
    *,
    now: float | None = None,
    stop: threading.Event | None = None,
) -> tuple[int, bool]:
    """Replay every pending message for one device, oldest first.

    Returns ``(dropped, still_silent)``. Stops at the FIRST silent attempt: a
    peer that did not answer one message will not answer the next one either, and
    hammering an overloaded device is what made it overloaded. Stops, too, when
    ``stop`` is set between records (the relay is shutting down).

    Every read and drop goes through the ONE device directory fd opened here, so
    a directory swapped at the path mid-pass cannot redirect a drop (review S2).
    """
    root = Path(server.root)
    dropped = 0
    qfd = _open_queue(root, create=False)
    if qfd is None:
        return 0, False
    try:
        try:
            dfd = _open_device(qfd, device_id, create=False)
        except MeshRefusal:
            return 0, False
        if dfd is None:
            return 0, False
        try:
            with _DeviceLock(dfd):
                _sweep_stages(dfd)
            for slot in _slots(dfd):
                if stop is not None and stop.is_set():
                    return dropped, False
                moment = time.time() if now is None else now
                try:
                    entry, why = _prepare(root, dfd, device_id, slot, moment)
                except Exception as exc:  # noqa: BLE001 — one bad record, not the queue
                    entry, why = None, f"it could not be judged ({type(exc).__name__})"
                if why:
                    _unlink_record(dfd, slot.name)
                    dropped += 1
                    if entry is not None and why.startswith("expired:"):
                        notify_sender(entry, why.removeprefix("expired:"))
                    else:
                        logger.warning("mesh send queue: dropped %s unsent: %s", slot.name, why)
                    continue
                assert entry is not None
                try:
                    target, why = send_authority(root, device_id)
                except Exception:  # noqa: BLE001 — our records unreadable: retry, never drop
                    logger.warning("mesh send queue: authority check failed", exc_info=True)
                    return dropped, True
                if target is None:
                    # SECURITY: re-checked before EVERY attempt, so a member removed or
                    # narrowed while the message waited is sent nothing.
                    _unlink_record(dfd, slot.name)
                    dropped += 1
                    notify_sender(entry, f"it may no longer be sent there: {why}")
                    continue
                verdict, why = _attempt(server, entry)
                if verdict == "silent":
                    logger.info("mesh send queue: %s still silent (%s)", device_id, why)
                    return dropped, True
                if verdict == "ambiguous":
                    # KEPT, under its stored id, and backed off like silence; the
                    # same authority re-check and expiry apply before the next try.
                    _mark_unconfirmed(dfd, slot.name, entry, why)
                    logger.info("mesh send queue: %s unconfirmed (%s)", device_id, why)
                    return dropped, True
                _unlink_record(dfd, slot.name)
                dropped += 1
                logger.info(
                    "mesh send queue: %s for %s %s (%s)",
                    entry.get("message_id"),
                    device_id,
                    verdict,
                    why,
                )
                if verdict == "refused":
                    notify_sender(entry, why, refused=True)
        finally:
            os.close(dfd)
    finally:
        os.close(qfd)
    return dropped, False


def queued_devices(root: Path | None) -> list[str]:
    """Devices with at least one queued record — directory names only (review m3)."""
    qfd = _open_queue(root, create=False)
    if qfd is None:
        return []
    try:
        return _device_names(qfd)
    finally:
        os.close(qfd)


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
            devices = queued_devices(self.server.root)
            # A schedule for a device with nothing queued (a link-up for a peer we
            # owe nothing) would hold the sleep at zero: forget it.
            for stale in set(self._due) - set(devices):
                self._due.pop(stale, None)
                self._attempts.pop(stale, None)
            for device_id in devices:
                if self._stop_event.is_set():
                    return
                due = self._due.get(device_id)
                if due is None:
                    # First sight: the CLI's own attempt was the first failure.
                    self._attempts[device_id] = 1
                    due = moment + redial.backoff_s(0)
                    self._due[device_id] = due
                if not force and due > moment:
                    continue
                try:
                    _dropped, silent = flush_device(
                        self.server, device_id, now=now, stop=self._stop_event
                    )
                except Exception:  # noqa: BLE001 — one device must not stop the others (S3)
                    logger.warning("mesh send queue: flushing %s failed", device_id, exc_info=True)
                    silent = True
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
    if not queue_supported():
        return None  # nothing can be queued, so there is nothing to flush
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
    try:
        write_flusher_marker(server.root, str(server.instance_id))
    except (MeshRefusal, OSError):
        # No marker, no queueing: the CLI reads the marker before it promises a
        # delivery, so an unsafe queue directory (a planted symlink) disables
        # the queue on this device instead of being written through.
        logger.warning("mesh send queue: disabled; its directory is unsafe", exc_info=True)
        with _FLUSHERS_LOCK:
            _FLUSHERS.pop(id(server), None)
        flusher.stop()
        return None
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
