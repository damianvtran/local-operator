"""Mesh file push: one local file INTO a peer's session, byte for byte (S2).

docs/design/mesh-file-transfer.md, slice S2. S1 (``files.py``) is the READ half: a head
node pulls a file out of a session on a peer. This is the WRITE half, and it exists for
the same reason in the other direction: the only route for a file to reach a session on
another device was base64 through the model, which corrupts bytes. ``net_file_put`` is a
peer-to-peer, authenticated, SHA-verified push inside the pairing trust, on the existing
PeerLink (no new port).

THE SHAPE, and why each piece is what it is:

* **Three phases, one op.** ``begin`` {name, bytes, sha256, mime} announces the whole
  file's digest BEFORE any byte moves and answers {transfer_id, have_bytes}; ``chunk``
  {transfer_id, offset, data, chunk_digest} carries ≤512 KiB (S1's framing, well under
  ``wire.MAX_RECORD_BYTES``); ``commit`` {transfer_id} makes the file visible. Nothing is
  visible — not the attachment store, not the session's pad — until the whole staged
  file hashes to the announced value.
* **The owner of the session decides, on its own side.** Every check below runs in the
  RECEIVING relay on every phase; the sender's CLI repeats a few of them only so a typo
  costs no dial. A hostile sender that skips its own CLI meets the same refusals.
* **Authority is the existing table.** ``prompt`` (a drive member) in
  ``types.OP_CAPABILITY``, checked against the pusher's member row by the chokepoint
  BEFORE this handler runs, plus ``_session_scope`` ownership. A ``view``/``list`` member
  is refused there, so a read-role push stages nothing. Drive members can already put
  content into a session (a prompt with images); this is the same trust, for bytes.
* **Where bytes may land — two places, both inside the receiving device's own root.**
  The device's attachment store (the blob, by content digest) and the session's
  ``scratchpad/received/<name>``. The pad copy is written ONLY through the sync copy's
  contained, no-follow primitives (``sync.write_scope`` / ``open_stage``) and linked into
  place with a no-replace ``link(2)``, so a name collision becomes `` (1)`` and a planted
  symlink anywhere on the path (``received`` itself included) is refused rather than
  followed. The pad's own write policy (``scratchpad.check_scratchpad_write``: refused
  suffixes, the per-write ceiling and the pad's total budget) runs at ``begin``, before
  a byte moves, and again at ``commit``, because two pushes can both pass ``begin``.
* **A name is a basename and nothing more.** ``/``, ``\\``, ``..``, a leading ``.``, NUL
  and every other control character are refused at ``begin`` by :func:`validate_name`.
* **Resumable, and never trusting a prefix nobody verified.** The receiver stages
  ``<root>/network/staging/files/<sha256>.put.part`` (outside ``sessions/`` for the reason
  ``sync.staging_dir`` is; ``.put.part`` rather than S1's ``.part`` so a pull of the same
  digest on that device never shares the file). ``begin`` returns ``have_bytes`` AND the
  sha256 of that prefix; the pusher compares it with its own first ``have_bytes`` and
  restarts from zero if they differ — the push-side mirror of S1's ``verify`` phase.
* **Corruption fails closed.** A chunk that does not match its digest is refused; a file
  that does not hash to the announced digest at ``commit`` deletes the part and refuses.
  The pusher retries once from zero, then refuses (S1's rule).
* **Caps.** 512 KiB per chunk; at most ``MAX_INFLIGHT_PER_PEER`` unfinished pushes per
  pushing device, and ``STAGING_MAX_BYTES`` of staged pushes in total, both enforced at
  ``begin`` (so a refused begin stages nothing). A transfer idle for ``TRANSFER_IDLE_S``
  stops counting; its part stays resumable until ``files.PART_MAX_AGE_S``, and parts and
  outgoing clones older than that are swept when the relay starts.
* **The sender's half runs in its own relay, from a clone.** The relay is the only
  process holding links, and it reads and writes only inside its own root. So the CLI
  checks the source (the credential vocabulary first: ``~/.ssh``, ``.env``, the config
  dir — before ANY dial), copies it into ``<root>/network/staging/files-out/`` and sends
  the relay a clone token, never a path and never bytes.
* **An old peer is named, not guessed around.** The pusher checks ``wire.MESH_FILE_PUT_V1``
  before its first request and answers "update <device>".
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import logging
import os
import re
import secrets
import stat
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import quote

from local_operator.network import files, sync, wire
from local_operator.network.types import MeshRefusal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.network.relay import PeerLink, RelayServer

logger = logging.getLogger(__name__)

#: One request's owner-side deadline: S1's, because a request here is one chunk write or
#: one streamed hash of at most ``files.FILE_MAX_BYTES``, the same work.
PUT_OP_DEADLINE_S = files.FILE_OP_DEADLINE_S

#: How long the CLI waits for its own relay to finish a whole push (S1's reasoning: a
#: give-up is not a loss — the receiver keeps the verified prefix and the same command
#: resumes it).
PUSH_CLIENT_TIMEOUT_S = files.FILE_PULL_CLIENT_TIMEOUT_S

#: One chunk, S1's framing (``sync.SYNC_CHUNK_BYTES``): ~683 KiB as base64, interleaved
#: with other ops on the link.
PUT_CHUNK_BYTES = files.FILE_CHUNK_BYTES

#: Unfinished pushes one pushing device may hold open on this device. Two, not one, so a
#: pusher can send two files at once; not more, because each is a staged file and a
#: worker's worth of attention that a peer should not be able to multiply (design:
#: "at most 2 inbound puts per link").
MAX_INFLIGHT_PER_PEER = 2

#: Bytes of staged pushes this device holds for ALL its peers together (design: 512 MiB,
#: two full-size transfers). Counted as the declared size of each live transfer plus the
#: size of every orphan part, so a refused push never needed disk it could not have.
STAGING_MAX_BYTES = 512 * 1024 * 1024

#: A transfer with no request for this long stops counting against the caps above and is
#: forgotten. Invariant: it must outlast the longest HEALTHY gap between two requests of
#: one push, which is one op deadline (a request that did not answer in
#: ``PUT_OP_DEADLINE_S`` has already failed the push). Five deadlines is that gap with
#: margin; too short costs only a resume, because the part is kept. Without it a peer
#: that began and walked away would hold a cap slot until the relay restarted.
TRANSFER_IDLE_S = 5 * PUT_OP_DEADLINE_S

#: The staged part's suffix: swept by the same ``.part`` rule as a pull's, never shared.
PART_SUFFIX = ".put.part"

#: Where the CLI clones a source for its relay, relative to the root (beside the pull
#: staging, outside ``sessions/``).
OUTGOING_PARTS: tuple[str, ...] = ("network", "staging", "files-out")

#: The folder a pushed file lands in, inside the session's scratchpad.
RECEIVED_DIRNAME = "received"

#: UTF-8 bytes a pushed name may take. Under the usual 255-byte filename limit with room
#: for the `` (N)`` a collision appends and the stage's own prefix.
NAME_MAX_BYTES = 200

#: Collision suffixes tried before giving up (`` (1)`` … `` (999)``).
COLLISION_LIMIT = 999

#: Characters left readable in a ``scratchpad://received/<name>`` reference; ``?``, ``#``,
#: ``%`` and ``/`` are always percent-encoded so the scratchpad's own parser round-trips it.
_URL_SAFE = " ()[]!,;=@+$&-_.~"
_CLONE = re.compile(r"[0-9a-f]{32}\.out")
_TRANSFER = re.compile(r"[0-9a-f]{32}")
#: The hidden name ``sync.open_stage`` gives a landing's pad stage:
#: ``.<token>.<pid>.<rand>.put`` (``_land``'s random token, the pid, four random bytes, the
#: ``put`` suffix). The crash sweep matches ONLY this shape, never a looser dotfile
#: pattern, so it cannot reach anything the session's own agent wrote.
_LANDING_STAGE = re.compile(r"\.[0-9a-f]{16}\.[0-9]+\.[0-9a-f]{8}\.put")
_SEPARATORS = re.compile(r"[/\\]")
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _refuse(code: str, message: str) -> MeshRefusal:
    return MeshRefusal(code, message)


def outgoing_root(root: Path) -> Path:
    return Path(root).joinpath(*OUTGOING_PARTS)


# ---------------------------------------------------------------------------
# Sentences a PERSON reads (the pusher is typing on a terminal, not driving an agent)
# ---------------------------------------------------------------------------


def size_text(count: int) -> str:
    """``files.human_bytes`` with the one case it gets wrong in a sentence: ``1 byte``.

    ``files.human_bytes`` is the pull's helper and its output is pinned, so the push
    does its own singular here rather than change the pull.
    """
    return "1 byte" if count == 1 else files.human_bytes(count)


def size_with_bytes(count: int) -> str:
    """``3.0 MiB (3145728 bytes)``; below 1 KiB the figure IS the byte count, said once."""
    if count < 1024:
        return size_text(count)
    return f"{files.human_bytes(count)} ({count} bytes)"


def _quoted(text: str) -> str:
    """``'text'`` for a sentence, with control characters escaped exactly ONCE.

    ``files._printable`` already escapes a control character (a tab becomes the two
    characters backslash and ``t``); ``!r`` on top of that doubled the backslash.
    """
    return f"'{files._printable(text)}'"  # noqa: SLF001 — the family's one escaper


def pad_ceiling_bytes() -> int:
    """The most one file may be in a session's scratchpad: the PAD's own per-write ceiling.

    ONE definition, read from ``scratchpad`` at call time and never copied, because it is
    the pad that refuses an oversized file, so it is the pad's number a person must be
    told. ``files.FILE_MAX_BYTES`` (256 MiB) is only the transport's internal bound and
    is not a limit anyone should be shown.
    """
    from local_operator import scratchpad

    return int(scratchpad.SCRATCHPAD_MAX_WRITE_BYTES)


def _too_big(subject: str, size: int) -> str:
    """The one sentence for a file over what a push can land, the same on both ends."""
    ceiling = pad_ceiling_bytes()
    if size > ceiling:
        return (
            f"{subject} is {size_text(size)}; a session's scratchpad takes files up to "
            f"{size_text(ceiling)}. Make it smaller or split it, then push again"
        )
    # Only the transport's own bound can be the reason here, and it is not a number a
    # person should be taught as "the limit".
    return (
        f"{subject} is {size_text(size)}, which is more than one push can carry. "
        "Make it smaller or split it, then push again"
    )


def pad_reference(name: str) -> str:
    """``scratchpad://received/<name>``, spelled readably where the pad parses it the same.

    ``_land`` percent-encodes every name so ``?``, ``#`` and ``%`` round-trip, which also
    turns ``café`` into ``caf%C3%A9`` in a sentence. A name with none of those characters
    parses identically unencoded, so the person is shown the readable spelling.
    """
    if any(char in name for char in "?#%/\\"):
        return f"scratchpad://{RECEIVED_DIRNAME}/{quote(name, safe=_URL_SAFE)}"
    return f"scratchpad://{RECEIVED_DIRNAME}/{name}"


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def validate_name(name: object) -> str:
    """``name`` as a landing basename, or a ``bad_name`` refusal naming the rule.

    ONE definition, called by the receiver (authority) and by the sender's CLI (so a typo
    costs no dial). The sender only ever supplies a basename: whatever the pad's own
    layout is, a peer does not get to choose a directory in it.
    """
    if not isinstance(name, str) or not name:
        raise _refuse("bad_name", "a pushed file needs a name")
    if "\x00" in name:
        raise _refuse("bad_name", "a file name cannot contain a NUL character")
    if "/" in name or "\\" in name:
        # What a person can type next: the part after the last separator, when there is
        # one worth naming (``a/b`` -> ``b``; ``a/`` and ``x/..`` have none).
        last = _SEPARATORS.split(name)[-1]
        example = f" such as {_quoted(last)}" if last and not last.startswith(".") else ""
        raise _refuse(
            "bad_name",
            f"{_quoted(name)} has a folder in it. Give --name a plain file name{example}; "
            f"pushed files are always filed under {RECEIVED_DIRNAME}/",
        )
    if name in (".", "..") or name.startswith("."):
        raise _refuse(
            "bad_name",
            f"{_quoted(name)} starts with '.', and a session's scratchpad does not "
            "list or read dotfiles; pass --name to give it another name",
        )
    if name != name.strip() or name.endswith("."):
        raise _refuse("bad_name", f"{_quoted(name)} starts or ends with a space or a dot")
    if any(
        unicodedata.category(char) in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") for char in name
    ):
        raise _refuse(
            "bad_name",
            f"{_quoted(name)} contains a control or invisible character",
        )
    if len(name.encode("utf-8", "surrogatepass")) > NAME_MAX_BYTES:
        raise _refuse(
            "bad_name", f"a file name is at most {NAME_MAX_BYTES} bytes; pass a shorter --name"
        )
    return name


def _candidate(name: str, index: int) -> str:
    """``name`` for 0, else ``stem (index).ext`` — the collision spelling."""
    if index == 0:
        return name
    path = Path(name)
    suffix = "".join(path.suffixes[-1:])
    stem = name[: len(name) - len(suffix)] if suffix else name
    return f"{stem} ({index}){suffix}"


def collision_note(requested: str, landed: str) -> str:
    """The sentence for a file filed under another name than the one pushed.

    ``_candidate`` spells a collision ``stem (N).ext``, so the landed name's N says how
    many names were already taken: ``report.txt`` alone for N=1, ``report.txt`` and
    ``report (1).txt`` for N=2. A flat "kept both" was wrong from the second collision on.
    """
    taken = next(
        (
            index
            for index in range(1, COLLISION_LIMIT + 1)
            if _candidate(requested, index) == landed
        ),
        None,
    )
    if taken == 1:
        reason = f"{requested} was already there"
    elif taken == 2:
        reason = f"{requested} and {_candidate(requested, 1)} were already there"
    elif taken:
        reason = f"{requested} and {taken - 1} numbered copies of it were already there"
    else:
        reason = f"a file named {requested} was already there"
    return f"saved as '{landed}' because {reason}; nothing was replaced"


# ---------------------------------------------------------------------------
# The receiver: what may land, and landing it
# ---------------------------------------------------------------------------


@dataclass
class _Transfer:
    """One live push on THIS device. In memory only: the part on disk is what resumes."""

    transfer_id: str
    link_id: str
    peer: tuple[str, str]  # (network_id, device_id): who pushed
    session_id: str
    name: str
    size: int
    sha256: str
    mime: str
    last_active: float = field(default_factory=time.monotonic)
    #: One request at a time per transfer: a pusher that pipelines two chunks would
    #: otherwise interleave writes into one part.
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_active = time.monotonic()


class _PutService:
    """The receiving half: ``net_file_put``'s three phases over a registry of transfers."""

    def __init__(self, server: "RelayServer") -> None:
        self.server = server
        self.root = Path(server.root)
        self._transfers: dict[str, _Transfer] = {}
        self._lock = threading.RLock()

    def _owner(self) -> str:
        """This device's own NAME: these sentences are read on the pusher (S1's rule)."""
        return self.server._own_label()  # noqa: SLF001 — the relay's one device-name source

    # -- entry --------------------------------------------------------------

    def handle(self, link: "PeerLink", frame: dict[str, Any]) -> dict[str, Any]:
        if isinstance(frame.get("frame"), dict):
            # ONE SESSION ID, THE ONE THE CHOKEPOINT CHECKED (S1's rule): the chokepoint
            # scopes a NESTED frame's session id when one is present and this handler
            # serves the OUTER one, so a frame carrying both could name an owned session
            # to the check and another directory here. This op never nests.
            raise _refuse("bad_request", "a file push carries no nested frame")
        session_id = str(frame.get("session_id") or "")
        if not session_id:
            raise _refuse("bad_request", "a push needs the id of the session to write into")
        if os.name == "nt":
            raise _refuse(
                "unsupported_platform",
                f"{self._owner()} is a Windows device, which cannot receive a " "pushed file yet",
            )
        phase = str(frame.get("phase") or "")
        try:
            if phase == "begin":
                return self._begin(link, session_id, frame)
            if phase == "chunk":
                return self._chunk(link, session_id, frame)
            if phase == "commit":
                return self._commit(link, session_id, frame)
        except sync.SyncRefused:
            # Belt: a containment refusal this module did not translate must still leave
            # as a named refusal, never the relay's generic error with this device's
            # absolute paths in it (S1's QA Q3).
            raise _refuse("unsafe_path", "that session cannot take a pushed file here") from None
        except OSError as error:
            logger.warning("file push: %s failed on this device: %s", phase, error)
            raise _refuse(
                "staging_failed",
                f"{self._owner()} could not write the pushed file "
                f"({os.strerror(error.errno) if error.errno else 'I/O error'}); nothing was saved",
            ) from None
        raise _refuse("bad_request", f"unknown file push phase {phase!r}")

    # -- the session and its pad -------------------------------------------

    def _session_pad(self, session_id: str) -> tuple[Path, Path]:
        from local_operator.scratchpad import scratchpad_root

        directory = sync.session_dir(self.root, session_id)
        pad = scratchpad_root(directory)
        if pad is None or not directory.is_dir():
            raise _refuse(
                "session_not_found",
                f"session {session_id} is not on {self._owner()}",
            )
        return directory, pad

    def _pad_scope(self, pad: Path) -> sync.WriteScope:
        try:
            return sync.write_scope(self.root, pad)
        except sync.SyncRefused:
            raise _refuse(
                "unsafe_path",
                "that session's scratchpad is behind a link on this device, not a plain "
                "folder, so nothing was saved there",
            ) from None

    def _check_pad(self, pad: Path, name: str, size: int) -> str | None:
        """The pad's OWN write policy for ``received/<name>`` at ``size`` bytes.

        Suffix refusals (``.zip`` and the other archive/build shapes), the per-write
        ceiling and the pad's total budget are one definition in ``scratchpad``; a push
        is another write into that pad, so it obeys the same one. Returns the soft
        "pad is N% full" note, if any.

        The pad's own sentences are written for an AGENT that wrote the file itself (they
        send it to a git worktree or ``mktemp``), which is advice a person pushing a file
        cannot use, so the POLICY is the pad's and the WORDS are this module's:
        :meth:`_pad_refusal` re-derives which rule fired and says it once, plainly.
        """
        from local_operator.scratchpad import (
            ScratchpadContentError,
            check_scratchpad_write,
        )

        url = f"scratchpad://{RECEIVED_DIRNAME}/{quote(name, safe=' ()')}"
        try:
            warning = check_scratchpad_write(pad / RECEIVED_DIRNAME / name, pad, url, size)
        except ScratchpadContentError:
            raise _refuse("pad_refused", self._pad_refusal(pad, name, size)) from None
        return self._pad_note(warning) if warning else None

    @staticmethod
    def _pad_note(warning: str) -> str:
        """The pad's "75% full" advisory for a person: the figure, none of the agent advice.

        The pad's line tells an agent to delete its biggest file or use a worktree. The
        person who pushed cannot remove anything from that pad, so they get the fact
        only. The percentage is read from the pad's own sentence so the two cannot
        disagree; a sentence this build cannot read still yields a plain note.
        """
        found = re.search(r"(\d{1,3})% full", warning)
        if found:
            return f"note: that session's scratchpad is now {found.group(1)}% full"
        return "note: that session's scratchpad is getting full"

    def _pad_refusal(self, pad: Path, name: str, size: int) -> str:
        """One plain sentence for the rule that turned a push away.

        The asker puts ``<device> refused:`` in front of this, so it never repeats the
        device name. The rules are tried in the order the pad tries them (suffix, size,
        entry count, total) from the same inputs, so the sentence names the rule that
        actually fired; anything this build cannot place gets a generic plain sentence,
        never the pad's agent-facing text.
        """
        from local_operator import scratchpad

        suffix = scratchpad._refused_suffix(name)  # noqa: SLF001 — the pad's one suffix rule
        if suffix is not None:
            return (
                f"a session's scratchpad does not take {suffix} files (archives, programs and "
                "model files are turned away). If it is an archive, unpack it and push the "
                "files inside, one at a time"
            )
        if size > pad_ceiling_bytes():
            return _too_big("the file", size)
        budget = scratchpad.scratchpad_budget_bytes()
        held, _over, truncated = scratchpad.scratchpad_footprint(pad, budget)
        remedy = "Ask the session to delete files it no longer needs, then push again"
        if truncated:
            entries = scratchpad.SCRATCHPAD_BUDGET_SCAN_ENTRIES
            return (
                f"that session's scratchpad already holds more than {entries:,} files, so "
                f"nothing was saved. {remedy}"
            )
        if size > budget:
            # Not "too full": the file alone is bigger than the whole pad may ever hold
            # (the configurable cap can sit below the per-write ceiling), so deleting
            # files would not help; only a smaller file will.
            return (
                f"the file is {size_text(size)}, more than a session's scratchpad can hold in "
                f"total ({size_text(budget)}). Make it smaller or split it, then push again"
            )
        if held + size > budget:
            # ``held`` is a lower bound once the walk crossed the budget; say no more than
            # the budget itself in that case.
            return (
                "that session's scratchpad is too full to take this file "
                f"({size_text(min(held, budget))} of {size_text(budget)} used), so nothing "
                f"was saved. {remedy}"
            )
        return "that session's scratchpad would not take this file, so nothing was saved"

    def _probe_received(self, scope: sync.WriteScope, pad: Path) -> None:
        """Refuse a ``received`` that is a link or a file, BEFORE any byte is staged.

        ``commit`` is the authority (it writes through the contained primitives); this
        is the early answer, so a planted symlink costs the pusher no transfer. A pad or
        ``received`` that does not exist yet is fine: the commit creates it.
        """
        target = pad / RECEIVED_DIRNAME
        try:
            info = os.lstat(target)
        except FileNotFoundError:
            return
        except OSError:
            info = None
        if info is None or not stat.S_ISDIR(info.st_mode):
            raise _refuse(
                "unsafe_path",
                f"{RECEIVED_DIRNAME}/ in that session's scratchpad is a link or a file on "
                f"{self._owner()}, not a plain folder, so nothing was saved",
            )
        try:
            os.close(
                sync.open_directory(scope, Path(RECEIVED_DIRNAME), RECEIVED_DIRNAME, create=False)
            )
        except sync.SyncRefused as refusal:
            if refusal.code != "missing":
                raise _refuse(
                    "unsafe_path",
                    f"{RECEIVED_DIRNAME}/ in that session's scratchpad is not a plain folder "
                    f"on {self._owner()}, so nothing was saved",
                ) from None

    def _sweep_stale_stages(
        self, scope: sync.WriteScope, pad: Path, *, now: float | None = None
    ) -> None:
        """Remove hidden landing stages a CRASH left in this session's ``received/``.

        ``_land`` stages ``received/.<token>.<pid>.<rand>.put`` and removes it in a
        ``finally``; SIGKILL or power loss between the two leaves it. Nothing else would
        ever sweep it, and it travels with the session (the pad is in the copy set) and
        counts against the pad's budget, up to one file's worth per crash.

        THE SMALLEST SWEEP THAT IS SAFE, and its invariants: it runs at ``begin`` for the
        one session being pushed into (no walk of every session); it opens ``received/``
        through the contained no-follow primitive (a link or file there is skipped); it
        acts only on a REGULAR file whose name is exactly the stage shape (never a
        directory, a link, or any other dotfile, which the session's own agent may have
        written); it unlinks through ``sync.unlink_at`` (contained and no-follow, the same
        primitive ``_unlink_stage`` uses, so a directory swapped in meanwhile is refused
        rather than removed); and only a file untouched for ``files.PART_MAX_AGE_S`` (the
        age every other staged leftover here uses) goes, because a LIVE landing is
        rewritten for seconds and is never that old. Best effort: any error leaves the
        file for the next begin.
        """
        try:
            directory = sync.open_directory(
                scope, Path(RECEIVED_DIRNAME), RECEIVED_DIRNAME, create=False
            )
        except sync.SyncRefused:
            return  # no received/ yet, or one that is not a plain folder (the probe says so)
        cutoff = (time.time() if now is None else now) - files.PART_MAX_AGE_S
        stale: list[str] = []
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if not _LANDING_STAGE.fullmatch(entry.name):
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                        stale.append(entry.name)
        except OSError:
            return
        finally:
            os.close(directory)
        removed = 0
        for name in stale:
            try:
                sync.unlink_at(pad / RECEIVED_DIRNAME, name, scope)
                removed += 1
            except (OSError, sync.SyncRefused):
                continue
        if removed:
            logger.info("file push: removed %d stale landing stage(s) from a session pad", removed)

    # -- staging ------------------------------------------------------------

    def _staging_scope(self) -> sync.WriteScope:
        try:
            return sync.write_scope(self.root, files.staging_root(self.root))
        except sync.SyncRefused:
            raise _refuse(
                "staging_failed",
                f"{self._owner()}'s staging folder for transfers is a link or not "
                "a folder, so nothing was saved",
            ) from None

    def _part_size(self, sha: str) -> int:
        part = files.staging_root(self.root) / f"{sha.removeprefix('sha256:')}{PART_SUFFIX}"
        try:
            info = os.lstat(part)
        except OSError:
            return 0
        return info.st_size if stat.S_ISREG(info.st_mode) else 0

    def _staged_bytes(self, *, excluding: str) -> int:
        """Bytes this device would hold for pushes other than ``excluding``'s."""
        live = {t.sha256.removeprefix("sha256:"): t for t in self._transfers.values()}
        total = sum(
            max(t.size, self._part_size(t.sha256)) for sha, t in live.items() if sha != excluding
        )
        try:
            entries = list(os.scandir(files.staging_root(self.root)))
        except OSError:
            return total
        for entry in entries:
            if not entry.name.endswith(PART_SUFFIX):
                continue
            sha = entry.name[: -len(PART_SUFFIX)]
            if sha == excluding or sha in live:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
        return total

    def _reap_idle(self) -> None:
        cutoff = time.monotonic() - TRANSFER_IDLE_S
        for key, transfer in list(self._transfers.items()):
            if transfer.last_active >= cutoff:
                continue
            # A request in flight on this transfer holds its lock: it is not idle.
            if transfer.lock.acquire(blocking=False):
                try:
                    self._transfers.pop(key, None)
                finally:
                    transfer.lock.release()

    def _admit(self, link: "PeerLink", sha: str, size: int) -> tuple[str, str]:
        """The caps, under the registry lock. Returns the pushing peer's key."""
        peer = (str(link.network_id), str(link.device_id))
        bare = sha.removeprefix("sha256:")
        for key, other in list(self._transfers.items()):
            if other.sha256 != sha:
                continue
            if other.peer != peer:
                raise _refuse(
                    "transfer_in_progress",
                    "another device is already pushing this exact file to "
                    f"{self._owner()}; try again in a few minutes",
                )
            # THE SAME PEER AGAIN, for the same bytes: a resume after a link cut. The old
            # record is theirs and the part is kept, so it is superseded, not refused.
            self._transfers.pop(key, None)
        mine = sum(1 for other in self._transfers.values() if other.peer == peer)
        if mine >= MAX_INFLIGHT_PER_PEER:
            raise _refuse(
                "too_many_transfers",
                f"{self._owner()} already has {MAX_INFLIGHT_PER_PEER} unfinished "
                "pushes from this device; finish or wait for one, then push again",
            )
        if self._staged_bytes(excluding=bare) + size > STAGING_MAX_BYTES:
            raise _refuse(
                "staging_full",
                f"{self._owner()} is holding too many half-received files "
                f"right now ({files.human_bytes(STAGING_MAX_BYTES)} is the most it stages); "
                "try again in a few minutes",
            )
        return peer

    # -- phases -------------------------------------------------------------

    def _begin(self, link: "PeerLink", session_id: str, frame: dict[str, Any]) -> dict[str, Any]:
        name = validate_name(frame.get("name"))
        sha = str(frame.get("sha256") or "")
        if not files._SHA256.fullmatch(sha):  # noqa: SLF001 — the family's one digest shape
            raise _refuse("bad_request", "a file push announces the whole file's sha256 first")
        announced = frame.get("bytes")
        if isinstance(announced, bool):
            # ``int(True)`` is 1: a boolean would open a one-byte transfer that can never
            # commit and hold a cap slot until the idle reap.
            raise _refuse("bad_request", "a file push announces the file's size in bytes")
        try:
            size = int(announced or 0)
        except (TypeError, ValueError):
            size = 0
        if size <= 0:
            raise _refuse("empty_file", "there is nothing to push: the file is empty")
        if size > files.FILE_MAX_BYTES:
            raise _refuse("too_large", _too_big("the file", size))
        mime = files._filed_mime(str(frame.get("mime") or ""))  # noqa: SLF001
        restart = frame.get("restart") is True
        # EVERYTHING THAT CAN REFUSE RUNS BEFORE ANYTHING IS CREATED: a refused begin
        # stages nothing (acceptance: read member, bad name, symlinked received/, a
        # refused suffix and an over-budget file all leave staging empty).
        _directory, pad = self._session_pad(session_id)
        scope = self._pad_scope(pad)
        # BEFORE the pad's budget is judged: a stage a crash left behind counts against it.
        self._sweep_stale_stages(scope, pad)
        warning = self._check_pad(pad, name, size)
        self._probe_received(scope, pad)
        staging = self._staging_scope()
        files._sweep_stale_parts(self.root, staging)  # noqa: SLF001
        with self._lock:
            self._reap_idle()
            peer = self._admit(link, sha, size)
            fd, part = files._open_part(self.root, staging, sha, suffix=PART_SUFFIX)  # noqa: SLF001
            try:
                have = os.fstat(fd).st_size
                if restart or have > size:
                    os.ftruncate(fd, 0)
                    have = 0
                # THE PREFIX'S DIGEST, so the pusher can check the part is its own file's
                # prefix before trusting it (the push-side mirror of S1's ``verify``).
                have_sha = files._hash_fd(fd, have) if have else ""  # noqa: SLF001
            finally:
                os.close(fd)
            transfer = _Transfer(
                transfer_id=secrets.token_hex(16),
                link_id=str(link.link_id),
                peer=peer,
                session_id=session_id,
                name=name,
                size=size,
                sha256=sha,
                mime=mime,
            )
            self._transfers[transfer.transfer_id] = transfer
        logger.info("file push: %s begun (%d of %d bytes already staged)", part.name, have, size)
        reply: dict[str, Any] = {
            "transfer_id": transfer.transfer_id,
            "have_bytes": have,
            "have_sha256": have_sha,
            "chunk_bytes": PUT_CHUNK_BYTES,
        }
        if warning:
            reply["warning"] = warning
        return reply

    def _transfer_for(self, link: "PeerLink", session_id: str, frame: dict[str, Any]) -> _Transfer:
        """The live transfer the frame names, only for the device and session that began it."""
        transfer_id = str(frame.get("transfer_id") or "")
        with self._lock:
            transfer = (
                self._transfers.get(transfer_id) if _TRANSFER.fullmatch(transfer_id) else None
            )
        if (
            transfer is None
            or transfer.peer != (str(link.network_id), str(link.device_id))
            or transfer.session_id != session_id
        ):
            raise _refuse(
                "unknown_transfer",
                f"{self._owner()} has no such push open (it may have timed out); "
                "run the same command again to resume",
            )
        return transfer

    def _chunk(self, link: "PeerLink", session_id: str, frame: dict[str, Any]) -> dict[str, Any]:
        transfer = self._transfer_for(link, session_id, frame)
        try:
            offset = int(frame.get("offset", -1))
            data = base64.b64decode(str(frame.get("data") or ""), validate=True)
        except (TypeError, ValueError, binascii.Error):
            raise _refuse(
                "bad_request", "a chunk needs an integer offset and base64 data"
            ) from None
        if not data or len(data) > PUT_CHUNK_BYTES:
            raise _refuse(
                "bad_request", f"a chunk carries 1 to {PUT_CHUNK_BYTES} bytes, not {len(data)}"
            )
        staging = self._staging_scope()
        with transfer.lock:
            with self._lock:
                if self._transfers.get(transfer.transfer_id) is not transfer:
                    raise _refuse("unknown_transfer", "that push is no longer open")
            if sync.sha256_bytes(data) != str(frame.get("chunk_digest") or ""):
                # DAMAGE ENDS THE TRANSFER, as it does for a pull (S1): the part goes and
                # the transfer closes, so a pusher that gives up after its one retry leaves
                # nothing staged here, and the retry itself starts from zero. The chunk was
                # never written; what is dropped is a prefix nobody can vouch for now.
                part = (
                    files.staging_root(self.root)
                    / f"{transfer.sha256.removeprefix('sha256:')}{PART_SUFFIX}"
                )
                files._drop_part(self.root, staging, part)  # noqa: SLF001
                self._forget(transfer)
                raise _refuse(
                    "chunk_corrupt", f"the chunk at offset {offset} failed its own digest"
                )
            fd, _part = files._open_part(
                self.root, staging, transfer.sha256, suffix=PART_SUFFIX
            )  # noqa: SLF001
            try:
                have = os.fstat(fd).st_size
                if offset != have:
                    raise _refuse(
                        "bad_offset",
                        f"the file is staged up to byte {have}, not {offset}; "
                        "run the same command again to resume",
                    )
                if have + len(data) > transfer.size:
                    raise _refuse(
                        "too_much",
                        f"that chunk would take the file past the {transfer.size} bytes it "
                        "announced",
                    )
                files._write_at(fd, data, offset)  # noqa: SLF001
                have += len(data)
            finally:
                os.close(fd)
            transfer.touch()
        return {"have_bytes": have}

    def _commit(self, link: "PeerLink", session_id: str, frame: dict[str, Any]) -> dict[str, Any]:
        transfer = self._transfer_for(link, session_id, frame)
        staging = self._staging_scope()
        with transfer.lock:
            with self._lock:
                if self._transfers.get(transfer.transfer_id) is not transfer:
                    raise _refuse("unknown_transfer", "that push is no longer open")
            fd, part = files._open_part(
                self.root, staging, transfer.sha256, suffix=PART_SUFFIX
            )  # noqa: SLF001
            try:
                have = os.fstat(fd).st_size
                if have != transfer.size:
                    raise _refuse(
                        "incomplete",
                        f"only {files.human_bytes(have)} of {files.human_bytes(transfer.size)} "
                        "reached this device, so nothing was filed",
                    )
                os.fsync(fd)
                digest = files._hash_fd(fd, have)  # noqa: SLF001
            finally:
                os.close(fd)
            if digest != transfer.sha256:
                # NOTHING VISIBLE, and the part goes: a file that did not hash to the
                # digest announced before it moved is damage, and keeping it would only
                # let the next resume start from it.
                files._drop_part(self.root, staging, part)  # noqa: SLF001
                self._forget(transfer)
                raise _refuse(
                    "integrity_failed",
                    "the bytes received did not match the digest announced "
                    f"({transfer.sha256}); nothing was saved",
                )
            try:
                receipt = self._land(transfer, part, staging)
            except MeshRefusal:
                # The staged file verified; only the filing was refused. The part is
                # kept (resumable for a retry once the cause is fixed) but the transfer
                # is closed, so the next begin re-runs every check.
                self._forget(transfer)
                raise
            self._forget(transfer)
        return receipt

    def _forget(self, transfer: _Transfer) -> None:
        with self._lock:
            if self._transfers.get(transfer.transfer_id) is transfer:
                del self._transfers[transfer.transfer_id]

    # -- landing ------------------------------------------------------------

    def _land(self, transfer: _Transfer, part: Path, staging: sync.WriteScope) -> dict[str, Any]:
        """File a verified part in the session's pad and the attachment store.

        Order, and why: the pad copy is STAGED first (so a pad that refuses costs the
        part nothing), the store adopts the part second (it re-hashes and renames, and
        its own gate is what files a blob under a content name), and the pad copy is
        LINKED into its final name last — so the session never sees a name before the
        store holds the verified blob. The one failure that leaves anything behind is the
        last step, and what it leaves is a content-addressed store blob that the
        attachment store's orphan GC reclaims.
        """
        from local_operator.session.attachments import (
            ATTACHMENTS_DIRNAME,
            AttachmentStore,
        )

        _directory, pad = self._session_pad(transfer.session_id)
        scope = self._pad_scope(pad)
        warning = self._check_pad(pad, transfer.name, transfer.size)
        received = pad / RECEIVED_DIRNAME
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
        # The stage is named for a RANDOM token, not for the final name: ``open_stage``
        # refuses a destination whose leaf is a link, and the final name may well be one
        # (a link the session planted there counts as TAKEN — `` (1)`` — not as a failure).
        stage_fd, staged = sync.open_stage(
            received / secrets.token_hex(8), scope, flags, suffix="put"
        )
        try:
            self._copy_verified(stage_fd, part, staging, transfer)
        except BaseException:
            self._unlink_stage(scope, received, staged.name)
            raise
        store = AttachmentStore(self.root / ATTACHMENTS_DIRNAME)
        ref = store.adopt_file(part, transfer.mime, expected_sha256=transfer.sha256)
        if ref is None:
            self._unlink_stage(scope, received, staged.name)
            files._drop_part(self.root, staging, part)  # noqa: SLF001
            raise _refuse(
                "landing_failed",
                f"the pushed file verified but {self._owner()} could not file it "
                "in its attachment store; nothing was saved",
            )
        try:
            landed = self._link_no_replace(scope, received, staged.name, transfer.name)
        finally:
            self._unlink_stage(scope, received, staged.name)
        # WHO PUT WHAT IN THIS PAD: the pushing device, the name it landed under, a digest
        # prefix, the size and the session. The owner cannot otherwise answer "where did
        # this file come from". Ids and names only: no path, and no content. (The audit
        # vocabulary is closed, so this is a log line, not an audit row.)
        logger.info(
            "file push: device %s filed %s in session %s (%d bytes, %s)",
            transfer.peer[1],
            files._printable(landed),  # noqa: SLF001
            transfer.session_id,
            transfer.size,
            transfer.sha256[:19],
        )
        receipt: dict[str, Any] = {
            "name": landed,
            "scratchpad": f"scratchpad://{RECEIVED_DIRNAME}/{quote(landed, safe=_URL_SAFE)}",
            "attachment": ref.digest,
            "sha256": transfer.sha256,
            "bytes": transfer.size,
            "mime": transfer.mime,
        }
        if warning:
            receipt["warning"] = warning
        return receipt

    def _copy_verified(
        self, stage_fd: int, part: Path, staging: sync.WriteScope, transfer: _Transfer
    ) -> None:
        """Copy the verified part into the pad stage, hashing what was ACTUALLY written."""
        digest = hashlib.sha256()
        source = sync.open_for_read(part, staging, nonblock=True)
        try:
            with os.fdopen(stage_fd, "wb") as out, os.fdopen(source, "rb") as origin:
                source = -1  # owned by ``origin`` now
                stage_fd = -1
                while block := origin.read(1 << 20):
                    digest.update(block)
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
        finally:
            for descriptor in (source, stage_fd):
                if descriptor >= 0:
                    os.close(descriptor)
        if "sha256:" + digest.hexdigest() != transfer.sha256:
            raise _refuse(
                "landing_failed",
                f"the staged copy changed while it was filed on {self._owner()}; "
                "nothing was saved",
            )

    def _link_no_replace(
        self, scope: sync.WriteScope, received: Path, stage_name: str, name: str
    ) -> str:
        """Link the stage into ``received/`` under the first free name; NEVER replace one.

        ``link(2)`` fails with ``EEXIST`` instead of replacing, so a collision (and two
        pushes racing for one name) gives `` (1)`` and cannot overwrite — including a
        planted symlink or a file the session's agent wrote there, which counts as taken.
        ``sync.replace_at`` is a rename and WOULD replace; it is deliberately not used.
        """
        parent = sync.open_directory(scope, scope.relative_in(received), name)
        try:
            kwargs: dict[str, Any] = {"src_dir_fd": parent, "dst_dir_fd": parent}
            if os.link in os.supports_follow_symlinks:
                kwargs["follow_symlinks"] = False
            for index in range(COLLISION_LIMIT + 1):
                candidate = _candidate(name, index)
                try:
                    os.link(stage_name, candidate, **kwargs)
                except FileExistsError:
                    continue
                except OSError as error:
                    raise _refuse(
                        "landing_failed",
                        f"{self._owner()} could not file the pushed file in that "
                        f"session's scratchpad ({os.strerror(error.errno or errno.EIO)}); "
                        "nothing was saved there",
                    ) from None
                return candidate
        finally:
            os.close(parent)
        raise _refuse(
            "name_taken",
            f"{COLLISION_LIMIT} files named like {_quoted(name)} are already in "
            "that session's received/ folder; pass --name to use another name",
        )

    def _unlink_stage(self, scope: sync.WriteScope, received: Path, stage_name: str) -> None:
        try:
            sync.unlink_at(received, stage_name, scope)
        except (OSError, sync.SyncRefused):
            logger.debug("file push: could not remove stage %s", stage_name, exc_info=True)

    # -- housekeeping -------------------------------------------------------

    def link_closed(self, link: "PeerLink", _reason: str) -> None:
        """Forget a closed link's open transfers. Their parts stay: that is the resume."""
        with self._lock:
            for key, transfer in list(self._transfers.items()):
                if transfer.link_id == str(link.link_id):
                    del self._transfers[key]

    def sweep(self) -> None:
        """Delete staged parts and outgoing clones nobody resumed within a day (start-up)."""
        sweep_stale(self.root)


def sweep_stale(root: Path, *, now: float | None = None) -> None:
    """Age out ``staging/files/*.part`` (a pull's AND a push's) and ``files-out/*.out``."""
    try:
        staging = sync.write_scope(root, files.staging_root(root))
        files._sweep_stale_parts(root, staging, now=now)  # noqa: SLF001
    except sync.SyncRefused:
        pass
    try:
        outgoing = sync.write_scope(root, outgoing_root(root))
        files._sweep_stale_parts(  # noqa: SLF001
            root, outgoing, now=now, directory=outgoing_root(root), suffix=".out"
        )
    except sync.SyncRefused:
        pass


# ---------------------------------------------------------------------------
# The sender: check, clone, push
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedSource:
    """A local file cloned for this device's relay: the token it is asked by, never a path."""

    clone: str
    name: str
    bytes: int


def _source_refusal(shown: str, rule: str) -> MeshRefusal:
    why = files._SENSITIVE_WHY.get(rule, "its name looks like a credential")  # noqa: SLF001
    return _refuse(
        "sensitive",
        f"{shown} is not pushed: {why}, and credential-looking files never leave a device "
        "over the mesh. If it is not a secret, copy it to another name and push that",
    )


def stage_source(source: str, *, name: str | None = None, root: Path | None = None) -> StagedSource:
    """Check a local file and clone it for the relay. Refuses BEFORE any dial.

    The credential vocabulary runs first and on the path as the person wrote it AND as
    it resolves (``supplements.denylist.is_sensitive``): ``~/.ssh/id_rsa``, ``.env``, a
    file in this device's own config dir, a link whose target is any of those. A hard
    link is refused too, for S1's reason: it is a second name for bytes the name checks
    never saw. The clone is made by streaming, never trusting a size taken earlier, and
    is capped at ``files.FILE_MAX_BYTES``.

    The relay reads this clone, and only this clone, from inside its own root: a path
    never crosses the control socket, so the relay is not a way to read an arbitrary file.
    """
    from local_operator.paths import config_dir
    from local_operator.supplements.denylist import is_sensitive

    if os.name == "nt":
        raise _refuse(
            "unsupported_platform", "pushing a file from a Windows device is not supported yet"
        )
    text = str(source or "").strip()
    if not text:
        raise _refuse("source_missing", "name the local file to push")
    shown = files._printable(text)  # noqa: SLF001
    expanded = os.path.expanduser(text)
    rule = is_sensitive(expanded, cwd=os.getcwd())
    if rule:
        raise _source_refusal(shown, rule)
    resolved = os.path.realpath(expanded)
    if not os.path.lexists(expanded):
        raise _refuse("source_missing", f"{shown} does not exist")
    try:
        # NOFOLLOW on the RESOLVED path: the checks above judged this very target, and
        # a swap to a link between the check and the open is refused rather than followed.
        fd = os.open(resolved, os.O_RDONLY | _O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | _O_BINARY)
    except OSError as error:
        if error.errno == errno.ENOENT:
            # A link whose target is gone: ``lexists`` saw the link, the open found nothing.
            # To the person it is a missing path, not a failed open.
            raise _refuse(
                "source_missing", f"{shown} does not exist (it is a link to a file that is gone)"
            ) from None
        raise _refuse(
            "source_unreadable", f"{shown} could not be opened ({error.strerror or error})"
        ) from None
    clone_fd = -1
    clone_path: Path | None = None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _refuse(
                "not_a_file",
                f"{shown} is a folder or a special file, not a plain file; push the files "
                "inside it one at a time",
            )
        if info.st_nlink > 1:
            raise _refuse(
                "hard_linked",
                f"{shown} is not pushed: it is a hard link, so its bytes may belong to a file "
                "this check never saw. Copy it to a new file and push that",
            )
        if info.st_size == 0:
            raise _refuse("empty_file", f"{shown} is empty; there is nothing to push")
        # AN ADVISORY CHECK, BEFORE the clone, the hash and the dial: the size the pad
        # will take (its per-write ceiling) is the real limit, so a file over it is
        # refused here in plain words rather than after the whole transfer machinery has
        # run. The RECEIVER stays the authority (it applies the same pad policy at begin
        # and commit); this only saves the person the wait and tells them the number.
        # ``FILE_MAX_BYTES`` is the transport's internal bound and takes the same sentence.
        if info.st_size > min(pad_ceiling_bytes(), files.FILE_MAX_BYTES):
            raise _refuse("too_large", _too_big(shown, info.st_size))
        # Named as the person typed it (a link called latest.png keeps that name), not as
        # whatever it resolves to.
        chosen = validate_name(name if name else Path(expanded).name)
        base = Path(root) if root is not None else config_dir()
        scope = sync.write_scope(base, outgoing_root(base))
        token = secrets.token_hex(16) + ".out"
        clone_path = outgoing_root(base) / token
        parent = sync.open_directory(scope, scope.relative_in(outgoing_root(base)), token)
        try:
            clone_fd = os.open(
                token,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_BINARY,
                0o600,
                dir_fd=parent,
            )
        finally:
            os.close(parent)
        copied = 0
        with os.fdopen(clone_fd, "wb") as out, os.fdopen(fd, "rb") as origin:
            clone_fd = fd = -1
            while block := origin.read(1 << 20):
                copied += len(block)
                if copied > files.FILE_MAX_BYTES:
                    raise _refuse(
                        "too_large",
                        f"{shown} kept growing while it was being copied, past what one push "
                        "can carry; wait until it stops changing, or make it smaller, then "
                        "push again",
                    )
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        if copied == 0:
            raise _refuse("empty_file", f"{shown} is empty; there is nothing to push")
        return StagedSource(clone=token, name=chosen, bytes=copied)
    except BaseException:
        if clone_path is not None:
            discard_clone(clone_path.name, root=Path(root) if root is not None else None)
        raise
    finally:
        for descriptor in (fd, clone_fd):
            if descriptor >= 0:
                os.close(descriptor)


def discard_clone(token: str, *, root: Path | None = None) -> None:
    """Remove a clone by token. Idempotent; a token is a bare name, never a path."""
    from local_operator.paths import config_dir

    if not _CLONE.fullmatch(token or ""):
        return
    base = Path(root) if root is not None else config_dir()
    try:
        scope = sync.write_scope(base, outgoing_root(base))
        sync.unlink_at(outgoing_root(base), token, scope)
    except (OSError, sync.SyncRefused):
        logger.debug("file push: could not remove clone %s", token, exc_info=True)


def _open_clone(root: Path, token: str) -> tuple[int, int]:
    """The relay's no-follow, single-link, regular open of ITS OWN clone, and its size."""
    if not _CLONE.fullmatch(token or ""):
        raise _refuse("bad_request", "a file push names a staged clone, never a path")
    try:
        scope = sync.write_scope(root, outgoing_root(root))
        fd = sync.open_for_read(outgoing_root(root) / token, scope, nonblock=True)
    except (sync.SyncRefused, OSError):
        raise _refuse(
            "source_missing",
            "the file to push is no longer staged on this device; run the command again",
        ) from None
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size <= 0:
        os.close(fd)
        raise _refuse("source_missing", "the staged file is not usable; run the command again")
    if info.st_size > files.FILE_MAX_BYTES:
        os.close(fd)
        raise _refuse("too_large", "the staged file is over the push limit")
    return fd, info.st_size


class _PushFailed(Exception):
    """A step the pusher should redo once from zero (damage, not a refusal of the push)."""


def push_file(
    server: "RelayServer", *, peer: str, session_id: str, clone: str, name: str
) -> dict[str, Any]:
    """Push the staged clone into ``peer``'s session. Raises :class:`MeshRefusal`.

    Returns the receipt ``{ok, direction, peer, device_id, session_id, name, bytes,
    sha256, attachment, mime, verified, landed: {store, scratchpad}, resumed_bytes}``.
    The clone is ALWAYS removed when this returns or raises: a lost link keeps the
    RECEIVER's verified prefix, which is what the next run resumes, so a stale local
    copy has no use.
    """
    root = Path(server.root)
    try:
        name = validate_name(name)
        device_id = server._resolve_peer(peer)  # noqa: SLF001 — the family's one name resolver
        label = files._printable(server._peer_label(peer))  # noqa: SLF001
        if not session_id:
            raise _refuse(
                "bad_request",
                f"name the session to push into (see `lop network sessions --peer {label}`)",
            )
        fd, size = _open_clone(root, clone)
    except BaseException:
        discard_clone(clone, root=root)
        raise
    try:
        sweep_stale(root)
        sha = files._hash_fd(fd, size)  # noqa: SLF001
        link = server._ensure_link(device_id)  # noqa: SLF001 — the one dial seam
        if link is None:
            raise _refuse(
                "peer_unreachable",
                f"{label} cannot be reached from this device right now, so no file was "
                "pushed; check it with `lop network peers` or `lop network doctor`",
            )
        if wire.MESH_FILE_PUT_V1 not in link.capabilities:
            # NEVER A FALLBACK: the route this replaces (base64 through the model) is the
            # one that corrupted bytes, so an old peer gets a named remedy, not a detour.
            raise _refuse(
                "predates_file_transfer",
                f"{label} does not support receiving files yet; update it from here with "
                f"`lop network update {label}` (or run `lop update` on it), then push again",
            )
        asker = files._Asker(  # noqa: SLF001
            server,
            link,
            label,
            session_id,
            {},
            op="net_file_put",
            capability="prompt",
            verb="push",
        )
        resumed = 0
        receipt: dict[str, Any] | None = None
        mime = files._mime_for(name)  # noqa: SLF001
        for attempt in (1, 2):
            try:
                receipt = _push_once(
                    asker, fd, size, sha, name, mime, restart=attempt == 2, first=attempt == 1
                )
            except _PushFailed as failure:
                if attempt == 1:
                    # ONE RETRY FROM ZERO (S1's rule): a single damaged chunk should not
                    # need a human; a second failure means the damage is not transient.
                    logger.info(
                        "file push to %s failed verification (%s); retrying", label, failure
                    )
                    continue
                raise _refuse(
                    "integrity_failed",
                    f"the copy {label} received did not match the file you sent, so nothing "
                    "was saved there. Push again; if it keeps happening, the file may be "
                    "changing while it is sent, or the connection is damaging data",
                ) from None
            resumed = receipt.pop("resumed_bytes")
            break
        if receipt is None:  # pragma: no cover - the second failure above raises
            raise _refuse(
                "integrity_failed", f"{label} did not confirm the file; nothing was saved"
            )
        attachment = str(receipt.get("attachment") or "")
        landed_name = files._printable(str(receipt.get("name") or name))  # noqa: SLF001
        if (
            str(receipt.get("sha256") or "") != sha
            or int(receipt.get("bytes") or -1) != size
            or not re.fullmatch(r"[0-9a-f]{32}", attachment)
        ):
            raise _refuse("peer_refused", f"{label} confirmed a different file than the one sent")
        return {
            "ok": True,
            "direction": "push",
            "peer": label,
            "device_id": device_id,
            "session_id": session_id,
            "name": landed_name,
            "requested_name": name,
            "bytes": size,
            "sha256": sha,
            "attachment": attachment,
            "mime": str(receipt.get("mime") or mime),
            "verified": True,
            "landed": {
                "store": f"attachment:{attachment}",
                "scratchpad": files._printable(
                    str(receipt.get("scratchpad") or "")
                ),  # noqa: SLF001
            },
            "resumed_bytes": resumed,
            **(
                {"warning": files._printable(str(receipt["warning"]))}
                if receipt.get("warning")
                else {}
            ),  # noqa: SLF001
        }
    finally:
        os.close(fd)
        discard_clone(clone, root=root)


def _push_once(
    asker: Any,
    fd: int,
    size: int,
    sha: str,
    name: str,
    mime: str,
    *,
    restart: bool,
    first: bool,
) -> dict[str, Any]:
    """One begin → chunks → commit. ``_PushFailed`` means "redo from zero", nothing else."""
    begun = asker.ask(phase="begin", name=name, bytes=size, sha256=sha, mime=mime, restart=restart)
    transfer_id = str(begun.get("transfer_id") or "")
    try:
        have = int(begun.get("have_bytes") or 0)
    except (TypeError, ValueError):
        have = -1
    if not _TRANSFER.fullmatch(transfer_id) or have < 0 or have > size:
        raise _refuse("peer_refused", f"{asker.label} answered something this build cannot read")
    if have:
        # NEVER TRUST A PREFIX NOBODY VERIFIED: the receiver's part is only the start of
        # THIS file if its digest says so. A mismatch restarts it from zero.
        if files._hash_fd(fd, have) != str(begun.get("have_sha256") or ""):  # noqa: SLF001
            if restart:
                raise _PushFailed("the receiver's staged prefix did not match after a restart")
            raise _PushFailed("the receiver's staged prefix is not this file's")
    resumed = have if first else 0
    asker.staged = have
    offset = have
    while offset < size:
        span = files._read_span(fd, offset, min(PUT_CHUNK_BYTES, size - offset))  # noqa: SLF001
        if not span:
            raise _refuse(
                "source_changed", "the staged file changed while it was being pushed; push again"
            )
        try:
            ack = asker.ask(
                phase="chunk",
                transfer_id=transfer_id,
                offset=offset,
                data=base64.b64encode(span).decode("ascii"),
                chunk_digest=sync.sha256_bytes(span),
            )
        except MeshRefusal as refusal:
            if refusal.code == "chunk_corrupt":
                raise _PushFailed(refusal.sentence) from None
            raise
        offset += len(span)
        if int(ack.get("have_bytes", -1)) != offset:
            raise _PushFailed(f"the receiver staged {ack.get('have_bytes')} bytes, not {offset}")
        asker.staged = offset
    try:
        done = asker.ask(phase="commit", transfer_id=transfer_id)
    except MeshRefusal as refusal:
        if refusal.code == "integrity_failed":
            raise _PushFailed(refusal.sentence) from None
        raise
    done["resumed_bytes"] = resumed
    return done


def local_push_handler(server: "RelayServer") -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The ``session_file_push`` local op: the CLI's frame carries names and a clone token."""

    def _handle(frame: dict[str, Any]) -> dict[str, Any]:
        return push_file(
            server,
            peer=str(frame.get("peer") or ""),
            session_id=str(frame.get("session_id") or ""),
            clone=str(frame.get("clone") or ""),
            name=str(frame.get("name") or ""),
        )

    return _handle


def install(server: "RelayServer") -> None:
    """Register ``net_file_put`` (slow: a commit hashes and copies up to 256 MiB) and the verb."""
    service = _PutService(server)
    server.register_ops(
        {"net_file_put": service.handle},
        local_handlers={"session_file_push": local_push_handler(server)},
        slow={"net_file_put": PUT_OP_DEADLINE_S},
        # The start-up sweep: parts and clones older than a day belong to a transfer
        # nobody will resume, and nothing else is guaranteed to run at relay start.
        on_start={"file-put-sweep": service.sweep},
        # A closed link's open pushes stop counting at once; their parts are the resume.
        on_link_closed={"file-put-links": service.link_closed},
    )
