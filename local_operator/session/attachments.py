"""Content-addressed store for message attachments (images and other media).

Transcripts reference images by base64 inline in ``transcript.jsonl``. On a
screenshot-heavy install that payload dominates the session store — measured
at 102 of 134 MB (76%) across 142 real sessions — and it is the single most
redundant data on the disk:

- **Base64 inflation.** One third of every stored image byte is encoding
  overhead; the decoded bytes are 25% smaller before anything else happens.
- **Cross-session duplication.** The same screenshot is re-stored by every
  session that pasted or captured it. Measured: 434 image references reduced
  to 355 unique images, ~20 MB of exact duplicates.

This module is the answer. ``<config>/attachments/<digest>.bin`` holds each
unique image ONCE, named by the sha256 of its decoded bytes, with a small
``<digest>.json`` sidecar carrying the mime type. A transcript row then
carries a reference — ``{"type": "image", "attachment": "<digest>",
"mime_type": ...}`` — instead of the payload. At the measured ratios this
takes the session store from 134 MB to ~52 MB, with the saving growing
faster than the store itself as duplicates accumulate.

Two properties make this safe where the old retention ceilings were not:

- **Nothing is ever deleted.** There is no eviction, no sweep, no ceiling.
  An attachment lives for as long as any transcript references it, and after
  that too — reclaiming orphaned bytes is a user's explicit choice, exactly
  like session transcripts themselves.
- **Reads are fully backward compatible.** A row carrying inline ``data``
  loads exactly as before, so transcripts written by older builds, exports,
  and any external tool that reads the JSONL directly all keep working.
  Re-attaching the inline bytes on load (rather than rewriting the file)
  would break the dedup the store exists for, so rows are externalized on
  write only.

The store deliberately does NOT reuse the spill store (``tools/spill.py``):
spill is LRU-evicted under a byte ceiling and is allowed to forget content
a transcript still references, which is exactly the failure this work
exists to remove from the session store.

The OUTPUT half of the attachment contract rides the SAME store and the same
digests, deliberately — one mechanism, two directions. A tool that produces
binary media (a generated image, a fetched video) registers the bytes once
through :func:`cache_media` and hands the transcript a pointer-shaped
``AttachmentContent`` block instead of bytes; every surface already knows how
to resolve a digest, so a second transport would be duplicate plumbing with a
second set of failure modes. The properties above are exactly what generated
media needs: never evicted (a transcript that references a video must keep
resolving it), deduplicated across sessions, and readable by anything that
can read a file. What moves between machines is the config dir; a session
moved WITHOUT it degrades to the block's ``source_url`` or to a surface's own
unavailable state — never to a broken row.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import secrets
import stat as _stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.paths import config_dir

_O_BINARY = getattr(os, "O_BINARY", 0)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.harness.types import AttachmentContent

logger = logging.getLogger(__name__)

#: Directory under the config dir holding deduplicated attachment content.
ATTACHMENTS_DIRNAME = "attachments"

#: Characters of the hex digest used for file names. 32 hex chars is 128
#: bits — collision-free for any realistic store, and short enough that a
#: transcript reference is a rounding error next to the payload it replaced.
_DIGEST_CHARS = 32

#: Ceiling for one composer upload, in DECODED bytes. 32 MB matches
#: Anthropic's per-request limit — the tightest native document limit in the
#: capability table — but that is a STORAGE bound, not native eligibility:
#: base64 inflates 4/3, so a file at this ceiling encodes to ~44 MB and does
#: NOT fit Anthropic's 32 MB request as a native part. The delivery policy
#: (``providers/documents.py``) compares the encoded size and the per-request
#: total, and extracts instead; this cap only bounds what one upload may
#: store and how much the upload body may carry.
MAX_ATTACHMENT_UPLOAD_BYTES = 32 * 1024 * 1024

#: Suffix → MIME for the text-ish types the upload route classifies. CONTENT
#: decides first (a PDF is a PDF whatever it is called); the suffix is the
#: fallback for text, where no portable magic number exists. Deliberately a
#: closed set: everything else is ``application/octet-stream``, because a
#: guessed text MIME would make a binary file eligible for text extraction.
_TEXT_MIME_BY_SUFFIX = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".py": "text/x-python",
    ".log": "text/plain",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".html": "text/html",
    ".htm": "text/html",
    ".xml": "application/xml",
}


def sniff_document_mime(raw: bytes, name: str | None = None) -> str:
    """The MIME an uploaded attachment is stored as, decided from the BYTES.

    The client's declared type is never consulted: a browser's ``File.type``
    comes from the operating system's extension table and is wrong for
    renamed files, which is exactly the case that matters — a PDF behind a
    ``.txt`` name must still reach a provider's native document path.

    PDF is the only format with a magic number this store needs to recognise
    (delivery treats it specially); text has no portable magic, so the
    SUFFIX is consulted for the closed text set and everything else is
    opaque. The order is the contract: content first, suffix second.
    """
    if raw[:5] == b"%PDF-":
        return "application/pdf"
    suffix = Path(str(name or "")).suffix.lower()
    return _TEXT_MIME_BY_SUFFIX.get(suffix, "application/octet-stream")


#: Supported on-disk ``encoding`` and ``tier`` values written in ``<digest>.json``.
#: Unknown values fail closed on read so a build never serves compressed bytes
#: from a future format as if they were raw.
_VALID_ENCODINGS = frozenset({"raw", "zstd"})
_VALID_TIERS = frozenset({"raw", "lossless", "lossy"})
_SHA256_HEX_CHARS = 64
#: Upper bound on one zstd-decompressed attachment payload (matches the 256 MiB
#: mesh file pull ceiling) so a corrupted/malicious frame cannot OOM readers.
_MAX_ZSTD_DECODED_BYTES = 256 * 1024 * 1024


def _is_valid_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _SHA256_HEX_CHARS
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically publish ``data`` to ``target`` via an ``O_EXCL`` sibling temp."""
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
    created = False
    try:
        fd = os.open(tmp, flags, 0o600)
        created = True
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
        finally:
            os.close(fd)
        os.replace(tmp, target)
        created = False
    finally:
        if created:
            try:
                tmp.unlink()
            except OSError:
                pass


@dataclass(frozen=True)
class AttachmentRef:
    """The reference a transcript row carries in place of inline base64."""

    digest: str
    mime_type: str
    bytes: int  # decoded bytes — what the reference stands in for


@dataclass(frozen=True)
class BlobDescriptor:
    """Single-source description of one stored attachment blob on disk.

    ``digest`` remains the immutable 32-hex sha256 of the ORIGINAL bytes so no
    transcript, Library, or Ask reference ever changes when Tier 1 compresses a
    blob. ``expected_disk_sha256`` holds the full 64-hex ``stored_sha256`` of
    the bytes physically stored in ``path`` when present in ``<digest>.json``,
    or falls back to the legacy 32-hex logical ``digest`` prefix for raw blobs.
    """

    path: Path
    mime_type: str
    expected_disk_sha256: str
    encoding: str
    size_bytes: int
    tier: str
    original_mime_type: str | None = None
    original_bytes: int | None = None
    compressed_at: float | None = None
    skip_tier1: str | None = None

    def matches_disk_sha256(self, computed_hex: str) -> bool:
        """True when full 64-hex ``computed_hex`` satisfies this descriptor."""
        if len(self.expected_disk_sha256) == _SHA256_HEX_CHARS:
            return computed_hex == self.expected_disk_sha256
        return computed_hex[:_DIGEST_CHARS] == self.expected_disk_sha256


def attachment_digest(raw: bytes) -> str:
    """Name bytes without publishing them (e.g. while validating a staged turn)."""
    return hashlib.sha256(raw).hexdigest()[:_DIGEST_CHARS]


def attachments_dir() -> Path:
    """Directory holding the store. Resolved per call, never cached:
    ``config_dir()`` reads the environment on every call precisely so tests
    can relocate it after import."""
    return config_dir() / ATTACHMENTS_DIRNAME


def store_for_transcript_dir(directory: str | Path) -> AttachmentStore:
    """The store that OWNED the journal in ``directory``, derived from its path.

    ``directory`` is a session directory — the one holding ``transcript.jsonl``,
    i.e. ``<cfg>/sessions/<id>``. A journal written there was written by a
    process whose config dir was ``<cfg>``, because that is the only place
    ``Transcript`` externalizes to (``AttachmentStore()`` ==
    ``config_dir()/attachments``). So ``<cfg>/attachments`` is the writer's
    store **by construction**, independent of what ``config_dir()`` resolves to
    in the process doing the reading.

    That independence is the whole point, and it is why this is a path
    computation rather than the env default. Two readers know the config dir
    that OWNS the transcript they are reading without being the writer: the
    sidebar's saved-preview reader and the attached viewer's cold replay. For
    them the env default happens to be the same directory in every shipped
    caller today, which is exactly the kind of unstated coincidence that let a
    second, wrong root live beside this one before (#694 — a per-session root
    that nothing writes to, so every reference resolved to ``None`` and a
    live screenshot replayed as "image unavailable"). One definition keeps the
    readers and the write path from drifting apart again.

    NEVER root this at the session directory itself: nothing ever writes under
    ``<cfg>/sessions/<id>``, so a store there can only return ``None``.
    """
    return AttachmentStore(Path(directory).parent.parent / ATTACHMENTS_DIRNAME)


class AttachmentStore:
    """Content-addressed binary store under the config dir.

    Instantiate per transcript directory; ``root`` is injectable for tests
    and for callers that resolve the config dir themselves.
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root if self._root is not None else attachments_dir()

    # -- paths -------------------------------------------------------------

    @staticmethod
    def _is_valid_digest(digest: str) -> bool:
        return len(digest) == _DIGEST_CHARS and all(c in "0123456789abcdef" for c in digest)

    @staticmethod
    def _shard_writes_enabled() -> bool:
        return os.environ.get("LOP_SHARD_ATTACHMENTS") == "1"

    def _flat_content_path(self, digest: str) -> Path:
        return self.root / f"{digest}.bin"

    def _sharded_content_path(self, digest: str) -> Path:
        return self.root / digest[:2] / f"{digest}.bin"

    def _flat_meta_path(self, digest: str) -> Path:
        return self.root / f"{digest}.json"

    def _sharded_meta_path(self, digest: str) -> Path:
        return self.root / digest[:2] / f"{digest}.json"

    def _flat_peaks_path(self, digest: str) -> Path:
        return self.root / f"{digest}.peaks.json"

    def _sharded_peaks_path(self, digest: str) -> Path:
        return self.root / digest[:2] / f"{digest}.peaks.json"

    def _write_content_path(self, digest: str) -> Path:
        """Writers stay flat in Release N so older live runtimes read safely.

        Set ``LOP_SHARD_ATTACHMENTS=1`` in tests/benchmarks to exercise sharded
        ``<root>/<digest[:2]>/<digest>.bin`` writes.
        """
        if self._shard_writes_enabled() and self._is_valid_digest(digest):
            return self._sharded_content_path(digest)
        return self._flat_content_path(digest)

    def _write_meta_path(self, digest: str) -> Path:
        if self._shard_writes_enabled() and self._is_valid_digest(digest):
            return self._sharded_meta_path(digest)
        return self._flat_meta_path(digest)

    def _content_path(self, digest: str) -> Path:
        """Read-side resolution: check ``<root>/<digest[:2]>/<digest>.bin`` first, then flat."""
        if self._is_valid_digest(digest):
            sharded = self._sharded_content_path(digest)
            if sharded.is_file():
                return sharded
        return self._flat_content_path(digest)

    def _meta_path(self, digest: str) -> Path:
        if self._is_valid_digest(digest):
            sharded = self._sharded_meta_path(digest)
            if sharded.is_file():
                return sharded
        return self._flat_meta_path(digest)

    def _peaks_path(self, digest: str) -> Path:
        """Waveform sidecar path: sharded if present, else flat ``<root>/<digest>.peaks.json``."""
        if self._is_valid_digest(digest):
            sharded = self._sharded_peaks_path(digest)
            if sharded.is_file():
                return sharded
        return self._flat_peaks_path(digest)

    def path_for(self, digest: str) -> Path:
        """The content file ``digest`` names — sharded ``<ab>/<digest>.bin`` if present, else flat.

        The naming rule, exposed rather than re-spelled: callers that must
        NAME the file a digest addresses (the request-side attachment hints,
        ``session/attachment_hints.py``) should read it from here, so a second
        copy of the ``.bin`` convention cannot drift from this one. Does not
        require existence — when neither exists it returns the flat path, and
        a caller that needs the bytes actually there reads through :meth:`get`
        and degrades on ``None``.
        """
        return self._content_path(digest)

    def has(self, digest: str) -> bool:
        """Fast stat-only existence check for both content blob and metadata sidecar."""
        if not self._is_valid_digest(digest):
            return False
        sharded_bin = self._sharded_content_path(digest)
        if sharded_bin.is_file() and self._sharded_meta_path(digest).is_file():
            return True
        return self._flat_content_path(digest).is_file() and self._flat_meta_path(digest).is_file()

    def size_for(self, digest: str) -> int | None:
        """Return byte length of the stored blob for ``digest`` via ``stat``, or ``None``."""
        if not self._is_valid_digest(digest):
            return None
        try:
            return self._content_path(digest).stat().st_size
        except OSError:
            return None

    # -- write -------------------------------------------------------------

    def put(self, data_b64: str, mime_type: str) -> AttachmentRef | None:
        """Store base64 ``data_b64`` and return its reference.

        ``None`` is a normal outcome, not an error: undecodable input, a
        read-only home directory, or a full disk all land here, and the
        caller's contract is to keep the inline base64 in the transcript —
        strictly worse on disk, never wrong to read. Raising instead would
        turn a degraded store into a failed message append.

        Writing the same image twice is idempotent: the digest is the
        identity, so the second write is a no-op that costs a hash and a
        stat. That is the dedup the store exists for.
        """
        try:
            raw = base64.b64decode(data_b64, validate=False)
        except (ValueError, TypeError):
            return None
        return self.put_bytes(raw, mime_type)

    def _reuse_existing_blob(self, digest: str) -> BlobDescriptor | None:
        """Confirm ``digest`` has valid ``.bin`` + ``.json`` and refresh both mtimes.

        Returns the valid :class:`BlobDescriptor` when both files exist, pass
        sidecar validation, and survive mtime refresh; returns ``None`` if
        either file is missing/invalid (e.g. concurrent ``.json``-first GC
        unlink) so callers republish atomically.
        """
        pair = self._blob_paths(digest)
        if pair is None:
            return None
        desc = self.describe_blob(digest)
        if desc is None or desc.path != pair[0]:
            return None
        content_path, meta_path = pair
        # Refresh `.bin` before `.json`: if GC already unlinked `.json`,
        # touching `.json` raises FileNotFoundError and triggers full republish,
        # while touching `.bin` first makes GC's pre-`.bin` re-stat abort.
        for path in (content_path, meta_path):
            try:
                os.utime(path, None)
            except FileNotFoundError:
                return None
            except OSError:
                if not path.is_file():
                    return None
        return desc

    def put_bytes(self, raw: bytes, mime_type: str) -> AttachmentRef | None:
        """Store decoded ``raw`` bytes and return their reference.

        The bytes-in counterpart of :meth:`put`, for producers that already
        hold decoded media — a generated image, a fetched video — and would
        otherwise pay a base64 round-trip only for this side to undo it.
        Same contract as :meth:`put` in every other respect: content-addressed,
        idempotent, ``None`` on any failure, never raises.
        """
        if not raw:
            return None
        digest = attachment_digest(raw)
        if self._reuse_existing_blob(digest) is None:
            existing = self._content_path(digest)
            if existing.is_file():
                # Keep the `.json` sidecar co-located with an already-present
                # `.bin` (e.g. mixed sharded/flat layout or sidecarless crash /
                # `.json`-first GC race) so `has(digest)` and `describe_blob`
                # always find both files in the same directory.
                content = existing
                meta_path = existing.with_suffix(".json")
            else:
                content = self._write_content_path(digest)
                meta_path = self._write_meta_path(digest)
            try:
                # Publish content BEFORE the sidecar, both atomically via O_EXCL
                # temp + os.replace: a sidecar pointing at absent content would
                # resolve to nothing on read, and atomic renames prevent partial
                # reads or racing a `.json`-first orphan GC unlink.
                _atomic_write_bytes(content, raw)
                meta = {"digest": digest, "mime_type": mime_type, "bytes": len(raw)}
                _atomic_write_bytes(meta_path, json.dumps(meta).encode("utf-8"))
            except OSError as exc:
                logger.debug("attachment store: cannot write %s: %s", digest, exc)
                return None
        return AttachmentRef(digest=digest, mime_type=mime_type, bytes=len(raw))

    def adopt_file(
        self,
        staged: Path,
        mime_type: str,
        *,
        expected_sha256: str,
        logical_digest: str | None = None,
        tier: str | None = None,
    ) -> AttachmentRef | None:
        """Move an already-written file into the store, verified; ``None`` on mismatch.

        The FILE counterpart of :meth:`put_bytes`, for a mesh file pull
        (``network/files.py``) whose payload can be up to 256 MiB: holding it in
        memory to call ``put_bytes`` is the allocation the pull exists to avoid. So
        the bytes are hashed STREAMED, and the staged file is RENAMED into place, which
        also means the content never exists in the store half-written.

        ``expected_sha256`` is the full 64-hex digest the sender announced before any
        byte moved. A file that does not hash to it is NOT adopted (the caller deletes
        it): the store is content-addressed by the first 32 hex of that digest (or
        ``logical_digest`` when adopting a Tier-1 ``tier="lossy"`` transcoded image
        whose on-disk bytes hash to ``stored_sha256``), so adopting a mismatch would
        file wrong bytes under a name that promises others.
        Same order as ``put_bytes``: content first, then atomic sidecar, so a crash
        between them leaves unused content rather than a sidecar naming nothing.
        ``staged`` must be on the store's filesystem (the relay stages under the same
        config root) — a cross-device rename fails and returns ``None``.
        """
        try:
            digest_full = hashlib.sha256()
            size = 0
            with Path(staged).open("rb") as handle:
                while True:
                    block = handle.read(1 << 20)
                    if not block:
                        break
                    size += len(block)
                    digest_full.update(block)
        except OSError as exc:
            logger.debug("attachment store: cannot read staged %s: %s", staged, exc)
            return None
        hexdigest = digest_full.hexdigest()
        if size == 0 or hexdigest != str(expected_sha256).removeprefix("sha256:"):
            return None
        natural_digest = hexdigest[:_DIGEST_CHARS]
        is_lossy_alias = False
        if logical_digest is not None:
            if not self._is_valid_digest(logical_digest):
                return None
            if logical_digest != natural_digest:
                if tier != "lossy":
                    return None
                is_lossy_alias = True
            digest = logical_digest
        else:
            if tier is not None and tier not in _VALID_TIERS:
                return None
            digest = natural_digest

        existing_desc = self._reuse_existing_blob(digest)
        # Only reuse an existing blob when its physical `.bin` bytes already
        # match the verified staged payload (`raw` encoding + matching sha256);
        # otherwise callers like `lop network files pull --out` that read
        # `path_for(digest)` directly would see mismatched (e.g. zstd) bytes.
        if (
            existing_desc is not None
            and existing_desc.encoding == "raw"
            and existing_desc.matches_disk_sha256(hexdigest)
        ):
            try:
                Path(staged).unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("attachment store: cannot remove redundant staged %s: %s", staged, exc)
            return AttachmentRef(digest=digest, mime_type=mime_type, bytes=size)

        existing = self._content_path(digest)
        if existing.is_file():
            # Keep the `.json` sidecar co-located with an already-present `.bin`
            # so flat/sharded mixed layouts stay readable by ``has(digest)`` and
            # ``describe_blob(digest)``.
            content = existing
            meta_path = existing.with_suffix(".json")
        else:
            content = self._write_content_path(digest)
            meta_path = self._write_meta_path(digest)
        try:
            content.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.replace(staged, content)
            # Refresh mtime on the adopted `.bin` so a previously staged file
            # gets a fresh 24h orphan-grace window immediately on landing.
            try:
                os.utime(content, None)
            except OSError:
                pass
            meta: dict[str, Any] = {"digest": digest, "mime_type": mime_type, "bytes": size}
            if is_lossy_alias or tier == "lossy":
                meta.update(
                    {
                        "encoding": "raw",
                        "stored_sha256": hexdigest,
                        "tier": "lossy",
                    }
                )
            _atomic_write_bytes(meta_path, json.dumps(meta).encode("utf-8"))
        except OSError as exc:
            logger.debug("attachment store: cannot adopt %s: %s", digest, exc)
            return None
        return AttachmentRef(digest=digest, mime_type=mime_type, bytes=size)

    def locate(self, data_b64: str, mime_type: str) -> AttachmentRef | None:
        """The reference for bytes the store is EXPECTED to already hold.

        The read-only sibling of :meth:`put`, for callers that report where a
        stored image lives (:mod:`local_operator.session.attachment_hints`)
        without being allowed to populate the store as a side effect — a
        request render runs per provider step and beside every token count, so
        a write here would churn the operator's store on paths that are meant
        to be pure functions of the conversation.

        ``None`` means the file (or its sidecar) is not there, which is the
        same normal, degraded outcome :meth:`put` returns ``None`` for: the
        caller omits the reference rather than naming a path that dangles.
        The file's own integrity check is :meth:`get_bytes`'s — a bit-rotted
        or hand-rewritten file fails its digest there and reads as missing
        here too, so a path this returns always addresses the bytes it is
        standing for.
        """
        try:
            raw = base64.b64decode(data_b64, validate=False)
        except (ValueError, TypeError):
            return None
        if not raw:
            return None
        digest = hashlib.sha256(raw).hexdigest()[:_DIGEST_CHARS]
        if self.get_bytes(digest) is None:
            return None
        return AttachmentRef(digest=digest, mime_type=mime_type, bytes=len(raw))

    # -- waveform peaks ----------------------------------------------------

    def get_peaks(self, digest: str) -> dict[str, Any] | None:
        """The waveform payload for ``digest``, or ``None``.

        Reads the ``<digest>.peaks.json`` sidecar and validates its shape
        (``{version, bars, peaks}`` with exactly ``bars`` finite numbers).
        ``None`` means "this artifact has no waveform on this machine" — a
        BYOK-era artifact stored before peaks existed, a host without the
        optional decoder at creation time, or a damaged sidecar — and every
        consumer degrades to its no-waveform state rather than raising, the
        same contract ``get`` states for bytes. Does NOT compute a waveform:
        decoding belongs to artifact creation, never to a render/read loop
        (see ``audiogen.peaks``).
        """
        try:
            payload = json.loads(self._peaks_path(digest).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        peaks = payload.get("peaks")
        bars = payload.get("bars")
        version = payload.get("version")
        if not isinstance(peaks, list) or not isinstance(bars, int) or isinstance(bars, bool):
            return None
        if bars <= 0 or len(peaks) != bars or not isinstance(version, int):
            return None
        values: list[float] = []
        for value in peaks:
            if isinstance(value, bool) or not isinstance(value, int | float):
                return None
            number = float(value)
            if number != number or number in (float("inf"), float("-inf")):
                return None
            values.append(number)
        return {"version": version, "bars": bars, "peaks": values}

    def put_peaks(self, digest: str, peaks: list[float]) -> bool:
        """Write the ``<digest>.peaks.json`` sidecar for ``digest``.

        The caller supplies the raw bar list; the payload envelope
        (``{version, bars, peaks}``) comes from ``audiogen.peaks`` — one
        spelling for the sidecar and the waveform route. Idempotent (the
        digest names the content the peaks summarise) and never raises: a
        read-only home or a full disk degrades to "no waveform", exactly
        like ``put_bytes``'s own failure contract. Returns whether the
        sidecar is now on disk.
        """
        if self._peaks_path(digest).exists():
            return True
        path = (
            self._sharded_peaks_path(digest)
            if self._shard_writes_enabled() and self._is_valid_digest(digest)
            else self._flat_peaks_path(digest)
        )
        try:
            from local_operator.audiogen.peaks import (
                peaks_payload,  # lazy: keep this module lean
            )

            payload = peaks_payload(list(peaks))
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Same write order rule as ``put_bytes``: the sidecar is written
            # whole (one small JSON blob), so a crash leaves either the file
            # or nothing, never a truncated read worth guarding against.
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError as exc:
            logger.debug("attachment store: cannot write peaks for %s: %s", digest, exc)
            return False
        return True

    def _blob_paths(self, digest: str) -> tuple[Path, Path] | None:
        """Co-located ``(content_path, meta_path)`` across sharded and flat layouts."""
        if not self._is_valid_digest(digest):
            return None
        sharded_bin = self._sharded_content_path(digest)
        sharded_meta = self._sharded_meta_path(digest)
        if sharded_bin.is_file() and sharded_meta.is_file():
            return sharded_bin, sharded_meta
        flat_bin = self._flat_content_path(digest)
        flat_meta = self._flat_meta_path(digest)
        if flat_bin.is_file() and flat_meta.is_file():
            return flat_bin, flat_meta
        # Fallback for mixed legacy layouts where only one half was sharded.
        content = self._content_path(digest)
        meta = self._meta_path(digest)
        if content.is_file() and meta.is_file():
            return content, meta
        return None

    def describe_blob(
        self, digest: str, *, default_mime: str = "application/octet-stream"
    ) -> BlobDescriptor | None:
        """Resolve on-disk layout, integrity expectation, and encoding for ``digest``.

        Returns ``None`` on invalid digest, missing files, damaged sidecars,
        unknown ``encoding``/``tier``, or malformed ``stored_sha256``. Every
        direct ``.bin`` reader should consult this helper rather than
        re-implementing hash or sidecar parsing.
        """
        pair = self._blob_paths(digest)
        if pair is None:
            return None
        content_path, meta_path = pair
        try:
            st = content_path.stat()
            if not _stat.S_ISREG(st.st_mode):
                return None
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        raw_encoding = meta.get("encoding", "raw")
        if not isinstance(raw_encoding, str) or raw_encoding not in _VALID_ENCODINGS:
            logger.warning("attachment store: unsupported encoding %r for %s", raw_encoding, digest)
            return None
        raw_tier = meta.get("tier", "raw")
        if not isinstance(raw_tier, str) or raw_tier not in _VALID_TIERS:
            logger.warning("attachment store: unsupported tier %r for %s", raw_tier, digest)
            return None
        stored_sha256 = meta.get("stored_sha256")
        if stored_sha256 is not None:
            if not _is_valid_sha256_hex(stored_sha256):
                logger.warning("attachment store: invalid stored_sha256 for %s", digest)
                return None
            expected_disk_sha256 = str(stored_sha256)
        else:
            # Compressed or transcoded blobs MUST carry an explicit 64-hex
            # stored_sha256 because their on-disk bytes no longer hash to the
            # original 32-hex logical digest.
            if raw_encoding != "raw" or raw_tier != "raw":
                logger.warning(
                    "attachment store: missing stored_sha256 for non-raw blob %s", digest
                )
                return None
            expected_disk_sha256 = digest
        mime_raw = meta.get("mime_type")
        mime_type = str(mime_raw) if mime_raw is not None else default_mime
        orig_mime_raw = meta.get("original_mime_type")
        orig_mime = str(orig_mime_raw) if isinstance(orig_mime_raw, str) and orig_mime_raw else None
        orig_bytes_raw = meta.get("original_bytes")
        orig_bytes = (
            int(orig_bytes_raw)
            if isinstance(orig_bytes_raw, int)
            and not isinstance(orig_bytes_raw, bool)
            and orig_bytes_raw >= 0
            else None
        )
        comp_at_raw = meta.get("compressed_at")
        comp_at = (
            float(comp_at_raw)
            if isinstance(comp_at_raw, (int, float)) and not isinstance(comp_at_raw, bool)
            else None
        )
        skip_raw = meta.get("skip_tier1")
        skip_tier1 = str(skip_raw) if isinstance(skip_raw, str) and skip_raw else None
        return BlobDescriptor(
            path=content_path,
            mime_type=mime_type,
            expected_disk_sha256=expected_disk_sha256,
            encoding=raw_encoding,
            size_bytes=st.st_size,
            tier=raw_tier,
            original_mime_type=orig_mime,
            original_bytes=orig_bytes,
            compressed_at=comp_at,
            skip_tier1=skip_tier1,
        )

    def _read_verified(self, digest: str, *, default_mime: str) -> tuple[bytes, str] | None:
        """Read, hash-verify, and transparently decode one stored blob."""
        desc = self.describe_blob(digest, default_mime=default_mime)
        if desc is None:
            return None
        try:
            raw = desc.path.read_bytes()
        except OSError:
            return None
        disk_sha = hashlib.sha256(raw).hexdigest()
        if not desc.matches_disk_sha256(disk_sha):
            logger.warning("attachment store: digest mismatch for %s", digest)
            return None
        if desc.encoding == "zstd":
            from local_operator.session.compression import zstd_decoder

            decoder = zstd_decoder()
            if decoder is None:
                logger.warning("attachment store: no zstd decoder available for %s", digest)
                return None
            try:
                with decoder.ZstdFile(io.BytesIO(raw), "rb") as stream:
                    decoded = stream.read(_MAX_ZSTD_DECODED_BYTES + 1)
            except Exception as exc:  # noqa: BLE001 - corrupt zstd degrades cleanly
                logger.warning("attachment store: zstd decode failed for %s: %s", digest, exc)
                return None
            if len(decoded) > _MAX_ZSTD_DECODED_BYTES:
                logger.warning("attachment store: zstd blob %s exceeded decode cap", digest)
                return None
            if desc.tier == "lossless":
                if hashlib.sha256(decoded).hexdigest()[:_DIGEST_CHARS] != digest:
                    logger.warning(
                        "attachment store: lossless decoded digest mismatch for %s", digest
                    )
                    return None
                if desc.original_bytes is not None and len(decoded) != desc.original_bytes:
                    logger.warning(
                        "attachment store: lossless decoded length mismatch for %s", digest
                    )
                    return None
            return decoded, desc.mime_type
        return raw, desc.mime_type

    # -- read --------------------------------------------------------------

    def get(self, digest: str) -> tuple[str, str] | None:
        """``(base64 data, mime_type)`` for ``digest``, or ``None``.

        ``None`` means the reference is unresolvable — an interrupted write
        or a store the user pruned by hand. Callers must treat that as
        ordinary and degrade to a placeholder, never raise: a resumed
        session must survive a missing attachment the same way it survives a
        dropped malformed transcript line.
        """
        resolved = self._read_verified(digest, default_mime="image/png")
        if resolved is None:
            return None
        raw, mime_type = resolved
        return base64.b64encode(raw).decode("ascii"), mime_type

    def mime_type_for(self, digest: str) -> str | None:
        """Read retained MIME metadata without loading a whole media object.

        A chunked session-media reader still validates the content hash itself;
        this is metadata, not proof of integrity or permission to read a digest.
        Keep sidecar addressing here so bounded readers cannot invent a second
        store layout or silently relabel an unknown-type WebM as MP4.
        """
        if len(digest) != _DIGEST_CHARS or any(char not in "0123456789abcdef" for char in digest):
            return None
        try:
            meta = json.loads(self._meta_path(digest).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        return str(meta.get("mime_type", "application/octet-stream"))

    def get_bytes(self, digest: str) -> tuple[bytes, str] | None:
        """``(decoded bytes, mime_type)`` for ``digest``, or ``None``.

        The bytes-out counterpart of :meth:`get`, for consumers that would
        immediately decode its base64 anyway — the TUI's artifact-image mount,
        the mobile image endpoint. Same degradation contract in every other
        respect: unresolvable is ordinary (interrupted write, hand-pruned
        store), a bit-rotted file fails its own digest check, and neither
        raises.
        """
        return self._read_verified(digest, default_mime="application/octet-stream")


#: MIME major type → the contract's ``kind`` vocabulary, for :func:`cache_media`.
#: Exact on purpose — anything else is refused rather than guessed into
#: "image", because ``kind`` decides which surface renders the block, and a
#: wrong guess shows a video where a picture belongs.
_KIND_BY_MAJOR_TYPE = {"image": "image", "video": "video", "audio": "audio"}


def cache_media(
    raw: bytes,
    content_type: str,
    *,
    kind: str | None = None,
    name: str | None = None,
    source_url: str | None = None,
    width: int | None = None,
    height: int | None = None,
    duration_s: float | None = None,
) -> AttachmentContent | None:
    """Register ``raw`` as a first-class artifact and return the block to carry.

    THE one registration call of the output-attachment contract: media a
    tool produced or fetched for the USER's surfaces goes through here, and
    the returned :class:`~local_operator.harness.types.AttachmentContent`
    block (all-nullable metadata around a store digest) is what rides the
    tool result. Content-addressed through :meth:`AttachmentStore.put_bytes`,
    so the same bytes registered twice collapse to one digest, and it is the
    same store and digest format user-pasted images already resolve through
    — one mechanism, two directions, as the module docstring argues.

    ``None`` is a normal outcome, not an error: an empty payload, a
    non-media ``content_type``, a read-only home directory or a full disk all
    land here, and the caller's contract is to degrade to a text error —
    never to raise into a turn. A caller told ``None`` must NOT build an
    artifact block around it; a block with no digest renders as unavailable,
    which would be a lie about a write that never happened.

    ``kind`` is derived from ``content_type``'s major type when omitted, and
    refused when neither path lands in the contract's vocabulary. Image
    dimensions are read from the header for free (``media.sniff_image``) when
    the caller does not know them; nothing is decoded. ``content_type`` is
    trusted as given — unlike the mobile ingest path, which re-sniffs
    everything — because the caller here is a tool holding provider bytes,
    an authority the phone's wire payload does not have.

    AUDIO also gets its waveform PEAKS here, computed once at creation and
    stored as the ``<digest>.peaks.json`` sidecar (``audiogen.peaks``; the
    server contract emits no waveform, so this is the default source). The
    decoder ships in the base runtime, with a guarded import so a damaged or
    older install still preserves audio bytes without a sidecar. The waveform
    route can repair small legacy artifacts within bounded server-side limits;
    otherwise it returns 404/no-waveform. Creation decodes ONLY when the digest
    has none yet, so re-registering identical bytes pays no second decode.
    Peaks are NOT part of the returned block: they are a rendering
    sidecar fetched by digest, never a field every attachment row carries.

    AUDIO also gets its DURATION reconciled here, from a decode of the bytes
    (its own, alongside the peaks' — two decodes at creation, measured; see
    ``audiogen.peaks._decode``): absent
    from BYOK vendors, cross-checked where a provider states one. It IS part
    of the block, because the player cannot draw without it (see
    ``audiogen.peaks.compute_duration``).
    """
    if not raw:
        return None
    resolved = (
        kind
        if kind is not None
        else _KIND_BY_MAJOR_TYPE.get(content_type.partition("/")[0].strip().lower())
    )
    # The check spells the literal tuple rather than `_KIND_BY_MAJOR_TYPE.values()`
    # deliberately: pyright narrows ``str`` through a membership test against
    # literal values, which is exactly what types ``resolved`` for the
    # ``AttachmentContent(kind=...)`` constructor below.
    if resolved not in ("image", "video", "audio"):
        return None
    if resolved == "image" and (width is None or height is None):
        from local_operator.media import sniff_image  # lazy: keep this module lean

        info = sniff_image(raw)
        if info is not None:
            width = width if width is not None else info.width
            height = height if height is not None else info.height
    store = AttachmentStore()
    ref = store.put_bytes(raw, content_type)
    if ref is None:
        return None
    if resolved == "audio":
        from local_operator.audiogen.peaks import (  # lazy: optional engine
            compute_duration,
            compute_peaks,
        )

        if store.get_peaks(ref.digest) is None:
            peaks = compute_peaks(raw)
            if peaks is not None:
                store.put_peaks(ref.digest, peaks)
        # THE DURATION IS A PROPERTY OF THE BYTES, so this is where a caller's
        # claim and the artifact's own length are reconciled. A caller that
        # knows the duration (Radient states one) is CROSS-CHECKED rather than
        # trusted; a caller that does not (the BYOK legs, whose vendors state
        # no duration) is filled from the bytes. Without this a sound record
        # can reach a surface with no length, and the player it needs renders
        # nothing: a generated clip the user cannot play, with no error to
        # explain it. A disagreement is logged with the digest so it is visible
        # to whoever reads the run, and the BYTES win - a provider's duration
        # is a second opinion, never the source.
        decoded_duration = compute_duration(raw)
        if decoded_duration is not None:
            if duration_s is not None and abs(float(duration_s) - decoded_duration) > max(
                0.05, 0.02 * decoded_duration
            ):
                logger.warning(
                    "attachments: %s states a duration of %.6fs; the bytes decode "
                    "to %.6fs - keeping the bytes",
                    ref.digest,
                    float(duration_s),
                    decoded_duration,
                )
            # The bytes are the source, so the block ALWAYS carries the decoded
            # length - agreeing with a provider is not a reason to keep the
            # provider's spelling of it.
            duration_s = decoded_duration
    from local_operator.harness.types import AttachmentContent  # lazy: import weight

    return AttachmentContent(
        kind=resolved,
        content_type=content_type,
        attachment=ref.digest,
        source_url=source_url,
        size_bytes=len(raw),
        width=width,
        height=height,
        duration_s=duration_s,
        name=name,
    )


def artifact_details(blocks: "list[AttachmentContent]") -> list[dict[str, object]]:
    """The durable ``details.artifacts`` list for a tool result's ``AttachmentContent`` blocks.

    WHY IT EXISTS. A generated image or video has no filesystem path: its only durable identity
    is the digest in the result's CONTENT, and content is exactly what compaction and pruning
    blank (``transcript._pruned_entry`` keeps ``provider_payload.details`` and replaces the
    content with a notice). Mirroring the digest and its display facts into ``details`` is what
    lets the per-session file index (``session_files/scan.py``) still list the artifact after
    the row was pruned. ADDITIVE: no existing key changes, and an older reader ignores it.

    Blocks the store refused (no digest) are skipped: a listing entry for bytes that were never
    stored would be a lie. Field names are the ``AttachmentContent`` ones, and nothing in an
    entry is a filesystem path (``name`` is a display handle; see its docstring).
    """
    return [
        {
            "digest": block.attachment,
            "kind": block.kind,
            "name": block.name,
            "content_type": block.content_type,
            "size_bytes": block.size_bytes,
            "width": block.width,
            "height": block.height,
            "duration_s": block.duration_s,
        }
        for block in blocks
        if block.attachment
    ]
