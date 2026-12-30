"""Retained session media, addressed by transcript identity rather than paths.

A view grant to one conversation is not a grant to the whole attachment store.
Resolve the published entry and family-specific index first, then its retained
content. Origin paths and source URLs are display metadata, never byte sources.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.session.transcript import TranscriptEntry

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionMedia:
    mime: str
    media_id: str
    total: int
    path: Path | None = None
    data: bytes | None = None
    fingerprint: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        # Stored/imported MIME is descriptive, not HTTP-header authority. The
        # same resolver serves local files and remote chunks, so enforce this
        # invariant here rather than only on the mesh receiver.
        if not self.mime.isascii() or "\r" in self.mime or "\n" in self.mime:
            object.__setattr__(self, "mime", "application/octet-stream")

    def read(self, offset: int, length: int) -> bytes:
        if self.path is not None:
            with self.path.open("rb") as handle:
                before = os.fstat(handle.fileno())
                if (before.st_ino, before.st_size, before.st_mtime_ns) != self.fingerprint:
                    raise OSError("retained media changed")
                handle.seek(offset)
                data = handle.read(length)
                after = os.fstat(handle.fileno())
                if (after.st_ino, after.st_size, after.st_mtime_ns) != self.fingerprint:
                    raise OSError("retained media changed")
                return data
        return (self.data or b"")[offset : offset + length]


# The common writer envelope, up to the payload. A different layout or an
# escaped id goes through the normal parser instead of silently losing the row.
_MEDIA_ROW_HEAD = re.compile(
    rb'\{"id":\s*"([^"\\]*)",\s*"ts":\s*[-+0-9.eE]+,\s*"type":\s*"([a-z_]+)"\s*,'
)
_TOOL_CALL_FIELD = re.compile(rb'"tool_call_id"\s*:\s*("[^"\\]*(?:\\.[^"\\]*)*")')


def _entry(directory: Path, entry_id: str) -> TranscriptEntry | None:
    from local_operator.session import compression
    from local_operator.session.transcript import TranscriptEntry

    # Synthetic phone ids are not journal cursors. Resolve raw ids, parent
    # proofs, results and prune markers against one opened journal, without
    # restarting the walk for each possible prefix or page of older results.
    archive_proof: list[compression.ArchiveReadProof] = []
    journal = compression.transcript_for_read(
        directory, read_only=True, archive_proof=archive_proof
    )
    if journal is None:
        return None
    live_call = entry_id[3:] if entry_id.startswith("tc-") else ""
    composite = not live_call and ":" in entry_id

    def matches_call(call_id: str) -> bool:
        if live_call:
            return call_id == live_call
        return bool(call_id) and composite and entry_id.endswith(":" + call_id)

    def possible_result(raw: bytes) -> bool:
        # Filter by the value as well as the key: unrelated tool results can
        # contain very large payloads. The full parse is still the authority
        # (e.g. a nested occurrence is not the payload's own call id).
        for match in _TOOL_CALL_FIELD.finditer(raw):
            token = match[1]
            try:
                call_id = json.loads(token) if b"\\" in token else token[1:-1].decode("utf-8")
            except ValueError:
                return True
            if matches_call(call_id):
                return True
        return b"\\u00" in raw  # A foreign serializer may escape ASCII in the key.

    exact: TranscriptEntry | None = None
    parents: set[str] = set()
    results: dict[str, TranscriptEntry] = {}
    pruned: set[str] = set()
    try:
        with journal.open("rb") as handle:
            source_stat = os.fstat(handle.fileno())
            # The observed EOF is the snapshot cut. Include appends read before
            # it (including prunes), without rejecting unrelated appends only
            # the final stat observes. Transcript rewrites replace the inode.
            for raw in handle:
                head = _MEDIA_ROW_HEAD.match(raw)
                if head is not None and head[2] != b"prune":
                    row_id = head[1].decode("utf-8", errors="replace")
                    if not (
                        row_id == entry_id
                        or (composite and entry_id.startswith(row_id + ":"))
                        or (
                            (live_call or composite)
                            and head[2] == b"message"
                            and possible_result(raw)
                        )
                    ):
                        continue
                row = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                if row is None:
                    continue
                if row.id == entry_id:
                    exact = row
                if row.type == "prune":
                    target = row.payload.get("target")
                    if isinstance(target, str):
                        pruned.add(target)
                if composite and entry_id.startswith(row.id + ":"):
                    call_id = entry_id[len(row.id) + 1 :]
                    calls = row.payload.get("tool_calls")
                    if (
                        row.type == "message"
                        and row.payload.get("role") == "assistant"
                        and isinstance(calls, list)
                        and any(
                            isinstance(call, dict) and call.get("id") == call_id for call in calls
                        )
                    ):
                        parents.add(call_id)
                    else:
                        parents.discard(call_id)
                if row.type == "message" and row.payload.get("role") == "tool":
                    call_id = row.payload.get("tool_call_id")
                    if isinstance(call_id, str) and matches_call(call_id):
                        results[call_id] = row
            current = journal.stat()
            if archive_proof:
                # The decoded file is immutable and must still represent the
                # preferred archive, not a newly restored or replaced journal.
                observed = compression.observe_transcript_source(directory)
                if (
                    compression.journal_file_stamp(current)
                    != compression.journal_file_stamp(source_stat)
                    or observed is None
                    or archive_proof[0].for_descriptor(source_stat)
                    != (observed[0], compression.journal_file_stamp(observed[1]))
                ):
                    return None
            elif (
                (current.st_dev, current.st_ino) != (source_stat.st_dev, source_stat.st_ino)
                or current.st_size < max(source_stat.st_size, handle.tell())
                or (
                    current.st_size == source_stat.st_size
                    and current.st_mtime_ns != source_stat.st_mtime_ns
                )
            ):
                return None
    except OSError:
        return None

    if exact is None:
        # A colon may be part of either id. The longest proven parent wins,
        # even if it has no result (do not borrow one from a shorter prefix).
        call_id = live_call or min(parents, key=len, default="")
        exact = results.get(call_id) if call_id else None
    return exact if exact is not None and exact.id not in pruned else None


def session_media(
    root: Path, session_id: str, entry_id: str, index: int, kind: str
) -> SessionMedia | None:
    """Resolve image/video/file bytes retained by this exact user conversation.

    Store-backed videos are hashed and read in existing mesh-sized chunks; they
    are never materialized as a whole-video bytes/base64 object. Hash validation
    preserves AttachmentStore's bit-rot contract and makes a changed object fail
    the receiver's expected-media identity on subsequent chunks.
    """
    from local_operator.network.sync import SYNC_CHUNK_BYTES
    from local_operator.resume import is_user_session
    from local_operator.session.attachments import store_for_transcript_dir
    from local_operator.session.compression import has_transcript

    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        return None
    if type(index) is not int or index < 0 or kind not in ("image", "video", "file"):
        return None
    directory = root / "sessions" / session_id
    if not has_transcript(directory) or not is_user_session(directory):
        return None
    entry = _entry(directory, entry_id)
    if entry is None or entry.type != "message":
        return None
    content = entry.payload.get("content")
    if not isinstance(content, list):
        return None
    blocks = []
    for block in content:
        if not isinstance(block, dict):
            continue
        # Same family index as mobile projection._image_refs/_video_refs.
        artifact_kind = block.get("kind")
        block_type = block.get("type")
        family = None
        if artifact_kind in ("image", "video", "audio") and any(
            field in block for field in ("content_type", "attachment", "source_url")
        ):
            family = artifact_kind
        elif block_type == "document" or (
            not block_type and "filename" in block and "mime_type" in block
        ):
            family = "file"
        elif block_type == "image" or (
            not block_type
            and not artifact_kind
            and any(field in block for field in ("data", "attachment"))
            and not str(block.get("mime_type", "")).startswith("audio/")
        ):
            # Default ImageContent fields are omitted in durable rows: an
            # inline PNG can be exactly {data: ...}, not {type: image, ...}.
            family = "image"
        if family == kind:
            blocks.append(block)
    if index >= len(blocks):
        return None
    block = blocks[index]
    mime = str(
        block.get("content_type")
        or block.get("mime_type")
        or {"image": "image/png", "video": "video/mp4", "file": "application/octet-stream"}[kind]
    )
    digest = block.get("attachment")
    if digest:
        # The digest came from the retained row, not the phone. Validate it
        # anyway: a damaged journal must not turn a store lookup into traversal.
        if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{32}", digest) is None:
            return None
        store = store_for_transcript_dir(directory)
        desc = store.describe_blob(digest)
        if desc is None:
            return None
        # Tier 1 lossy transcoding (e.g. PNG -> WebP) updates the stored MIME in
        # the sidecar while leaving immutable transcript rows untouched, so the
        # sidecar MIME takes precedence for lossy blobs.
        mime = (
            desc.mime_type
            if desc.tier == "lossy"
            else str(block.get("content_type") or block.get("mime_type") or desc.mime_type)
        )
        if desc.encoding == "zstd":
            resolved = store.get_bytes(digest)
            if resolved is None:
                return None
            decoded, _decoded_mime = resolved
            return SessionMedia(
                mime,
                hashlib.sha256(decoded).hexdigest(),
                len(decoded),
                data=decoded,
            )
        path = desc.path
        try:
            before = path.stat()
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(SYNC_CHUNK_BYTES):
                    hasher.update(chunk)
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                return None
            identity = hasher.hexdigest()
            if not desc.matches_disk_sha256(identity):
                return None
            return SessionMedia(
                mime,
                identity,
                after.st_size,
                path=path,
                fingerprint=(after.st_ino, after.st_size, after.st_mtime_ns),
            )
        except OSError:
            return None
    raw = block.get("data")
    if not isinstance(raw, str):
        return None
    try:
        data = base64.b64decode(raw)
    except (ValueError, binascii.Error):
        return None
    return SessionMedia(mime, hashlib.sha256(data).hexdigest(), len(data), data=data)


# ---------------------------------------------------------------------------
# Turn supplements (Highlights): the ONE byte policy for featured files, and the
# digest-addressed component/sound sources. Shared by the relay's local routes
# (``mobile/daemon.py``) and the mesh owner (``mobile/remote_sessions.owner_read``)
# so "what a featured file may be" has a single definition on every machine:
# a remote viewer is answered by the owner running exactly the function the
# owner's own phone route runs, never by a re-implementation that could drift.
# ---------------------------------------------------------------------------

#: A supplement JOB id: ``persistence.new_job_id`` mints 12 lowercase hex, and the
#: file route keys on it. Shape-checked before any lookup so a crafted job segment
#: can never be anything but a miss (it is a lookup key, never a path).
SUPPLEMENT_JOB = re.compile(r"^[a-f0-9]{12}$")

#: The file route's per-request byte cap (memo §2.7: "a 10 MB cap"), re-applied here
#: rather than trusted from the decision, because the bytes on disk are what is read.
SUPPLEMENT_FILE_MAX_BYTES = 10 * 1024 * 1024

#: The SUFFIX -> Content-Type allowlist for the file route. Never ``text/html``,
#: ``image/svg+xml``, ``application/xhtml+xml``, or any ``+xml`` (memo §2.7, S15):
#: the served type is decided by this table alone, never by the bytes, so a ``.txt``
#: whose body opens with ``<script>`` is still served as ``text/plain`` under
#: ``nosniff`` and cannot execute. ``svg`` and ``xml`` are deliberately absent.
#: A remote viewer re-checks a peer's reply against this table's VALUES too, so a
#: buggy or hostile owner cannot get ``text/html`` served from the viewer's origin.
SUPPLEMENT_FILE_TYPES: dict[str, str] = {
    ".txt": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".avif": "image/avif",
    # Video for the written-video preview tile. Inert media types (the player decodes;
    # nothing executes), still under the 10 MB cap and ``nosniff`` like every entry.
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}

#: A stored component's raw size cap on the REMOTE document read. The viewer
#: assembles the document itself (so the CSP comes from the build serving the
#: phone), which means it must buffer the raw blob; 1 MiB is ~10x the largest
#: referenced component measured across 1,500 local sessions (67 blobs, median
#: 25.7 KB, max 97 KB — architect note for the #4057 follow-on).
SUPPLEMENT_DOCUMENT_MAX_BYTES = 1024 * 1024

#: Refusal tokens of :func:`resolve_supplement_file`. Tokens, not exceptions: the
#: local route maps them to HTTP statuses and the mesh owner to refusal codes, and
#: both must stay exhaustive over the same small set.
SUPPLEMENT_MISSING = "missing"
SUPPLEMENT_NO_CWD = "no-cwd"
SUPPLEMENT_TOO_LARGE = "too-large"

#: WHO MAY READ A FEATURED FILE THROUGH A MESH VIEW GRANT: exactly what the owner's
#: own phone may (operator decision, 2026-11-15: "Every file the Highlight names, with
#: the same rules as on that computer"). A remote viewer is answered by the OWNER
#: running this module's :func:`resolve_supplement_file` with the owner's OWN live
#: cwd — cwd, ``~`` and the session's scratchpad as roots, the same §4.3 denylist,
#: regular file, 10 MB cap, suffix allowlist. The reasoning: view grants go to the
#: operator's own devices, so a Highlight's file opening on the phone is the same
#: disclosure as opening it on the computer. This deliberately goes beyond
#: ``network/files.py``'s pull scope (pad + referenced digests); docs/mobile.md
#: records the decision. There is no second remote policy: narrowing it again means
#: adding one here, beside this note.


def resolve_supplement_file(
    directory: Path,
    job: str,
    index: int,
    *,
    cwd: str,
    fallback_cwd: str = "",
) -> SessionMedia | str:
    """``row["files"][index]`` of supplement ``job`` as bytes, or a refusal token.

    Extracted verbatim from the relay's local file route (memo §2.7) so the mesh
    owner applies the identical policy: the newest version of the job's row names
    the file; the resolved path must stay under ``cwd``, ``~`` or the session's own
    scratchpad (a tampered row does not become a read primitive); the §4.3
    sensitive-path denylist is re-applied; the file must be a regular file of at
    most :data:`SUPPLEMENT_FILE_MAX_BYTES`; the type comes from
    :data:`SUPPLEMENT_FILE_TYPES` alone.

    ``cwd`` is the caller's LIVE runtime record's cwd or ``""``. An empty cwd makes
    a cwd-relative path ``no-cwd`` rather than resolved against a guess — the class
    of silent wrong-directory this codebase refuses. Locally that comes from the
    daemon's session table; on the mesh owner, from its OWN registry record, never
    from the viewer (nothing the viewer sends is a path).

    ``fallback_cwd`` is the DURABLE record's cwd for a session with no live runtime
    (an ended session's frontend checkpoint, or its marker/wake index). It is a
    recollection, not a vouched root, so it only JOINS a cwd-relative path and only
    when the resolved file still matches the row's recorded ``size_bytes`` and
    ``mtime`` exactly (a row without that fingerprint stays ``no-cwd``): a file that
    changed since the Highlight was pinned, or a directory that is no longer the
    one the agent worked in, is refused rather than served. It is never an allowed
    root and never the denylist's cwd, so a recorded cwd such as ``/`` cannot widen
    reads beyond ``~`` and the session's scratchpad.

    The SAME function answers a mesh viewer on the owner (see the scope note above
    this function): there is no remote-only branch to drift.

    The returned :class:`SessionMedia` holds the bytes (<= 10 MB, read once), their
    sha256 as ``media_id`` and the stat fingerprint: a mesh reader re-resolves per
    chunk and a file that changed between chunks fails ``expected_media_id``.
    """
    import os

    from local_operator.session.transcript import Transcript
    from local_operator.supplements import denylist
    from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

    if not SUPPLEMENT_JOB.fullmatch(job):
        return SUPPLEMENT_MISSING
    try:
        # Keep the pre-optimization open semantics: the full parser accepts
        # noncompact JSONL in append order, and the writer open can restore a
        # legacy archive even when the read-only cache cannot materialize it.
        entries = Transcript(directory).entries()
    except Exception:  # noqa: BLE001 -- an odd transcript serves no file
        return SUPPLEMENT_MISSING
    newest: dict[str, Any] | None = None
    for entry in entries:
        if entry.type != "custom":
            continue
        payload = entry.payload if isinstance(entry.payload, dict) else {}
        if payload.get("custom_type") != SUPPLEMENT_CUSTOM_TYPE:
            continue
        details = payload.get("details")
        if not isinstance(details, dict) or details.get("job") != job:
            continue
        version = details.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            continue
        if newest is None or version >= int(newest.get("version", -1)):
            newest = details
    if newest is None:
        return SUPPLEMENT_MISSING
    files = newest.get("files")
    if not isinstance(files, list) or not 0 <= index < len(files):
        return SUPPLEMENT_MISSING
    recorded = files[index] if isinstance(files[index], dict) else {}
    raw = recorded.get("path")
    if not isinstance(raw, str) or not raw:
        return SUPPLEMENT_MISSING

    home = str(Path.home())
    expanded = os.path.expanduser(raw)
    must_match: tuple[int, float] | None = None
    if not os.path.isabs(expanded):
        if cwd:
            expanded = os.path.join(cwd, expanded)
        else:
            # No live record: a cwd-relative path has no root we can vouch for, and
            # resolving it against a guess is the class of silent wrong-directory
            # this codebase refuses. The durable cwd may stand in only when the
            # file it names is provably the one the row recorded (see the
            # docstring), so a wrong directory cannot serve a look-alike.
            size, mtime = recorded.get("size_bytes"), recorded.get("mtime")
            if (
                not fallback_cwd
                or isinstance(size, bool)
                or not isinstance(size, int)
                or isinstance(mtime, bool)
                or not isinstance(mtime, (int, float))
            ):
                return SUPPLEMENT_NO_CWD
            must_match = (size, float(mtime))
            expanded = os.path.join(fallback_cwd, expanded)
    resolved_path = Path(os.path.realpath(expanded))
    # The row's own session scratchpad is a root beside cwd/home (a relocated config
    # dir may sit outside ``~``), mirroring the prefilter that admitted the path.
    from local_operator.scratchpad import scratchpad_root

    own_pad = scratchpad_root(directory)
    allowed_roots = [
        Path(os.path.realpath(root))
        for root in (cwd, home, str(own_pad) if own_pad is not None else "")
        if root
    ]
    if not any(
        resolved_path == root or resolved_path.is_relative_to(root) for root in allowed_roots
    ):
        return SUPPLEMENT_MISSING
    # The row's own session scratchpad is servable (the prefilter admitted it under
    # the same carve-out); every credential rule and every OTHER session's store
    # stay refused. Derived from the requested session's directory, never the env.
    if denylist.is_sensitive_for_supplements(
        str(resolved_path),
        cwd=cwd or home,
        session_scratchpad=str(own_pad) if own_pad is not None else None,
    ):
        _logger.info("supplement file refused by the denylist for %s", directory.name)
        return SUPPLEMENT_MISSING
    try:
        if not resolved_path.is_file():
            return SUPPLEMENT_MISSING
        # The pre-read stat is the fingerprint: a second, post-read stat would turn
        # bytes already read into a 404 if the file were unlinked in between (the
        # local route never did that), and the bytes-backed media never re-checks it.
        before = resolved_path.stat()
        if must_match is not None and (before.st_size, before.st_mtime) != must_match:
            return SUPPLEMENT_NO_CWD
        if before.st_size > SUPPLEMENT_FILE_MAX_BYTES:
            return SUPPLEMENT_TOO_LARGE
        fingerprint = (before.st_ino, before.st_size, before.st_mtime_ns)
        # Every policy check above has already run for THIS request; the memo only
        # skips re-reading and re-hashing bytes whose stat identity is unchanged.
        memo_key = (str(directory), job, index, str(resolved_path), fingerprint)
        cached = _resolved_file_memo_get(memo_key)
        if cached is not None:
            return cached
        data = resolved_path.read_bytes()
    except OSError:
        return SUPPLEMENT_MISSING
    if len(data) > SUPPLEMENT_FILE_MAX_BYTES:
        return SUPPLEMENT_TOO_LARGE
    mime = SUPPLEMENT_FILE_TYPES.get(resolved_path.suffix.lower())
    if mime is None:
        return SUPPLEMENT_MISSING
    media = SessionMedia(
        mime,
        hashlib.sha256(data).hexdigest(),
        len(data),
        data=data,
        fingerprint=fingerprint,
    )
    _resolved_file_memo_put(memo_key, media)
    return media


#: Owner-side memo for :func:`resolve_supplement_file` (security review S-3). A mesh
#: viewer re-resolves per 512 KiB chunk, so without it one 10 MB download costs ~20
#: full reads + sha256s, and a ``length=1`` viewer can scale that per byte. Keyed by
#: the session directory, job, index, resolved path AND the pre-read stat identity
#: ``(st_ino, st_size, st_mtime_ns)``: a rewrite changes the stat, misses the memo,
#: re-hashes, and the new sha256 fails ``expected_media_id`` (``remote_media_changed``)
#: exactly as before. Bounded to a few entries (each <= 10 MB) so the owner never
#: holds more than ~40 MB; a lock because resolvers run on worker threads.
_RESOLVED_FILE_MEMO_ENTRIES = 4
_resolved_file_memo: OrderedDict[tuple[Any, ...], SessionMedia] = OrderedDict()
_resolved_file_memo_lock = threading.Lock()


def _resolved_file_memo_get(key: tuple[Any, ...]) -> SessionMedia | None:
    with _resolved_file_memo_lock:
        media = _resolved_file_memo.get(key)
        if media is not None:
            _resolved_file_memo.move_to_end(key)
        return media


def _resolved_file_memo_put(key: tuple[Any, ...], media: SessionMedia) -> None:
    with _resolved_file_memo_lock:
        _resolved_file_memo[key] = media
        _resolved_file_memo.move_to_end(key)
        while len(_resolved_file_memo) > _RESOLVED_FILE_MEMO_ENTRIES:
            _resolved_file_memo.popitem(last=False)


#: Inline `image_grid` relay byte policy: raster images only (never SVG/HTML/+xml),
#: 20 MiB per image. Keyed by lowercase suffix and re-checked on BOTH the requested
#: path and the resolved target so a symlink can never swap an extension.
INLINE_IMAGE_MAX_BYTES = 20 * 1024 * 1024
INLINE_IMAGE_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".avif": "image/avif",
}
INLINE_IMAGE_MISSING = "missing"
INLINE_IMAGE_TOO_LARGE = "too-large"


def resolve_inline_image(
    directory: Path,
    src: str,
    *,
    cwd: str,
) -> SessionMedia | str:
    """Resolve one `image_grid` `src` path to immutable bytes, or a refusal token.

    Unlike supplements (addressed by recorded journal row), an `image_grid` widget
    names a local path directly so the phone can render what the agent cited. That
    makes the root check the security boundary: symlinks are resolved BEFORE roots
    are compared, and both the written suffix and the resolved suffix must be in
    :data:`INLINE_IMAGE_TYPES`. Refusals return ``INLINE_IMAGE_MISSING`` (or
    ``INLINE_IMAGE_TOO_LARGE`` over the byte cap); the HTTP route maps them to
    statuses so missing and forbidden paths are indistinguishable on the wire.

    One carve-out sits inside the config dir, before the denylist: a pinned
    `image_grid` store file (``<config_dir>/inline-images/<digest>.<ext>``,
    published at transcript-write time by
    :func:`local_operator.session.inline_image_store.pin_inline_image`) is
    accepted when the written leaf is not a symlink, its ``realpath`` sits
    directly in the store (a symlinked parent alias resolving into the store is
    fine), it names its own sha256 prefix, and it passes the same regular-file,
    suffix and size checks. See :func:`_resolve_pinned_inline_image`.
    """
    from local_operator import paths
    from local_operator.scratchpad import scratchpad_root
    from local_operator.session.inline_image_store import INLINE_IMAGES_DIRNAME
    from local_operator.supplements import denylist

    # HTTP `/inline-image` route filesystem/path-safety guard: its explicit BMP
    # path rules below are its own and intentionally NOT identical to the wire
    # `src` validator (`inline_ui_text._grid_src_text` rejects all `unicodedata`
    # category `C` characters, mirrored by phone-web `inline-ui-parts.ts` via
    # `/[\p{C}\P{Assigned}]/u`). Both check BOM before strip (JS trim strips BOM,
    # Python's does not).
    if not isinstance(src, str) or "\ufeff" in src:
        return INLINE_IMAGE_MISSING
    s = src.strip()
    if (
        not s
        or len(s.encode("utf-16-le", "surrogatepass")) // 2 > 1024
        or not ((s.startswith("/") and not s.startswith("//")) or s.startswith("~/"))
        or ".." in s.split("/")
    ):
        return INLINE_IMAGE_MISSING
    for ch in s:
        code = ord(ch)
        if (
            code < 0x20
            or 0x7F <= code <= 0x9F
            or code in (0x3C, 0x3E)
            or 0x200B <= code <= 0x200F
            or 0x202A <= code <= 0x202E
            or 0x2060 <= code <= 0x206F
            or 0xE000 <= code <= 0xF8FF
        ):
            return INLINE_IMAGE_MISSING

    expanded = os.path.expanduser(s)
    if not os.path.isabs(expanded):
        return INLINE_IMAGE_MISSING
    try:
        resolved = Path(os.path.realpath(expanded))
    except (OSError, ValueError):
        return INLINE_IMAGE_MISSING

    own_pad = scratchpad_root(directory)
    store_dir = paths.config_dir() / INLINE_IMAGES_DIRNAME
    home = str(Path.home())
    allowed_roots = [
        Path(os.path.realpath(root))
        for root in (
            cwd,
            home,
            str(own_pad) if own_pad is not None else "",
            str(store_dir),
            tempfile.gettempdir(),
            "/tmp",
            "/var/tmp",
        )
        if root
    ]
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        return INLINE_IMAGE_MISSING

    suffix = resolved.suffix.lower()
    if suffix not in INLINE_IMAGE_TYPES or Path(s).suffix.lower() not in INLINE_IMAGE_TYPES:
        return INLINE_IMAGE_MISSING

    # The pinned `image_grid` store is the ONE accepted path inside the config
    # dir: digest-verified regular files whose written leaf is not a symlink and
    # whose realpath sits directly in the store, published by
    # `inline_image_store.pin_inline_image`. Everything else under the config
    # dir falls through to the denylist below and stays refused.
    pinned = _resolve_pinned_inline_image(store_dir, expanded, resolved)
    if pinned is not None:
        return pinned

    if denylist.is_sensitive_for_supplements(
        str(resolved),
        cwd=cwd or home,
        session_scratchpad=str(own_pad) if own_pad is not None else None,
    ):
        _logger.info("inline image refused by the denylist for %s", directory.name)
        return INLINE_IMAGE_MISSING

    try:
        if not resolved.is_file():
            return INLINE_IMAGE_MISSING
        # Pre-read stat only: bytes are held in memory on SessionMedia, so a post-read
        # stat would reject a complete read if the agent unlinked/replaced it meanwhile.
        before = resolved.stat()
        if before.st_size <= 0:
            return INLINE_IMAGE_MISSING
        if before.st_size > INLINE_IMAGE_MAX_BYTES:
            return INLINE_IMAGE_TOO_LARGE
        fingerprint = (before.st_ino, before.st_size, before.st_mtime_ns)
        data = resolved.read_bytes()
    except OSError:
        return INLINE_IMAGE_MISSING
    if not data:
        return INLINE_IMAGE_MISSING
    if len(data) > INLINE_IMAGE_MAX_BYTES:
        return INLINE_IMAGE_TOO_LARGE
    # Read fresh per request (no byte memo): agents overwrite `after.png` in place,
    # and the route's ETag/If-None-Match pair already answers unchanged bytes cheaply.
    return SessionMedia(
        INLINE_IMAGE_TYPES[suffix],
        hashlib.sha256(data).hexdigest(),
        len(data),
        data=data,
        fingerprint=fingerprint,
    )


def _resolve_pinned_inline_image(
    store_dir: Path, expanded: str, resolved: Path
) -> SessionMedia | str | None:
    """Digest-verified read of one pinned `image_grid` store file, else ``None``.

    Resolver-local carve-out for :func:`resolve_inline_image`: ``None`` means
    "not the pinned-store case" and the caller continues with the existing
    policy (allowed roots, suffix, denylist), which refuses every other file
    under the config dir. A file whose realpath sits in the store but fails a
    check also returns ``None`` so the denylist answers it like any other
    config-dir path.

    Accepted only when ALL hold:

    * the written path is not itself a symlink (a symlink pointing into the
      store must not borrow its acceptance) and its ``realpath`` sits directly
      in ``<config_dir>/inline-images`` (no subdirectory);
    * the resolved filename is ``<32 lowercase hex>.<lowercase ext>`` (see
      :data:`PINNED_IMAGE_NAME`) with ``.<ext>`` in :data:`INLINE_IMAGE_TYPES`;
    * it is an existing regular non-empty file within
      :data:`INLINE_IMAGE_MAX_BYTES`; and
    * the sha256 of its bytes, truncated to 32 hex chars, equals the name's
      digest — immutable content-addressed bytes are the whole point, so a
      same-named file with different content is refused, never served.
    """
    from local_operator.session.inline_image_store import PINNED_IMAGE_NAME

    try:
        if os.path.islink(expanded):
            return None
        if resolved.parent != Path(os.path.realpath(store_dir)):
            return None
    except (OSError, ValueError):
        return None
    match = PINNED_IMAGE_NAME.fullmatch(resolved.name)
    if match is None:
        return None
    digest_prefix, _, ext = resolved.name.partition(".")
    suffix = f".{ext}"
    if suffix not in INLINE_IMAGE_TYPES:
        return None
    try:
        if not resolved.is_file():
            return None
        before = resolved.stat()
        if before.st_size <= 0:
            return INLINE_IMAGE_MISSING
        if before.st_size > INLINE_IMAGE_MAX_BYTES:
            return INLINE_IMAGE_TOO_LARGE
        fingerprint = (before.st_ino, before.st_size, before.st_mtime_ns)
        data = resolved.read_bytes()
    except OSError:
        return None
    if not data:
        return INLINE_IMAGE_MISSING
    if len(data) > INLINE_IMAGE_MAX_BYTES:
        return INLINE_IMAGE_TOO_LARGE
    full_digest = hashlib.sha256(data).hexdigest()
    if full_digest[: len(digest_prefix)] != digest_prefix:
        return None
    return SessionMedia(
        INLINE_IMAGE_TYPES[suffix],
        full_digest,
        len(data),
        data=data,
        fingerprint=fingerprint,
    )


def journal_references_component(payload: bytes, digest: str) -> bool:
    """Whether a ``supplement_v1`` row of this journal references ``digest``.

    §2.7's letter for the document route: the reference is read per
    ``supplement_v1`` row. Deliberately narrower than a raw session-wide scan
    with sync's byte grammar -- the grammar also matches ``"attachment"``
    references on other row types (message media carries the same key today),
    and a future text-mime producer must not become servable through this door
    without the authorisation being reconsidered (round-1 review R4). The cheap
    pre-filter keeps JSON parsing to the lines that can be supplement rows.

    Module level (not a relay closure) so the mesh owner authorises a remote
    document read by the same rule as the owner's own phone route.
    """
    import json

    from local_operator.network.sync import _ATTACHMENT_REF
    from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

    marker = SUPPLEMENT_CUSTOM_TYPE.encode("ascii")
    needle = digest.encode("ascii")
    for line in payload.splitlines():
        if marker not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        row_payload = row.get("payload")
        if not isinstance(row_payload, dict):
            continue
        if row_payload.get("custom_type") != SUPPLEMENT_CUSTOM_TYPE:
            continue
        if any(match == needle for match in _ATTACHMENT_REF.findall(line)):
            return True
    return False


def journal_references_sound(lines: Iterable[str], digest: str) -> bool:
    """Whether a ``supplement_v1`` row's ``sounds[]`` names ``digest``.

    THE SOUND ROUTES' THIRD AUTHORISATION FACT, and deliberately a PRECISE
    reader rather than :func:`journal_references_component`: that helper
    matches any ``attachment`` reference on a supplement row, which includes
    the COMPONENT document digests. Serving an audio route off a component
    digest would let the bytes family be reached through a reference that
    never meant it — the round-1 review's own distinction (B1's sibling).

    Lines, not bytes: after #2798 a settled transcript may be archived, so
    every caller passes ``session.compression.iter_lines(directory)``. A
    plain ``transcript.jsonl`` probe would read a compressed session as
    "no reference" and 404 its own sounds — the guard
    ``test_no_plain_name_probe_outside_the_resolver`` exists for exactly
    this.

    Read per row, with the same cheap pre-filter (the marker and the digest
    must both appear on the line before a parse is worth doing). A beat that
    has not yet been journaled references nothing yet; the live projection
    only paints a settled beat, whose row the job writes at settle.

    Module level (not a relay closure) so the mesh owner authorises a remote
    sound read by the same rule as the owner's own phone route.
    """
    import json

    from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

    marker = SUPPLEMENT_CUSTOM_TYPE
    for line in lines:
        if marker not in line or digest not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        row_payload = row.get("payload")
        if not isinstance(row_payload, dict):
            continue
        if row_payload.get("custom_type") != SUPPLEMENT_CUSTOM_TYPE:
            continue
        details = row_payload.get("details")
        if not isinstance(details, dict):
            continue
        sounds = details.get("sounds")
        if not isinstance(sounds, list):
            continue
        for sound in sounds:
            if isinstance(sound, dict) and sound.get("attachment") == digest:
                return True
    return False


def supplement_digest_media(
    root: Path, session_id: str, digest: str, kind: str
) -> SessionMedia | str:
    """A supplement component (``document``) or sound (``sound``) blob, or a token.

    The mesh owner's source for the two digest-addressed supplement families. The
    authorisation is the local routes' own: the session is a user conversation on
    THIS device, and a ``supplement_v1`` row of its journal references the digest
    in the family's own slot (any attachment reference for a component, ``sounds[]``
    for a sound — a component digest never reaches the audio family). Referenced
    digests are already inside the view-grant policy (``network/files.py``: "digests
    its transcript references"), so serving them remotely widens nothing.

    The returned :class:`SessionMedia` is path-backed with a sha256 identity that
    must extend the store digest (AttachmentStore's bit-rot contract), so a blob
    replaced between chunks fails ``expected_media_id`` at the viewer.
    """
    from local_operator.network.sync import SYNC_CHUNK_BYTES
    from local_operator.resume import is_user_session
    from local_operator.session import compression
    from local_operator.session.attachments import store_for_transcript_dir
    from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE, is_digest

    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        return SUPPLEMENT_MISSING
    if kind not in ("document", "sound") or not is_digest(digest):
        return SUPPLEMENT_MISSING
    directory = root / "sessions" / session_id
    if not compression.has_transcript(directory) or not is_user_session(directory):
        return SUPPLEMENT_MISSING
    try:
        if kind == "document":
            payload = b"\n".join(
                line.encode("utf-8", "replace")
                for line in compression.iter_lines(directory)
                if SUPPLEMENT_CUSTOM_TYPE in line
            )
            referenced = journal_references_component(payload, digest)
        else:
            referenced = journal_references_sound(compression.iter_lines(directory), digest)
    except (OSError, compression.ArchiveError):
        return SUPPLEMENT_MISSING
    if not referenced:
        return SUPPLEMENT_MISSING
    store = store_for_transcript_dir(directory)
    desc = store.describe_blob(digest)
    if desc is None:
        return SUPPLEMENT_MISSING
    mime = desc.mime_type
    if kind == "sound":
        # The local sound route's rule: the store's "no stated type" sentinel
        # stands in as mpeg, and anything not audio is NEVER served through the
        # audio family (a component's text/html blob shares the store).
        if mime == "application/octet-stream":
            mime = "audio/mpeg"
        if not mime.startswith("audio/"):
            return SUPPLEMENT_MISSING
    if desc.encoding == "zstd":
        if (
            kind == "document"
            and desc.original_bytes is not None
            and desc.original_bytes > SUPPLEMENT_DOCUMENT_MAX_BYTES
        ):
            return SUPPLEMENT_TOO_LARGE
        resolved = store.get_bytes(digest)
        if resolved is None:
            return SUPPLEMENT_MISSING
        decoded, _decoded_mime = resolved
        if kind == "document" and len(decoded) > SUPPLEMENT_DOCUMENT_MAX_BYTES:
            return SUPPLEMENT_TOO_LARGE
        return SessionMedia(mime, hashlib.sha256(decoded).hexdigest(), len(decoded), data=decoded)
    path = desc.path
    try:
        before = path.stat()
        if kind == "document" and before.st_size > SUPPLEMENT_DOCUMENT_MAX_BYTES:
            return SUPPLEMENT_TOO_LARGE
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(SYNC_CHUNK_BYTES):
                hasher.update(chunk)
        after = path.stat()
    except OSError:
        return SUPPLEMENT_MISSING
    fingerprint = (after.st_ino, after.st_size, after.st_mtime_ns)
    if (before.st_ino, before.st_size, before.st_mtime_ns) != fingerprint:
        return SUPPLEMENT_MISSING
    identity = hasher.hexdigest()
    if not desc.matches_disk_sha256(identity):
        return SUPPLEMENT_MISSING
    return SessionMedia(mime, identity, after.st_size, path=path, fingerprint=fingerprint)
