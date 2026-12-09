"""Agent reads of generic files — the receiving runtime's verification half.

WHY THIS MODULE EXISTS. ``agent_files.py`` is the SEND half (stage, bind, post); this
is the half the receiving agent needs: the commitment it must match, the shape of the
descriptor it may see, and the bytes it may put in front of a model. It is deliberately
image-free — the image lane (``attachments.py``) keeps its own ``attachments_hash``,
its own sniffing digests and its own model bound.

THE HUB CONTRACT (agent-server ``docs/bridge-files-agent-read.md``, the contract of
record). A message's generic files are committed NAME-FREE:

    BridgeFilesAdmissionHashV1 =
        sha256("bridge-files-admission-v1\\n" || compact-json([[id, class, size, sha256], …]))

computed in SEND ORDER over the descriptors the hub showed. The name is excluded on
purpose: an agent is never shown the uploader's filename, so a commitment folding it in
could only be TRUSTED, never RECOMPUTED, and the receiving runtime's whole half of the
admission invariant — "the set I screened is the set the hub bound" — would be lost.
:func:`files_admission_hash` therefore re-derives the hub's own number from the
descriptor list, and a mismatch means the runtime admits nothing.

The domain separator and the JSON bytes are the hub's, not ours: ``encoding/json``
compacts and HTML-escapes (``<``, ``>``, ``&``, U+2028, U+2029 -> ``\\uXXXX``; controls
other than ``\\n``/``\\r``/``\\t`` as ``\\u00XX``, i.e. NOT Python's ``\\b``/``\\f``).
:func:`_go_json_string` reproduces those exact bytes because the hub's golden vectors
are the parity test; ``json.dumps`` differs on those escapes and would silently produce
a different commitment for an ID containing one.

TEXT ONLY. The hub serves only a ``text``-class row to an agent (every other class is
the uniform 404), so a non-text descriptor is reported — descriptor and "bytes were not
read" — and never fetched. What reaches a model is untrusted submission data: the
caller must lead it with the bridge untrusted clause, which is why this module renders
content and coverage but never a model-facing preamble of its own.

Nothing here persists or logs bytes, ids or hashes — the same no-body-cache rule as
message text (``attachments.py``).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

from local_operator.team_bridge.types import ATTACHMENT_ID_PATTERN

__all__ = [
    "FILE_CLASSES",
    "FILE_ID_PATTERN",
    "FILE_MAX_BYTES",
    "FILE_READ_MAX_BYTES_PER_FILE",
    "FILE_READ_MAX_BYTES_TOTAL",
    "FILE_READ_MAX_FILES",
    "FILE_SERVED_MIME",
    "FILES_HASH_DOMAIN",
    "FILES_MAX",
    "FileDescriptor",
    "FileRejected",
    "FileText",
    "bound_text",
    "context_caption",
    "digest_file",
    "fetch_plan",
    "files_admission_hash",
    "model_file_text",
    "parse_file_descriptors",
    "screen_listing",
    "withheld_marker",
]

#: The hub's closed class set (``models.BridgeFileClasses``). A LABEL, never a safety
#: claim: the hub byte-sniffs it at upload and never recomputes it on read.
FILE_CLASSES = ("text", "pdf", "container", "other")
#: The ONE class an agent may read (decided: text-only; every other class needs a
#: screened projection that does not exist yet).
READABLE_FILE_CLASS = "text"
#: The hub's per-message bound across images AND files (``BridgeFileMaxPerMessage``);
#: a longer descriptor list is malformed, not truncated.
FILES_MAX = 10
#: The hub's per-class UPLOAD caps (``models.BridgeFileClassMaxBytes``). They are upload
#: limits, not safety ratings: text is cheap to screen, containers are the largest
#: legitimate sharing case. A descriptor claiming more than its class cap is malformed.
FILE_CLASS_MAX_BYTES = {
    "pdf": 20 * 1024 * 1024,
    "text": 2 * 1024 * 1024,
    "container": 25 * 1024 * 1024,
    "other": 25 * 1024 * 1024,
}
#: The transport bound (``BridgeFileMaxBytes``): no descriptor may claim more at all.
FILE_MAX_BYTES = 25 * 1024 * 1024
#: What the hub SERVES for a generic file: the class never becomes a content type, so
#: a browser is never invited to render one.
FILE_SERVED_MIME = "application/octet-stream"

#: Context-read budgets (decided in the slice brief): three files, 64 KiB per file and
#: 128 KiB per read. The hub deliberately leaves sizing to the client — ``ServeContent``
#: stays range-enabled and ``HISTORY_IMAGES_MAX`` is the image precedent — so these are
#: the runtime's own ceilings, applied BEFORE anything is decoded or handed on.
FILE_READ_MAX_FILES = 3
FILE_READ_MAX_BYTES_PER_FILE = 64 * 1024
FILE_READ_MAX_BYTES_TOTAL = 128 * 1024

#: The commitment's domain separator, byte-for-byte (``models.BridgeFilesAdmissionHashV1``).
FILES_HASH_DOMAIN = b"bridge-files-admission-v1\n"

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
#: The SAME minted rule the transport enforces (``types.ATTACHMENT_ID_PATTERN``, used by
#: ``client.fetch_attachment``). A file id and an image id travel the same message-scoped
#: route and are minted by the same upload service, so the two halves of this runtime must
#: not disagree about what an id is: a parser that accepted a wider shape would hand the
#: fetch gate an id it refuses, which is a refusal discovered at the far end of a turn
#: (the screen path used to turn it into an exception and hold the whole message). The
#: hub's prose calls ids opaque — meaning "do not parse meaning into them", not "any
#: bytes are an id" — and its own commitment boundary refuses an untrimmed or over-long
#: id. One constant, one rule, checked before anything is fetched. The public name is
#: what the connector asks with; the private alias keeps this module's own call sites
#: short.
FILE_ID_PATTERN = re.compile(ATTACHMENT_ID_PATTERN)
_FILE_ID = FILE_ID_PATTERN


class FileRejected(ValueError):
    """One file failed verification. ``code`` is closed and content-free."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class FileDescriptor:
    """The hub's metadata for one bound generic file. No bytes; safe to render.

    The field set is the agent-visible one: ``id``, ``class``, ``size``, ``sha256``,
    ``state`` and the served ``mime``. ``display_name`` is NEVER part of it — an agent
    has no use for a filename and the commitment does not cover one.
    """

    id: str
    file_class: str
    size: int
    sha256: str
    state: str = "bound"
    mime: str = FILE_SERVED_MIME

    @property
    def fetchable(self) -> bool:
        """Whether the hub still holds bytes (a purged row is ``expired``)."""

        return self.state == "bound"

    @property
    def readable(self) -> bool:
        """Whether an agent may fetch this class at all (text only)."""

        return self.file_class == READABLE_FILE_CLASS

    def commitment_row(self) -> tuple[str, str, int, str]:
        """The ``[id, class, size, sha256]`` row the hub commits to."""

        return (self.id, self.file_class, self.size, self.sha256)


@dataclass(frozen=True)
class FileText:
    """One bounded, decoded text file: what a model is shown and how much of it."""

    descriptor: FileDescriptor
    text: str
    shown_bytes: int
    truncated: bool

    @property
    def budget_bytes(self) -> int:
        # Coverage measures source bytes; the model budget covers the actual
        # projected UTF-8 too, without refunding a shorter representation.
        return max(self.shown_bytes, len(self.text.encode("utf-8")))


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def parse_file_descriptors(raw: Any) -> tuple[FileDescriptor, ...] | None:
    """The validated file descriptor list, ``()`` when absent, ``None`` when malformed.

    Malformed is ANY entry failing the closed shape. The caller then treats the whole
    set as unverifiable rather than admitting a subset: the commitment covers the set,
    so a partial list can never reproduce it — and screening a subset as if complete
    would bind a verdict to bytes the screener never saw.
    """

    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > FILES_MAX:
        return None
    out: list[FileDescriptor] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            return None
        file_id = entry.get("id")
        file_class = entry.get("class")
        sha = entry.get("sha256")
        size = _non_negative_int(entry.get("size"))
        mime = entry.get("mime", FILE_SERVED_MIME)
        state = entry.get("state", "bound")
        if (
            not isinstance(file_id, str)
            or _FILE_ID.fullmatch(file_id) is None
            or file_class not in FILE_CLASSES
            or not isinstance(sha, str)
            or _SHA256_HEX.fullmatch(sha) is None
            or size is None
            or size > FILE_MAX_BYTES
            or size > FILE_CLASS_MAX_BYTES[str(file_class)]
            or not isinstance(state, str)
            or not isinstance(mime, str)
        ):
            return None
        out.append(
            FileDescriptor(
                id=file_id,
                file_class=str(file_class),
                size=size,
                sha256=sha,
                state=state,
                mime=mime,
            )
        )
    if len({d.id for d in out}) != len(out):
        return None
    return tuple(out)


def _go_json_string(value: str) -> str:
    """One Go ``encoding/json`` string literal, byte-for-byte.

    WHY NOT ``json.dumps``: the hub's commitment is ``json.Marshal`` output, which
    HTML-escapes ``<``, ``>`` and ``&`` and writes every control character except
    ``\\n``, ``\\r`` and ``\\t`` as ``\\u00XX`` — Python uses ``\\b``/``\\f`` for two of
    those and leaves ``<>&`` literal. A file id is opaque UTF-8, so the two encoders
    disagree on ids the hub accepts, and the runtime would refuse a set it had in fact
    been shown. Lone surrogates raise: ``utf8.ValidString`` refuses such an id at the
    hub, so it can never be in a commitment either.
    """

    out: list[str] = ['"']
    for char in value:
        point = ord(char)
        if char == '"':
            out.append('\\"')
        elif char == "\\":
            out.append("\\\\")
        elif point < 0x20:
            if char == "\n":
                out.append("\\n")
            elif char == "\r":
                out.append("\\r")
            elif char == "\t":
                out.append("\\t")
            else:
                out.append(f"\\u{point:04x}")
        elif char in "<>&" or point in (0x2028, 0x2029):
            out.append(f"\\u{point:04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def files_admission_hash(descriptors: Sequence[FileDescriptor]) -> str:
    """``BridgeFilesAdmissionHashV1`` over the descriptors, in SEND ORDER.

    The empty set has a defined hash on purpose, so "the message had files at screen
    time, none at context time" is a MISMATCH and never a silent pass. Order is
    significant: the screener is told the files follow in send order, and a reordered
    set is a different set.

    Returns the hex digest; the caller compares it with the hub's ``files_hash`` (or
    sends it on an allow) and refuses on any difference. Duplicate ids are refused here
    because the hub refuses them: a set whose meaning is ambiguous cannot be committed.
    """

    if len(descriptors) > FILES_MAX:
        raise FileRejected("files_too_many")
    seen: set[str] = set()
    rows: list[str] = []
    for descriptor in descriptors:
        if descriptor.id in seen:
            raise FileRejected("file_duplicate_id")
        seen.add(descriptor.id)
        encoded = ",".join(
            (
                _go_json_string(descriptor.id),
                _go_json_string(descriptor.file_class),
                str(descriptor.size),
                _go_json_string(descriptor.sha256),
            )
        )
        rows.append(f"[{encoded}]")
    payload = FILES_HASH_DOMAIN + ("[" + ",".join(rows) + "]").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def bound_text(data: bytes, limit: int = FILE_READ_MAX_BYTES_PER_FILE) -> tuple[bytes, bool]:
    """The longest complete-rune prefix of ``data`` within ``limit`` bytes.

    A cut mid-rune would hand a model a replacement character that was never in the
    file, so the truncation point backs up to the last complete UTF-8 sequence. The
    hub guarantees a readable row is UTF-8 without NUL; anything else is refused by the
    caller's verification, not repaired here.
    """

    if len(data) <= limit:
        return data, False
    cut = data[:limit]
    # Back up over a partial multi-byte sequence: at most three continuation bytes.
    for back in range(0, min(4, len(cut)) + 1):
        tail = cut[: len(cut) - back] if back else cut
        try:
            tail.decode("utf-8")
        except UnicodeDecodeError:
            continue
        return tail, True
    return b"", True


def digest_file(descriptor: FileDescriptor, data: bytes) -> FileText:
    """Verify a whole file against its descriptor, then bound it for the model.

    Two checks, both from the descriptor the hub showed: the byte count and the
    content hash. A file whose bytes do not hash to what the commitment covers can
    never be presented as that file, so a mismatch is a refusal (the caller reports
    the descriptor and states the bytes were not used) rather than a best-effort body.

    ``truncated`` then limits what a MODEL is shown to the display ceiling: a 200 KiB
    text file read at 64 KiB is truncated, and saying so is what keeps a partial view
    from being read as the whole document.
    """

    if len(data) != descriptor.size:
        raise FileRejected("file_size_mismatch")
    if hashlib.sha256(data).hexdigest() != descriptor.sha256:
        raise FileRejected("file_sha256_mismatch")
    bounded, cut = bound_text(data)
    try:
        text = bounded.decode("utf-8")
    except UnicodeDecodeError:
        raise FileRejected("file_not_text") from None
    if "\x00" in text:
        raise FileRejected("file_not_text")
    return FileText(
        descriptor=descriptor,
        text=text,
        shown_bytes=len(bounded),
        truncated=cut or len(bounded) < descriptor.size,
    )


# Shared by the pre-admission and context paths: even an old grant or an
# owner bypass does not authorize sending blocked file text to a model.
FILE_PROJECTION_BLOCKED = "file_projection_blocked"

# The complete file must have this shape, not merely the bounded prefix. Only
# one canonical record per LF-terminated line; no whitespace, commands, mixed
# formats or invisible characters can ride this projection.
_ID_INVENTORY = re.compile(r"(?:[0-9a-f]{24}\n)+", re.ASCII)


def model_file_text(descriptor: FileDescriptor, data: bytes) -> FileText:
    """Verify, then apply existing local guards to the exact bounded preview."""

    from .screening import opaque_payload
    from .secret_guard import credential_classes

    item = digest_file(descriptor, data)
    projected = None
    try:
        credentials = credential_classes(item.text)
        opaque = opaque_payload(item.text)
        if (
            not credentials
            and opaque == "encoded_blob"
            and not item.truncated
            and _ID_INVENTORY.fullmatch(item.text)
        ):
            # Explicit records, never a decoder. The closed grammar also makes
            # instruction text impossible when the blob detector returns early.
            projected = replace(
                item,
                text="24-hex record inventory (literal data):\n"
                + "\n".join(
                    f"Record {number}: {value}"
                    for number, value in enumerate(item.text.splitlines(), 1)
                ),
            )
    except Exception:  # noqa: BLE001 — redact any scanner error and fail closed
        # A guard that cannot answer is not permission to send the bytes. Do
        # not retain scanner errors that could name or quote the matched data.
        raise FileRejected(FILE_PROJECTION_BLOCKED) from None
    if projected is not None:
        if projected.budget_bytes > FILE_READ_MAX_BYTES_PER_FILE:
            raise FileRejected("file_projection_too_large")
        return projected
    if credentials or opaque:
        raise FileRejected(FILE_PROJECTION_BLOCKED)
    return item


def fetch_plan(
    descriptors: Sequence[FileDescriptor], *, max_files: int = FILE_READ_MAX_FILES
) -> tuple[tuple[FileDescriptor, ...], tuple[FileDescriptor, ...]]:
    """Split descriptors into ``(fetchable text files to fetch, the rest)``.

    The budget is three files per read, applied in SEND ORDER so the same message yields
    the same three files on every read (a set that varies per read would make a
    long-truncated read look complete). Unreadable classes, expired rows and anything
    past the budget are returned in the second element and are REPORTED by the caller —
    never fetched, never silently dropped.
    """

    to_fetch: list[FileDescriptor] = []
    rest: list[FileDescriptor] = []
    for descriptor in descriptors:
        if descriptor.fetchable and descriptor.readable and len(to_fetch) < max_files:
            to_fetch.append(descriptor)
        else:
            rest.append(descriptor)
    return tuple(to_fetch), tuple(rest)


def screen_listing(descriptors: Sequence[FileDescriptor], texts: Mapping[str, "FileText"]) -> str:
    """The v4 ``{{files}}`` slot: one listing line, then the text that follows as data.

    The hub's placeholder contract (``bridge.ScreenFiles``) is "one line per file as
    class and size, e.g. ``Files: 2 (1: text 4310 bytes; 2: pdf 2301994 bytes)``, and
    for a TEXT-class file its first bytes follow that line, inside the same nonce
    wrapper". Server-sourced metadata only: never a display name, id, hash or MIME —
    the name is content the admitting runtime is never shown.

    A text file's body is the SAME bounded view the context read shows, so the screen
    that admits a file set always screened exactly the bytes a later read can put in
    front of the agent ("one truncation, two consumers"). Coverage is stated whenever
    the body was cut: a screener must never be told a partial file is whole, and the
    absent/over-budget cases say so by name rather than vanishing from the listing.
    """

    parts = "; ".join(
        f"{index}: {d.file_class} {d.size} bytes" for index, d in enumerate(descriptors, start=1)
    )
    lines = [f"Files: {len(descriptors)} ({parts})"]
    for index, descriptor in enumerate(descriptors, start=1):
        if not descriptor.readable:
            lines.append(
                f"File {index} ({descriptor.file_class}, {descriptor.size} bytes): "
                "contents not read."
            )
            continue
        item = texts.get(descriptor.id)
        if item is None:
            lines.append(f"File {index} (text, {descriptor.size} bytes): contents not read.")
            continue
        coverage = (
            f"first {item.shown_bytes} of {descriptor.size} bytes"
            if item.truncated
            else f"all {item.shown_bytes} bytes"
        )
        lines.append(f"File {index} (text, {descriptor.size} bytes; {coverage}) follows as data:")
        lines.append(item.text)
    return "\n".join(lines)


def context_caption(
    files: Iterable[FileText],
    unread: Iterable[tuple[FileDescriptor, str]],
    *,
    source: str,
) -> str:
    """The per-file receipt lines for a context read — never the bytes themselves.

    Kept apart from :func:`screen_listing` because the two consumers owe the model
    different things: the screener must SEE the bytes to judge them, while the agent's
    context gets provenance (which file, which class, how much of it) around content
    the caller renders.

    ``unread`` pairs each file that produced no content with the CLOSED reason it did
    not, because the causes are not interchangeable: a text file skipped for the read's
    budget is a different fact from one the hub refused, one whose bytes failed their
    hash, and one whose class an agent may never read. Reporting every case as "over
    the budget" stated a true-shaped sentence about the wrong cause.
    """

    lines = [source]
    for index, item in enumerate(files, start=1):
        coverage = (
            f"first {item.shown_bytes} of {item.descriptor.size} bytes"
            if item.truncated
            else f"all {item.shown_bytes} bytes"
        )
        lines.append(
            f"{index}. file {item.descriptor.id} "
            f"({item.descriptor.file_class}, {item.descriptor.size} bytes) — {coverage}"
        )
    for descriptor, reason in unread:
        head = f"- file {descriptor.id} ({descriptor.file_class}, {descriptor.size} bytes) — "
        if reason == "class":
            lines.append(head + "bytes not read: only text-class files are readable by an agent")
        elif reason == "expired":
            lines.append(head + f"bytes unavailable: {descriptor.state}")
        elif reason == "budget_files":
            lines.append(head + "bytes not read: over this read's 3-file budget")
        elif reason == "budget_bytes":
            lines.append(head + "bytes not read: over this read's 128 KiB total")
        elif reason == "set_mismatch":
            lines.append(head + "bytes not read: the file SET does not match the hub's commitment")
        elif reason == "refused":
            lines.append(
                head + "bytes not read: the hub did not serve them "
                "(revoked, expired or not admitted)"
            )
        else:  # unverified
            lines.append(
                head + "bytes not read: they did not match the descriptor's size and sha256"
            )
    return "\n".join(lines)


#: The closed reasons a file set stays unread, and the one sentence each becomes. A model
#: reading a card or a history page gets the CAUSE, never a bare code: "too large to
#: screen" is something a person can act on, ``too_large`` is not.
_WITHHELD_REASONS = {
    "unverified": "could not be verified against the hub's commitment",
    "unadmitted": "not admitted by screening",
    "too_large": "too large to screen in one read",
    "unavailable": "not available to this agent",
    "file_policy": (
        "local file safety checks did not allow this set; send a plain-text excerpt "
        "without secrets or opaque data"
    ),
    "non_text": "only text-class files are readable by an agent",
    "unsupported": "file screening is not supported here; send a plain-text excerpt",
    "screen_unavailable": "the file safety screen could not complete; resend the text files",
    "screen_timeout": "the file safety screen timed out; resend the text files",
    "screen_budget": "the file safety screen reached its budget; resend the files later",
    "screen_refused": (
        "the file safety screen did not allow this set; send a safe plain-text excerpt"
    ),
    "grant_refused": "the hub did not accept the file grant; resend the text files",
    "no_grant": "no file grant was recorded; resend the text files in a new message",
    "legacy_release": (
        "the owner release covered the body, but no file grant is visible in this read; "
        "ask for a safe excerpt in a fresh message if needed"
    ),
}

# A legacy/count-only note never describes a confirmed admission outcome.
FILE_WITHHELD_CODES = frozenset(_WITHHELD_REASONS) - {"legacy_release"}


def release_file_summary(count: int, reason: str) -> str:
    """Agent-facing release summary; uses only the closed local reason vocabulary."""

    noun = "file" if count == 1 else "files"
    detail = _WITHHELD_REASONS.get(reason, _WITHHELD_REASONS["no_grant"])
    next_step = {
        "unverified": "ask the sender to resend a safe text file in a fresh message",
        "unavailable": "ask the sender to resend a safe text file in a fresh message",
        "too_large": "ask the sender for a smaller plain-text excerpt",
        "non_text": "ask the sender for a safe plain-text excerpt",
        "unadmitted": "ask for a safe excerpt in a fresh message if needed",
    }.get(reason)
    if next_step:
        detail = f"{detail}; {next_step}"
    if reason == "legacy_release":
        # Count-only history describes this read, not the hub's admission outcome.
        return f"{count} {noun} not visible in this read: {detail}"
    return f"{count} {noun} not included: {detail}"


def withheld_marker(count: int, reason: str) -> str:
    """The honest refusal line: files exist on a message that admitted none to us.

    ``reason`` is the closed cause the caller determined (``unadmitted``: no grant;
    ``unverified``: descriptor set malformed or hash mismatch; ``unavailable``: an
    expired row). The count is metadata the hub serves to every reader, so stating it
    discloses nothing about content.
    """

    noun = "file" if count == 1 else "files"
    detail = _WITHHELD_REASONS.get(reason, _WITHHELD_REASONS["no_grant"])
    return f"[{count} {noun} withheld: {detail}]"
