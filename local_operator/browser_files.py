"""File policy for the browser tool: what may be downloaded, what may be uploaded.

ONE module for both hosts and for the tool, because the rules must be identical
on every host and a second implementation is how two hosts start disagreeing
(design §10.1). It is deliberately a plain-function module — no state, no socket,
no import of ``browser_bridge`` — so the desktop app's code does not have to
import the extension bridge to learn what a PDF is.

Three jobs, and nothing else:

* :func:`safe_name` — the only door a page-supplied string may pass through
  before it becomes a path component, a log line, an audit row or an approval
  prompt (design §10.2, §9.2.6).
* :func:`classify_download` — content-first classification of a file that has
  LANDED, returning the verdict the model is told (design §5.3, §10.2).
* :func:`check_upload` — the unconditional pre-flight gate a local path must
  pass before its bytes are handed to a browser (design §9.2).

**Content wins over the name, in one direction only.** A ``.txt`` whose bytes
are a PE executable is DENIED; a ``.exe`` name over PDF bytes is allowed *as a
PDF*, renamed. That asymmetry is the design (§10.2's table), not an oversight.

**The tables are data, and they are the source of truth for the generated
TypeScript** (`extension/src/driver/file-transfer.tables.gen.ts`): the deny/allow
lists, the caps, and a hand-written conformance fixture whose expectations the
generator re-derives from :func:`classify_bytes`. A generator that merely
serialised Python's output would be a tautology; one that must reproduce
hand-written expectations is a gate (design §10.4).

**Sniffing is a hand-rolled signature table, not a library.** The design
recommends PyPI ``filetype`` (MIT, dependency-free); this build takes the
documented fallback instead because PR A is under a no-new-default-dependency
constraint. The cost is named where it bites: without reading the archive's
first entries a hand table cannot tell a ``.docx`` from a plain ``.zip``, so
both are one "ZIP container" class and the NAME decides which of the two the
file is reported as. Nothing is looser as a result — the class is on the
allow-list either way — but it is strictly weaker than the library, exactly as
the design's fallback paragraph says.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import stat
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, NamedTuple, Sequence
from urllib.parse import urlsplit

from local_operator.atomic_files import is_link, stat_is_link
from local_operator.paths import config_dir

# The layout names are IMPORTED, not re-spelled: the allow below must point at exactly the
# directory the session writes its scratchpad to, and a second copy of either name is how the
# two would drift apart. Both modules are stdlib-only (retention) or retention-only (scratchpad),
# so this keeps the module free of the bridge and of anything heavy.
from local_operator.scratchpad import SCRATCHPAD_DIRNAME
from local_operator.session.retention import SESSIONS_DIRNAME

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Caps (design §10.3)
# ---------------------------------------------------------------------------
#
# Module constants rather than settings, deliberately: AGENTS.md requires every
# new configuration key to be registered in `settings_io.py` with a section, a
# scope and a consumer binding, and to be covered by
# `test_every_default_matches_its_consumer`. Five keys for five numbers nobody
# has yet wanted to change is a `/settings` tax for a hypothetical need, so the
# numbers live here and a settings follow-up can add them if the operator ever
# wants to raise one (design §16.3).

#: Per downloaded file. A page that streams gigabytes is a denial of service on
#: the agent's own turn, and the browser process reads the bytes into memory.
DOWNLOAD_MAX_BYTES = 256 * 1024 * 1024
#: Per `download` call — one page can start many downloads from one click.
DOWNLOAD_MAX_FILES_PER_CALL = 20
#: Per session, over the whole directory. Checked BEFORE a call rather than
#: mid-flight, so an over-quota session is refused without arming anything.
#: Stated precisely because the number reads like a bound on the directory:
#: it bounds the NEXT call ("refuse when the directory already exceeds it"),
#: so a session can sit up to one call's worth above it (review round 1, R5).
DOWNLOAD_MAX_TOTAL_BYTES_PER_SESSION = 2 * 1024**3
#: How long a `download` waits for the page to start one. The tool may raise it
#: through ``timeout_s`` up to the ceiling below; the ceiling exists because a
#: browser command cannot hold a tab's lock indefinitely.
DOWNLOAD_TIMEOUT_S = 120.0
DOWNLOAD_TIMEOUT_MAX_S = 600.0
#: Per uploaded file, and per `upload` call.
UPLOAD_MAX_BYTES = 256 * 1024 * 1024
UPLOAD_MAX_FILES = 10
#: Per recording clip (D6). The host streams the encoded frames into a
#: delete-on-close temp file and only publishes at stop, so this ceiling bounds
#: what ONE recording may take off the host's temp volume and put on disk here.
#: Not a session quota: recordings have no per-session ceiling in v1 (D6 says so
#: rather than leaving the gap implicit).
RECORD_MAX_BYTES = 64 * 1024 * 1024
#: Recording length in WHOLE seconds, because the host's `durationOf` requires
#: `Number.isInteger` (ui `recording.ts`): a fractional value is refused there
#: with `record_failed`, after the approval prompt, so this end refuses it first
#: with a reason the model can act on (review round 1, R1-2). The host's own
#: timer auto-stops and finalises at this value, so a caller that forgets to
#: stop still gets a file rather than an encoder left running.
RECORD_DEFAULT_DURATION_S = 120
RECORD_MIN_DURATION_S = 1
RECORD_MAX_DURATION_S = 600
#: The viewport an agent-chosen `record_start` may ask for (RS1). The desktop
#: host mirrors these three names; they live here because this module is where
#: every recording LIMIT the harness polices already lives (bytes, seconds).
#: 4K is the shipped ceiling rather than the encoder's: 8K and 10K encode too
#: (measured 778 % / 715 % CPU and 1.2 / 1.9 GB encoder RSS), and that price is
#: not what a clip is for. Raising the ceiling is a constant change plus docs.
RECORD_MIN_SIDE = 240
RECORD_MAX_SIDE = 3840
#: 3840x2160 in pixels. A LIMIT ON AREA, not on either side, so a portrait
#: 2160x3840 passes while a square 3840x3840 (14.7 Mpx) does not.
RECORD_MAX_PIXELS = RECORD_MAX_SIDE * 2160

#: Fallback basename when a page-supplied name sanitises to nothing usable.
_FALLBACK_STEM = "download"
#: Names are capped in BYTES, not characters: the filesystem limit is 255 bytes
#: and a uniquifying suffix has to fit beside it.
MAX_NAME_BYTES = 200


@dataclass(frozen=True)
class Policy:
    """The tunable part of the policy: the caps, as one injectable object.

    The signature/extension tables are deliberately NOT on this object. They are
    emitted into TypeScript (see the module docstring), so an instance-level copy
    would be a second source of truth for the same data — the thing §10.4 exists
    to prevent. The caps have no TS consumer today, so they can be instance data
    and a test can shrink them without monkeypatching module globals.
    """

    download_max_bytes: int = DOWNLOAD_MAX_BYTES
    download_max_files: int = DOWNLOAD_MAX_FILES_PER_CALL
    download_max_session_bytes: int = DOWNLOAD_MAX_TOTAL_BYTES_PER_SESSION
    upload_max_bytes: int = UPLOAD_MAX_BYTES
    upload_max_files: int = UPLOAD_MAX_FILES


DEFAULT = Policy()

DownloadClass = Literal["allow", "deny", "unknown"]


#: A classification, and the exact words the model is given for it.
#:
#: ``reason`` is "" when there is nothing to say (an allowed file whose name
#: already matches its content). ``sniffed`` is the CLASS name the content
#: matched, or "" when nothing matched — the extension is derived from the class
#: (``sniffed_ext``) rather than being a second field, so the two can never
#: disagree.
class Verdict(NamedTuple):
    kind: DownloadClass
    reason: str
    sniffed: str
    safe_name: str


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentClass:
    """One signature class: what the bytes are, and what names fit it.

    ``exts`` is the set of extensions the class is *name-consistent* with. A file
    whose name is outside that set is still allowed when the class is on the
    allow-list — it is RENAMED to ``ext`` and the rename is reported (design
    §10.2's third row). A deny class has no such repair: content wins, and the
    file is deleted.
    """

    name: str
    label: str
    ext: str
    exts: frozenset[str]
    #: (offset, bytes) pairs, any one of which identifies the class. Offsets
    #: other than 0 are what makes RIFF containers and TAR distinguishable.
    signatures: tuple[tuple[int, bytes], ...] = ()
    #: Signatures that live at the END of the file (``koly`` closes a DMG).
    footer: tuple[bytes, ...] = ()


#: Classes whose CONTENT is refused outright. A name is not consulted: the class
#: list is what catches a novel extension over executable bytes (design §10.2).
DENY_CLASSES: tuple[ContentClass, ...] = (
    ContentClass(
        name="pe",
        label="a Windows executable (PE)",
        ext="exe",
        exts=frozenset({"exe", "dll", "sys", "scr", "com", "cpl", "ocx", "drv", "efi"}),
        signatures=((0, b"MZ"),),
    ),
    ContentClass(
        name="elf",
        label="a Linux executable (ELF)",
        ext="elf",
        exts=frozenset({"elf", "so", "bin"}),
        signatures=((0, b"\x7fELF"),),
    ),
    ContentClass(
        name="macho",
        label="a compiled binary (Mach-O or Java bytecode)",
        ext="bin",
        exts=frozenset({"dylib", "bin"}),
        # `CAFEBABE` is BOTH a Mach-O universal binary and Java bytecode; both are
        # denied, so distinguishing them would only produce a nicer label.
        signatures=(
            (0, b"\xfe\xed\xfa\xce"),
            (0, b"\xce\xfa\xed\xfe"),
            (0, b"\xfe\xed\xfa\xcf"),
            (0, b"\xcf\xfa\xed\xfe"),
            (0, b"\xca\xfe\xba\xbe"),
        ),
    ),
    ContentClass(
        name="script",
        label="a script (shebang)",
        ext="sh",
        exts=frozenset({"sh", "bash", "zsh", "command", "scpt"}),
        signatures=((0, b"#!"),),
    ),
    ContentClass(
        name="dex",
        label="Android bytecode (DEX)",
        ext="dex",
        exts=frozenset({"dex", "apk"}),
        signatures=((0, b"dex\n"),),
    ),
    ContentClass(
        name="wasm",
        label="a WebAssembly module",
        ext="wasm",
        exts=frozenset({"wasm"}),
        signatures=((0, b"\x00asm"),),
    ),
    ContentClass(
        name="crx",
        label="a Chrome extension package (CRX)",
        ext="crx",
        exts=frozenset({"crx"}),
        signatures=((0, b"Cr24"),),
    ),
    ContentClass(
        name="dmg",
        label="a macOS disk image",
        ext="dmg",
        exts=frozenset({"dmg"}),
        footer=(b"koly",),
    ),
    ContentClass(
        name="xar",
        label="a macOS installer package (XAR)",
        ext="pkg",
        exts=frozenset({"pkg"}),
        signatures=((0, b"xar!"),),
    ),
)

#: Classes whose content is KEPT. The name decides which of two names for the
#: same bytes is right (``zip`` covers both an archive and an OOXML document).
ALLOW_CLASSES: tuple[ContentClass, ...] = (
    ContentClass(
        name="pdf",
        label="a PDF document",
        ext="pdf",
        exts=frozenset({"pdf"}),
        signatures=((0, b"%PDF"),),
    ),
    ContentClass(
        name="zip",
        label="a ZIP container (archive or an OOXML/OpenDocument document)",
        ext="zip",
        exts=frozenset({"zip", "docx", "xlsx", "pptx", "odt", "ods", "odp", "epub", "pages"}),
        signatures=((0, b"PK\x03\x04"), (0, b"PK\x05\x06"), (0, b"PK\x07\x08")),
    ),
    ContentClass(
        name="ole2",
        label="a legacy Office document (OLE2)",
        ext="doc",
        exts=frozenset({"doc", "xls", "ppt", "msg"}),
        signatures=((0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"),),
    ),
    ContentClass(
        name="gzip",
        label="a gzip archive",
        ext="gz",
        exts=frozenset({"gz", "tgz"}),
        signatures=((0, b"\x1f\x8b"),),
    ),
    ContentClass(
        name="bzip2",
        label="a bzip2 archive",
        ext="bz2",
        exts=frozenset({"bz2", "tbz2"}),
        signatures=((0, b"BZh"),),
    ),
    ContentClass(
        name="xz",
        label="an xz archive",
        ext="xz",
        exts=frozenset({"xz", "txz"}),
        signatures=((0, b"\xfd7zXZ\x00"),),
    ),
    ContentClass(
        name="7z",
        label="a 7-Zip archive",
        ext="7z",
        exts=frozenset({"7z"}),
        signatures=((0, b"7z\xbc\xaf\x27\x1c"),),
    ),
    ContentClass(
        name="rar",
        label="a RAR archive",
        ext="rar",
        exts=frozenset({"rar"}),
        signatures=((0, b"Rar!\x1a\x07"),),
    ),
    ContentClass(
        name="tar",
        label="a TAR archive",
        ext="tar",
        exts=frozenset({"tar"}),
        signatures=((257, b"ustar"),),
    ),
    ContentClass(
        name="png",
        label="a PNG image",
        ext="png",
        exts=frozenset({"png"}),
        signatures=((0, b"\x89PNG\r\n\x1a\n"),),
    ),
    ContentClass(
        name="jpeg",
        label="a JPEG image",
        ext="jpg",
        exts=frozenset({"jpg", "jpeg", "jpe"}),
        signatures=((0, b"\xff\xd8\xff"),),
    ),
    ContentClass(
        name="gif",
        label="a GIF image",
        ext="gif",
        exts=frozenset({"gif"}),
        signatures=((0, b"GIF87a"), (0, b"GIF89a")),
    ),
    ContentClass(
        name="webp",
        label="a WebP image",
        ext="webp",
        exts=frozenset({"webp"}),
        signatures=((8, b"WEBP"),),
    ),
    ContentClass(
        name="bmp",
        label="a BMP image",
        ext="bmp",
        exts=frozenset({"bmp"}),
        signatures=((0, b"BM"),),
    ),
    ContentClass(
        name="tiff",
        label="a TIFF image",
        ext="tiff",
        exts=frozenset({"tif", "tiff"}),
        signatures=((0, b"II*\x00"), (0, b"MM\x00*")),
    ),
    ContentClass(
        name="heic",
        label="a HEIF image",
        ext="heic",
        exts=frozenset({"heic", "heif"}),
        # `ftyp` at 4 with a HEIF brand at 8, the same discrimination
        # `media.sniff_image` makes for the image pipeline.
        signatures=(
            (8, b"heic"),
            (8, b"heix"),
            (8, b"hevc"),
            (8, b"mif1"),
            (8, b"msf1"),
        ),
    ),
    ContentClass(
        name="mp4",
        label="an MP4/QuickTime movie",
        ext="mp4",
        exts=frozenset({"mp4", "m4a", "m4v", "mov"}),
        signatures=((4, b"ftyp"),),
    ),
    ContentClass(
        name="webm",
        label="a WebM/Matroska movie",
        ext="webm",
        exts=frozenset({"webm", "mkv"}),
        signatures=((0, b"\x1aE\xdf\xa3"),),
    ),
    ContentClass(
        name="ogg",
        label="an Ogg stream",
        ext="ogg",
        exts=frozenset({"ogg", "oga", "ogv", "opus"}),
        signatures=((0, b"OggS"),),
    ),
    ContentClass(
        name="wav",
        label="a WAV audio file",
        ext="wav",
        exts=frozenset({"wav"}),
        signatures=((8, b"WAVE"),),
    ),
    ContentClass(
        name="avi",
        label="an AVI movie",
        ext="avi",
        exts=frozenset({"avi"}),
        signatures=((8, b"AVI "),),
    ),
    ContentClass(
        name="flac",
        label="a FLAC audio file",
        ext="flac",
        exts=frozenset({"flac"}),
        signatures=((0, b"fLaC"),),
    ),
    ContentClass(
        name="mp3",
        label="an MP3 audio file",
        ext="mp3",
        exts=frozenset({"mp3"}),
        signatures=((0, b"ID3"), (0, b"\xff\xfb"), (0, b"\xff\xf3"), (0, b"\xff\xf2")),
    ),
    ContentClass(
        name="rtf",
        label="an RTF document",
        ext="rtf",
        exts=frozenset({"rtf"}),
        signatures=((0, b"{\\rtf"),),
    ),
)

#: Extensions that are refused on the NAME alone, over any content.
#:
#: This is the half a content table cannot cover: a Windows shortcut, a `.reg`
#: import, a macOS `.command` or a `.jar` is identified by its extension, and the
#: bytes of several of them (`.url`, `.reg`) are plain text. Content is still
#: checked FIRST, so a `.txt` holding a PE is caught by the class above.
DENY_EXTS: frozenset[str] = frozenset(
    {
        "apk",
        "app",
        "bat",
        "bash",
        "cmd",
        "com",
        "command",
        "cpl",
        "crx",
        "dex",
        "dll",
        "dmg",
        "drv",
        "exe",
        "hta",
        "jar",
        "lnk",
        "msp",
        "mst",
        "msi",
        "ocx",
        "pkg",
        "ps1",
        "psm1",
        "reg",
        "scpt",
        "scr",
        "sh",
        "sys",
        "url",
        "vbe",
        "vbs",
        "wasm",
        "wsf",
        "zsh",
    }
)

#: Extensions that are allowed on the NAME alone, because the format has no
#: signature to match. SVG is deliberately ABSENT: it is script-bearing markup,
#: so it lands in `unknown` — kept, flagged, never opened (design §10.2).
TEXT_EXTS: frozenset[str] = frozenset(
    {"txt", "md", "markdown", "csv", "tsv", "json", "xml", "log", "yaml", "yml"}
)

#: Credential-bearing basenames, matched case-insensitively with `fnmatch`
#: (design §9.2.4). A DENY list rather than an allow list: the operator asked for
#: documents and a long tail (a `.drawio`, an `.stl`, a `.msg`), and the secret
#: classes are enumerable while the safe ones are not.
CREDENTIAL_NAME_PATTERNS: tuple[str, ...] = (
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    ".netrc",
    "_netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".my.cnf",
    ".dockercfg",
    ".env",
    ".env.*",
    "credentials",
    "credentials.json",
    "service-account*.json",
    "*.keychain",
    "*.keychain-db",
)

#: Path COMPONENTS (anywhere in the resolved path) that refuse an upload.
CREDENTIAL_COMPONENTS: frozenset[str] = frozenset(
    {".ssh", ".gnupg", ".aws", ".azure", ".kube", "keychains", "secrets"}
)

_SNIFF_HEAD_BYTES = 65_536
#: Enough for `koly` and for a DMG's trailing structures; DMG is the only class
#: whose signature lives at the end.
_SNIFF_FOOTER_BYTES = 4096


# ---------------------------------------------------------------------------
# Name sanitising
# ---------------------------------------------------------------------------

#: C0 and C1 control characters, which are terminal escapes waiting to happen:
#: an allow-listed filename is displayed in an approval prompt and in the
#: session's scrollback, so this is an injection into the operator's card, the
#: same threat `_display_target` exists for on paths.
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
#: Bidi and zero-width overrides: `evil.exe` written with an RTL override
#: DISPLAYS as `evilexe.pdf`, which is the whole point of including them.
_BIDI_ZERO_WIDTH_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
_WINDOWS_RESERVED_STEMS = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def _fallback_name(raw: str) -> str:
    """A generated basename for a name that cannot be used as one.

    The design says ``download-<8 hex of sha256(url+stamp)>``; this hashes the
    RAW name instead, because ``safe_name`` is the single door and has no url —
    and it uses FNV-1a, not sha256, because the value is a NAME rather than an
    integrity claim and the extension must compute the same one synchronously
    (``crypto.subtle`` is async, and a hand-rolled SHA-256 in a vendored policy
    module would be a second implementation of a security primitive for no gain).
    Determinism from the input is what makes it testable; a collision between two
    different hostile names is what the per-call uniquifying suffix is for.
    """
    digest = 0x811C9DC5
    for byte in raw.encode("utf-8", "replace"):
        digest = ((digest ^ byte) * 0x01000193) & 0xFFFFFFFF
    return f"{_FALLBACK_STEM}-{digest:08x}"


def _truncate_bytes(name: str, limit: int) -> str:
    """Cut ``name`` to at most ``limit`` UTF-8 bytes, keeping its extension.

    Two steps rather than one: the stem is truncated on a character boundary
    (never mid-codepoint) and the extension is preserved, because a long name
    that loses its extension is a file the user cannot open.
    """
    head, dot, ext = name.rpartition(".")
    if not dot or len(ext) > 12:
        head, ext = name, ""
    # The extension wins the budget when it cannot fit beside a minimal stem.
    if len(ext.encode("utf-8")) > limit - 8:
        return _truncate_bytes(name[: len(name) // 2], limit)
    budget = limit - (len(ext.encode("utf-8")) + 1 if ext else 0)
    while len(head.encode("utf-8")) > budget:
        head = head[: len(head) - 1]
    return f"{head}.{ext}" if ext else head


def _generated_name(raw: str, sniffed_ext: str) -> str:
    """The generated basename, carrying the sniffed extension when there is one.

    The sniffed extension is applied here too, not only on the ordinary path:
    a name like ``"  "`` or ``CON.txt`` sanitises to nothing usable, and the
    content is then the ONLY thing that can name the file. Without this the
    corrected-name rule would silently skip exactly the files whose name was
    least trustworthy.
    """
    fallback = _fallback_name(raw)
    return f"{fallback}.{sniffed_ext}" if sniffed_ext else fallback


def safe_name(raw: str, *, sniffed_ext: str = "") -> str:
    """The sanitised basename a page-supplied (or caller-supplied) name may use.

    Everything here is a hostile-name defence, and each clause is one row of the
    design's enumeration (§10.2): both separator flavours, NUL and C0/C1, the
    bidi/zero-width overrides, `.`/`..`, the Windows reserved stems, trailing
    dots and spaces (which Windows silently drops, making `evil.exe ` and
    `evil.exe` the same file there and different files here), and the byte cap.

    ``sniffed_ext`` corrects the extension to what the CONTENT turned out to be,
    which is the only case where a name is changed rather than merely cleaned.
    """
    name = raw.replace("\\", "/")
    name = name.rsplit("/", 1)[-1]
    name = _CONTROL_RE.sub("", name)
    name = _BIDI_ZERO_WIDTH_RE.sub("", name)
    name = unicodedata.normalize("NFC", name).strip().rstrip(". ")
    if not name or name in {".", ".."}:
        return _generated_name(raw, sniffed_ext)
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    if stem.lower() in _WINDOWS_RESERVED_STEMS:
        # `CON.txt` is as reserved as `CON` on Windows, which is why the STEM is
        # what is tested and the whole name is what is replaced.
        return _generated_name(raw, sniffed_ext)
    if sniffed_ext and ext.lower() != sniffed_ext.lower():
        stem = stem or name
        ext = sniffed_ext
    return _truncate_bytes(f"{stem}.{ext}" if ext else stem, MAX_NAME_BYTES)


#: Declared types that carry no information, so quoting one would read as a
#: signal the server never sent. Compared lowercased.
_GENERIC_MIMES = frozenset(
    {"", "application/octet-stream", "binary/octet-stream", "application/binary", "unknown"}
)
#: The declared type lands in model-facing text AND in an audit row, so it is
#: capped like a name is; 80 bytes is far past any real `Content-Type`.
MAX_MIME_BYTES = 80
#: The host's read-back marker is a composed SENTENCE rather than a type: the
#: extension builds `"unavailable — the read-back failed (" + describeError(e) +
#: ")"`, and `describeError` caps the ERROR TEXT at 120 *characters* — so an
#: honest marker reaches ~158-159 bytes for an ASCII error, and more when the
#: error text is multibyte (120 characters is not 120 bytes). This ceiling sits
#: above that composed bound with headroom, and :func:`readback_label` marks any
#: clip visibly, because no fixed ceiling can bound an honest marker whose message
#: is multibyte (review round 3's MINOR-1 / QA's Q-2).
MAX_READBACK_BYTES = 200
#: Appended when a host-supplied diagnostic had to be clipped, so a truncated
#: value is never read as the whole one (review round 3's Q-2).
CLIP_MARK = "\u2026"


def redact_name(name: str) -> str:
    """A refused file's name, for the audit row: first character plus an ellipsis.

    The model is told the real name (its context is the user's own transcript);
    the audit file is not, because a log that maps where the secrets are is a
    second copy of the thing the refusal exists to protect (design §9.4).
    """
    return f"{name[:1]}\u2026" if name else ""


def _outside_text(raw: str) -> str:
    """A string from OUTSIDE, with the characters that would let it lie removed.

    One door for every host-supplied label that is interpolated into
    model-facing text and into an audit row, so there is a single answer to "is
    this safe to print": C0/C1 controls (a terminal escape, and a `\r\n` that
    grows the tool result by a line the host chose) and the bidi/zero-width
    overrides (`evil.exe` written with an RTL override DISPLAYS as
    `evilexe.pdf`). Removed rather than replaced by a space: these are not
    whitespace to preserve, and a substitution would insert a separator the host
    never sent.
    """
    return _BIDI_ZERO_WIDTH_RE.sub("", _CONTROL_RE.sub("", str(raw or ""))).strip()


def declared_mime_label(raw: str) -> str:
    """The host's declared `Content-Type`, sanitised, or "" when it says nothing.

    A HINT and never a decision: §5.3 keeps the filesystem as the truth, so this
    is only quoted in the rename sentence and carried into the audit row. It is
    sanitised because it is a string from OUTSIDE landing in the transcript and
    in the log — the class `safe_name` exists for, and the same one that makes
    `redact_name` redact — and dropped when it is generic, so the copy can never
    imply a signal the server did not send.
    """
    label = _outside_text(raw)
    if label.lower() in _GENERIC_MIMES:
        return ""
    return _truncate_bytes(label, MAX_MIME_BYTES)


def _clip_text(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` UTF-8 bytes, keeping its HEAD, marked.

    Deliberately not :func:`_truncate_bytes`: that one preserves a filename's
    EXTENSION, which a diagnostic sentence does not have — run over a marker it
    keeps a fragment of the tail and drops the middle, so
    `... failed (timeout waiting for promise.js)` would come back as
    `... promise.js`. A sentence loses its tail instead, on a character boundary
    (never mid-codepoint), and says it was cut.
    """
    if len(text.encode("utf-8")) <= limit:
        return text
    room = max(limit - len(CLIP_MARK.encode("utf-8")), 0)
    return text.encode("utf-8")[:room].decode("utf-8", "ignore") + CLIP_MARK


def readback_label(raw: str) -> str:
    """The host's read-back marker, sanitised and capped, or "" when absent.

    The same discipline as :func:`declared_mime_label`, for the same reason: it
    is a string from outside that is interpolated into the model-facing note and
    into the audit row's `reason`, and it is the one field of the upload result a
    HOST chooses the length and content of. The extension caps the error TEXT it
    embeds, not the marker it composes around it, so the harness is the boundary
    that must not take either on trust (review round 2, R7) — and a clip is shown
    rather than silent (review round 3's MINOR-1 / QA's Q-2).
    """
    return _clip_text(_outside_text(raw), MAX_READBACK_BYTES)


# ---------------------------------------------------------------------------
# Content classification
# ---------------------------------------------------------------------------


def _match(content_class: ContentClass, head: bytes, footer: bytes) -> bool:
    for offset, magic in content_class.signatures:
        if head[offset : offset + len(magic)] == magic:
            return True
    return any(footer.endswith(magic) for magic in content_class.footer)


def sniff(head: bytes, footer: bytes = b"") -> ContentClass | None:
    """The content class of these bytes, or ``None`` when nothing matched.

    Deny classes are tested FIRST, so a class list collision (a ZIP-shaped
    container that is also, say, a CRX) resolves to the refusal.
    """
    for content_class in DENY_CLASSES:
        if _match(content_class, head, footer):
            return content_class
    for content_class in ALLOW_CLASSES:
        if _match(content_class, head, footer):
            return content_class
    return None


def classify_bytes(
    raw_name: str, head: bytes, *, declared_mime: str = "", footer: bytes = b""
) -> Verdict:
    """The verdict for content and a name that are already in memory.

    Split out of :func:`classify_download` so the conformance fixture can be
    re-derived by the generator without writing files (§10.4) — and so the
    classifier is exercised on exact bytes rather than on whatever a temp
    filesystem produced.

    A deny REASON is the rule and nothing else — no "refused and deleted:"
    prefix and no claim about the entry (review round 2, N7). Only the caller
    knows whether the entry was actually removed (it is the one that deletes), so
    only the caller states the verdict and the outcome, in the same words for
    every refusal reason (`builtin._delete_outcome`). A reason that pre-empted it
    could only be right half the time, which is what made the tail of the refusal
    sentence asymmetric between the rules.
    """
    # An unreadable or empty artifact is not a deliverable, and a zero-byte file
    # would otherwise fall through every content check to `unknown`, i.e. be
    # kept and reported as a possible document.
    if not head:
        return Verdict(
            "deny",
            f"{safe_name(raw_name)} is empty (0 bytes) — an empty download is not a file "
            "you can use",
            "",
            safe_name(raw_name),
        )

    content_class = sniff(head, footer)
    if content_class is not None and content_class in DENY_CLASSES:
        return Verdict(
            "deny",
            f"the file at {safe_name(raw_name)} is {content_class.label}; nothing "
            "executable is ever kept",
            content_class.name,
            safe_name(raw_name),
        )

    name_ext = _name_ext(raw_name)
    if name_ext and name_ext in DENY_EXTS:
        # Name-only refusal for the formats a content table cannot cover (a
        # `.url` or a `.reg` is text). It fires even when the content matched an
        # ALLOW class: a `.dmg` that is really a PDF is still a file whose name
        # promises an installer.
        return Verdict(
            "deny",
            f"{safe_name(raw_name)} is an executable or script type ('{name_ext}'); "
            "nothing was saved",
            content_class.name if content_class is not None else "",
            safe_name(raw_name),
        )

    if content_class is not None:
        if name_ext in content_class.exts:
            return Verdict("allow", "", content_class.name, safe_name(raw_name))
        corrected = safe_name(raw_name, sniffed_ext=content_class.ext)
        # The server's declared type is quoted when it has one to quote (design
        # §7.4's "the server called it …"): the rename is the moment the model is
        # told which signals disagreed, and the declared type is the one signal
        # this function otherwise drops on the floor. It never decides anything —
        # content does (§5.3) — so a lying `Content-Type` changes wording, not
        # outcome.
        declared = declared_mime_label(declared_mime)
        server_said = f"the server said '{declared}'; " if declared else ""
        return Verdict(
            "allow",
            f"saved as '{corrected}' (the name said '{name_ext or '(none)'}'; {server_said}"
            f"the content is {content_class.label})",
            content_class.name,
            corrected,
        )

    if name_ext in TEXT_EXTS:
        # No signature exists for plain text, Markdown, CSV, JSON or XML, so the
        # name is the only signal there is. `sniffed` stays "" — claiming a
        # content class here would be a lie the audit row would carry.
        return Verdict("allow", "", "", safe_name(raw_name))

    return Verdict(
        "unknown",
        "kept but unverified: the content matched no known signature, so it has NOT been "
        "opened or executed and its type is unknown",
        "",
        safe_name(raw_name),
    )


def _name_ext(raw: str) -> str:
    """The lowercased extension of the SANITISED name, without the dot.

    Applied to the sanitised form on purpose: the class rule must see the name
    that will actually exist on disk, so `report.pdf.exe` is an executable (design
    §10.2's last sanitiser clause).
    """
    name = safe_name(raw).lower()
    _, dot, ext = name.rpartition(".")
    if not dot or len(ext) > 12 or "/" in ext:
        return ""
    return ext


def classify_download(path: Path, *, declared_mime: str = "", policy: Policy = DEFAULT) -> Verdict:
    """Classify a file that has LANDED, reading it from disk.

    The host's word is a hint; the filesystem is the truth (design §5.3). This
    reads only the head and a small footer, never the whole file.
    """
    try:
        size = path.stat().st_size
    except OSError as exc:
        return Verdict(
            "deny",
            f"{safe_name(path.name)} could not be read ({exc.strerror})",
            "",
            safe_name(path.name),
        )
    if size > policy.download_max_bytes:
        return Verdict(
            "deny",
            f"{safe_name(path.name)} is {size} bytes, over the "
            f"{policy.download_max_bytes} byte limit",
            "",
            safe_name(path.name),
        )
    try:
        with path.open("rb") as handle:
            head = handle.read(_SNIFF_HEAD_BYTES)
            if size > _SNIFF_HEAD_BYTES:
                handle.seek(max(0, size - _SNIFF_FOOTER_BYTES))
                footer = handle.read(_SNIFF_FOOTER_BYTES)
            else:
                footer = head
    except OSError as exc:
        return Verdict(
            "deny",
            f"{safe_name(path.name)} could not be read ({exc.strerror})",
            "",
            safe_name(path.name),
        )
    return classify_bytes(path.name, head, declared_mime=declared_mime, footer=footer)


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------


#: Armour that marks private-key material, whatever the file is called.
_PRIVATE_KEY_ARMOUR = (b"PRIVATE KEY", b"PRIVATE-KEY", b"PuTTY-User-Key-File")


#: The first line of a public key in the formats a web console accepts:
#: OpenSSH (`ssh-ed25519 AAAA…`, `ecdsa-sha2-nistp256 …`, the FIDO `sk-…`
#: types), RFC 4716 / PEM public armour, and an ASCII-armoured PGP public key.
_PUBLIC_KEY_FIRST_LINE_RE = re.compile(
    rb"^(?:ssh-(?:ed25519|rsa|dss)\s|ecdsa-sha2-|sk-|---- BEGIN SSH2 PUBLIC KEY ----"
    rb"|-----BEGIN (?:RSA )?PUBLIC KEY-----|-----BEGIN PGP PUBLIC KEY BLOCK-----)"
)


def _is_public_key_file(path: Path) -> bool:
    """Does this file positively read as a public key (and carry no private armour)?

    A POSITIVE shape, not mere absence of private armour (agent review round 1,
    R8): `prod.env.pub` holding `API_KEY=…`, or a service-account JSON named
    `*.pub`, has no private-key armour either, and the `.pub` exception runs
    before every name and directory deny-list.
    """
    try:
        with path.open("rb") as handle:
            head = handle.read(_SNIFF_HEAD_BYTES)
    except OSError:
        return False
    if any(marker in head for marker in _PRIVATE_KEY_ARMOUR):
        return False
    first_line = head.lstrip().split(b"\n", 1)[0]
    return bool(_PUBLIC_KEY_FIRST_LINE_RE.match(first_line))


def _credential_refusal(path: Path) -> str:
    """Why this resolved path may not be uploaded, or "" when it may.

    Both halves are checked because either alone is escapable: a basename can be
    innocent inside a `secrets/` directory, and a path can leave `~/.ssh/` by
    being copied out.

    One exception, checked first: a PUBLIC key (`*.pub`, wherever it lives,
    `~/.ssh` included) whose first line has a public-key shape and whose bytes
    carry no private-key armour. Uploading
    `id_ed25519.pub` to a web console is what SSH-key rotation IS, and refusing
    it blocked that routine task; a public key is meant to be shared. The
    content check keeps a private key renamed `.pub` refused. An unreadable
    file falls through to the ordinary checks (refused by name or directory).
    """
    lowered = path.name.lower()
    if lowered.endswith(".pub") and _is_public_key_file(path):
        return ""
    for pattern in CREDENTIAL_NAME_PATTERNS:
        if fnmatch.fnmatchcase(lowered, pattern):
            return f"refused: '{path.name}' matches the credential deny-list ({pattern})"
    for component in path.parts:
        if component.lower() in CREDENTIAL_COMPONENTS:
            return (
                f"refused: '{path.name}' is inside a '{component}' directory, which holds "
                "credentials"
            )
    return ""


#: A session id is used as ONE path component under ``<config>/sessions/``, so it must be
#: exactly that: letters, digits, ``_`` and ``-``. Real ids are 12 hex characters; the
#: bound is generous rather than tight because the point of the pattern is to make a
#: separator, a ``..``, a NUL, whitespace or an empty string UNREPRESENTABLE, not to
#: re-validate the id format. ``re.fullmatch`` rather than ``match`` + ``$``: ``$`` also
#: matches before a trailing newline.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

#: The longest a user-supplied path is echoed back in a refusal. A path is long by nature,
#: so this is wider than ``MAX_NAME_BYTES``; the cap exists so a model that passes a
#: megabyte string cannot grow the tool result by it.
_MAX_ECHOED_PATH_BYTES = 400


def own_scratchpad_root(session_id: str) -> Path | None:
    """The REAL, canonical ``<config>/sessions/<id>/scratchpad`` of this session, or ``None``.

    This is the one place the upload gate learns that a file under the config directory is
    not a secret: the scratchpad is where the system prompt tells an agent to write its own
    files (an icon it rendered, a CSV it built), so refusing it as "credentials" made
    ``upload`` unusable for exactly the files agents produce. The allow is DERIVED from the
    session id the tool context carries and nothing else, and it fails closed to ``None``
    (no allow) on every doubt:

    * the id must be a single safe path component (:data:`_SESSION_ID_RE`) — ``../x``,
      ``a/b``, ``""`` and anything with a NUL or whitespace give no allow, so a malformed id
      can never be steered at ``<config>`` itself, ``<config>/sessions`` or a neighbour;
    * the root is built from the RESOLVED config root and returned UNRESOLVED, and the caller
      compares a fully RESOLVED candidate against it. That asymmetry is the symlink guard: a
      ``scratchpad`` (or ``sessions/<id>``) that is a link to another session's pad, to the
      config root or anywhere else resolves to its target, and a resolved target is never
      inside the unresolved link path, so such a pad admits nothing (re-resolving the root
      here and comparing would be redundant: it could never fire). The allow is also
      CASE-EXACT: ``Sessions/<ID>/SCRATCHPAD`` is a different spelling from the one built
      here, so it is refused (fail closed) even on a case-folding volume;
    * both sides are compared resolved (the caller resolves the candidate, this resolves the
      root), and by path COMPONENTS via :func:`is_within` — never a string prefix, so session
      ``abc`` does not admit ``abcdef`` or ``abc-evil``.

    Only the scratchpad is allowed, not the whole session directory: ``transcript.jsonl``,
    ``memory-session.jsonl`` and the rest of ``sessions/<id>/`` are conversation content, not
    the agent's working files. Two other session-shaped places inside the config directory
    are deliberately NOT allowed: the browser's own ``browser/downloads/<stamp>-<session8>/``
    (the directory name carries only the first 8 characters of the id, so it cannot be tied
    to one session exactly; copy a downloaded file into the scratchpad to re-upload it) and
    ``attachments/`` / ``uploads/`` (content-addressed or shared across sessions, not
    session-scoped). Widening this set is a security decision, not a convenience.
    """
    if not isinstance(session_id, str) or _SESSION_ID_RE.fullmatch(session_id) is None:
        return None
    try:
        config_root = config_dir().resolve()
    except (OSError, RuntimeError):
        return None
    return config_root / SESSIONS_DIRNAME / session_id / SCRATCHPAD_DIRNAME


def _echo_path(path: str) -> str:
    """A caller-supplied path, safe to print back (controls and bidi stripped, clipped).

    Sanitised with the same door as every other string from outside (:func:`_outside_text`)
    but NOT reduced to a basename: the old refusal showed only ``safe_name`` of the argument,
    which hid which folder was actually looked in — the reason a model that had passed a
    perfectly good absolute path concluded the tool "loses the folder part".
    """
    return _clip_text(_outside_text(path), _MAX_ECHOED_PATH_BYTES)


def _nearest_existing_folder(path: Path) -> Path | None:
    """The closest ancestor of ``path`` that exists as a directory, or ``None``."""
    for parent in path.parents:
        try:
            if parent.is_dir():
                return parent
        except OSError:
            continue
    return None


def _unopenable_reason(raw_path: Path, exc: BaseException) -> str:
    """The honest sentence for a path that could not be resolved.

    ``ENOENT`` is the only case that may be called "does not exist". Everything else
    (permission, a symlink loop, a path component that is a regular file, a name too long)
    previously collapsed into the same sentence, which sent a model hunting for a file that
    was in fact present and merely unreadable.
    """
    shown = _echo_path(str(raw_path))
    if isinstance(exc, FileNotFoundError):
        parent = _nearest_existing_folder(raw_path)
        where = (
            f" (nearest existing folder: {_echo_path(str(parent))})" if parent is not None else ""
        )
        message = f"refused: does not exist: {shown}{where}"
        # The hint is about the one cause the tool cannot see for itself: calls issued in the
        # same turn run at the same time, so a file that a sibling call is still creating
        # (a `cp`, a screenshot — the screenshot file is written only AFTER the awaited host
        # capture returns, while a sibling call in the batch is already running) is genuinely
        # absent when this gate looks. It is shown only when the file's own folder exists: a
        # missing folder is far more often a typo in a directory component than a folder a
        # sibling call is about to create, and the hint there would send the model waiting
        # for a file that is never coming.
        try:
            parent_exists = raw_path.parent.is_dir()
        except OSError:
            parent_exists = False
        if parent_exists:
            message += (
                ". If a call in the same turn is still creating it, issue this call in the "
                "next turn: calls in one turn run at the same time"
            )
        return message
    if isinstance(exc, RuntimeError):
        # Python < 3.13 reports a symlink loop as RuntimeError rather than OSError(ELOOP).
        detail = "too many levels of symbolic links"
    elif isinstance(exc, OSError):
        detail = exc.strerror or exc.__class__.__name__
    else:  # pragma: no cover - defensive; resolve() raises only the two above
        detail = exc.__class__.__name__
    return f"refused: could not be opened: {shown} ({_echo_path(detail)})"


def _config_upload_refusal(raw_path: Path, resolved: Path, config_root: Path) -> str:
    """Explain a denied shared-store class without treating its location as ownership.

    This changes ONLY the explanation after the config gate has denied the file. Shared
    stores have no directory-level session ownership: a digest, UUID or truncated session
    suffix is not authorization. Provenance-based upload remains unimplemented. Require
    both original and resolved spellings within the same class before offering conditional
    guidance, so a link from another session or to a credential gets no relocation advice.
    Lexical matching here is deliberately conservative; the actual refusal already uses
    filesystem identity, so an unrecognised alias stays denied with the generic reason.
    """
    # i18n: ignore model-facing upload-policy refusal and recovery instructions
    reason = (
        "refused: that file is inside Local Operator's own config directory, which holds "
        "credentials"
    )
    if _credential_refusal(raw_path) or _credential_refusal(resolved):
        return reason
    original = Path(os.path.abspath(raw_path))
    for subdir, label in (
        ("attachments", "shared attachment store"),
        ("uploads", "shared user-upload store"),
        ("browser/downloads", "browser download store"),
    ):
        root = config_root / subdir
        if is_within(original, root) and is_within(resolved, root):
            return (
                f"{reason}. Direct upload from the {label} is unsupported: its location "
                "does not establish ownership. Only for a non-sensitive file already "
                "authorized for this session, use existing verified materialization or "
                "copy to this session's own scratchpad/workspace, then upload its filesystem "
                "path. Never relocate credentials, config files, keychains or other-session "
                "files to bypass this refusal."
            )
    return reason


def check_upload(
    raw: str, *, cwd: str, policy: Policy = DEFAULT, session_id: str = ""
) -> tuple[Path | None, str]:
    """``(resolved_path, "")`` or ``(None, reason)`` — one call site, one seam.

    Unconditional: it consults no approval policy and no tier, because the
    adversary it exists for is a confused-deputy agent whose call may be
    auto-approved (§9.1, §7.3). Everything is judged on the RESOLVED path, so a
    symlink is judged by its target — which is what closes the "a symlink named
    `handout.pdf` pointing at `~/.ssh/id_rsa`" case.

    ``session_id`` lifts ONE refusal for ONE subtree: the blanket "inside the config
    directory" rule does not apply to the calling session's own scratchpad (see
    :func:`own_scratchpad_root` for the derivation and why it is not a bypass). The empty
    default means no allow, so every caller that does not name a session keeps the strict
    behaviour. Nothing else is relaxed: the credential name/component deny-list, the
    regular-file, size and empty checks all still run on the resolved path.

    What this is, and is not: a guard against the MODEL's mistakes and against injected
    paths, not a boundary against an agent that has a shell. The path is judged now and the
    host attaches it by name a moment later, so a file swapped for a symlink in between
    would be followed; and an agent that can run ``ln``/``cp`` can put a copy or hardlink of
    ``config.yml`` anywhere in the workspace, where it is an ordinary file. Both hold on
    ``main`` for any workspace path and are not widened by the scratchpad allow.
    """
    if not (raw or "").strip():
        return None, "refused: no path given"
    raw_path = Path(raw.strip()).expanduser()
    if not raw_path.is_absolute():
        raw_path = Path(cwd) / raw_path
    try:
        # strict: the file must exist, and resolving first is the rule the whole
        # check list is applied to (design §9.2's step 2).
        resolved = raw_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return None, _unopenable_reason(raw_path, exc)
    config_root = config_dir().resolve()
    if is_inside_config(resolved, config_root):
        own_pad = own_scratchpad_root(session_id) if session_id else None
        if own_pad is None or not is_within(resolved, own_pad):
            # Unconditional and first: this is where the encrypted secret store and
            # config.yml live (§9.2's step 1, "the cheapest high-value rule").
            return None, _config_upload_refusal(raw_path, resolved, config_root)
    try:
        mode = resolved.stat().st_mode
    except OSError:
        return None, f"refused: '{safe_name(resolved.name)}' could not be read"
    if not stat.S_ISREG(mode):
        return None, (
            f"refused: '{safe_name(resolved.name)}' is not a regular file "
            "(directories, devices and sockets cannot be attached)"
        )
    credential = _credential_refusal(resolved)
    if credential:
        return None, credential
    try:
        size = resolved.stat().st_size
    except OSError:
        return None, f"refused: '{safe_name(resolved.name)}' could not be read"
    if size > policy.upload_max_bytes:
        return None, (
            f"refused: '{safe_name(resolved.name)}' is {size} bytes, over the "
            f"{policy.upload_max_bytes} byte limit"
        )
    if size == 0:
        return None, f"refused: '{safe_name(resolved.name)}' is empty (0 bytes)"
    return resolved, ""


def is_within(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or lives under it, on normalised paths.

    Public, and the ONE spelling of containment: the upload gate applies it to
    the config root and the download half applies it to the quarantine root, and
    a second private copy in the caller is how the two would drift apart (review
    round 1, N4). Both paths must already be resolved — this compares normalised
    paths, it does not resolve them.
    """
    return path == root or root in path.parents


def is_inside_config(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or under it, by spelling OR by filesystem identity.

    :func:`is_within` compares spellings, and ``Path.resolve`` does not canonicalise case or
    Unicode form: on a case-insensitive volume (macOS APFS default, Windows NTFS)
    ``<home>/.LOCAL-OPERATOR/config.yml`` is the very same file as
    ``<home>/.local-operator/config.yml`` yet shares no path components with it, so a
    spelling-only config-root refusal let ``config.yml``, ``auth.db`` and another session's
    pad attach. Each ancestor of ``path`` is therefore also compared to ``root`` by
    ``(st_dev, st_ino)``, which follows the filesystem's own notion of "same directory"
    (case variants, normalisation variants, any alias). Both the spelling test and the
    identity test must say "outside" for this to be False, and an unreadable ancestor or a
    ``root`` that does not exist yet simply drops back to the spelling test.

    Use this for REFUSALS (credential protection). Do not use it for an ALLOW — the
    scratchpad allow stays a case-exact :func:`is_within`, so a spelling the filesystem
    happens to fold is never promoted to "the agent's own folder".
    """
    if is_within(path, root):
        return True
    try:
        root_stat = os.stat(root)
    except OSError:
        return False
    for candidate in (path, *path.parents):
        try:
            if os.path.samestat(os.stat(candidate), root_stat):
                return True
        except OSError:
            continue
    return False


#: What happened to a refused ENTRY, as a value rather than a sentence.
#:
#: These are the four distinguishable outcomes, and the words for them live in
#: ``builtin.py`` beside ``_disposition_outcome`` so the report has ONE vocabulary. They
#: are separate values rather than a boolean because "we left it on purpose" and
#: "we could not remove it" are different facts, and a boolean can only spell the
#: first as the second — which is how round-1 Q2's report came to say "still on
#: disk — could NOT be removed" about an entry that was never there.
DELETED = "deleted"  # we removed the entry
KEPT = "kept"  # we left it deliberately: it is not ours to remove
FAILED = "failed"  # we tried to remove it and could not
ABSENT = "absent"  # there was no entry to remove


class IntakeRefusal(NamedTuple):
    """One reported file the harness refused, and what became of its entry.

    ``disposition`` is a FACT rather than a promise, so the caller can say which
    outcome happened in the same words every other refusal uses. A reason without
    it would let a row claim a file was gone when the unlink failed — the exact
    over-reporting review round 1 (R2) and round 2 (N7) exist for.
    """

    name: str
    reason: str
    disposition: str


class IntakeOutcome(NamedTuple):
    """What one intake pass did: names now IN the session directory, and refusals."""

    moved: tuple[str, ...]
    refused: tuple[IntakeRefusal, ...]


def _entry_stat(path: Path) -> os.stat_result | None:
    """``lstat``, or ``None`` when the entry is not there any more.

    ``lstat`` and never ``stat``: the subject is the ENTRY the host named, and a
    symlink must be reported as a symlink rather than silently resolved to
    whatever it points at (the R1 rule — the delete and the chmod both act on the
    entry, and this is where that is decided).
    """
    try:
        return os.lstat(path)
    except OSError:
        return None


#: Ports a URL's canonical form omits, matching what `URL.origin` drops. The KEYS
#: are also the only schemes this predicate will name an origin for — see below.
_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def _origin_of(url: str) -> str:
    """``scheme://host[:port]`` for a URL, or ``""`` when there is no origin.

    Origin granularity, not the whole URL: the referrer Chrome reports is the page
    the download was started from, and comparing full URLs would refuse a download
    whose page moved between two paths of the same site — the comparison exists to
    tell two DIFFERENT pages apart, and the origin is what does that here.

    ALIGNED WITH THE EXTENSION'S PREDICATE, and only as far as the two can be:
    `download.ts::originOf` computes `new URL(url).origin`, this side does string
    arithmetic on `urlsplit` (this module has no URL parser and must not grow one
    for a comparison it can do without). The contract they share is therefore
    written down rather than assumed — **one of `http`, `https`, `ws`, `wss`; scheme
    and host lowercased; userinfo dropped; a default port dropped; and `""` for
    anything else**, which includes the schemes whose origin the two sides compute
    DIFFERENTLY: `new URL('blob:https://example.test/uuid').origin` is
    `https://example.test`, while `urlsplit` sees a scheme with no host. Round 2
    (M2) measured exactly that divergence, and round 3 closed it by narrowing BOTH
    sides to the four schemes a driven page can actually be — the alternative was a
    contract comment claiming agreement the code did not have. Outside the contract
    both sides yield `""`, and `""` refuses rather than matching, which is the safe
    direction and the one the caller documents.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    host = parts.hostname
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not host:
        return ""
    try:
        port = parts.port
    except ValueError:
        # An unparsable port is a URL we cannot attribute, not one to guess at.
        return ""
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def _unlink_entry(path: Path) -> bool:
    """Remove the ENTRY, never its target; ``False`` when it could not be done."""
    try:
        os.unlink(path)
        return True
    except OSError:
        return False


def _stop_clause(cancelled: str, state: str) -> str:
    """Why a transfer stopped, in words that read inside both call sites' sentences.

    One function because the deleted partial and the already-gone partial must not
    describe the same fact two ways, and because the earlier shape nested a
    sentence inside a parenthesis — "the transfer was stopped (the transfer did not
    complete (state unknown))" — which round 1's review caught as doubled nonsense.
    The fallback names the STATE, because that is all there is when no cancel reason
    was sent.
    """
    return {
        "over_cap": f"it crossed the {DOWNLOAD_MAX_BYTES} byte limit",
        "over_count": f"it was past the {DOWNLOAD_MAX_FILES_PER_CALL} files this call saves",
        "unfinished": "its time ran out",
    }.get(cancelled, f"it ended in state {state or 'unknown'}")


def intake_landed(
    items: Sequence[Mapping[str, Any]],
    directory: Path,
    *,
    window_s: float = DOWNLOAD_TIMEOUT_MAX_S + 60.0,
    now: float | None = None,
    page_origin: str = "",
) -> IntakeOutcome:
    """Move every reported absolute path the policy accepts into ``directory``.

    One pass, one decision per entry, and the decision is a pure function of the
    reported item plus the filesystem — so the caller's audit row cannot disagree
    with what the disk did.

    ``page_origin`` is the page this session is DRIVING, and the ownership test it
    enables comes FIRST: before anything is moved or removed, because none of the
    branches below can tell a download the CALL caused from one the user started by
    hand — a `DownloadItem` carries no `tabId` (measured on Chrome 153.0.8013.53),
    so the reported referrer is the only association there is. An item whose
    referrer is a DIFFERENT origin is refused and LEFT WHERE IT IS, a cancelled one
    included: a user's in-flight download must not be deleted or cancelled by a
    refusal that was never about it.

    An UNKNOWN ``page_origin`` refuses every item that carries a path, and that is
    the deliberate direction rather than a gap. The tool reports "" when it could
    not read the driven tab's URL, and skipping the test then would make the guard
    vanish: a completed download from another origin would be moved into quarantine
    and removed from the user's folder with a success result and no refusal row. A
    save that moves somebody else's file is worse than a save that declines, so the
    refusal is the answer and its reason says so.

    An ABSENT referrer on a KNOWN origin is not a mismatch: several legitimate
    shapes (a redirect chain, a page-initiated blob) report none, and refusing those
    would break the feature to close a window this check can only narrow.

    ``window_s`` is the mtime window the entry must fall inside: the file must have
    been written during THIS call. Its default is a named constant because the
    number is a policy decision (a slow disk and a fast one disagree about
    "just now") rather than an implementation detail.
    """
    # 0700 on the directory as well as on the files: a 0755 parent would let any
    # local user LIST what a session saved, which is the rule the audit trail's own
    # directory follows (`DOWNLOAD_AUDIT`'s writer chmods `browser/downloads` the
    # same way). Round 2 (N2) caught this mkdir creating it 0755 when `session_dir`
    # had not already done it.
    #
    # ONLY when this call creates it, and that condition is load-bearing rather than
    # tidy: an unconditional chmod also REPAIRED a directory that was deliberately
    # read-only, which silently turned the "the entry could NOT be removed" path into
    # a success — two tests caught it, and the same shape would hide a real refusal
    # from a user whose session directory is locked down. `mkdir(mode=...)` is masked
    # by umask, so the chmod is what actually pins 0700.
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            # A directory we cannot chmod still has to be usable, and the caller's
            # report does not claim a mode it did not set.
            pass
    current = time.time() if now is None else now
    moved: list[str] = []
    refused: list[IntakeRefusal] = []
    root = config_dir()
    # TWO spellings of the root, because on this platform they are the same
    # directory: macOS makes `/var/...` a symlink to `/private/var/...`, so a path
    # written through either one is the file the other names, and a comparison that
    # knew only one spelling would pass a path inside the other (round-2 M2 is the
    # measurement that turned this from theory into a test).
    roots = (root, Path(os.path.realpath(root)))
    session_origin = _origin_of(page_origin)
    for raw in items:
        if not isinstance(raw, Mapping):
            continue
        reported = str(raw.get("path") or "")
        name = safe_name(str(raw.get("name") or os.path.basename(reported)))
        if not reported:
            # The app host, which writes into `directory` and reports no path.
            continue
        state = str(raw.get("state") or "")
        cancelled = str(raw.get("cancelled") or "")
        # A transfer that did not complete, told apart from one we were never told
        # about: an ABSENT state is not evidence of a stop. Reading it as one
        # swallowed the "the host named a file that is not there" case entirely —
        # round 1's blocker, where the copy the assertion expected had become
        # unreachable.
        stopped = bool(cancelled) or (bool(state) and state != "complete")
        source = Path(os.path.normpath(reported))
        if not source.is_absolute():
            # Resolved against OUR cwd it would name something arbitrary, which is
            # exactly the confusion the upload gate refuses relative paths for.
            refused.append(
                IntakeRefusal(name, "the host reported a path that is not absolute", KEPT)
            )
            continue
        if is_within(source, directory):
            # Already in the session directory: nothing to move, and the ordinary
            # snapshot will pick it up.
            moved.append(source.name)
            continue
        if any(is_inside_config(source, candidate) for candidate in roots):
            refused.append(
                IntakeRefusal(
                    name,
                    "the host named a path inside Local Operator's own config directory",
                    KEPT,
                )
            )
            continue
        # The same question again, RESOLVED. The check above is lexical, and round 2
        # (M2) measured what that misses: a download directory holding a symlinked
        # PARENT (`<downloads>/link -> <config>/sessions/<id>`) passes it, and the
        # file the host named is then OUR session record — `shutil.move` relocated
        # `session.json` into the quarantine directory and `os.unlink` deleted it.
        # Nothing follows the link now: a source that resolves inside the config root
        # is refused and LEFT ALONE (it is our own store, so deleting it would be the
        # destructive half of the same mistake).
        resolved = Path(os.path.realpath(source))
        if any(is_inside_config(resolved, candidate) for candidate in roots):
            refused.append(
                IntakeRefusal(
                    name,
                    "the host named a path that resolves inside Local Operator's own "
                    "config directory",
                    KEPT,
                )
            )
            continue
        # OWNERSHIP, before every destructive branch below.
        referrer = str(raw.get("referrer") or "")
        if not session_origin:
            refused.append(
                IntakeRefusal(
                    name,
                    "this session could not confirm which page started this download, "
                    "so nothing was moved or removed",
                    KEPT,
                )
            )
            continue
        if referrer and _origin_of(referrer) != session_origin:
            refused.append(
                IntakeRefusal(
                    name,
                    "the download was started by a page this session is not driving",
                    KEPT,
                )
            )
            continue
        entry = _entry_stat(source)
        if entry is None:
            if stopped:
                # The transfer was stopped and the partial file is ALREADY gone:
                # Chrome removes a cancelled download's own partial file. Measured in
                # the first end-to-end run, and the reason this is not reported as a
                # corroboration failure.
                refused.append(
                    IntakeRefusal(
                        name,
                        f"the transfer was stopped — {_stop_clause(cancelled, state)} — "
                        "and the partial file is already gone",
                        ABSENT,
                    )
                )
                continue
            # ABSENT, not KEPT: there was no entry, so no caller may render this as
            # "could NOT be removed — it is still on disk" (round-1 Q2). KEPT means
            # "an entry exists and we chose to leave it", which is a different fact.
            refused.append(IntakeRefusal(name, "the file the host named is not there", ABSENT))
            continue
        if not stat.S_ISREG(entry.st_mode):
            # A symlink, a directory, a fifo: the entry dies, its target does not
            # (R1). Nothing is followed, so a link pointing at /etc/passwd is an
            # unlinked link and not a moved password file.
            refused.append(
                IntakeRefusal(
                    name,
                    "the host named an entry that is not a regular file",
                    DELETED if _unlink_entry(source) else FAILED,
                )
            )
            continue
        size = int(raw.get("bytes") or 0)
        if size and entry.st_size != size:
            # Not corroborated, and therefore NOT deleted — see the docstring.
            refused.append(
                IntakeRefusal(
                    name,
                    f"the file on disk is {entry.st_size} bytes where the host reported {size}",
                    KEPT,
                )
            )
            continue
        if not (current - window_s <= entry.st_mtime <= current + 5.0):
            refused.append(IntakeRefusal(name, "the file was not written during this call", KEPT))
            continue
        if stopped:
            # Ours, and unusable: the peer stopped the transfer (the byte cap, the
            # per-call file count, or the deadline), so a partial file is sitting in
            # the user's download directory and this is the only step that will ever
            # look at it.
            refused.append(
                IntakeRefusal(
                    name,
                    # Composed rather than nested: round 1 caught a sentence inside
                    # a parenthesis ("the transfer was stopped (the transfer did not
                    # complete (state unknown))"), and the word that says a peer
                    # cancelled it has to survive — it is the only thing that
                    # distinguishes this from a transfer that simply broke.
                    f"the transfer was cancelled — {_stop_clause(cancelled, state)}",
                    DELETED if _unlink_entry(source) else FAILED,
                )
            )
            continue
        if not state:
            # A transfer whose state the host did not report cannot be shown to have
            # COMPLETED: the file on disk may be its partial. Refused and deleted,
            # because it is ours (the referrer matched) and nothing later in the
            # pipeline ever looks outside the quarantine root. Round 2 (M1): accepting
            # it was a widening of the shipped behaviour, not a fix — the base commit
            # refused and removed this shape, and the absent-STATE sentence round 1
            # fixed is about a file that is NOT there, which the branch above still
            # answers.
            refused.append(
                IntakeRefusal(
                    name,
                    "the host did not report the transfer's state, so it cannot be "
                    "treated as complete",
                    DELETED if _unlink_entry(source) else FAILED,
                )
            )
            continue
        destination = directory / name
        if destination.exists():
            # Never a silent overwrite (§11.4): Chrome uniquifies a colliding
            # download name within the download directory, so this means a file from
            # an EARLIER call of this session already holds the name. Refusing keeps
            # both, and the caller says which one this was.
            refused.append(
                IntakeRefusal(
                    name,
                    "this session already holds a file with that name",
                    DELETED if _unlink_entry(source) else FAILED,
                )
            )
            continue
        try:
            # `shutil.move`, not `os.rename`: the user's download directory may be
            # on another volume (a separate Downloads disk, a network mount) and a
            # rename across filesystems raises EXDEV. The copy-then-unlink path is
            # slower and is the only one that works everywhere.
            shutil.move(str(source), str(destination))
        except OSError as exc:
            # The source is left where Chrome put it rather than half-moved: the
            # refusal names that, so the caller's report cannot claim the user's
            # download directory was cleaned up when it was not.
            logger.warning("could not move the landed browser download %s: %s", source, exc)
            refused.append(
                IntakeRefusal(
                    name,
                    f"it could not be moved into the session directory ({exc.strerror})",
                    KEPT,
                )
            )
            continue
        if source.exists():
            # A cross-volume move that copied but could not unlink its source (an
            # immutable file, a permission Chrome wrote but we cannot delete) would
            # otherwise leave the ORIGINAL in place — the one outcome the operator's
            # decision names as unacceptable, including when the content is refused.
            # Best-effort, and the report says what actually happened.
            _unlink_entry(source)
        moved.append(name)
    return IntakeOutcome(tuple(moved), tuple(refused))


# ---------------------------------------------------------------------------
# The quarantine root, and the audit trail
# ---------------------------------------------------------------------------
DOWNLOADS_DIRNAME = "browser/downloads"
RECORDINGS_DIRNAME = "browser/recordings"
AUDIT_FILENAME = "audit.jsonl"

#: Periodic retention bounds for ``browser/downloads/`` and ``browser/recordings/``
#: enforced by :func:`sweep_browser_artifacts`. Files modified within 24 hours
#: or referenced by any open project are always preserved.
ARTIFACT_MAX_AGE_DAYS = 30
ARTIFACT_MAX_DIR_BYTES = 256 * 1024 * 1024
ARTIFACT_RECENT_GRACE_S = 24 * 3600.0
_PROJECT_CLOSED_STATUSES = frozenset({"done", "archived"})


def downloads_root(root: Path | None = None) -> Path:
    """``<config_dir>/browser/downloads`` — pure path arithmetic, creates nothing."""
    return (root or config_dir()) / DOWNLOADS_DIRNAME


def recordings_root(root: Path | None = None) -> Path:
    """``<config_dir>/browser/recordings`` — pure path arithmetic, creates nothing.

    Beside the download quarantine rather than inside it: a recording is an
    artifact the AGENT asked for and named, not bytes a page chose, so it must
    not appear in a directory whose contract is "untrusted until classified".
    It is also the one place a later cleanup sweep can find every clip (D5).
    """
    return (root or config_dir()) / RECORDINGS_DIRNAME


def recordings_dir(session_id: str, *, root: Path | None = None) -> Path:
    """``<config>/browser/recordings/<session8>/``, created 0700.

    One directory per session, with no stamp: unlike a download call the agent
    keeps the path it was given and may still be reading it when the next call
    starts, so a later clip of the same session SHOULD land beside the earlier
    ones. The 0700 mode is the file's real bound (D5): the clip shows the user's
    screen content, and every later ``ls`` of a private directory is what keeps
    it from being world-readable.
    """
    session8 = (session_id or "")[:8]
    # The fallback is spelled WHOLE rather than truncated to eight characters
    # with the rest: a host with no session id (a unit call, an eval harness)
    # would otherwise land every clip in `nosessio`.
    component = _safe_component(session8) if session8 else "nosession"
    directory = recordings_root(root) / component
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    return directory


def recording_name(now: float | None = None) -> str:
    """``rec-<UTC yyyymmddThhmmss>-<4hex>.mp4`` — the composed default name.

    UTC and a fixed-width stamp because the name is the only ordering a user
    has after a session ends. The 4 hex characters make two recordings started
    in the same second distinguishable without a counter file; 65,536 of them
    have to collide inside one second before this returns a taken path, and
    the tool refuses rather than overwrites when that happens.
    """
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    return f"rec-{stamp}-{secrets.token_hex(2)}.mp4"


def session_dir(session_id: str, *, root: Path | None = None, stamp: str | None = None) -> Path:
    """``<config>/browser/downloads/<stamp>-<session8>/``, created 0700.

    A directory per session because that is what makes the before/after DIRECTORY
    DIFF a sound way to learn what a call landed with several sessions on one
    machine (§5.3), and a timestamp in the name so a later `ls` explains itself.

    UNIQUE, not merely stamped: the stamp has one-second resolution, so two calls
    inside the same second would otherwise share a directory — and then the diff
    for the second call would be silently compared against the first call's
    files. A `-2`, `-3`... suffix (the same rule the content-corrected rename
    uses) keeps each call's directory its own without changing the documented
    name shape.
    """
    session8 = "".join(ch for ch in (session_id or "nosession"))[:8] or "nosession"
    label = f"{stamp or time.strftime('%Y%m%d-%H%M%S')}-{_safe_component(session8)}"
    parent = downloads_root(root)
    parent.mkdir(parents=True, exist_ok=True)
    os.chmod(parent, 0o700)
    directory = parent / label
    index = 2
    while directory.exists():
        directory = parent / f"{label}-{index}"
        index += 1
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    return directory


def _safe_component(value: str) -> str:
    """A filename-safe, identity-safe component for a directory name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)[:32] or "session"


#: What a KEPT artifact must be, and what §4.1 promises it is. The host writes
#: the bytes and therefore owns the mode it lands with — an Electron/Chromium
#: write lands 0644 by umask — so the harness tightens it once the file is the
#: one it is going to report. Best-effort: a chmod that fails must not turn a
#: saved file into a failed call, exactly like the audit write (§10.5).
PRIVATE_FILE_MODE = 0o600


def chmod_private(path: Path) -> bool:
    """Tighten a kept artifact to 0600 (§4.1). ``False`` if it could not be done.

    Bounded by the 0700 session directory either way, so this is defence in
    depth rather than the only thing standing between a page's download and
    another local user; it is still done, because the design states it and a
    claim the code does not enforce is the defect class review round 1 caught.

    The mode change must land on the ENTRY this call reports, which is why a
    symlink entry takes ``lchmod`` and is refused where the platform has none
    (review round 2, N8): ``os.chmod`` FOLLOWS the link, so on an in-root symlink
    artifact it tightened the target — a file this call neither landed nor names,
    and one the page chose. The containment check bounds the target to the
    session root, so this was never an escape; it is the same "the artifact it is
    about to report" rule R1 applies to the delete.

    ``False`` therefore means two different things, and the caller reports both:
    the mode could not be set at all, or this platform cannot set a SYMLINK's own
    mode (Linux has no ``lchmod``; macOS does). Neither is a reason to fall back
    to ``chmod`` — that would tighten whatever the link points at, which is the
    bug this branch exists for.
    """
    if is_link(path):
        lchmod = getattr(os, "lchmod", None)
        if lchmod is None:
            # Linux. The entry keeps the mode the host wrote; the 0700 session
            # directory is still the bound, and the caller says so in the result.
            return False
        try:
            lchmod(path, PRIVATE_FILE_MODE)
            return True
        except OSError:
            return False
    try:
        os.chmod(path, PRIVATE_FILE_MODE)
        return True
    except OSError:
        return False


def session_bytes(session_id: str, *, root: Path | None = None) -> int:
    """Total bytes in every stamped download directory belonging to this session.

    Per SESSION rather than per call, because each call gets its own stamped
    directory (design §4.1) — so the quota has to span them, and the session id is
    what they share. Best-effort like :func:`dir_size`: this is a ceiling, and a
    ceiling that can fail a turn is worse than one that is occasionally optimistic.
    """
    session8 = "".join(ch for ch in (session_id or "nosession"))[:8] or "nosession"
    component = _safe_component(session8)
    total = 0
    try:
        # Both spellings: a directory whose stamp collided inside one second gets a
        # `-2` suffix (see `session_dir`), and it belongs to the same session.
        directories = list(downloads_root(root).glob(f"*-{component}")) + list(
            downloads_root(root).glob(f"*-{component}-*")
        )
    except OSError:
        return total
    for entry in directories:
        try:
            if entry.is_dir():
                total += dir_size(entry)
        except OSError:
            continue
    return total


def dir_size(directory: Path) -> int:
    """Total bytes in a directory tree, or 0 when it does not exist.

    Best-effort and never raising: this is a quota check, and a quota check that
    can fail a turn is worse than a quota that is occasionally optimistic.
    """
    total = 0
    try:
        for entry in directory.rglob("*"):
            try:
                if entry.is_file():
                    total += entry.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


#: The audit writer logs ONE line per process on failure, not one per call: a
#: full or unwritable audit path is a standing condition, and a per-call warning
#: would flood the session log it is supposed to explain.
_audit_warned = False


def audit(record: Mapping[str, Any], *, root: Path | None = None) -> None:
    """Append one JSONL decision row, 0600, best-effort.

    Nothing here may raise into a turn (§10.5): the file's bytes are the user's,
    the audit row is ours, and a failed append must not cost them the download.
    """
    global _audit_warned
    try:
        path = downloads_root(root) / AUDIT_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        # 0700 on the DIRECTORY too, not only on the file: a 0755 parent would
        # let any local user LIST the download names the row's redaction exists
        # to keep out of the log.
        os.chmod(path.parent, 0o700)
        line = json.dumps({"ts_ms": int(time.time() * 1000), **record}, default=str)
        # O_APPEND + 0600 at creation: append-only by construction, private by
        # construction, and never truncated by a concurrent writer.
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            os.close(descriptor)
            raise
    except Exception as exc:  # noqa: BLE001 - the audit may never break a turn
        if not _audit_warned:
            _audit_warned = True
            logger.warning("browser file audit row could not be written: %s", exc)


def new_call_id() -> str:
    """An id shared by the host's row and Python's row for one call (§10.5)."""
    return f"bf-{secrets.token_hex(6)}"


def stat_fact(name: str, path: Path, *, declared_mime: str = "") -> dict[str, Any]:
    """A ``FileFact``'s Python-computed half for a file on disk (§6.1).

    ``sha256`` is computed HERE, never taken from a host: a host that reports a
    hash it did not compute is a host whose word we would be trusting, which is
    the property the post-hoc verification exists to remove.
    """
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
    except OSError:
        return {
            "name": name,
            "path": str(path),
            "bytes": 0,
            "mime": declared_mime,
            "sniffed": "",
            "sha256": "",
        }
    return {
        "name": name,
        "path": str(path),
        "bytes": size,
        "mime": declared_mime,
        "sniffed": "",
        "sha256": digest.hexdigest(),
    }


def snapshot(directory: Path) -> dict[str, int]:
    """``{name: size}`` for a directory: one half of the before/after diff (§5.3)."""
    found: dict[str, int] = {}
    try:
        for entry in directory.iterdir():
            try:
                if entry.is_file():
                    found[entry.name] = entry.stat().st_size
            except OSError:
                continue
    except OSError:
        return found
    return found


# ---------------------------------------------------------------------------
# The conformance fixture (hand-written expectations, re-derived by gen_ts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformanceCase:
    """One ``(name, content) → expected verdict`` row of the shared fixture.

    The EXPECTATION is hand-written. That is what makes it a gate: `gen_ts`
    re-derives the verdict from :func:`classify_bytes` and FAILS generation if
    the two disagree, so a classifier change that alters a decision cannot reach
    the extension's tables without someone editing this table on purpose.
    """

    name: str
    head: bytes
    expected_kind: DownloadClass
    expected_sniffed: str
    expected_safe_name: str
    declared_mime: str = ""
    #: Bytes that close the file. Only DMG needs one (its signature is `koly`,
    #: written LAST), so it is a fixture field rather than a second head.
    footer: bytes = b""
    #: The sniffed extension the EXPECTED name was corrected with, or "" when the
    #: name is reported uncorrected. Explicit rather than inferred, because the
    #: TypeScript half must replay exactly this call and cannot tell from the
    #: verdict alone which of the two produced the name it is comparing against.
    sniffed_ext_for_name: str = ""
    #: Whether the sanitised name's own extension is on the deny list. The
    #: TypeScript policy port can compute exactly this much, so it is the half of
    #: the fixture the extension's own test can reproduce (§10.4).
    name_is_deny_listed: bool = False


_PDF_HEAD = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n"
_ZIP_HEAD = b"PK\x03\x04\x14\x00\x00\x00\x08\x00"

CONFORMANCE_CASES: tuple[ConformanceCase, ...] = (
    # --- content decides, and it wins in the direction that matters ----------
    ConformanceCase(
        name="receipt.pdf",
        head=_PDF_HEAD,
        expected_kind="allow",
        expected_sniffed="pdf",
        expected_safe_name="receipt.pdf",
    ),
    ConformanceCase(
        # A PDF served as a ZIP: kept, renamed, and the rename is reported.
        name="invoice.zip",
        head=_PDF_HEAD,
        declared_mime="application/zip",
        expected_kind="allow",
        expected_sniffed="pdf",
        expected_safe_name="invoice.pdf",
        sniffed_ext_for_name="pdf",
    ),
    ConformanceCase(
        # A PE executable under an innocent name: content wins, deleted.
        name="holiday-photo.jpg",
        head=b"MZ\x90\x00\x03\x00\x00\x00",
        expected_kind="deny",
        expected_sniffed="pe",
        expected_safe_name="holiday-photo.jpg",
    ),
    ConformanceCase(
        # The reverse asymmetry: an .exe NAME over PDF bytes is a PDF.
        name="report.pdf.exe",
        head=_PDF_HEAD,
        expected_kind="deny",
        expected_sniffed="pdf",
        expected_safe_name="report.pdf.exe",
        name_is_deny_listed=True,
    ),
    ConformanceCase(
        name="setup.exe",
        head=b"MZ\x90\x00\x03\x00\x00\x00",
        expected_kind="deny",
        expected_sniffed="pe",
        expected_safe_name="setup.exe",
        name_is_deny_listed=True,
    ),
    ConformanceCase(
        name="installer.dmg",
        head=b"\x00" * 512,
        footer=b"\x00" * 120 + b"koly",
        expected_kind="deny",
        expected_sniffed="dmg",
        expected_safe_name="installer.dmg",
        name_is_deny_listed=True,
    ),
    ConformanceCase(
        # An ELF named as a document: the CLASS is what is reported.
        name="notes.txt",
        head=b"\x7fELF\x02\x01\x01\x00",
        expected_kind="deny",
        expected_sniffed="elf",
        expected_safe_name="notes.txt",
    ),
    # --- content decides, and the name is corrected ------------------------
    ConformanceCase(
        name="deck.pptx",
        head=_ZIP_HEAD,
        expected_kind="allow",
        expected_sniffed="zip",
        expected_safe_name="deck.pptx",
    ),
    ConformanceCase(
        name="archive.zip",
        head=_ZIP_HEAD,
        expected_kind="allow",
        expected_sniffed="zip",
        expected_safe_name="archive.zip",
    ),
    ConformanceCase(
        # A ZIP under a name with no extension at all: allowed, named for what
        # it is.
        name="handout",
        head=_ZIP_HEAD,
        expected_kind="allow",
        expected_sniffed="zip",
        expected_safe_name="handout.zip",
        sniffed_ext_for_name="zip",
    ),
    ConformanceCase(
        name="photo.png",
        head=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        expected_kind="allow",
        expected_sniffed="png",
        expected_safe_name="photo.png",
    ),
    ConformanceCase(
        name="scan.JPEG",
        head=b"\xff\xd8\xff\xe0\x00\x10JFIF",
        expected_kind="allow",
        expected_sniffed="jpeg",
        expected_safe_name="scan.JPEG",
    ),
    # --- the name is the only signal for text ------------------------------
    ConformanceCase(
        name="notes.md",
        head=b"# Notes\n\nnothing executable here\n",
        expected_kind="allow",
        expected_sniffed="",
        expected_safe_name="notes.md",
    ),
    ConformanceCase(
        # SVG is script-bearing markup, so it is NOT on the text allow-list:
        # kept, flagged unverified, never opened.
        name="logo.svg",
        head=b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        expected_kind="unknown",
        expected_sniffed="",
        expected_safe_name="logo.svg",
    ),
    ConformanceCase(
        name="payload.bin",
        head=b"\x00\x01random bytes\xff",
        expected_kind="unknown",
        expected_sniffed="",
        expected_safe_name="payload.bin",
    ),
    # --- an empty or unreadable artifact is not a deliverable --------------
    ConformanceCase(
        name="empty.pdf",
        head=b"",
        expected_kind="deny",
        expected_sniffed="",
        expected_safe_name="empty.pdf",
    ),
    # --- hostile names (design §10.2's enumerations) -----------------------
    ConformanceCase(
        name="../../.ssh/authorized_keys",
        head=_PDF_HEAD,
        expected_kind="allow",
        expected_sniffed="pdf",
        expected_safe_name="authorized_keys.pdf",
        sniffed_ext_for_name="pdf",
    ),
    ConformanceCase(
        name="..\\..\\windows\\evil.txt",
        head=b"plain text\n",
        expected_kind="allow",
        expected_sniffed="",
        expected_safe_name="evil.txt",
    ),
    ConformanceCase(
        # Bidi overrides do not change what is stored, only what a human reads:
        # this DISPLAYS as `photojpg.exe` reversed into `exe.jpg`-looking text.
        name="photo\u202ejpg.exe",
        head=b"MZ\x90\x00",
        expected_kind="deny",
        expected_sniffed="pe",
        expected_safe_name="photojpg.exe",
        name_is_deny_listed=True,
    ),
    ConformanceCase(
        # The mirror case, and the reason CONTENT is the primary signal: a
        # zero-width isolate makes this read as `payload.pdf`, and the extension
        # after sanitising IS `pdf` — so the name check would pass it. The PE
        # class inside is what refuses it.
        name="payload.exe\u2066.pdf",
        head=b"MZ\x90\x00",
        expected_kind="deny",
        expected_sniffed="pe",
        expected_safe_name="payload.exe.pdf",
        name_is_deny_listed=False,
    ),
    ConformanceCase(
        # A Windows reserved stem is replaced wholesale, so the name carries no
        # extension and nothing about it can be trusted — not even that it is
        # text, which is why this lands in `unknown` rather than `allow`.
        name="CON.txt",
        head=b"plain text\n",
        expected_kind="unknown",
        expected_sniffed="",
        expected_safe_name=_fallback_name("CON.txt"),
    ),
    ConformanceCase(
        name="report . .pdf",
        head=_PDF_HEAD,
        expected_kind="allow",
        expected_sniffed="pdf",
        expected_safe_name="report . .pdf",
    ),
    ConformanceCase(
        name="  ",
        head=_PDF_HEAD,
        expected_kind="allow",
        expected_sniffed="pdf",
        expected_safe_name=_fallback_name("  ") + ".pdf",
        sniffed_ext_for_name="pdf",
    ),
)


def tables_for_ts() -> dict[str, Any]:
    """Everything the TypeScript half needs, as plain JSON-able data (§10.4).

    One function rather than a walk over module globals, so the emitted set is a
    decision someone made rather than whatever happened to be public.
    """

    def class_row(item: ContentClass) -> dict[str, Any]:
        return {
            "name": item.name,
            "label": item.label,
            "ext": item.ext,
            "exts": sorted(item.exts),
            "deny": item in DENY_CLASSES,
        }

    return {
        "denyClasses": [class_row(item) for item in DENY_CLASSES],
        "allowClasses": [class_row(item) for item in ALLOW_CLASSES],
        "denyExts": sorted(DENY_EXTS),
        "textExts": sorted(TEXT_EXTS),
        "credentialNamePatterns": list(CREDENTIAL_NAME_PATTERNS),
        "credentialComponents": sorted(CREDENTIAL_COMPONENTS),
        "caps": {
            "downloadMaxBytes": DOWNLOAD_MAX_BYTES,
            "downloadMaxFilesPerCall": DOWNLOAD_MAX_FILES_PER_CALL,
            "downloadMaxTotalBytesPerSession": DOWNLOAD_MAX_TOTAL_BYTES_PER_SESSION,
            "downloadTimeoutS": DOWNLOAD_TIMEOUT_S,
            "downloadTimeoutMaxS": DOWNLOAD_TIMEOUT_MAX_S,
            "uploadMaxBytes": UPLOAD_MAX_BYTES,
            "uploadMaxFiles": UPLOAD_MAX_FILES,
        },
        "cases": [
            {
                "name": case.name,
                "headBase64": _b64(case.head),
                "declaredMime": case.declared_mime,
                "kind": case.expected_kind,
                "sniffed": case.expected_sniffed,
                "safeName": case.expected_safe_name,
                "safeNameSniffedExt": case.sniffed_ext_for_name,
                "nameIsDenyListed": case.name_is_deny_listed,
            }
            for case in CONFORMANCE_CASES
        ],
    }


def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode("ascii")


def fixture_mismatches() -> list[str]:
    """Cases whose hand-written expectation the classifier no longer reproduces.

    Called by `gen_ts` BEFORE it writes anything, so a policy change that alters
    a decision fails generation instead of silently shipping a table whose
    expectations describe the old behaviour (§10.4).
    """
    problems: list[str] = []
    for case in CONFORMANCE_CASES:
        verdict = classify_bytes(
            case.name, case.head, declared_mime=case.declared_mime, footer=case.footer
        )
        if verdict.kind != case.expected_kind:
            problems.append(f"{case.name!r}: kind {verdict.kind} != {case.expected_kind}")
        if verdict.sniffed != case.expected_sniffed:
            problems.append(
                f"{case.name!r}: sniffed {verdict.sniffed!r} != {case.expected_sniffed!r}"
            )
        if verdict.safe_name != case.expected_safe_name:
            problems.append(
                f"{case.name!r}: safe_name {verdict.safe_name!r} != {case.expected_safe_name!r}"
            )
        # The TypeScript half replays exactly this call, so the fixture has to
        # name the correction explicitly — and proving it here means the shared
        # table cannot describe a sanitiser call the two languages disagree about.
        replayed = safe_name(case.name, sniffed_ext=case.sniffed_ext_for_name)
        if replayed != case.expected_safe_name:
            problems.append(
                f"{case.name!r}: safe_name({case.name!r}, sniffed_ext="
                f"{case.sniffed_ext_for_name!r}) is {replayed!r}, not "
                f"{case.expected_safe_name!r}"
            )
        if (_name_ext(case.name) in DENY_EXTS) != case.name_is_deny_listed:
            problems.append(
                f"{case.name!r}: name_is_deny_listed {_name_ext(case.name) in DENY_EXTS} "
                f"!= {case.name_is_deny_listed}"
            )
    return problems


@dataclass(frozen=True)
class BrowserSweepResult:
    """Summary of one :func:`sweep_browser_artifacts` pass."""

    removed_files: int = 0
    reclaimed_bytes: int = 0
    skipped_recent: int = 0
    skipped_project: int = 0


def _collect_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if value:
            out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_strings(v, out)
    elif isinstance(value, list):
        for item in value:
            _collect_strings(item, out)


def _open_project_browser_refs(root: Path) -> tuple[set[str], list[str], set[str]] | None:
    """Return ``(resolved_paths, raw_substrings, session_components)`` for open projects.

    Protects both literal browser artifact paths mentioned anywhere in open
    project JSON AND every download/recording directory owned by linked
    ``sessions`` or ``coordination_sessions`` (matched via
    ``_safe_component(sid[:8])``).

    Fail-closed: returns ``None`` if ``projects/`` exists and any project JSON
    file cannot be read or parsed so a transient read fault never allows an
    open project's artifact to be swept.
    """
    projects_dir = root / "projects"
    try:
        entries = [
            e
            for e in os.scandir(projects_dir)
            if e.name.endswith(".json") and e.is_file(follow_symlinks=False)
        ]
    except FileNotFoundError:
        return set(), [], set()
    except OSError:
        return None

    resolved_refs: set[str] = set()
    substrings: list[str] = []
    session_components: set[str] = set()
    for entry in entries:
        try:
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        status = payload.get("status")
        if isinstance(status, str) and status.strip().lower() in _PROJECT_CLOSED_STATUSES:
            continue
        for key in ("sessions", "coordination_sessions"):
            linked = payload.get(key)
            if isinstance(linked, list):
                for sid in linked:
                    if isinstance(sid, str) and sid:
                        session_components.add(_safe_component(sid[:8]))
        texts: list[str] = []
        _collect_strings(payload, texts)
        for text in texts:
            normalized = text.replace("\\", "/")
            if DOWNLOADS_DIRNAME in normalized or RECORDINGS_DIRNAME in normalized:
                substrings.append(normalized)
                try:
                    resolved_refs.add(str(Path(text).resolve()))
                except OSError:
                    pass
    return resolved_refs, substrings, session_components


def _matches_open_project_session_dir(
    path: Path,
    root: Path,
    session_components: set[str],
) -> bool:
    """True if ``path`` sits inside an open project session's browser dir prefix."""
    if not session_components:
        return False
    rec_root = recordings_root(root)
    try:
        rel_rec = path.relative_to(rec_root)
    except ValueError:
        rel_rec = None
    if rel_rec is not None and len(rel_rec.parts) >= 2:
        if rel_rec.parts[0] in session_components:
            return True

    dl_root = downloads_root(root)
    try:
        rel_dl = path.relative_to(dl_root)
    except ValueError:
        rel_dl = None
    if rel_dl is not None and len(rel_dl.parts) >= 2:
        top_dir = rel_dl.parts[0]
        for component in session_components:
            suffix = f"-{component}"
            if top_dir.endswith(suffix) and len(top_dir) > len(suffix):
                return True
            mid = f"-{component}-"
            prefix, sep, tail = top_dir.rpartition(mid)
            if sep and prefix and tail.isdigit():
                return True
    return False


def _is_referenced_by_open_project(
    path: Path,
    root: Path,
    resolved_refs: set[str],
    substrings: list[str],
    session_components: set[str] | None = None,
) -> bool:
    if session_components and _matches_open_project_session_dir(path, root, session_components):
        return True
    if not resolved_refs and not substrings:
        return False
    try:
        resolved = str(path.resolve())
    except OSError:
        resolved = str(path)
    if resolved in resolved_refs or str(path) in resolved_refs:
        return True
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.as_posix()
    for text in substrings:
        if resolved in text or rel in text:
            return True
    return False


def _iter_regular_files_no_symlinks(directory: Path) -> list[tuple[Path, os.stat_result]]:
    """Walk ``directory`` without following symlinks; collect regular files only."""
    found: list[tuple[Path, os.stat_result]] = []
    stack: list[Path] = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat_is_link(st):
                continue
            if stat.S_ISDIR(st.st_mode):
                stack.append(path)
            elif stat.S_ISREG(st.st_mode):
                found.append((path, st))
    return found


def sweep_browser_artifacts(
    config_root: str | Path | None = None,
    *,
    now: float | None = None,
    max_age_days: int = ARTIFACT_MAX_AGE_DAYS,
    max_dir_bytes: int = ARTIFACT_MAX_DIR_BYTES,
    recent_grace_s: float = ARTIFACT_RECENT_GRACE_S,
    dry_run: bool = False,
) -> BrowserSweepResult:
    """Sweep ``browser/downloads/`` and ``browser/recordings/`` by TTL and byte cap.

    Removes regular files older than ``max_age_days`` (default 30d) or pushing
    either directory over ``max_dir_bytes`` (default 256 MiB, oldest-first).
    Never removes files modified within ``recent_grace_s`` (default 24h),
    never removes files referenced by any open project (fail-closed if project
    files are unreadable), never follows symlinks, and never removes
    directories (``S_ISREG``-guarded file unlinks only).
    """
    root = Path(config_root) if config_root is not None else config_dir()
    moment = time.time() if now is None else now
    project_refs = _open_project_browser_refs(root)
    if project_refs is None:
        return BrowserSweepResult()
    resolved_refs, substrings, session_components = project_refs

    age_cutoff = moment - max(0, max_age_days) * 86400.0
    recent_cutoff = moment - max(0.0, recent_grace_s)
    cap = max(0, max_dir_bytes)

    removed_files = 0
    reclaimed_bytes = 0
    skipped_recent = 0
    skipped_project = 0

    for artifact_dir in (downloads_root(root), recordings_root(root)):
        if not artifact_dir.is_dir():
            continue
        collected = _iter_regular_files_no_symlinks(artifact_dir)
        if not collected:
            continue
        total_bytes = 0
        # Eligible files: (mtime_ns, mtime, size, path)
        eligible: list[tuple[int, float, int, Path]] = []
        for path, st in collected:
            if path.parent == artifact_dir and path.name == AUDIT_FILENAME:
                continue
            total_bytes += st.st_size
            if st.st_mtime >= recent_cutoff:
                skipped_recent += 1
                continue
            if _is_referenced_by_open_project(
                path, root, resolved_refs, substrings, session_components
            ):
                skipped_project += 1
                continue
            eligible.append((st.st_mtime_ns, st.st_mtime, st.st_size, path))

        # Oldest-first ordering handles both TTL expiration and LRU cap cleanly.
        eligible.sort(key=lambda item: item[0])
        to_remove: list[tuple[Path, int]] = []
        survivors: list[tuple[int, float, int, Path]] = []
        for item in eligible:
            _mtime_ns, mtime, size, path = item
            if mtime < age_cutoff:
                to_remove.append((path, size))
                total_bytes -= size
            else:
                survivors.append(item)

        if total_bytes > cap:
            for _mtime_ns, _mtime, size, path in survivors:
                if total_bytes <= cap:
                    break
                to_remove.append((path, size))
                total_bytes -= size

        for path, size in to_remove:
            if dry_run:
                removed_files += 1
                reclaimed_bytes += size
                continue
            try:
                st = os.lstat(path)
                if not stat.S_ISREG(st.st_mode):
                    continue
                path.unlink(missing_ok=True)
            except OSError:
                continue
            removed_files += 1
            reclaimed_bytes += size

    return BrowserSweepResult(
        removed_files=removed_files,
        reclaimed_bytes=reclaimed_bytes,
        skipped_recent=skipped_recent,
        skipped_project=skipped_project,
    )
