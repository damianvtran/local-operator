"""Local desktop projection of provider-witnessed passive widgets.

A provider hint records what a request advertised, not who is viewing the
reply. Fold the human driver's presentation choice over journal order,
independently of provider retries, run boundaries and page cuts. Never upgrade
a Message or edit the journal; shared pages and replay rings stay literal.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from io import DEFAULT_BUFFER_SIZE
from pathlib import Path
from typing import Any, BinaryIO, TypeVar, get_args

from local_operator.asks.surfaces import is_desktop_answer
from local_operator.harness.message_types import PEER_DELIVERABLE_CUSTOM_TYPES
from local_operator.providers.replay import visible_fingerprint
from local_operator.session import compression, open_io
from local_operator.session.condensed_reader import (
    _MAX_INDEXED_ROW_BYTES,
    widget_admission,
)
from local_operator.session.input_classifiers import (
    INPUT_SURFACE_KEY,
    ON_SCREEN_TURN_KEY,
)
from local_operator.session.row_clip import wire_size
from local_operator.session.runtime.inline_ui_egress import (
    _MAX_SIDECAR_BYTES,
    RecoveredGridRow,
    _attach,
    is_text_block,
    passive_projection,
    passive_source,
    replace_text_content,
)
from local_operator.session.transcript import (
    INLINE_UI_DRIVER_VETO,
    _inline_ui_admission,
    _read_inline_ui_blocks,
    _resolved_transcript_path,
)
from local_operator.stat_cache import StatSig, stat_sig

_Page = TypeVar("_Page")


def read_local_page(reader: Callable[..., _Page], directory: Path, **options: Any) -> _Page:
    """Only the local desktop worker can price *admitted* legacy rows.

    Scope the check to this synchronous read, including the indexed, streaming
    and span fitters. The actual overlay still requires a fresh egress check.
    """
    if not options.get("inline_ui"):
        return reader(directory, **options)
    token = widget_admission.set(lambda mid, text: mid in _eligible(directory, {mid: text}, None))
    try:
        return reader(directory, **options)
    finally:
        widget_admission.reset(token)


def _witnessed(message: dict[str, Any], source: str) -> bool:
    """An exact native-replay fingerprint checks consistency, NOT admission."""
    provider = message.get("provider_payload")
    replay = provider.get("native_replay") if isinstance(provider, dict) else None
    usage = message.get("usage")
    if not (
        isinstance(replay, dict)
        and isinstance(usage, dict)
        and message.get("stop_reason") in ("toolUse", "stop")
        and usage.get("provider")
        and usage["provider"] == replay.get("provider")
        and usage.get("model_id")
        and usage["model_id"] == replay.get("model")
        and passive_source(message) == source
    ):
        return False
    calls = [
        {"id": call["id"], "name": call["name"], "args": call.get("arguments", {})}
        for call in message.get("tool_calls", [])
    ]
    return replay.get("visible") == visible_fingerprint(source, calls)


def _legacy_admission(directory: Path, payload: dict[str, Any], *, v1_steer: bool = False) -> bool:
    """Pre-declaration journals: require the *exact* original opted-in receipt.

    Staged images have durable digest and MIME references. The owning store
    can supply the missing length without reading image data. Never consult
    widget paths. A non-reconstructible command fails closed for this driver.
    """
    from local_operator.server.routes.desktop_sessions import (
        FileRef,
        Prompt,
        PromptDelivery,
        PromptImage,
        PromptMode,
    )
    from local_operator.server.utils.desktop_receipts import DesktopReceipts
    from local_operator.session.attachments import store_for_transcript_dir

    command = payload.get("producer_command_id")
    content = payload.get("content", [])
    if not (isinstance(command, str) and command and content):
        return False
    if v1_steer and not (len(content) == 1 and is_text_block(content[0])):
        return False
    receipts = DesktopReceipts(directory.parent.parent)
    try:
        stored = receipts.recorded_fingerprint(f"{directory.name}:{command}")
    except (sqlite3.Error, OSError):
        # Unavailable legacy evidence must not suppress a different driver's
        # durable declaration in the same page.
        return False
    if not stored:
        return False
    text = content[0]["text"] if is_text_block(content[0]) else ""
    images: list[PromptImage] = []
    files: list[FileRef] = []
    try:
        for block in content[1:] if text else content:
            # The journal can retain a small document inline with its original
            # digest. Larger documents and staged images use attachment refs.
            # Paths are send metadata for the fingerprint, never read targets.
            if block.get("type") == "document":
                files.append(
                    FileRef(
                        digest=block.get("attachment") or block["digest"],
                        name=block["filename"],
                        mime_type=block["mime_type"],
                        bytes=block.get("bytes"),
                        path=block.get("path"),
                    )
                )
            elif not files and isinstance(block.get("attachment"), str):
                images.append(
                    PromptImage(
                        digest=block["attachment"],
                        mime_type=block["mime_type"],
                        origin_path=block.get("path"),
                    )
                )
            else:
                return False
        prompt = Prompt(
            request_id=command,
            text=text,
            images=images,
            files=files,
            inline_ui=True,
            input_mode=payload.get("input_mode"),
            input_path=payload.get("input_path"),
        )
    except (KeyError, ValueError):
        return False

    def matches() -> bool:
        # Use the same serialization as the writer (e.g. delivery=None is
        # absent, not JSON null). No retry can upgrade the recorded choice.
        return any(
            receipts.fingerprint(
                prompt.model_copy(update={"mode": mode, "delivery": delivery}).model_dump()
            )
            == stored
            for delivery in ((None,) if v1_steer else (None, *get_args(PromptDelivery)))
            for mode in (("steer",) if v1_steer else get_args(PromptMode))
        )

    if matches():
        return True
    if not images:
        return False
    store = store_for_transcript_dir(directory)
    for image in prompt.images:
        if not image.digest or not (size := store.size_for(image.digest)):
            return False
        image.bytes = size
    return matches()


# An attention marker alone is not an input. In particular, an ask opener
# needs an actual accepted desktop answer before the driver can continue.
_CONTINUATIONS = {
    "monitor": "monitor_prompt",
    "wake": "wake_prompt",
    "resume_catchup": "wake_prompt",
    "ask": "ask_response",
}


@dataclass
class _Driver:
    # Defer legacy lookups until a candidate is encountered. Cache an offset,
    # not prompt content; new journals already contain the original decision.
    offset: int | None
    admission: bool | None
    # Only pre-declaration journals have the original v1 marker + same-run
    # answer protocol. It neither establishes nor extends driver admission.
    legacy: bool = False
    # V1 accepted folded evidence only if an opted-in plain steer carried
    # a preceding marker. An opening prompt receipt is not that proof.
    carried_marker: bool = False
    marked: bool = False
    answered: bool = False
    # Only the original human run can renew after ambiguous legacy mail.
    inherited: bool = False

    def admitted(self, handle: BinaryIO, directory: Path) -> bool:
        if self.admission is None:
            assert self.offset is not None
            position = handle.tell()
            handle.seek(self.offset)
            row = json.loads(handle.readline(_MAX_INDEXED_ROW_BYTES))
            handle.seek(position)
            self.admission = _legacy_admission(directory, row["payload"])
        return self.admission


def _desktop_driver(
    row: dict[str, Any],
    offset: int,
    directory: Path,
    previous: _Driver | None,
) -> _Driver | None:
    payload = row["payload"]
    provider = payload.get("provider_payload")
    # Local prompts and steers carry only the connection's surface and,
    # for the desktop HUD, an on-screen flag. Require that positive shape
    # before considering either a declaration or a historical receipt.
    if (
        payload.get("kind") != "message"
        or not isinstance(provider, dict)
        or provider.get(INPUT_SURFACE_KEY) != "desktop"
        or not provider.keys() <= {INPUT_SURFACE_KEY, ON_SCREEN_TURN_KEY}
        or provider.get(ON_SCREEN_TURN_KEY, True) is not True
    ):
        return None
    admission = _inline_ui_admission(row)
    if admission is not None:
        return _Driver(offset, True) if admission else None
    if payload.get("producer_command_id"):
        # Only an original, opted-in plain steer could carry a preceding
        # marker. Newer recoverable identities must not expand that protocol.
        carried = bool(
            previous and previous.marked and _legacy_admission(directory, payload, v1_steer=True)
        )
        return _Driver(
            offset, True if carried else None, legacy=True, carried_marker=carried, marked=carried
        )
    return _Driver(None, False, legacy=True)


def _injected(payload: dict[str, Any]) -> bool:
    provider = payload.get("provider_payload") or {}
    return (
        provider.get("harness_injected") is True
        and INPUT_SURFACE_KEY not in provider
        and not payload.get("producer_command_id")
    )


@dataclass
class _Proofs:
    # Only ids and offsets survive the read. Every durable id shadows an
    # unpersisted live end. Only eligible ids carry a source digest.
    signature: StatSig
    floor: int = 0
    positions: dict[str, int] = field(default_factory=dict)
    rows: dict[str, bytes] = field(default_factory=dict)
    folded: dict[str, tuple[int, bytes]] = field(default_factory=dict)
    driver: _Driver | None = None
    active: bool = False
    trigger: str | None = None
    # A legacy peer delivery could be an immediate mailbox append in the
    # middle of a tool batch, or a steer drained AFTER that batch. Suspend
    # inheritance until the next provider record distinguishes them.
    peer_at_ms: int | None = None
    # An unresolved peer suspends the driver for every crossing. This never
    # creates or renews the separate pre-declaration same-run v1 claim.
    suspended: bool = False
    # Stable across cold rereads: the last journal edge that supersedes an
    # uncommitted end. Never let a new run borrow an earlier replay's proof.
    boundary: int = 0
    pending_frame: tuple[str, int] | None = None
    cut: int = 0
    tail: bytes = b""

    def permits(self, handle: BinaryIO, directory: Path) -> bool:
        """One decision for settled rows and the live pre-commit end."""
        driver = self.driver
        if not self.active or not driver or self.peer_at_ms is not None:
            return False
        # The earlier reader recognized v1 marker + same-run answer on its
        # own. Never let a new-style declaration or a failed command receipt
        # mint that claim. Pending peer evidence still blocks every reader.
        original = driver.marked and driver.answered
        if driver.offset is None:
            return original
        return (not self.suspended or original) and driver.admitted(handle, directory)

    def matches(self, mid: str, source: str) -> bool:
        digest = self.rows.get(mid)
        if digest is None and mid in self.folded:
            position, digest = self.folded[mid]
            if position >= self.cut:
                return False
        return digest is not None and digest == hashlib.sha256(source.encode()).digest()


@dataclass(slots=True)
class PendingWidgetEnd:
    """Frame-local replay evidence, independent of the disposable journal index.

    The journal is append-only or atomically replaced. Even across a cache
    miss, the same run boundary must still be active in the same file and the
    exact frame must still carry its original provider witness.
    """

    stamp: tuple[tuple[str, int], StatSig, int] | None = None

    def matches(self, frame_id: tuple[str, int], proof: _Proofs) -> bool:
        if self.stamp is None:
            return False
        original, signature, boundary = self.stamp
        return (
            original == frame_id
            and proof.boundary == boundary
            and (
                proof.signature == signature
                or (proof.signature[:2] == signature[:2] and proof.signature[2] > signature[2])
            )
        )


@dataclass
class _Journal:
    lock: threading.Lock = field(default_factory=threading.Lock)
    proof: _Proofs | None = None


@lru_cache(maxsize=32)
def _journal(path: Path, directory: Path) -> _Journal:
    # Local to this adapter, not a durable authority and never shared across
    # receipt roots. Serialize concurrent readers of one journal, not all opens.
    return _Journal()


def _eligible(
    directory: Path,
    wanted: dict[str, str],
    pending_end: dict[str, Any] | None,
    *,
    live: bool = True,
    frame_id: tuple[str, int] | None = None,
    retained: PendingWidgetEnd | None = None,
) -> set[str]:
    """Reuse one verified prefix across snapshot, replay subsets and live ends."""
    try:
        path = _resolved_transcript_path(directory, read_only=True)
        if path is None:
            return set()
        cache = _journal(path, directory)
        with cache.lock:
            proof = cache.proof
            # A spend receipt or the tool batch can land during the cold read.
            # Catch up once from that exact prefix instead of losing the end or
            # spinning on a busy journal. Never serve an unstable generation.
            signature = stat_sig(path.stat())
            for _ in range(2):
                if proof is None or proof.signature != signature:
                    # _scan extends in place. A failed read must not leave
                    # partially applied replacements or admission cached.
                    cache.proof = None
                    proof = _scan(path, directory, proof)
                # A tail proof cannot establish absence (notably for a live
                # pre-commit end), or answer a page in an older run. Expand
                # once and retain the full prefix for future requests.
                if proof and proof.floor and not wanted.keys() <= proof.positions.keys():
                    proof = _scan(path, directory, None, full=True)
                if proof is None:
                    return set()
                if proof is cache.proof:
                    break
                cache.proof = proof
                signature = stat_sig(path.stat())
                if proof.signature == signature:
                    break
            if proof is None or proof.signature != signature:
                return set()
            found = {mid for mid, source in wanted.items() if proof.matches(mid, source)}
            # The owner emits message_end before persisting the tool-loop batch.
            if pending_end and (mid := pending_end["id"]) not in proof.positions:
                replay = frame_id is not None and (
                    retained.matches(frame_id, proof)
                    if retained is not None
                    else proof.pending_frame == frame_id
                )
                if (live or replay) and mid in wanted and _witnessed(pending_end, wanted[mid]):
                    with path.open("rb") as handle:
                        if stat_sig(os.fstat(handle.fileno())) != signature or not proof.permits(
                            handle, directory
                        ):
                            return found
                    if live and retained is not None and frame_id is not None:
                        retained.stamp = (frame_id, proof.signature, proof.boundary)
                    proof.pending_frame = frame_id
                    found.add(mid)
            return found
    except (
        compression.ArchiveError,
        sqlite3.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        return set()


_CHUNK = 256 * 1024


def _independent_tail(handle: BinaryIO, size: int) -> int:
    """A complete, independently admitted run beats a cold historical scan.

    This is a fast path, never a retention bound. Only start at a confirmed
    reset. A pre-declaration steer can still carry an earlier v1 marker.
    """
    if size <= _CHUNK:
        return 0
    handle.seek(size - _CHUNK)
    tail = handle.read(_CHUNK)
    if len(tail) != _CHUNK or not tail.endswith(b"\n"):
        return 0
    lines = tail.split(b"\n")
    end = size
    for line in reversed(lines[1:-1]):  # exclude the first partial and final empty fragments
        end -= len(line) + 1
        if b'"role":"user"' in line[:256] or b'"attention_started"' in line[:256]:
            row = json.loads(line)
            payload = row["payload"]
            if (
                payload.get("custom_type") == "attention_started"
                and payload.get("details", {}).get("opener") not in _CONTINUATIONS
            ) or (
                row["type"] == "message"
                and payload.get("role") == "user"
                and ("inline_ui_admission" in row or not payload.get("producer_command_id"))
                and not _injected(payload)
            ):
                return end
    return 0


def _scan(
    path: Path, directory: Path, previous: _Proofs | None, *, full: bool = False
) -> _Proofs | None:
    """Read unstripped rows once, then only appends, not a moving history window.

    The writer appends or replaces the journal atomically. As in the transcript
    index, check the old boundary before reusing a prefix. A fold, shrink or
    rewrite resets both the admission state and every old source witness.
    """
    with path.open("rb", buffering=_CHUNK) as handle:
        signature = stat_sig(os.fstat(handle.fileno()))
        size = signature[2]
        start = 0
        proof = _Proofs(signature)
        if previous and signature[:2] == previous.signature[:2] and size > previous.signature[2]:
            end = previous.signature[2]
            handle.seek(max(0, end - DEFAULT_BUFFER_SIZE))
            if hashlib.sha256(handle.read(min(end, DEFAULT_BUFFER_SIZE))).digest() == previous.tail:
                start = end
                proof = previous
        if not start and not full:
            start = proof.floor = _independent_tail(handle, size)
        rows, folded, positions = proof.rows, proof.folded, proof.positions
        handle.seek(start)
        remaining = size - start
        while remaining:
            line = handle.readline(min(remaining, _CHUNK))
            remaining -= len(line)
            tool = b'"payload":{"kind":"message","role":"tool"' in line[:256]
            if not line.endswith(b"\n"):
                if tool:
                    # Only the id is needed to shadow an earlier placement.
                    # Drain even a huge result through a bounded buffer; never
                    # interpret a continuation fragment as a new record.
                    part = line
                    while remaining and part and not part.endswith(b"\n"):
                        part = handle.readline(min(remaining, _CHUNK))
                        remaining -= len(part)
                    if not part.endswith(b"\n"):
                        return None
                else:
                    rest = handle.readline(min(remaining, _MAX_INDEXED_ROW_BYTES - len(line)))
                    remaining -= len(rest)
                    if not rest.endswith(b"\n"):
                        return None
                    line += rest
            # TranscriptEntry.to_json writes a compact id first. Account for
            # replacements before skipping heavy tool results and plain rows.
            row = None
            if (
                line.startswith(b'{"id":"')
                and (end := line.find(b'"', 7)) > 7
                and b"\\" not in line[7:end]
            ):
                mid = line[7:end].decode()
            else:
                row = json.loads(line)
                mid = row["id"]
            rows.pop(mid, None)
            folded.pop(mid, None)
            position = size - remaining
            positions.setdefault(mid, position)
            if row is None:
                if tool:
                    continue
                if b'"payload":{"kind":"message","role":"assistant"' in line[:256]:
                    # Avoid scanning provider envelopes for every marker type
                    # when the compact header already identifies the row.
                    if proof.peer_at_ms is None:
                        if not proof.active and not proof.trigger:
                            continue
                        if (
                            not proof.trigger
                            and b'"inline_ui_source_' not in line
                            and b"lop-ui" not in line
                        ):
                            continue
                elif not any(key in line for key in _RELEVANT):
                    continue
                row = json.loads(line)
            payload = row["payload"]
            kind = payload.get("custom_type")
            if kind == INLINE_UI_DRIVER_VETO:
                proof.boundary = position
                proof.pending_frame = proof.driver = proof.trigger = proof.peer_at_ms = None
                proof.active = proof.suspended = False
                continue
            if kind in ("attention_started", "completion_attention"):
                if proof.peer_at_ms is not None or proof.suspended:
                    proof.driver = None
                    proof.peer_at_ms = None
                    proof.suspended = False
                proof.boundary = position
                proof.pending_frame = None
                proof.active = False
                if proof.driver:
                    proof.driver.marked = proof.driver.answered = False
                details = payload.get("details", {})
                proof.trigger = None
                if kind == "attention_started":
                    proof.trigger = _CONTINUATIONS.get(details.get("opener"))
                    if not proof.trigger:
                        proof.driver = None
                elif not (
                    details.get("origin", "desktop") == "desktop"
                    and not details.get("cause")
                    and (
                        details.get("kind") == "complete"
                        or ("kind" not in details and details.get("eligible") is False)
                    )
                ):
                    # A quiet completion carries no origin. An interruption,
                    # cancellation or change of driver breaks the chain.
                    proof.driver = None
            if row["type"] == "compaction":
                # Match context_cut_index: only strictly pre-cut messages lose
                # native_replay to the archive fold, never post-cut rows.
                anchor = payload.get("first_kept_entry_id")
                proof.cut = positions.get(anchor, 0) if anchor is not None else position
            if row["type"] != "message":
                continue
            if proof.trigger:
                # attention_started and its opening input are committed in order.
                proof.active = (
                    proof.driver is not None
                    and kind == proof.trigger
                    and payload.get("kind") == "custom"
                    and payload.get("attribution") == "user"
                    and proof.driver.admitted(handle, directory)
                )
                if proof.active and proof.driver:
                    proof.driver.inherited = True
                    proof.driver.answered = False
                else:
                    proof.driver = None
                proof.trigger = None
            if kind in PEER_DELIVERABLE_CUSTOM_TYPES:
                delivery = payload.get("details", {}).get("peer_delivery")
                if delivery is None:
                    # Only a running turn can be steered. An idle peer task
                    # opens `peer_wake` (which resets the driver above); a
                    # standalone inbox append between turns opens no task.
                    if proof.active and proof.driver is not None and proof.peer_at_ms is None:
                        proof.peer_at_ms = int(row["ts"] * 1000)
                elif delivery != "mailbox":
                    proof.active = False
                    proof.boundary = position
                    proof.pending_frame = proof.driver = proof.peer_at_ms = None
                continue
            if payload.get("role") == "user":
                if _injected(payload):
                    continue
                proof.boundary = position
                proof.suspended = False
                proof.pending_frame = proof.peer_at_ms = None
                proof.driver = _desktop_driver(row, position - len(line), directory, proof.driver)
                proof.active = proof.driver is not None
            elif kind == "ask_response":
                proof.boundary = position
                proof.pending_frame = None
                details = payload.get("details", {})
                # Older answer rows omitted surface entirely. They cannot
                # establish admission; they may continue a proven driver only
                # absent an explicit veto or conflicting attribution.
                accepted = (
                    payload.get("attribution") == "user"
                    and details.get("status") == "answered"
                    and _inline_ui_admission(row) is not False
                    and ("answered_by" not in details or is_desktop_answer(details["answered_by"]))
                )
                if not accepted:
                    proof.driver = None
                    proof.active = False
                elif proof.active and proof.driver:
                    # A local answer can renew a suspended human run. For
                    # pre-command journals it also completes the historic
                    # same-run marker + answer proof, never cross-run proof.
                    proof.driver.answered = proof.driver.marked
                    proof.suspended = False
                    proof.peer_at_ms = None
            elif payload.get("role") == "assistant":
                proof.boundary = position
                proof.pending_frame = None
                if proof.peer_at_ms is not None:
                    # Usage is stamped when the response arrives, before tool
                    # execution. A call already issued before the peer row and
                    # journaled after it proves inbox delivery, not a steer.
                    reported = (payload.get("usage") or {}).get("at_ms")
                    if not (
                        payload.get("stop_reason") == "toolUse"
                        and payload.get("tool_calls")
                        and type(reported) is int
                        and 0 < reported < proof.peer_at_ms
                    ):
                        if proof.driver and not proof.driver.inherited:
                            proof.suspended = True
                        else:
                            proof.driver = None
                            proof.active = False
                    proof.peer_at_ms = None
                if "inline_ui_source_version" in row or "inline_ui_source_blocks" in row:
                    version = row.get("inline_ui_source_version")
                    if proof.active and proof.driver:
                        valid_marker = (
                            type(version) is int
                            and version == 1
                            and bool(_read_inline_ui_blocks(row.get("inline_ui_source_blocks")))
                        )
                        # A marker is a historical fact, not admission. Check
                        # the effective driver's own receipt in permits(), not
                        # the superseded input's availability or attachment.
                        proof.driver.marked = (
                            proof.driver.legacy and not proof.driver.inherited and valid_marker
                        )
                        proof.driver.answered = False
                        if valid_marker:
                            proof.suspended = False
                elif (
                    "lop-ui" in (source := passive_source(payload))
                    and len(source) <= _MAX_SIDECAR_BYTES
                    and proof.permits(handle, directory)
                ):
                    digest = hashlib.sha256(source.encode()).digest()
                    if _witnessed(payload, source):
                        rows[mid] = digest
                    elif (
                        proof.driver
                        and proof.driver.admission
                        and (not proof.suspended or proof.driver.carried_marker)
                        and _folded_response(payload)
                    ):
                        folded[mid] = (position, digest)
        handle.seek(max(0, size - DEFAULT_BUFFER_SIZE))
        proof.tail = hashlib.sha256(handle.read(min(size, DEFAULT_BUFFER_SIZE))).digest()
        proof.signature = signature
        return proof


def _folded_response(payload: dict[str, Any]) -> bool:
    """Only with a verified desktop receipt AND a proven archive cut.

    Folding removes the native envelope, not the provider response id or the
    per-call accounting. Never substitute these for a mismatching witness.
    """
    provider = payload.get("provider_payload") or {}
    usage = payload.get("usage") or {}
    return bool(
        "native_replay" not in provider
        and isinstance(provider.get("id"), str)
        and provider["id"]
        and payload.get("stop_reason") in ("stop", "toolUse")
        and usage.get("provider")
        and usage.get("model_id")
        and usage.get("output_tokens", 0) > 0
        and usage.get("at_ms", 0) > 0
    )


_RELEVANT = (
    INLINE_UI_DRIVER_VETO.encode(),
    b'"compaction"',
    b"lop-ui",
    b'"user"',
    b'"attention_started"',
    b'"completion_attention"',
    b'"ask_response"',
    b'"monitor_prompt"',
    b'"wake_prompt"',
    b'"inline_ui_source_version"',
    b'"inline_ui_source_blocks"',
)


async def recover_widgets(
    directory: Path,
    data: dict[str, Any],
    *,
    image_grid: bool,
    budget: int,
    live: bool = False,
    frame_id: tuple[str, int] | None = None,
    retained: PendingWidgetEnd | None = None,
) -> dict[str, Any]:
    """Only inspect settled assistant rows on a negotiated local desktop read."""
    if "entries" in data:
        key = "entries"
    elif data.get("type") == "message_end":
        key = "message"
    elif data.get("type") in ("agent_end", "history_delta"):
        key = "messages"
    else:
        return data
    rows: list[dict[str, Any]] = [data.get(key, {})] if key == "message" else data.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return data
    envelope = data.get("inline_ui", {"version": 1, "messages": {}})
    if (
        not isinstance(envelope, dict)
        or type(envelope.get("version")) is not int
        or envelope["version"] != 1
    ):
        return data
    prior = envelope.get("messages")
    if not isinstance(prior, dict):
        return data
    wanted: dict[str, str] = {}
    positions: dict[str, int] = {}
    for index, row in enumerate(rows):
        mid = row.get("id")
        if not isinstance(mid, str) or mid in prior or row.get("truncated"):
            continue
        message = row.get("payload") if key == "entries" else row
        if not isinstance(message, dict):
            continue
        source = passive_source(message)
        if (
            len(source) <= _MAX_SIDECAR_BYTES
            and "lop-ui" in source
            and ("```" in source or "~~~" in source)
        ):
            if mid in wanted:
                return data  # ambiguous row identity
            wanted[mid] = source
            positions[mid] = index
    if not wanted:
        return data
    # The exceptional scan, Markdown parse and final frame measurement all
    # belong on the bounded read lane, never on the shared event loop.
    return await open_io.offload(
        _recover,
        directory,
        data,
        key,
        rows,
        wanted,
        positions,
        image_grid,
        budget,
        live,
        frame_id,
        retained,
    )


def _recover(
    directory: Path,
    data: dict[str, Any],
    key: str,
    rows: list[dict[str, Any]],
    wanted: dict[str, str],
    positions: dict[str, int],
    image_grid: bool,
    budget: int,
    live: bool,
    frame_id: tuple[str, int] | None,
    retained: PendingWidgetEnd | None,
) -> dict[str, Any]:
    pending_end = data.get("message") if key == "message" else None
    admitted = _eligible(
        directory, wanted, pending_end, live=live, frame_id=frame_id, retained=retained
    )
    if not admitted:
        return data
    result = dict(data)
    patched = list(rows)
    for mid, index in positions.items():
        if mid not in admitted:
            continue
        row = rows[index]
        projection = passive_projection(wanted[mid])
        if "inline_ui" not in projection:
            continue
        # Never turn a grid into Markdown image loads for a viewer without
        # grid admission, or drop code whose replacement did not fit.
        candidate = dict(result)
        if not _attach(candidate, mid, projection, include_text=True, image_grid=image_grid):
            continue
        messages = candidate["inline_ui"]["messages"]
        widgets = messages[mid]["widgets"]
        if widgets != projection["inline_ui"]["widgets"]:
            continue
        if any(w["payload"]["type"] == "image_grid" for w in widgets):
            messages[mid] = RecoveredGridRow(messages[mid], row)
        body: dict[str, Any] = dict(row["payload"] if key == "entries" else row)
        replace_text_content(body, projection["text"])
        patched[index] = {**row, "payload": body} if key == "entries" else body
        result = candidate
    if result.get("inline_ui") is data.get("inline_ui"):
        return data
    result[key] = patched[0] if key == "message" else patched
    return result if wire_size(result) <= budget else data
