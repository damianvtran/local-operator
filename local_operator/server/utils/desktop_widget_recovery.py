"""Read-only repair of passive widgets from workers that lost a hint at an ask.

Older workers could drop the active desktop run's admission on an answer. Their
journal contains literal fences, indistinguishable on the renderer from ordinary
examples. Check the local run and the original provider receipt on the server,
never upgrade a Message or edit the journal. The caller supplies only negotiated
local desktop views; the shared page, replay ring and other viewers stay literal.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, NamedTuple

from local_operator.providers.replay import visible_fingerprint
from local_operator.session import compression, open_io
from local_operator.session.condensed_reader import CONDENSED_HISTORY_BUDGET_BYTES
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    _parts,
    _project_parts,
)
from local_operator.session.input_classifiers import INPUT_SURFACE_KEY
from local_operator.session.row_clip import wire_size
from local_operator.session.runtime.inline_ui_egress import (
    _MAX_SIDECAR_BYTES,
    RecoveredGridRow,
    _attach,
    is_text_block,
    replace_text_content,
)
from local_operator.session.transcript import (
    _read_inline_ui_blocks,
    _resolved_transcript_path,
)
from local_operator.stat_cache import StatFileCache


def _source(message: dict[str, Any]) -> str:
    if message.get("role") != "assistant":
        return ""
    blocks = message.get("content")
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        return ""
    return "".join(b["text"] for b in blocks if is_text_block(b))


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
        and _source(message) == source
    ):
        return False
    calls = [
        {"id": call["id"], "name": call["name"], "args": call.get("arguments", {})}
        for call in message.get("tool_calls", [])
    ]
    return replay.get("visible") == visible_fingerprint(source, calls)


def _steer_opted_in(directory: Path, payload: dict[str, Any]) -> bool:
    """After a new human input the old marker alone is no longer evidence.

    A spooled steer retains its command id, not its presentation flag. Match
    the original desktop receipt, never the current viewer or a retry. Only
    reconstruct a plain steer; missing fields or a changed body fail closed.
    """
    from local_operator.server.routes.desktop_sessions import Prompt
    from local_operator.server.utils.desktop_receipts import DesktopReceipts

    command = payload.get("producer_command_id")
    content = payload.get("content", [])
    if not (
        payload.get("kind") == "message"
        and isinstance(command, str)
        and command
        and len(content) == 1
        and is_text_block(content[0])
    ):
        return False
    receipts = DesktopReceipts(directory.parent.parent)
    stored = receipts.recorded_fingerprint(f"{directory.name}:{command}")
    if not stored:
        return False
    prompt = Prompt(
        request_id=command,
        text=content[0]["text"],
        mode="steer",
        inline_ui=True,
        input_mode=payload.get("input_mode"),
        input_path=payload.get("input_path"),
    )
    return receipts.fingerprint(prompt.model_dump()) == stored


class _Proofs(NamedTuple):
    # Every durable id shadows an unpersisted live end, even when its newest
    # row is now plain text. Only eligible ids carry a source digest.
    rows: dict[str, bytes | None]
    pending: bool


_proofs = StatFileCache[_Proofs](maxsize=32)


def _eligible(
    directory: Path, wanted: dict[str, str], pending_end: dict[str, Any] | None
) -> set[str]:
    """Reuse one bounded generation across snapshot, replay subsets and live ends."""
    try:
        path = _resolved_transcript_path(directory, read_only=True)
        if path is None:
            return set()
        proof = _proofs.get_or_load(path, lambda p: _scan(p, directory), extra_key=directory)
        if not proof:
            return set()
        found = {
            mid
            for mid, source in wanted.items()
            if proof.rows.get(mid) == hashlib.sha256(source.encode()).digest()
        }
        # The owner emits message_end before persisting the tool-loop batch.
        if proof.pending and pending_end and (mid := pending_end["id"]) not in proof.rows:
            if mid in wanted and _witnessed(pending_end, wanted[mid]):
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


def _scan(path: Path, directory: Path) -> _Proofs | None:
    """Read the unstripped journal: open-frame rows omit usage and native replay."""
    rows: dict[str, bytes | None] = {}
    folded: dict[str, tuple[int, bytes]] = {}
    positions: dict[str, int] = {}
    desktop = marked = answered = receipt = False
    cut = 0
    # Thousands of tool rows share the read lane with the indexer. Read in
    # chunks instead of repeatedly releasing the GIL for each short line.
    with path.open("rb", buffering=256 * 1024) as handle:
        size = handle.seek(0, 2)
        start = max(0, size - CONDENSED_HISTORY_BUDGET_BYTES)
        handle.seek(start)
        remaining = size - start
        if start:
            remaining -= len(handle.readline(remaining))  # never trust a partial row
        while remaining:
            line = handle.readline(remaining)
            remaining -= len(line)
            if not line.endswith(b"\n"):
                return None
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
            rows[mid] = None
            folded.pop(mid, None)
            position = size - remaining
            positions.setdefault(mid, position)
            if row is None:
                if b'"payload":{"kind":"message","role":"tool"' in line[:256]:
                    continue
                if not any(key in line for key in _RELEVANT):
                    continue
                row = json.loads(line)
            payload = row["payload"]
            kind = payload.get("custom_type")
            if kind in ("attention_started", "completion_attention"):
                desktop = marked = answered = receipt = False
            if row["type"] == "compaction":
                # Match context_cut_index: only strictly pre-cut messages lose
                # native_replay to the archive fold, never post-cut rows.
                anchor = payload.get("first_kept_entry_id")
                cut = positions.get(anchor, 0) if anchor is not None else position
            if row["type"] != "message":
                continue
            if payload.get("role") == "user":
                desktop = (payload.get("provider_payload") or {}).get(
                    INPUT_SURFACE_KEY
                ) == "desktop"
                marked = receipt = desktop and marked and _steer_opted_in(directory, payload)
                answered = False
            elif kind == "ask_response":
                answered = (
                    desktop
                    and marked
                    and payload.get("attribution") == "user"
                    and payload.get("details", {}).get("status") == "answered"
                )
            elif payload.get("role") == "assistant":
                if "inline_ui_source_version" in row or "inline_ui_source_blocks" in row:
                    version = row.get("inline_ui_source_version")
                    marked = (
                        desktop
                        and type(version) is int
                        and version == 1
                        and bool(_read_inline_ui_blocks(row.get("inline_ui_source_blocks")))
                    )
                    answered = False
                elif (
                    answered
                    and "lop-ui" in (source := _source(payload))
                    and len(source) <= _MAX_SIDECAR_BYTES
                ):
                    digest = hashlib.sha256(source.encode()).digest()
                    if _witnessed(payload, source):
                        rows[mid] = digest
                    elif receipt and _folded_response(payload):
                        folded[mid] = (position, digest)
    for mid, (position, digest) in folded.items():
        if position < cut:
            rows[mid] = digest
    return _Proofs(rows, answered)


def _folded_response(payload: dict[str, Any]) -> bool:
    """Only with a verified steer receipt AND a proven archive cut.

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
    b'"compaction"',
    b"lop-ui",
    b'"user"',
    b'"attention_started"',
    b'"completion_attention"',
    b'"ask_response"',
    b'"inline_ui_source_version"',
)


async def recover_widgets(
    directory: Path, data: dict[str, Any], *, image_grid: bool, budget: int, live: bool = False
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
        source = _source(message)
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
        _recover, directory, data, key, rows, wanted, positions, image_grid, budget, live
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
) -> dict[str, Any]:
    pending_end = data.get("message") if live and key == "message" else None
    admitted = _eligible(directory, wanted, pending_end)
    if not admitted:
        return data
    result = dict(data)
    patched = list(rows)
    for mid, index in positions.items():
        if mid not in admitted:
            continue
        row = rows[index]
        projection = _project_parts(
            _parts(wanted[mid], streaming=False, passive_only=True),
            frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
        )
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
