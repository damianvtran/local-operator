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
from pathlib import Path
from typing import Any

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
    _attach,
    is_text_block,
    replace_text_content,
)
from local_operator.session.transcript import (
    _read_inline_ui_blocks,
    _resolved_transcript_path,
)
from local_operator.stat_cache import StatFileCache

# Reopens and snapshot repaints often ask about exactly the same rows. Cache
# only ids and digests (never message text), invalidated on any journal change.
_proofs = StatFileCache[set[str]](maxsize=32)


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


def _eligible(
    directory: Path, wanted: dict[str, str], pending_end: dict[str, Any] | None
) -> set[str]:
    """Bound the exceptional lookup, including a cold, one-row anchored page.

    The open-frame reader strips usage and native replay. Consult the unstripped
    local source by id *and exact visible text*, not the clipped wire copy. A
    folded-away receipt, an intervening run or missing evidence fails closed.
    """
    try:
        path = _resolved_transcript_path(directory, read_only=True)
        if path is None:
            return set()
        if pending_end is not None:
            return _scan(path, wanted, pending_end)
        key = tuple((mid, hashlib.sha256(s.encode()).digest()) for mid, s in wanted.items())
        return _proofs.get_or_load(path, lambda p: _scan(p, wanted, None), extra_key=key) or set()
    except (
        compression.ArchiveError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        return set()


def _scan(path: Path, wanted: dict[str, str], pending_end: dict[str, Any] | None) -> set[str]:
    found: set[str] = set()
    desktop = marked = answered = False
    with path.open("rb") as handle:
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
                return set()
            # Large tool results dominate the byte budget. Only skip the
            # writer's exact tool header; never infer authority from bytes.
            if b'"payload":{"kind":"message","role":"tool"' in line[:256]:
                continue
            if not any(key in line for key in _RELEVANT):
                continue
            row = json.loads(line)
            payload = row["payload"]
            if pending_end and row["id"] == pending_end["id"]:
                pending_end = None  # the journal already owns this id
            kind = payload.get("custom_type")
            if kind in ("attention_started", "completion_attention"):
                desktop = marked = answered = False
            if row["type"] != "message":
                continue
            if payload.get("role") == "user":
                desktop = (payload.get("provider_payload") or {}).get(
                    INPUT_SURFACE_KEY
                ) == "desktop"
                if not desktop:
                    marked = False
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
                elif (mid := row["id"]) in wanted:
                    found.discard(mid)
                    if answered and _witnessed(payload, wanted[mid]):
                        found.add(mid)
        # The owner emits message_end before persisting the tool-loop batch.
        # Only a *live* end may stand in for that still-unwritten row.
        if answered and pending_end and (mid := pending_end["id"]) in wanted:
            if _witnessed(pending_end, wanted[mid]):
                found.add(mid)
    return found


_RELEVANT = (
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
        widgets = candidate["inline_ui"]["messages"][mid]["widgets"]
        if widgets != projection["inline_ui"]["widgets"]:
            continue
        body: dict[str, Any] = dict(row["payload"] if key == "entries" else row)
        replace_text_content(body, projection["text"])
        patched[index] = {**row, "payload": body} if key == "entries" else body
        result = candidate
    if result.get("inline_ui") is data.get("inline_ui"):
        return data
    result[key] = patched[0] if key == "message" else patched
    return result if wire_size(result) <= budget else data
