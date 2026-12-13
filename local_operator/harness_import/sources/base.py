"""Source-adapter protocol and shared timestamp/JSON helpers.

Adapters are READ-ONLY generators. ``list_sessions`` parses only enough of a
body to identify and rank it; ``read_session`` streams the body once. Neither
may write into the foreign root, and neither imports an HTTP/provider client.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from local_operator.harness_import.types import (
    ImportWarning,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)

_CURSOR_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]+={0,2}")
_MAX_CURSOR_LEN = 512


def parse_ts(value: object, *, fallback: float = 0.0) -> float:
    """ISO 8601 or epoch seconds/millis → Unix seconds; never import time."""
    if isinstance(value, bool) or value is None:
        return fallback
    if isinstance(value, (int, float)):
        number = float(value)
        if number <= 0:
            return fallback
        return number / 1000.0 if number > 10_000_000_000 else number
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return fallback
        try:
            return parse_ts(float(text), fallback=fallback)
        except ValueError:
            pass
        try:
            parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return fallback
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    return fallback


def json_object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def json_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def json_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


class SourceAdapter(Protocol):
    source: str

    def probe(self) -> SourceInfo:
        """Check store presence only; counts and availability require detect()."""
        ...

    def detect(self) -> SourceInfo: ...

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]: ...

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]: ...

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]: ...


@dataclass(slots=True)
class ArchiveScan:
    info: SourceInfo
    sessions: list[SourceSession]
    warnings: list[ImportWarning]


@runtime_checkable
class SnapshotSourceAdapter(SourceAdapter, Protocol):
    """A shared archive is a set of conversation snapshots, not appendable logs."""

    def scan(self, *, snapshot_ids: Set[str] | None) -> ArchiveScan:
        """Read archives once; prepare selected snapshots (``None`` means all).

        Preparation need not keep bodies: an adapter may retain verified byte
        ranges and fetch one record on demand. Discovery still lists all metadata.
        """
        ...

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        """Validate the selected snapshot and hash the conversation, not its container."""
        ...


class UnsupportedBody(RuntimeError):
    """The body format exists but this Python/runtime cannot decode it."""


class InvalidCursorError(ValueError):
    """Raised when a pagination cursor token is malformed or unsupported."""


def cursor_tie_breaker(candidate_id: str) -> str:
    """Fixed-width deterministic tie-breaker (64 hex chars) for cursor sorting and encoding.

    Guarantees every encoded cursor stays well below the 512-char wire cap
    regardless of source ID or nested relative path length, and avoids leaking
    raw relative filesystem paths inside opaque cursor tokens.
    """
    return hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()


def encode_cursor(rank_key_ns: int, candidate_id: str) -> str:
    """Encode an opaque newest-first pagination cursor."""
    payload = json.dumps(
        {"v": 1, "k": int(rank_key_ns), "id": str(candidate_id)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


def decode_cursor(token: str) -> tuple[int, str]:
    """Strictly validate and decode a pagination cursor into ``(rank_key_ns, candidate_id)``."""
    if not isinstance(token, str) or not (1 <= len(token) <= _MAX_CURSOR_LEN):
        raise InvalidCursorError("invalid pagination cursor")
    if not _CURSOR_TOKEN_RE.fullmatch(token):
        raise InvalidCursorError("invalid pagination cursor")
    stripped = token.rstrip("=")
    if not stripped or len(stripped) % 4 == 1:
        raise InvalidCursorError("invalid pagination cursor")
    padded = stripped + "=" * (-len(stripped) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidCursorError("invalid pagination cursor") from exc
    if not isinstance(data, dict) or set(data.keys()) != {"v", "k", "id"}:
        raise InvalidCursorError("invalid pagination cursor")
    version = data.get("v")
    rank_key = data.get("k")
    candidate_id = data.get("id")
    if (
        type(version) is not int
        or version != 1
        or type(rank_key) is not int
        or not isinstance(candidate_id, str)
        or not candidate_id
    ):
        raise InvalidCursorError("invalid pagination cursor")
    return rank_key, candidate_id


def browse_label(title: str | None, source_id: str) -> str:
    """Match desktop UI ``sessionLabel``: replace Co/Cc with spaces, collapse, else source_id."""
    if not title:
        return source_id
    cleaned = "".join(" " if unicodedata.category(ch) in ("Cc", "Co") else ch for ch in title)
    collapsed = " ".join(cleaned.split())
    return collapsed or source_id


def matches_query(session: SourceSession, needle: str) -> bool:
    """Case-insensitive substring match against the visible browse label only."""
    if not needle:
        return True
    return needle in browse_label(session.title, session.source_id).lower()


def session_rank_key_ns(updated_ts: float) -> int:
    """Convert float Unix seconds to an integer nanosecond rank key."""
    return int(updated_ts * 1_000_000_000)


def paginate_sessions(
    sessions: Sequence[SourceSession],
    *,
    limit: int | None,
    cursor: str | None,
    query: str | None,
    complete: bool = True,
    total_if_unfiltered: int | None = None,
) -> SessionPage:
    """Newest-first cursor pagination with +1 lookahead and label-only filtering."""
    cursor_key: tuple[int, str] | None = None
    if cursor is not None:
        cursor_k, cursor_id = decode_cursor(cursor)
        cursor_key = (-cursor_k, cursor_id)

    needle = (query or "").strip().lower()

    ranked = sorted(
        (
            (session_rank_key_ns(row.updated_ts), cursor_tie_breaker(row.source_id), row)
            for row in sessions
        ),
        key=lambda item: (-item[0], item[1]),
    )

    matched: list[tuple[int, str, SourceSession]] = []
    need = limit + 1 if limit is not None else None
    for rank_key_ns, cid, row in ranked:
        if cursor_key is not None and (-rank_key_ns, cid) <= cursor_key:
            continue
        if needle and not matches_query(row, needle):
            continue
        matched.append((rank_key_ns, cid, row))
        if need is not None and len(matched) >= need:
            break

    has_more = False
    next_cursor: str | None = None
    if limit is not None and len(matched) > limit:
        has_more = True
        page_items = matched[:limit]
        last_k, last_id, _ = page_items[-1]
        next_cursor = encode_cursor(last_k, last_id)
    else:
        page_items = matched

    page_sessions = [row for _, _, row in page_items]
    total_count: int | None = None
    if not needle:
        if total_if_unfiltered is not None:
            total_count = total_if_unfiltered
        elif cursor is None and not has_more:
            total_count = len(page_sessions)

    return SessionPage(
        sessions=page_sessions,
        complete=complete,
        has_more=has_more,
        next_cursor=next_cursor,
        total_count=total_count,
    )
