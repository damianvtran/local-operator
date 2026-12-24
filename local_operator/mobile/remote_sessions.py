"""Owner-bound mobile access to mesh sessions.

The phone supplies only a session id. Ownership and transport facts are resolved
inside the authenticated relay; no peer address or owner control key crosses
HTTP. Reading a stopped conversation must never engage its runtime.
"""

from __future__ import annotations

import asyncio
import base64
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.mobile.types import SessionProjection
    from local_operator.notification_claims import TeamRestoreSource
    from local_operator.resume import SessionRow
    from local_operator.session.remote_open import PeerSessionAmbiguous


@dataclass
class RemoteSessionError(Exception):
    """A mesh failure, distinct from expired phone authentication."""

    code: str
    status: int = 503
    ambiguity: PeerSessionAmbiguous | None = None

    def payload(self) -> dict[str, Any]:
        body = {"error": self.code, "code": self.code, "remote": True}
        if self.ambiguity is not None:
            return body | {
                "message": str(self.ambiguity),
                "candidates": self.ambiguity.candidate_payload(),
            }
        return body


def public_error(error: Exception, *, command: bool = False) -> RemoteSessionError:
    """Keep mesh/transport failures outside the phone's HTTP-401 namespace."""
    if isinstance(error, RemoteSessionError):
        return error
    from local_operator.network.projection import ProjectionRefusal, RemoteStreamRefusal
    from local_operator.network.types import MeshRefusal
    from local_operator.session.remote_open import PeerSessionAmbiguous

    if isinstance(error, PeerSessionAmbiguous):
        # Only authenticated catalogue collisions disclose candidate labels.
        # A string code sent by a peer is not proof of two holders.
        return RemoteSessionError(error.code, 409, ambiguity=error)
    if isinstance(error, (MeshRefusal, ProjectionRefusal, RemoteStreamRefusal)):
        code = getattr(error, "code", "")
        if code in ("unsupported", "unknown_op"):
            return RemoteSessionError("remote_unsupported", 409)
        if code in (
            "peer_unreachable",
            "relay_unavailable",
            "session_unresolved",
            "session_unreachable",
            "session.relay_unavailable",
        ):
            return RemoteSessionError("remote_unreachable")
        return RemoteSessionError("remote_forbidden", 403)
    # A lost acknowledgement is not evidence of non-admission. Retain the
    # caller's UUID and let only a deliberate retry reach owner deduplication.
    return RemoteSessionError(
        "remote_command_ambiguous" if command else "remote_unreachable",
        409 if command else 503,
    )


def resolve_owner(root: Path, session_id: str) -> SessionRow | None:
    """Resolve once, retaining the session/owner binding for the operation.

    A partial mesh read is not evidence of local ownership. A known collision
    propagates as a typed refusal before a caller can acquire a viewer or
    fall back to a local runtime.
    """
    from local_operator.session.remote_open import remote_row_and_silence

    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        raise RemoteSessionError("remote_session_missing", 404)
    row, silent = remote_row_and_silence(session_id, root)
    if row is None and silent:
        raise RemoteSessionError("remote_owner_unresolved")
    if row is not None and not row.reachable:
        raise RemoteSessionError("remote_unreachable")
    return row


READ_CAPABILITY = "mobile-session-read-v1"
#: An explicit purpose on the existing, view-authorized history carrier. No
#: handshake change: a render-only owner cannot satisfy this request by echo.
JOURNAL_HISTORY = "journal_history"
#: Turn-supplement bytes on the same carrier (``wire.MOBILE_SESSION_SUPPLEMENTS_V1``).
#: Spelled as a literal like ``READ_CAPABILITY`` so this module stays import-light;
#: ``test_credentials_lifecycle_recipient`` pins both against ``wire``'s tuple.
SUPPLEMENTS_CAPABILITY = "mobile-session-supplements-v1"

#: A supplement read's address shapes. A job is ``persistence.new_job_id``'s 12 hex;
#: a digest is the attachment store's 32 hex. Both are lookup KEYS checked on both
#: peers before any lookup — never a path, never a URL.
_SUPPLEMENT_REF = {
    "file": re.compile(r"[a-f0-9]{12}"),
    "document": re.compile(r"[a-f0-9]{32}"),
    "sound": re.compile(r"[a-f0-9]{32}"),
}

#: Owner refusal tokens (``session/media.py``) -> mesh refusal codes. The codes are
#: mapped to phone statuses in :func:`_read_detail`; keep the two tables exhaustive.
_SUPPLEMENT_REFUSALS = {
    "missing": ("media_missing", "supplement unavailable"),
    "no-cwd": ("supplement_needs_running", "file previews need the session running"),
    "too-large": ("too_large", "supplement exceeds the preview limit"),
}


def validate_read(frame: dict[str, Any]) -> None:
    """Validate additive fields on BOTH sides of the authenticated carrier."""
    from local_operator.network.types import MeshRefusal

    purpose = frame.get("mobile_session_read")
    if purpose not in ("history", JOURNAL_HISTORY, "projection", "media", "supplement"):
        raise MeshRefusal("protocol_error", "invalid mobile_session_read")
    allowed = {"op", "req", "peer", "locality", "session_id", "mobile_session_read", "limit"}
    if purpose == "media":
        allowed.update({"entry_id", "index", "kind", "offset", "length", "expected_media_id"})
    elif purpose == "supplement":
        allowed.update({"kind", "ref", "index", "offset", "length", "expected_media_id"})
    elif purpose == "history":
        allowed.update({"before_id", "after_id"})
    elif purpose == JOURNAL_HISTORY:
        allowed.add("before_id")
        if frame.get("before_id") == "":
            raise MeshRefusal("protocol_error", "invalid journal cursor")
    if set(frame) - allowed:
        raise MeshRefusal("protocol_error", "mixed mobile read fields")
    if purpose == "media":
        if not isinstance(frame.get("entry_id"), str) or not frame["entry_id"]:
            raise MeshRefusal("protocol_error", "invalid media entry")
        if frame.get("kind") not in ("image", "video", "file"):
            raise MeshRefusal("protocol_error", "invalid media kind")
    if purpose == "supplement":
        kind = frame.get("kind")
        if kind not in _SUPPLEMENT_REF:
            raise MeshRefusal("protocol_error", "invalid supplement kind")
        ref = frame.get("ref")
        if not isinstance(ref, str) or _SUPPLEMENT_REF[kind].fullmatch(ref) is None:
            raise MeshRefusal("protocol_error", "invalid supplement reference")
    if purpose in ("media", "supplement"):
        from local_operator.network.sync import SYNC_CHUNK_BYTES

        for key in ("index", "offset", "length"):
            if type(frame.get(key)) is not int or frame[key] < 0:
                raise MeshRefusal("protocol_error", "invalid media coordinate")
        if not 0 < frame["length"] <= SYNC_CHUNK_BYTES:
            raise MeshRefusal("protocol_error", "invalid media length")
        if purpose == "supplement" and frame["kind"] != "file" and frame["index"] != 0:
            # Digest families have exactly one blob per address; a non-zero index
            # would be a second spelling of the same read.
            raise MeshRefusal("protocol_error", "invalid supplement index")
        expected = frame.get("expected_media_id")
        if expected is not None and (
            not isinstance(expected, str) or re.fullmatch(r"[a-f0-9]{64}", expected) is None
        ):
            raise MeshRefusal("protocol_error", "invalid media identity")
    for key in ("before_id", "after_id"):
        value = frame.get(key)
        if value is not None and (not isinstance(value, str)):
            raise MeshRefusal("protocol_error", "invalid history cursor")
    if frame.get("before_id") and frame.get("after_id"):
        raise MeshRefusal("protocol_error", "exclusive history cursors")


def _owner_cwd(root: Path, session_id: str) -> str:
    """The cwd of THIS device's live runtime for ``session_id``, else ``""``.

    The owner's own discovery record — the source the relay's catalogue already
    reads (``RelayServer`` rows) — and never anything the viewer sent. ``reap=False``
    keeps a read from moving a dead record aside (reaping is the daemon's job), and a
    ``stale`` record is no runtime: an empty cwd makes a cwd-relative featured file
    ``supplement_needs_running``, exactly the local route's 409.
    """
    from local_operator.session.runtime import registry

    try:
        records = registry.scan(root, reap=False)
    except OSError:
        return ""
    for record, state in records:
        if state != "stale" and getattr(record, "session_id", None) == session_id:
            return str(getattr(record, "cwd", "") or "")
    return ""


def _serve_chunk(
    frame: dict[str, Any], session_id: str, source: Any, address: dict[str, Any]
) -> dict[str, Any]:
    """One validated byte window of ``source`` as the carrier's reply.

    Shared by the ``media`` and ``supplement`` purposes so both apply the same
    identity, short-read and reply-budget checks; ``address`` is the purpose's
    own echo (``entry_id`` or ``ref``) the viewer re-checks.
    """
    from local_operator.network.relay import (
        SESSION_HISTORY_REPLY_BUDGET_BYTES,
        session_history_reply_bytes,
    )
    from local_operator.network.types import MeshRefusal

    if frame.get("expected_media_id") not in (None, source.media_id):
        raise MeshRefusal("media_changed", "retained media changed")
    offset = frame["offset"]
    if offset > source.total:
        raise MeshRefusal("protocol_error", "media offset past end")
    try:
        data = source.read(offset, frame["length"])
    except OSError as exc:
        raise MeshRefusal("media_changed", "retained media changed") from exc
    if len(data) != min(frame["length"], source.total - offset):
        raise MeshRefusal("media_changed", "retained media changed")
    result = {
        "mobile_session_read": 1,
        "session_id": session_id,
        **address,
        "index": frame["index"],
        "kind": frame["kind"],
        "media_id": source.media_id,
        "mime": source.mime,
        "total": source.total,
        "offset": offset,
        "data_b64": base64.b64encode(data).decode("ascii"),
    }
    # Raw chunks reuse SYNC_CHUNK_BYTES, whose base64 envelope already fits
    # the mesh. Check the actual ack too: oversized metadata cannot tear
    # down a shared authenticated link.
    if session_history_reply_bytes(frame.get("req"), result) > SESSION_HISTORY_REPLY_BUDGET_BYTES:
        raise MeshRefusal("page_too_large", "media reply exceeds mesh budget")
    return result


def _supplement_source(root: Path, session_id: str, frame: dict[str, Any]) -> Any:
    """Resolve a supplement read ON THE OWNER, per chunk, by the local routes' policy.

    Re-resolved on every frame (no turn-time snapshot, no cached handle): a grant
    revoked, a row rewritten or a file changed between two chunks is judged afresh
    at the next one. Featured files run ``resolve_supplement_file`` — the owner's
    own phone route's policy, by the operator's 2026-11-15 decision — with the
    owner's OWN live cwd (:func:`_owner_cwd`), never anything the viewer sent.
    """
    from local_operator.network.types import MeshRefusal
    from local_operator.session.media import (
        resolve_supplement_file,
        supplement_digest_media,
    )

    if frame["kind"] == "file":
        source = resolve_supplement_file(
            root / "sessions" / session_id,
            frame["ref"],
            frame["index"],
            cwd=_owner_cwd(root, session_id),
        )
    else:
        source = supplement_digest_media(root, session_id, frame["ref"], frame["kind"])
    if isinstance(source, str):
        code, reason = _SUPPLEMENT_REFUSALS.get(source, _SUPPLEMENT_REFUSALS["missing"])
        raise MeshRefusal(code, reason)
    return source


def owner_read(root: Path, session_id: str, frame: dict[str, Any]) -> dict[str, Any]:
    """Serve mobile schema without waking a runtime or reading a client path."""
    from local_operator.mobile.daemon import (
        _durable_projection,
        _history_page,
        _history_response,
        _projection_frame,
    )
    from local_operator.network.relay import (
        SESSION_HISTORY_REPLY_BUDGET_BYTES,
        fit_session_history_reply,
        session_history_reply_bytes,
        validate_history_limit,
    )
    from local_operator.network.types import MeshRefusal

    validate_read(frame)
    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        raise MeshRefusal("unknown_session", "unknown user session")
    from local_operator.resume import is_user_session
    from local_operator.session.compression import has_transcript

    directory = root / "sessions" / session_id
    if not directory.is_dir() or not is_user_session(directory):
        raise MeshRefusal("unknown_session", "unknown user session")
    journal = frame["mobile_session_read"] == JOURNAL_HISTORY
    if not journal and not has_transcript(directory):
        # An actual owner-created user directory can be empty before its first
        # turn. Reading it is an empty OWNER frame, never a local materialize or
        # an engage. Corrupt existing transcripts do not take this branch.
        if frame["mobile_session_read"] == "projection":
            from local_operator.mobile.types import SessionProjection

            return {
                "mobile_session_read": 1,
                "session_id": session_id,
                "projection": _projection_frame(SessionProjection(session_id=session_id, pid=0)),
            }
        if frame["mobile_session_read"] == "history":
            return {
                "mobile_session_read": 1,
                "session_id": session_id,
                "entries": [],
                "has_more": False,
            }
        raise MeshRefusal("media_missing", "retained media unavailable")
    if frame["mobile_session_read"] == "media":
        from local_operator.session.media import session_media

        source = session_media(root, session_id, frame["entry_id"], frame["index"], frame["kind"])
        if source is None:
            raise MeshRefusal("media_missing", "retained media unavailable")
        return _serve_chunk(frame, session_id, source, {"entry_id": frame["entry_id"]})
    if frame["mobile_session_read"] == "supplement":
        return _serve_chunk(
            frame, session_id, _supplement_source(root, session_id, frame), {"ref": frame["ref"]}
        )
    if frame["mobile_session_read"] == "projection":
        projection = _durable_projection(session_id, root=root)
        if projection is None:
            raise MeshRefusal("unavailable", "mobile projection unavailable")
        result = {
            "mobile_session_read": 1,
            "session_id": session_id,
            "projection": _projection_frame(projection),
        }
        if (
            session_history_reply_bytes(frame.get("req"), result)
            > SESSION_HISTORY_REPLY_BUDGET_BYTES
        ):
            raise MeshRefusal("page_too_large", "projection exceeds mesh budget")
        return result
    page, more = _history_page(
        session_id,
        frame.get("before_id"),
        validate_history_limit(frame.get("limit")),
        after=frame.get("after_id"),
        root=root,
        journal=journal,
    )
    result = {
        "mobile_session_read": 1,
        "session_id": session_id,
        **_history_response(page, more, journal=journal),
    }
    if getattr(page, "reset", ""):
        result.update(reset=True, code="remote_cursor_missing")
    # The existing authenticated reply budget bounds transport. Its fitter
    # preserves the cursor-bearing chronological tail, exactly as journal pages.
    # Forward reads keep the OLDEST part of the requested newer window. The
    # desktop fitter keeps a tail; reversing around it preserves forward reach.
    if frame.get("after_id"):
        result["entries"].reverse()
        result = fit_session_history_reply(
            frame.get("req"), result, entry_bounder=_bound_history_entry
        )
        result["entries"].reverse()
        return result
    cuts = getattr(page, "cuts", ()) if result.get("journal_v1") and result["entries"] else None
    try:
        return fit_session_history_reply(
            frame.get("req"), result, entry_bounder=_bound_history_entry, backed_cuts=cuts
        )
    except MeshRefusal as error:
        if cuts is None or error.code != "page_too_large":
            raise
        # Nothing fully representable fits, not EOF and not legacy truncation.
        return {
            "mobile_session_read": 1,
            "session_id": session_id,
            "entries": [],
            "has_more": False,
            "unavailable": "journal_group_too_large",
        }


def _bound_history_entry(entry: dict[str, Any], cap_bytes: int) -> dict[str, Any]:
    from local_operator.mobile.projection import cap_projection_frame
    from local_operator.mobile.types import SessionProjection, TranscriptEntry

    # Reuse the existing mobile degradation tiers, including text_complete=false
    # for a transported prefix. A one-row projection cannot reorder/drop sibling
    # rows, and the history fitter preserves this row's cursor identity.
    frame, _degraded = cap_projection_frame(
        SessionProjection(session_id="", pid=0, transcript=[TranscriptEntry(**entry)]),
        cap_bytes=cap_bytes,
    )
    return frame["transcript"][0]


def mesh_read(
    root: Path,
    row: SessionRow,
    purpose: str,
    *,
    receipt_source: TeamRestoreSource | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Call our local authenticated courier; retain typed refusals for HTTP."""
    from local_operator.network import relay, store
    from local_operator.notification_claims import TEAM_NOT_ATTACHED_SOURCE_FIELD

    if receipt_source is not None:
        # RX-local metadata is stripped by the courier, never a peer frame.
        # Old couriers reject the additional field before resolving any peer.
        fields[TEAM_NOT_ATTACHED_SOURCE_FIELD] = vars(receipt_source)
    record = store.find_own_relay(root)
    if record is None:
        raise RemoteSessionError("remote_unreachable")
    reply = relay.control_request(
        record,
        "peer_session_history",
        timeout=relay.session_history_client_bound_s(),
        peer=row.owner_device,
        session_id=row.id,
        mobile_session_read=purpose,
        **fields,
    )
    return _read_detail(reply, session_id=row.id, journal=purpose == JOURNAL_HISTORY)


async def async_mesh_read(
    root: Path, row: SessionRow, purpose: str, **fields: Any
) -> dict[str, Any]:
    from local_operator.network import relay, store

    record = await asyncio.to_thread(store.find_own_relay, root)
    if record is None:
        raise RemoteSessionError("remote_unreachable")
    reply = await relay.async_control_request(
        record,
        "peer_session_history",
        timeout=relay.session_history_client_bound_s(),
        peer=row.owner_device,
        session_id=row.id,
        mobile_session_read=purpose,
        **fields,
    )
    return _read_detail(reply, session_id=row.id, journal=purpose == JOURNAL_HISTORY)


def _visible_mobile_rows(rows: list[Any]) -> list[Any]:
    from local_operator.mobile.projection import visible_projected_rows

    return visible_projected_rows(rows)


class _UnprovenSeedCursor(Exception):
    """Legacy backward history cannot distinguish a missing cursor from EOF."""


async def visible_mesh_history(
    root: Path,
    row: SessionRow,
    *,
    journal: bool,
    before_id: str | None,
    after_id: str | None,
    limit: int,
    receipt_source: TeamRestoreSource | None = None,
    require_raw_rows: bool = False,
) -> dict[str, Any]:
    """Adapt an authenticated OWNER page before body hashing or HTTP caching."""
    from local_operator.mobile.projection import (
        projected_invocation_edge,
        visible_projected_rows,
    )
    from local_operator.network.projection import HiddenHistoryWalk

    async def read(before: str | None, after: str | None, count: int) -> dict[str, Any]:
        # Every hop, including lookbehind, repeats the owner's VIEW check and
        # the receipt's exact issuer link check.
        return await asyncio.to_thread(
            mesh_read,
            root,
            row,
            JOURNAL_HISTORY if journal else "history",
            before_id=before,
            limit=count,
            receipt_source=receipt_source,
            **({} if journal else {"after_id": after}),
        )

    forward = bool(after_id)
    walk = HiddenHistoryWalk(after_id if forward else before_id)
    pending = False
    while True:
        page = await read(before_id, after_id, limit)
        entries = page.get("entries")
        if not isinstance(entries, list) or page.get("reset") or page.get("unavailable"):
            return page
        visible = visible_projected_rows(entries, pending=pending)
        if visible or not page.get("has_more"):
            if require_raw_rows and not entries:
                raise _UnprovenSeedCursor
            break
        if forward and projected_invocation_edge(entries) == "open":
            pending = True
        cursor = walk.advance(entries, forward=forward)
        if cursor is None:
            raise RemoteSessionError("remote_unreachable")
        if forward:
            after_id = cursor
        else:
            before_id = cursor

    # A backward cut can put the hidden opener just outside this page. Only
    # an unstamped first candidate needs overlap. Inspect the raw predecessor
    # without returning it or changing page cuts; cross neutral rows under the
    # same deadline and cursor-cycle guard as hidden-only pages.
    if not forward and page.get("has_more") and projected_invocation_edge(entries) == "stamp":
        previous = entries
        count = 1
        while True:
            cursor = walk.advance(previous)
            if cursor is None:
                raise RemoteSessionError("remote_unreachable")
            overlap = await read(cursor, None, count)
            previous = overlap.get("entries")
            if not isinstance(previous, list) or overlap.get("reset") or overlap.get("unavailable"):
                return overlap
            edge = projected_invocation_edge(reversed(previous))
            if edge == "open":
                visible = visible_projected_rows(entries, pending=True)
            if edge or not overlap.get("has_more"):
                break
            # A run of neutral rows should not cost one round trip per row.
            count = limit
    return {**page, "entries": visible}


def _seed_cursor(row: Any) -> str | None:
    # Same eligibility as mobile web's history-cursor.ts. A live-only control
    # row must still paint, but it cannot replace a removed journal cursor.
    if not isinstance(row, dict) or row.get("kind") == "reasoning":
        return None
    cursor = row.get("id")
    if (
        not isinstance(cursor, str)
        or not cursor
        or cursor.startswith(
            ("rz-", "tc-", "nt-", "rt-", "err-", "rej-", "cx-", "peer-", "nonpeer-", "prompt:")
        )
    ):
        return None
    return cursor


@dataclass(frozen=True)
class _SeedAnchor:
    before: str
    limit: int
    pinned: bool
    # Ordered journal IDs, including the pin, prove the same raw window across
    # a durable read and a live welcome. Runtime status/version is not that proof.
    cursors: tuple[str | None, ...]


def _legacy_seed_anchor(
    rows: list[Any], visible: list[Any], *, head_pinned: Any
) -> _SeedAnchor | None:
    from local_operator.mobile.types import PROJECTION_TRANSCRIPT_LIMIT

    pinned = bool(head_pinned and rows and visible[:1] == rows[:1])
    skip = int(pinned)
    limit = min(len(rows) - len(visible), PROJECTION_TRANSCRIPT_LIMIT - len(visible))
    if limit <= 0 or any(map(_seed_cursor, visible[skip:])):
        return None
    cursors = tuple(map(_seed_cursor, rows))
    before = next(filter(None, cursors[skip:]), None)
    if before is None:
        return None
    return _SeedAnchor(before, limit, pinned, cursors)


async def _seed_history(
    root: Path, row: SessionRow, before: str, limit: int
) -> dict[str, Any] | None:
    from local_operator.network.relay import session_history_client_bound_s

    # The normal backward read can anchor on a *raw* row even if its fold no
    # longer renders that row. journal=1 verifies a *rendered* anchor instead.
    # This is the generic SSE route's VIEW read, not receipt-based admission.
    try:
        async with asyncio.timeout(session_history_client_bound_s()):
            return await visible_mesh_history(
                root,
                row,
                journal=False,
                before_id=before,
                after_id=None,
                limit=limit,
                require_raw_rows=True,
            )
    except _UnprovenSeedCursor:
        return None


def _splice_seed_history(
    frame: dict[str, Any], page: dict[str, Any] | None, *, pinned: bool, limit: int
) -> dict[str, Any]:
    from local_operator.mobile.projection import (
        PROJECTION_FRAME_SOFT_CAP_BYTES,
        _frame_bytes,
        _subtree_bytes,
    )

    if page is None or page.get("reset") or page.get("unavailable"):
        # No proof of exhaustion. Preserve the real rows and owner's cap facts.
        return frame
    entries, more = page.get("entries"), page.get("has_more")
    if not isinstance(entries, list) or type(more) is not bool:
        return frame

    rows = frame["transcript"]
    head, tail = (rows[:1], rows[1:]) if pinned else ([], rows)
    opener = _seed_cursor(head[0]) if head else None
    existing = set(filter(None, map(_seed_cursor, rows)))
    # The history reply has its own larger budget. Keep only a contiguous suffix
    # that fits the projection's budget; these rows now participate in SSE hashes.
    out = {**frame, "transcript_has_older": False, "transcript_head_pinned": False}
    room = PROJECTION_FRAME_SOFT_CAP_BYTES - _frame_bytes(out)
    if room < 0:
        return frame
    filled: list[dict[str, Any]] = []
    opener_slot: int | None = None
    trimmed = False
    for entry in reversed(entries):
        entry_id = _seed_cursor(entry)
        if entry_id is None:
            continue
        if entry_id == opener:
            opener_slot = len(filled)
        if entry_id in existing:
            continue
        if len(filled) == limit:
            trimmed = True
            break
        size = _subtree_bytes(entry) + 2  # list delimiter
        if size > room and not filled and room > 2:
            entry = _bound_history_entry(entry, room - 2)
            size = _subtree_bytes(entry) + 2
        if size > room:
            trimmed = True
            break
        existing.add(entry_id)
        filled.append(entry)
        room -= size

    more = more or trimmed
    # If the page reached the opener, put its existing paint at its actual
    # chronological slot. Otherwise the pin stays detached while a gap remains.
    if opener_slot is not None:
        filled[opener_slot:opener_slot] = head
        head = []
    out.update(
        transcript=[*head, *reversed(filled), *tail],
        transcript_has_older=more,
        transcript_head_pinned=bool(head and more),
    )
    return out


def _read_detail(
    reply: dict[str, Any] | None, *, session_id: str, journal: bool = False
) -> dict[str, Any]:
    if reply is None:
        raise RemoteSessionError("remote_unreachable")
    if reply.get("op") == "error":
        code = str(reply.get("code", ""))
        if code in ("unsupported", "unknown_op") or (
            journal
            and code == "protocol_error"
            and reply.get("message") == "invalid mobile_session_read"
        ):
            # Older couriers/owners recognize the carrier but not this purpose.
            # Don't relabel other protocol failures or view denials as unsupported.
            raise RemoteSessionError("remote_unsupported", 409)
        if code == "unknown_session":
            raise RemoteSessionError("remote_session_missing", 404)
        if code == "media_missing":
            raise RemoteSessionError("remote_media_missing", 404)
        if code == "media_changed":
            raise RemoteSessionError("remote_media_changed", 409)
        # Supplement refusals the phone acts on (docs/mobile.md): "Open on <owner>"
        # when a cwd-relative file needs the owner's runtime, and the local
        # route's own 413.
        if code == "supplement_needs_running":
            raise RemoteSessionError("remote_supplement_needs_running", 409)
        if code == "too_large":
            raise RemoteSessionError("remote_too_large", 413)
        if code in ("peer_unreachable", "timeout", "unavailable", "page_too_large"):
            raise RemoteSessionError("remote_unreachable")
        # Authorization deliberately conceals its finer reason at the mesh
        # boundary. A refusal is not a phone password expiration.
        raise RemoteSessionError("remote_forbidden", 403)
    detail = reply.get("detail")
    if (
        not isinstance(detail, dict)
        or type(detail.get("mobile_session_read")) is not int
        or detail["mobile_session_read"] != 1
    ):
        raise RemoteSessionError("remote_unsupported", 409)
    if reply.get("op") != "ack" or detail.get("session_id") != session_id:
        raise RemoteSessionError("remote_owner_unresolved")
    projection = detail.get("projection")
    if isinstance(projection, dict) and projection.get("session_id") != session_id:
        raise RemoteSessionError("remote_owner_unresolved")
    if journal:
        proof = detail.get("journal_v1")
        entries, more = detail.get("entries"), detail.get("has_more")
        reset, unavailable = detail.get("reset"), detail.get("unavailable")
        # Keep typed failures but never pass on legacy render rows, even from
        # an owner which already supports other mobile history reads.
        verified = (
            proof is True
            and reset is None
            and unavailable is None
            and isinstance(entries, list)
            and type(more) is bool
            and (bool(entries) or not more)
        )
        typed_failure = (
            proof is None
            and entries == []
            and more is False
            and (
                (reset is True and detail.get("code") == "remote_cursor_missing")
                or (reset is None and isinstance(unavailable, str) and bool(unavailable))
            )
        )
        if not (verified or typed_failure):
            raise RemoteSessionError("remote_unsupported", 409)
    return detail


@dataclass
class _PendingSeed:
    anchor: _SeedAnchor
    frame: dict[str, Any]


def _owned_elsewhere(frame: dict[str, Any]) -> dict[str, Any]:
    """The owner's frame with THIS relay's answer about signed ask answers.

    The owner's own ``ask_proof`` describes a phone paired with the owner and dialling
    it directly. This relay does not answer another device's asks at all
    (``admit_remote_command`` takes ``prompt``/``steer``) and no proof crosses the
    mesh, so passing the owner's "yes" on would be false.
    """
    if not frame.get("asks"):
        return frame
    from local_operator.asks import answer_proof

    return {**frame, "ask_proof": answer_proof.blocked(answer_proof.SESSION_ON_OTHER_DEVICE)}


class RemoteView:
    """One upstream mobile projection stream, shared by HTTP viewers only."""

    def __init__(self, root: Path, row: SessionRow) -> None:
        self.root = root
        self.row = row
        self.queues: set[asyncio.Queue[dict[str, Any]]] = set()
        self.client: Any = None
        self.frame: dict[str, Any] | None = None
        self._seed_page: tuple[_SeedAnchor, dict[str, Any] | None] | None = None
        self._seed_task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()
        self.readers = 0

    def publish(self, frame: dict[str, Any]) -> None:
        if not frame.get("remote"):
            self._seed_page = None
            rows = frame.get("transcript")
            if isinstance(rows, list):
                visible = _visible_mobile_rows(rows)
                if visible != rows:
                    # An older owner's serialized seed bypasses the local
                    # serializer. Filter before sharing it with either SSE
                    # adapter so hidden rows affect neither hashes nor diffs.
                    frame = {**frame, "transcript": visible}
            self.frame = frame
        for queue in self.queues:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(frame)

    def _publish_recovered(
        self, frame: dict[str, Any], anchor: _SeedAnchor, page: dict[str, Any] | None
    ) -> None:
        from local_operator.mobile.types import PROJECTION_TRANSCRIPT_LIMIT

        # Refit the authorized history into THIS envelope: a live repaint may
        # have a different byte budget, opener paint or transient status rows.
        limit = min(anchor.limit, PROJECTION_TRANSCRIPT_LIMIT - len(frame["transcript"]))
        if limit > 0:
            frame = _splice_seed_history(frame, page, pinned=anchor.pinned, limit=limit)
        if frame != self.frame:
            self.publish(frame)
        self._seed_page = (anchor, page)

    async def _publish_seed(self, frame: dict[str, Any], *, keepalive: bool) -> None:
        rows = frame.get("transcript")
        # The opener pin predates the explicit has-older bit; either proves a cut.
        if isinstance(rows, list) and (
            frame.get("transcript_has_older") or frame.get("transcript_head_pinned")
        ):
            visible = _visible_mobile_rows(rows)
            anchor = _legacy_seed_anchor(
                rows, visible, head_pinned=frame.get("transcript_head_pinned")
            )
            if anchor is not None:
                # A pin isn't a tail cursor. Recheck VIEW through projection on
                # each acquire/keepalive, but don't rewalk the same raw window.
                cached = self._seed_page
                page = (
                    cached[1]
                    if keepalive and cached is not None and cached[0] == anchor
                    else await _seed_history(self.root, self.row, anchor.before, anchor.limit)
                )
                self._publish_recovered({**frame, "transcript": visible}, anchor, page)
                return
        self.publish(frame)

    async def connect(self, *, keepalive: bool = False) -> None:
        async with self.lock:
            await self._connect(keepalive=keepalive)

    async def _connect(self, *, keepalive: bool) -> None:
        # Each newly admitted HTTP reader must cross owner authorization before
        # it can receive a cached frame. A shared live connection proves only
        # that an earlier reader was admitted, not that view is still granted.
        # Keep this inside the per-view lock and tentative-reference lifetime:
        # denial/cancellation drops only this acquire, leaving existing readers.
        result = await asyncio.to_thread(mesh_read, self.root, self.row, "projection")
        if self.client is not None and self.client.connected:
            return
        self.close()
        from local_operator.mobile.daemon import _projection_frame
        from local_operator.network.projection import PeerRow, remote_owner_for

        # Negotiate the complete owner-side mobile schema even for a LIVE
        # runtime. Otherwise an old peer could appear to open successfully but
        # fail history/media only after the user scrolls or opens an attachment.
        await self._publish_seed(_owned_elsewhere(result["projection"]), keepalive=keepalive)
        owner = await asyncio.to_thread(
            remote_owner_for,
            self.row.id,
            config_dir=self.root,
            root=self.root,
            row=PeerRow(
                session_id=self.row.id,
                device_id=self.row.owner_device,
                device_name=self.row.owner_device_name,
                reachable=self.row.reachable,
            ),
        )
        record, _pid = await asyncio.to_thread(owner.locate)
        if record is None:
            # locate never engages: keep the durable owner frame already read.
            return

        from local_operator.mobile.projection import is_internal_projected_notice
        from local_operator.network.relay import session_history_client_bound_s
        from local_operator.network.types import MeshRefusal

        pending: _PendingSeed | None = None
        opening = True

        async def recover_live() -> None:
            nonlocal pending
            try:
                # One bounded walk at a time. A newer live paint can supersede
                # it, but cannot pile up tasks or extend the startup budget.
                async with asyncio.timeout(session_history_client_bound_s()):
                    while pending is not None and self.client is client and client.connected:
                        request = pending
                        anchor = request.anchor
                        try:
                            page = await _seed_history(
                                self.root, self.row, anchor.before, anchor.limit
                            )
                        except (RemoteSessionError, MeshRefusal, TimeoutError):
                            if pending is request:
                                raise
                            continue
                        if pending is request and self.client is client and client.connected:
                            pending = None
                            self._publish_recovered(request.frame, anchor, page)
            except (RemoteSessionError, MeshRefusal, TimeoutError) as exc:
                if pending is None or self.client is not client:
                    return
                pending = None
                if opening:
                    raise
                self._seed_task = None
                self.close()
                self.publish(public_error(exc).payload())

        def repaint(projection: SessionProjection) -> None:
            nonlocal pending
            if self.client is not client:
                return
            if projection.session_id != self.row.id:
                self.close()
                self.publish(RemoteSessionError("remote_session_missing", 404).payload())
                return
            # The normal serializer strips warnings. Recognize a starved raw
            # cursor before that boundary, then publish only the live envelope
            # and visible rows plus any proven retained history.
            anchor = None
            if (projection.transcript_has_older or projection.transcript_head_pinned) and any(
                is_internal_projected_notice(row.kind, row.custom_type, row.details)
                for row in projection.transcript
            ):
                raw = [row.to_json() for row in projection.transcript]
                anchor = _legacy_seed_anchor(
                    raw, _visible_mobile_rows(raw), head_pinned=projection.transcript_head_pinned
                )
            projection.pid = record.pid
            frame = _owned_elsewhere(_projection_frame(projection))
            if anchor is None:
                pending = None
                self.publish(frame)
            elif self._seed_page is not None and self._seed_page[0] == anchor:
                pending = None
                self._publish_recovered(frame, anchor, self._seed_page[1])
            elif pending is not None and pending.anchor == anchor:
                pending.frame = frame
            else:
                # A different raw window cannot vouch for the cached EOF or
                # tail. Don't hand it to newly joining readers during the walk.
                self._seed_page = None
                self.frame = None
                pending = _PendingSeed(anchor, frame)
                if self._seed_task is None or self._seed_task.done():
                    self._seed_task = asyncio.create_task(recover_live())

        def disconnected(_reason: str) -> None:
            nonlocal pending
            if self.client is not client:
                return
            pending = None
            self._seed_page = None
            if not opening and self._seed_task is not None:
                self._seed_task.cancel()
            # The loaded frame remains with the phone. This is a typed event,
            # never an empty replacement projection or a login failure.
            self.publish(RemoteSessionError("remote_unreachable").payload())

        client = owner.make_client(repaint, disconnected)
        self.client = client
        try:
            await client.connect(record, self.row.id)
            if self._seed_task is not None:
                await self._seed_task
            if self.client is not client or not client.connected:
                raise RemoteSessionError("remote_unreachable")
            opening = False
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        task, self._seed_task = self._seed_task, None
        if task is not None:
            task.cancel()
        client, self.client = self.client, None
        if client is not None:
            # Live recovery is scoped to this attachment; a successor must
            # start from a new authenticated durable read, not this memo.
            self._seed_page = None
            client.close()


class RemoteViews:
    """Reference-count upstream readers by retained owner AND session identity.

    No idle cache/lease: the final HTTP/SSE release closes the upstream client.
    Operations still traverse mesh authorization; having a view grants no drive.
    """

    def __init__(self) -> None:
        self.views: dict[tuple[str, str], RemoteView] = {}

    async def acquire(
        self, root: Path, row: SessionRow
    ) -> tuple[RemoteView, asyncio.Queue[dict[str, Any]]]:
        key = (row.owner_device, row.id)
        view = self.views.get(key)
        if view is None:
            view = RemoteView(root, row)
            self.views[key] = view
        # Count in-flight acquires too: cancellation cannot close a viewer
        # another request is still joining. Only this session's lock spans
        # network IO, so an offline peer cannot serialize unrelated opens.
        view.readers += 1
        try:
            await view.connect()
        except BaseException:
            self._drop(view)
            raise
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
        view.queues.add(queue)
        return view, queue

    def _drop(self, view: RemoteView) -> None:
        view.readers -= 1
        if not view.readers:
            key = (view.row.owner_device, view.row.id)
            if self.views.get(key) is view:
                self.views.pop(key)
            view.close()

    def release(self, view: RemoteView, queue: asyncio.Queue[dict[str, Any]]) -> None:
        if queue in view.queues:
            view.queues.remove(queue)
            self._drop(view)


async def admit_command(
    root: Path, row: SessionRow, op: str, body: dict[str, Any]
) -> dict[str, Any]:
    """Use the desktop's owner admission/staging and the PHONE's stable UUID."""
    from local_operator.mobile.types import ContinuationCommand, validate_control_frame
    from local_operator.server.utils.desktop_sessions import prepare_images_for_owner
    from local_operator.session.remote_open import open_remote_viewer

    if op not in ("prompt", "steer") or body.get("files") or body.get("audio"):
        raise RemoteSessionError("remote_unsupported", 409)
    validate_control_frame({**body, "op": op, "session_id": row.id})
    command = ContinuationCommand.from_json(
        {**body, "session_id": row.id, "images": body.get("images", [])}
    )

    async def never_take_over() -> None:
        raise RemoteSessionError("remote_owner_unresolved")

    viewer = await open_remote_viewer(
        row.id,
        config_dir=root,
        row=row,
        takeover=never_take_over,
        slash_consumers=(),
    )
    if viewer is None:
        raise RemoteSessionError("remote_owner_unresolved")
    try:
        images = await asyncio.to_thread(prepare_images_for_owner, root, command.images)
        if len(images) != len(command.images):
            raise ValueError("invalid remote image")
        detail, duplicate = await viewer.admit_prompt(
            command.text,
            command_id=command.command_id,
            images=images,
            steer=op == "steer",
            input_mode=body.get("input_mode"),
            input_path=body.get("input_path"),
        )
        return {"ok": True, "detail": detail, "duplicate": duplicate}
    finally:
        await viewer.dispose()


def media_chunk(
    root: Path,
    row: SessionRow,
    *,
    entry_id: str,
    index: int,
    kind: str,
    offset: int,
    length: int,
    expected_media_id: str | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Validate an owner reply before any bytes reach an HTTP consumer."""
    fields: dict[str, Any] = {
        "entry_id": entry_id,
        "index": index,
        "kind": kind,
        "offset": offset,
        "length": length,
    }
    if expected_media_id is not None:
        fields["expected_media_id"] = expected_media_id
    result = mesh_read(root, row, "media", **fields)
    return _checked_media_result(
        row, result, address_key="entry_id", **_address(fields, "entry_id")
    )


async def async_media_chunk(
    root: Path,
    row: SessionRow,
    *,
    entry_id: str,
    index: int,
    kind: str,
    offset: int,
    length: int,
    expected_media_id: str | None = None,
) -> tuple[dict[str, Any], bytes]:
    fields: dict[str, Any] = {
        "entry_id": entry_id,
        "index": index,
        "kind": kind,
        "offset": offset,
        "length": length,
    }
    if expected_media_id is not None:
        fields["expected_media_id"] = expected_media_id
    result = await async_mesh_read(root, row, "media", **fields)
    return _checked_media_result(
        row, result, address_key="entry_id", **_address(fields, "entry_id")
    )


def _supplement_fields(
    kind: str, ref: str, index: int, offset: int, length: int, expected_media_id: str | None
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "kind": kind,
        "ref": ref,
        "index": index,
        "offset": offset,
        "length": length,
    }
    if expected_media_id is not None:
        fields["expected_media_id"] = expected_media_id
    return fields


def supplement_chunk(
    root: Path,
    row: SessionRow,
    *,
    kind: str,
    ref: str,
    index: int,
    offset: int,
    length: int,
    expected_media_id: str | None = None,
) -> tuple[dict[str, Any], bytes]:
    """One owner-validated window of a supplement blob (``document``/``file``/``sound``).

    The supplement twin of :func:`media_chunk`: same carrier, same reply checks,
    addressed by ``ref`` (a job for ``file``, a digest otherwise) instead of an
    entry id. The relay forwards it only to an owner advertising
    :data:`SUPPLEMENTS_CAPABILITY`.
    """
    fields = _supplement_fields(kind, ref, index, offset, length, expected_media_id)
    result = mesh_read(root, row, "supplement", **fields)
    return _checked_media_result(row, result, address_key="ref", **_address(fields, "ref"))


async def async_supplement_chunk(
    root: Path,
    row: SessionRow,
    *,
    kind: str,
    ref: str,
    index: int,
    offset: int,
    length: int,
    expected_media_id: str | None = None,
) -> tuple[dict[str, Any], bytes]:
    fields = _supplement_fields(kind, ref, index, offset, length, expected_media_id)
    result = await async_mesh_read(root, row, "supplement", **fields)
    return _checked_media_result(row, result, address_key="ref", **_address(fields, "ref"))


def _address(fields: dict[str, Any], key: str) -> dict[str, Any]:
    """``fields`` with the purpose's address renamed to the checker's ``address``."""
    renamed = {name: value for name, value in fields.items() if name != key}
    renamed["address"] = fields[key]
    return renamed


def _checked_media_result(
    row: SessionRow,
    result: dict[str, Any],
    *,
    address_key: str,
    address: str,
    index: int,
    kind: str,
    offset: int,
    length: int,
    expected_media_id: str | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Validate an owner's chunk reply before any byte reaches an HTTP consumer.

    ``address_key`` names the purpose's echoed address (``entry_id`` for retained
    media, ``ref`` for supplements); every other identity check is shared, so the
    two purposes cannot drift in what they accept from a peer.
    """
    import binascii

    identity = result.get("media_id")
    if (
        result.get("session_id") != row.id
        or result.get(address_key) != address
        or type(result.get("index")) is not int
        or result["index"] != index
        or result.get("kind") != kind
        or type(result.get("offset")) is not int
        or result["offset"] != offset
        or type(result.get("total")) is not int
        or result["total"] < offset
        or not isinstance(identity, str)
        or re.fullmatch(r"[a-f0-9]{64}", identity) is None
        or expected_media_id is not None
        and identity != expected_media_id
        or not isinstance(result.get("mime"), str)
        or "\r" in result["mime"]
        or "\n" in result["mime"]
        or not result["mime"].isascii()
    ):
        raise RemoteSessionError("remote_media_changed", 409)
    encoded = result.get("data_b64")
    if not isinstance(encoded, str):
        raise RemoteSessionError("remote_media_changed", 409)
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise RemoteSessionError("remote_media_changed", 409) from exc
    if len(data) != min(length, result["total"] - offset):
        raise RemoteSessionError("remote_media_changed", 409)
    return result, data
