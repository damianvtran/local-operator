"""``/api/sessions/{id}/checkpoints`` — one conversation's checkpoint manifest.

WHAT THIS IS. The relay half of ``GET /v1/desktop/sessions/{session_id}/checkpoints``
(the desktop rail's manifest, design D9): one entry per user turn and one per
completed agent turn, each with its outcome and, on completions, its naming
state. The derivation is ``local_operator/session/transcript_index.py`` — the
same function the desktop route calls — and this module serves it through the
desktop's OWN wire model (``server.models.desktop_sessions.CheckpointManifest``),
so the two surfaces cannot drift: the payload is validated as the very model
the desktop route declares as its ``response_model``, and the dump emits every
declared field.

WHY THE PHONE CANNOT DERIVE THIS FROM ITS TRANSCRIPT. The phone's projection is
a bounded tail WINDOW — older rows only arrive through a history page — so a
rail built from the frames a phone happens to hold would silently mark only the
tail of the conversation, which is worse than no rail. The manifest is derived
from the journal and covers EVERY turn, whether or not any frame ever loaded it.

THE EMPTY ANSWER AND THE FAILED ANSWER ARE DIFFERENT CLAIMS, and ``index.state``
is the manifest's own honest vocabulary — this module adds no flattening of its
own. ``ready`` with no checkpoints is a conversation with nothing written yet;
``building`` means a scan is in flight and the entries served are the previous
scan's (the rail paints them and polls — the desktop renderer's own discipline);
``error`` is a refresh that failed — a journal that fails to read after a
successful stat (the case the mobile suite pins: a ``chmod 000`` file) must
never render as "no checkpoints". The bound is exactly that, and the residual
is known: a journal that cannot be ``stat``'ed at all still maps to
``missing`` → ``ready`` + ``[]`` in the shared derivation (``probe_index``
catches any ``OSError``) — pre-existing, deferred: the fix changes the desktop
rail's and ``find``'s semantics and ships separately (recorded on PR #2068).
``unsupported`` cannot arise here: a conversation this daemon cannot see
locally is refused 404 before the derivation runs.

READ-ONLY, deliberately. Nothing here writes or dials a session, and the naming
warm (``sessions.checkpoints.warm``) is a desktop-plane spend this route
deliberately does not serve.

THREADING. The blocking steps (the probes, the scan) already run on worker
threads inside ``transcript_index``; this module's own work is the call plus a
model round-trip. It must be awaited ON the caller's loop — ``checkpoints_view``
keeps loop-bound in-flight and resident state — so never hand it to
``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.server.models.desktop_sessions import CheckpointManifest
from local_operator.session import transcript_index

_DEFAULT_CHECKPOINTS_VIEW = transcript_index.checkpoints_view
_MANIFEST_CACHE_MAX = 32


@dataclass(frozen=True)
class _EncodedManifestEntry:
    journal_sig: tuple[str, int, int, int, int, int] | None
    cache_sig: tuple[int, int, int, int] | None
    resident_id: int | None
    index_state: str
    raw: bytes
    etag: str


_MANIFEST_CACHE: OrderedDict[tuple[str, str], _EncodedManifestEntry] = OrderedDict()
_MANIFEST_CACHE_LOCK = threading.Lock()


def clear_manifest_cache() -> None:
    """Drop all cached encoded checkpoint manifests (tests / invalidation)."""
    with _MANIFEST_CACHE_LOCK:
        _MANIFEST_CACHE.clear()


def _manifest_stat_sigs(config_dir: Path | str, session_id: str) -> tuple[
    tuple[str, int, int, int, int, int] | None,
    tuple[int, int, int, int] | None,
]:
    """Stat physical journal (including ``st_mode`` for chmod 000) and cache file."""
    from local_operator.session import compression

    root = Path(config_dir)
    session_dir = root / "sessions" / session_id
    journal_sig: tuple[str, int, int, int, int, int] | None = None
    try:
        src_path, _codec = compression.transcript_source(session_dir)
        st = os.stat(src_path)
        journal_sig = (
            str(src_path),
            st.st_ino,
            st.st_size,
            st.st_mtime_ns,
            st.st_ctime_ns,
            st.st_mode,
        )
    except OSError:
        journal_sig = None

    cache_sig: tuple[int, int, int, int] | None = None
    try:
        cst = os.stat(transcript_index.index_path(root, session_id))
        cache_sig = (cst.st_ino, cst.st_size, cst.st_mtime_ns, cst.st_ctime_ns)
    except OSError:
        cache_sig = None

    return journal_sig, cache_sig


def _validate_and_dump(view: dict[str, Any]) -> dict[str, Any]:
    return CheckpointManifest.model_validate(view).model_dump(mode="json")


def _encode_manifest_view(view: dict[str, Any]) -> tuple[bytes, str]:
    """Validate, JSON-dump, and compute the weak ETag off the event loop."""
    dumped = _validate_and_dump(view)
    raw = json.dumps(dumped, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    etag = f'W/"{hashlib.sha256(raw).hexdigest()[:24]}"'
    return raw, etag


async def manifest_encoded(config_dir: Path | str, session_id: str) -> tuple[bytes, str]:
    """Pre-encoded ``(raw_json_bytes, weak_etag)`` for one session's checkpoints.

    Fast path: when a ``ready`` manifest is already cached and the physical
    journal stat (including ``st_mode``), disk index cache stat, and resident
    index state have not moved (with no in-flight build or failure), return the
    cached ``(raw, etag)`` directly without calling ``checkpoints_view`` or
    running Pydantic ``model_validate``/``model_dump``/``json.dumps``/SHA-256.
    On miss (and for ``building``/``error`` responses, which are never cached so
    honesty stays 100% intact), validation and serialization run off-loop in
    ``asyncio.to_thread``.
    """
    cache_key = (str(Path(config_dir)), session_id)
    ti_key = transcript_index._key(config_dir, session_id)
    can_use_cache = transcript_index.checkpoints_view is _DEFAULT_CHECKPOINTS_VIEW

    cached: _EncodedManifestEntry | None = None
    if can_use_cache:
        with _MANIFEST_CACHE_LOCK:
            cached = _MANIFEST_CACHE.get(cache_key)

    before_journal_sig: tuple[str, int, int, int, int, int] | None = None
    before_cache_sig: tuple[int, int, int, int] | None = None
    if cached is not None:
        before_journal_sig, before_cache_sig = await asyncio.to_thread(
            _manifest_stat_sigs, config_dir, session_id
        )
        with transcript_index._PARSED_LOCK:
            resident = transcript_index._RESIDENT.get(ti_key)
        resident_id = id(resident) if resident is not None else None
        in_flight = ti_key in transcript_index._IN_FLIGHT
        has_failure = ti_key in transcript_index._FAILURES
        if (
            not in_flight
            and not has_failure
            and cached.index_state == "ready"
            and cached.journal_sig == before_journal_sig
            and cached.cache_sig == before_cache_sig
            and cached.resident_id == resident_id
        ):
            with _MANIFEST_CACHE_LOCK:
                if _MANIFEST_CACHE.get(cache_key) is cached:
                    _MANIFEST_CACHE.move_to_end(cache_key)
            return cached.raw, cached.etag
    elif can_use_cache:
        before_journal_sig, before_cache_sig = await asyncio.to_thread(
            _manifest_stat_sigs, config_dir, session_id
        )

    view = await transcript_index.checkpoints_view(config_dir, session_id)
    raw, etag = await asyncio.to_thread(_encode_manifest_view, view)

    index_info = view.get("index") if isinstance(view, dict) else None
    index_state = str(index_info.get("state") or "") if isinstance(index_info, dict) else ""
    if can_use_cache and index_state == "ready":
        after_journal_sig, after_cache_sig = await asyncio.to_thread(
            _manifest_stat_sigs, config_dir, session_id
        )
        with transcript_index._PARSED_LOCK:
            resident = transcript_index._RESIDENT.get(ti_key)
        resident_id = id(resident) if resident is not None else None
        in_flight = ti_key in transcript_index._IN_FLIGHT
        has_failure = ti_key in transcript_index._FAILURES
        # Cache only when the journal did not move during the build (cache file
        # may have just been written by checkpoints_view, so store after_cache_sig).
        if not in_flight and not has_failure and after_journal_sig == before_journal_sig:
            entry = _EncodedManifestEntry(
                journal_sig=after_journal_sig,
                cache_sig=after_cache_sig,
                resident_id=resident_id,
                index_state="ready",
                raw=raw,
                etag=etag,
            )
            with _MANIFEST_CACHE_LOCK:
                _MANIFEST_CACHE[cache_key] = entry
                _MANIFEST_CACHE.move_to_end(cache_key)
                while len(_MANIFEST_CACHE) > _MANIFEST_CACHE_MAX:
                    _MANIFEST_CACHE.popitem(last=False)
    elif can_use_cache:
        with _MANIFEST_CACHE_LOCK:
            _MANIFEST_CACHE.pop(cache_key, None)

    return raw, etag


async def manifest_payload(config_dir: Path | str, session_id: str) -> dict[str, Any]:
    """One conversation's manifest, in the desktop's own wire shape (D9).

    Construction is the schedules relay's drift guard, applied to this row set:
    the answer is built as the very model the desktop route serves, so a change
    required to construct it fails loudly. The models ignore extras, though
    (construction alone cannot catch a defaulted addition or a rename — that
    lands as a default), so the quiet path is pinned instead of assumed:
    ``tests/unit/mobile/test_checkpoints_relay.py`` asserts the declared field
    sets, and a shared-wire change reds a test before a phone can read a
    default the desktop never serves.
    """
    view = await transcript_index.checkpoints_view(config_dir, session_id)
    # JSON mode: match the desktop serializer for non-JSON-native fields, off-loop.
    return await asyncio.to_thread(_validate_and_dump, view)
