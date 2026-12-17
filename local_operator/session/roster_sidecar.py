"""The subagent roster sidecar's name, schema version and reader: a stdlib-only leaf.

WHY THIS MODULE EXISTS. The roster sidecar (``subagent-roster.v1.json``) is
WRITTEN by the live owner (``session.session.Session._persist_subagent_roster``)
but READ by several cold, read-only paths: the desktop facade's cold restore
(``attached.AttachedSession._restore_cold_subagents`` / ``_durable_roster``), the
desktop child-trajectory roster read, and delete receipts in ``cleanup``. Those
readers used to import the reader and filename from ``session.session``, and
importing that module executes ``harness.guard_area`` → ``tools.builtin`` and
~90 further modules (the whole live tool stack). Measured on a 32k-row journal
(2026-10-25, CORE-L3C-ENTER-ATTRIBUTION): that one lazy import was the dominant
term of a cache-hit desktop session enter — a read-only open paid for a tool
registry it never constructs.

CONSTRAINTS.
- Stdlib only. ``tests/unit/server/test_desktop_cold_enter_fastpath.py`` pins it:
  ``test_the_roster_leaf_imports_nothing_from_the_package`` (this module loads no
  other ``local_operator`` module) and
  ``test_cold_desktop_enter_never_imports_the_live_session_or_tool_stack`` (a real
  cold desktop enter, roster restore included, never loads ``session.session`` or
  ``local_operator.tools``). Adding a heavy import here re-opens the regression.
- ``session.session`` re-exports every name below under its historical spelling
  (``SUBAGENT_ROSTER_SIDECAR``, ``SUBAGENT_ROSTER_CUSTOM_TYPE``,
  ``_SUBAGENT_ROSTER_VERSION``, ``_read_roster_sidecar``), so the writer and
  every existing caller/test keep one source of truth instead of a restated copy.
- The reader's acceptance rules are the writer's contract and are unchanged by
  the move: version must match, ``generation`` a non-negative non-bool int,
  ``jobs`` and ``records`` lists; anything else (absent, half-written, foreign
  version) reads as ``None`` so callers fall back to the legacy transcript row.
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from typing import Any

#: Transcript custom-entry type of the legacy (pre-sidecar) roster snapshot.
#: See ``session.session`` for the full history; defined here so cold readers
#: can name the fallback row without importing the live session module.
SUBAGENT_ROSTER_CUSTOM_TYPE = "subagent_roster"

#: The roster's own store, beside ``transcript.jsonl`` in the session directory.
SUBAGENT_ROSTER_SIDECAR = "subagent-roster.v1.json"

#: Schema version the writer stamps and the reader requires.
SUBAGENT_ROSTER_VERSION = 1

#: Maximum characters retained per free-text summary field inside persisted
#: ``subagent-roster.v1.json`` rows. Kept here (stdlib-only leaf) so both the
#: live writer in ``session.session`` and the maintenance compactor in
#: ``session.compression`` share one exact bound without pulling the tool stack.
SUBAGENT_SUMMARY_CHARS = 500


def compact_subagent_record(record: dict[str, Any]) -> dict[str, Any]:
    """Bound list-surface text while preserving the exact resume directory.

    Drops ``effective_prompt`` (full role/team/specialist preamble — no UI or
    runtime surface reads persisted ``effective_prompt``; ``comms.py`` defaults
    an absent key to ``""``) and caps every value in ``prior_launch_prompts``
    alongside ``prompt`` / ``error_text`` / ``result_text`` at
    :data:`SUBAGENT_SUMMARY_CHARS`.
    """
    compact = dict(record)
    compact.pop("effective_prompt", None)
    for key in ("prompt", "error_text", "result_text"):
        value = compact.get(key)
        if value is not None:
            compact[key] = str(value)[:SUBAGENT_SUMMARY_CHARS]
    prior_prompts = compact.get("prior_launch_prompts")
    if isinstance(prior_prompts, dict):
        compact["prior_launch_prompts"] = {
            str(k): str(v)[:SUBAGENT_SUMMARY_CHARS] for k, v in prior_prompts.items()
        }
    elif isinstance(prior_prompts, list):
        compact["prior_launch_prompts"] = [str(v)[:SUBAGENT_SUMMARY_CHARS] for v in prior_prompts]
    return compact


#: Maximum parsed roster sidecars held in memory per process.
_ROSTER_CACHE_MAX = 64
#: Approximate in-memory byte budget for parsed roster sidecars (decoded JSON
#: expands roughly 4x from disk bytes). Always retains at least 1 entry so a
#: single large active session still hits cache.
_ROSTER_CACHE_MAX_BYTES = 32 * 1024 * 1024
_ROSTER_CACHE: "OrderedDict[str, tuple[tuple[int, int, int], dict[str, Any]]]" = OrderedDict()
_ROSTER_CACHE_SIZES: dict[str, int] = {}
_ROSTER_CACHE_BYTES = 0
_ROSTER_CACHE_LOCK = threading.Lock()


def clear_roster_sidecar_cache() -> None:
    """Clear the process-local stat-keyed roster sidecar LRU cache."""
    global _ROSTER_CACHE_BYTES
    with _ROSTER_CACHE_LOCK:
        _ROSTER_CACHE.clear()
        _ROSTER_CACHE_SIZES.clear()
        _ROSTER_CACHE_BYTES = 0


def read_roster_sidecar(path: Any, *, require_generation: bool = True) -> dict[str, Any] | None:
    """Read a supported sidecar, or ``None`` so the caller falls back to the transcript.

    Uses a bounded stat-keyed ``(st_ino, st_size, st_mtime_ns)`` LRU cache so
    repeated cold opens/switches do not re-parse multi-megabyte sidecars while
    the file is untouched. Atomic replace rotates ``st_ino`` / ``st_mtime_ns``.
    Returns a shallow copy of the top-level dict so top-level key pops never
    corrupt the cache entry.
    """
    global _ROSTER_CACHE_BYTES
    try:
        st = os.stat(path)
    except OSError:
        cache_key = os.fspath(path)
        with _ROSTER_CACHE_LOCK:
            _ROSTER_CACHE.pop(cache_key, None)
            prev_size = _ROSTER_CACHE_SIZES.pop(cache_key, 0)
            _ROSTER_CACHE_BYTES = max(0, _ROSTER_CACHE_BYTES - prev_size)
        return None
    cache_key = os.fspath(path)
    stamp = (st.st_ino, st.st_size, st.st_mtime_ns)
    payload: dict[str, Any] | None = None
    with _ROSTER_CACHE_LOCK:
        hit = _ROSTER_CACHE.get(cache_key)
        if hit is not None and hit[0] == stamp:
            _ROSTER_CACHE.move_to_end(cache_key)
            payload = hit[1]
    if payload is None:
        try:
            with path.open(encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(loaded, dict) or loaded.get("version") != SUBAGENT_ROSTER_VERSION:
            return None
        if not isinstance(loaded.get("jobs"), list) or not isinstance(loaded.get("records"), list):
            return None
        payload = loaded
        est_bytes = max(256, int(st.st_size) * 4)
        with _ROSTER_CACHE_LOCK:
            prev_size = _ROSTER_CACHE_SIZES.pop(cache_key, 0)
            _ROSTER_CACHE_BYTES = max(0, _ROSTER_CACHE_BYTES - prev_size)
            _ROSTER_CACHE[cache_key] = (stamp, payload)
            _ROSTER_CACHE_SIZES[cache_key] = est_bytes
            _ROSTER_CACHE_BYTES += est_bytes
            _ROSTER_CACHE.move_to_end(cache_key)
            while len(_ROSTER_CACHE) > _ROSTER_CACHE_MAX or (
                len(_ROSTER_CACHE) > 1 and _ROSTER_CACHE_BYTES > _ROSTER_CACHE_MAX_BYTES
            ):
                evicted_key, _ = _ROSTER_CACHE.popitem(last=False)
                evicted_size = _ROSTER_CACHE_SIZES.pop(evicted_key, 0)
                _ROSTER_CACHE_BYTES = max(0, _ROSTER_CACHE_BYTES - evicted_size)
    if require_generation:
        generation = payload.get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            return None
    return dict(payload)
