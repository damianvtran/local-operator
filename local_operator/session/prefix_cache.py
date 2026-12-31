"""Witnessed, non-pickle persistent sidecar for :class:`_PrefixSink`.

Stored outside the session directory under::

    <config_dir>/cache/transcript_prefix/<sid>.prefix.v1.bin

Never uses ``pickle``. The binary layout is:

1. 8-byte magic ``b"LOPPFX01"``
2. 4-byte unsigned little-endian header JSON length ``<I``
3. UTF-8 JSON header with witness metadata and exact byte lengths of every
   trailing section (plus whole-body CRC32 so torn/corrupt files fail closed)
4. ``offsets`` — raw little-endian ``array('Q')`` (8 bytes / row)
5. ``lengths`` — raw little-endian ``array('Q')`` (8 bytes / row)
6. ``ts`` — raw little-endian ``array('d')`` (8 bytes / row)
7. ``ids_z`` — zlib-1 newline-delimited UTF-8 ids (or JSON array when any id
   contains a newline)
8. ``meta_z`` — zlib-1 compact JSON holding compactions, residue_index,
   injection_ids, latest_* slots, has_* booleans, admitted_command_ids,
   skip_bytes, residue_bytes, first_context_tokens
9. ``residue_z`` — zlib-1 compact JSON array of ``[id, ts, type, payload]``
   kept compressed until ``_PrefixSink.residue`` is actually read

Witness validation before trusting a sidecar (< 0.2 ms):
* ``(st.st_ino, st.st_dev)`` match
* ``st.st_size >= prefix_end > 0``
* SHA-256 of the final ``min(4096, prefix_end)`` bytes ending at ``prefix_end``
  matches ``tail_sha256``
* The final prefix row at ``(offsets[-1], lengths[-1])`` parses as a JSON
  object whose ``id == last_prefix_id``

Any mismatch returns ``None`` so ``Transcript.__init__`` falls through cleanly
to the cold single-pass binary loader.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import struct
import sys
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable

from local_operator.atomic_files import atomic_write_bytes
from local_operator.session.input_classifiers import INPUT_SURFACES, ProfileTrustFold

logger = logging.getLogger(__name__)

_MAGIC = b"LOPPFX01"
_VERSION = 1
_TAIL_WITNESS_BYTES = 4096
_MAX_HEADER_BYTES = 64 * 1024
_SID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_CACHE_DIRNAME = "transcript_prefix"
_SUFFIX = ".prefix.v1.bin"
#: Disk byte cap for ``<config_dir>/cache/transcript_prefix/`` (LRU eviction).
PREFIX_CACHE_MAX_BYTES = 128 * 1024 * 1024
_NEED_BYTESWAP = sys.byteorder != "little"
_PROFILE_TRUST_FOLD_KEYS = frozenset(
    {"has_record", "record_tainted", "untrusted_since_assistant", "legacy_tainted"}
)

#: Process-local debug counter incremented whenever an existing sidecar fails
#: witness validation and falls back to the cold scan.
mismatch_count = 0


@dataclass(frozen=True)
class LoadedPrefix:
    """Validated binary sidecar payload ready to populate a ``_PrefixSink``."""

    offsets: array[int]
    lengths: array[int]
    ts: array[float]
    ids: list[str]
    compactions: list[list[Any]]
    residue_index: list[int]
    residue_zlib: bytes
    injection_ids: set[str]
    has_message: bool
    has_assistant: bool
    has_non_bookkeeping: bool
    has_channel_activity: bool
    latest_by_type: dict[str, list[Any]]
    latest_custom_entries: dict[str, list[Any]]
    latest_user: list[Any] | None
    admitted_command_ids: set[str]
    prefix_end: int
    identity: tuple[int, int]
    skip_bytes: int
    residue_bytes: int
    first_context_tokens: int
    last_prefix_id: str
    profile_trust_fold: ProfileTrustFold | None = None
    input_driver: str | None = None
    input_driver_known: bool = False
    prefix_prunes: dict[str, str | dict[str, Any]] | None = None
    prefix_prunes_known: bool = False


def cache_path_for_session_dir(session_dir: Path) -> Path | None:
    """Return ``<config_dir>/cache/transcript_prefix/<sid>.prefix.v1.bin`` or ``None``.

    Only emits a sidecar path when ``session_dir`` follows the standard
    ``<config_dir>/sessions/<sid>`` layout so standalone scratch directories in
    tests never write outside their own tree.
    """
    parent = session_dir.parent
    if parent.name != "sessions":
        return None
    sid = session_dir.name
    if not _SID_RE.fullmatch(sid):
        return None
    cache_root = parent.parent / "cache" / _CACHE_DIRNAME
    target = cache_root / f"{sid}{_SUFFIX}"
    try:
        if not target.resolve().is_relative_to(cache_root.resolve()):
            return None
    except OSError:
        return None
    return target


def _entry_to_wire(entry: Any) -> list[Any]:
    return [entry.id, float(entry.ts), entry.type, entry.payload]


def _array_to_le_bytes(arr: Any) -> bytes:
    if _NEED_BYTESWAP:  # pragma: no cover - big-endian only
        copy_arr = array(arr.typecode, arr)
        copy_arr.byteswap()
        return copy_arr.tobytes()
    return arr.tobytes()


def _le_bytes_to_array(typecode: str, data: memoryview | bytes) -> Any:
    arr = array(typecode)
    arr.frombytes(data)
    if _NEED_BYTESWAP:  # pragma: no cover - big-endian only
        arr.byteswap()
    return arr


def _read_tail_sha256(handle: BinaryIO, prefix_end: int) -> tuple[int, str]:
    tail_len = min(_TAIL_WITNESS_BYTES, prefix_end)
    handle.seek(prefix_end - tail_len)
    tail = handle.read(tail_len)
    if len(tail) != tail_len:
        raise OSError("short read computing prefix tail witness")
    return tail_len, hashlib.sha256(tail).hexdigest()


def _is_wire_entry(item: Any) -> bool:
    return (
        isinstance(item, list)
        and len(item) == 4
        and isinstance(item[0], str)
        and isinstance(item[1], (int, float))
        and not isinstance(item[1], bool)
        and isinstance(item[2], str)
        and isinstance(item[3], dict)
    )


def decode_residue_entries(
    residue_zlib: bytes,
    factory: Callable[[str, float, str, dict[str, Any]], Any],
) -> list[Any]:
    """Decode lazy zlib-1 residue tuples into ``TranscriptEntry`` objects."""
    if not residue_zlib:
        return []
    raw_list = json.loads(zlib.decompress(residue_zlib))
    if not isinstance(raw_list, list):
        raise ValueError("corrupt prefix residue payload")
    out: list[Any] = []
    for item in raw_list:
        if not _is_wire_entry(item):
            raise ValueError("corrupt prefix residue wire entry")
        out.append(factory(item[0], float(item[1]), item[2], item[3]))
    return out


def encode_residue_entries(residue: list[Any]) -> bytes:
    """Serialize ``TranscriptEntry`` residue list to compact zlib-1 JSON bytes."""
    rows = [_entry_to_wire(entry) for entry in residue]
    return zlib.compress(json.dumps(rows, separators=(",", ":")).encode("utf-8"), 1)


def save_prefix_cache(
    cache_path: Path,
    journal_handle: BinaryIO,
    sink: Any,
    admitted_command_ids: set[str],
    first_context_tokens: int,
) -> bool:
    """Atomically write the witnessed binary sidecar for ``sink``.

    Returns ``True`` on success, ``False`` on skip or best-effort I/O failure.
    Never leaves a partial file at ``cache_path``.
    """
    count = len(sink.ids)
    prefix_end = int(sink.prefix_end)
    if count <= 0 or prefix_end <= 0:
        return False
    if len(sink.offsets) != count or len(sink.lengths) != count or len(sink.ts) != count:
        return False
    last_prefix_id = sink.ids[-1]
    if not isinstance(last_prefix_id, str) or not last_prefix_id:
        return False
    ino, dev = sink.identity
    if not ino:
        return False
    try:
        tail_len, tail_sha256 = _read_tail_sha256(journal_handle, prefix_end)
        offsets_bytes = _array_to_le_bytes(sink.offsets)
        lengths_bytes = _array_to_le_bytes(sink.lengths)
        ts_bytes = _array_to_le_bytes(sink.ts)

        if any("\n" in row_id or "\r" in row_id for row_id in sink.ids):
            ids_fmt = "json"
            ids_raw = json.dumps(sink.ids, separators=(",", ":")).encode("utf-8")
        else:
            ids_fmt = "nl"
            ids_raw = "\n".join(sink.ids).encode("utf-8")
        ids_z = zlib.compress(ids_raw, 1)

        meta_obj = {
            "compactions": [_entry_to_wire(c) for c in sink.compactions],
            "residue_index": list(sink.residue_index),
            "injection_ids": sorted(sink.injection_ids),
            "has_message": bool(sink.has_message),
            "has_assistant": bool(sink.has_assistant),
            "has_non_bookkeeping": bool(sink.has_non_bookkeeping),
            "has_channel_activity": bool(sink.has_channel_activity),
            "latest_by_type": {k: _entry_to_wire(v) for k, v in sink.latest_by_type.items()},
            "latest_custom_entries": {
                k: _entry_to_wire(v) for k, v in sink.latest_custom_entries.items()
            },
            "latest_user": (
                _entry_to_wire(sink.latest_user) if sink.latest_user is not None else None
            ),
            "admitted_command_ids": sorted(admitted_command_ids),
            "skip_bytes": int(sink.skip_bytes),
            "residue_bytes": int(sink.residue_bytes),
            "first_context_tokens": int(first_context_tokens),
        }
        # Persist optional v1 folds ONLY when actually observed so re-saving a
        # sink loaded from an older v1 sidecar (e.g. during compact_file) never
        # fabricates known-clean/known-None values over an unscanned prefix.
        pt_fold = getattr(sink, "profile_trust_fold", None)
        if pt_fold is not None:
            meta_obj["profile_trust_fold"] = {
                "has_record": bool(pt_fold.has_record),
                "record_tainted": bool(pt_fold.record_tainted),
                "untrusted_since_assistant": bool(pt_fold.untrusted_since_assistant),
                "legacy_tainted": bool(pt_fold.legacy_tainted),
            }
        if getattr(sink, "input_driver_known", False) is True:
            driver = getattr(sink, "input_driver", None)
            if driver is None or (isinstance(driver, str) and driver in INPUT_SURFACES):
                meta_obj["input_driver_known"] = True
                meta_obj["input_driver"] = driver
        if getattr(sink, "prefix_prunes_known", False) is True:
            prunes_raw = getattr(sink, "prefix_prunes", None)
            if isinstance(prunes_raw, dict):
                meta_obj["prefix_prunes_known"] = True
                meta_obj["prefix_prunes"] = prunes_raw
        meta_z = zlib.compress(json.dumps(meta_obj, separators=(",", ":")).encode("utf-8"), 1)

        raw_residue_z = getattr(sink, "_residue_zlib", None)
        if isinstance(raw_residue_z, (bytes, bytearray)):
            residue_z = bytes(raw_residue_z)
        else:
            residue_z = encode_residue_entries(sink.residue)

        crc = 0
        for part in (offsets_bytes, lengths_bytes, ts_bytes, ids_z, meta_z, residue_z):
            crc = zlib.crc32(part, crc)
        header = {
            "v": _VERSION,
            "ino": int(ino),
            "dev": int(dev),
            "prefix_end": prefix_end,
            "row_count": count,
            "last_prefix_id": last_prefix_id,
            "tail_len": tail_len,
            "tail_sha256": tail_sha256,
            "ids_fmt": ids_fmt,
            "offsets_len": len(offsets_bytes),
            "lengths_len": len(lengths_bytes),
            "ts_len": len(ts_bytes),
            "ids_z_len": len(ids_z),
            "meta_z_len": len(meta_z),
            "residue_z_len": len(residue_z),
            "body_crc32": crc & 0xFFFFFFFF,
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(header_bytes) > _MAX_HEADER_BYTES:
            return False
        blob = b"".join(
            (
                _MAGIC,
                struct.pack("<I", len(header_bytes)),
                header_bytes,
                offsets_bytes,
                lengths_bytes,
                ts_bytes,
                ids_z,
                meta_z,
                residue_z,
            )
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(cache_path, blob, mode=0o600)
        return True
    except (OSError, ValueError, TypeError, zlib.error):
        logger.debug("prefix_cache save failed for %s", cache_path, exc_info=True)
        return False


def _note_mismatch(cache_path: Path, reason: str) -> None:
    global mismatch_count
    mismatch_count += 1
    logger.debug("prefix_cache.mismatch (%s) for %s", reason, cache_path)


def load_prefix_cache(
    cache_path: Path,
    journal_handle: BinaryIO,
    journal_stat: os.stat_result,
) -> LoadedPrefix | None:
    """Validate witness and load ``cache_path`` for ``journal_handle``, or ``None``.

    Validates ``(st_ino, st_dev)``, ``st_size >= prefix_end``, SHA-256 of the
    final ``min(4096, prefix_end)`` bytes ending at ``prefix_end``, and that the
    final prefix row parses to ``last_prefix_id``.
    """
    try:
        raw = cache_path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        _note_mismatch(cache_path, "read_error")
        return None
    if len(raw) < len(_MAGIC) + 4 or raw[: len(_MAGIC)] != _MAGIC:
        _note_mismatch(cache_path, "bad_magic")
        return None
    (hdr_len,) = struct.unpack_from("<I", raw, len(_MAGIC))
    body_start = len(_MAGIC) + 4 + hdr_len
    if hdr_len == 0 or hdr_len > _MAX_HEADER_BYTES or body_start > len(raw):
        _note_mismatch(cache_path, "bad_header_len")
        return None
    try:
        hdr = json.loads(raw[len(_MAGIC) + 4 : body_start])
    except ValueError:
        _note_mismatch(cache_path, "bad_header_json")
        return None
    if not isinstance(hdr, dict) or hdr.get("v") != _VERSION:
        _note_mismatch(cache_path, "bad_version")
        return None
    try:
        ino = int(hdr["ino"])
        dev = int(hdr["dev"])
        prefix_end = int(hdr["prefix_end"])
        row_count = int(hdr["row_count"])
        last_prefix_id = hdr["last_prefix_id"]
        tail_len = int(hdr["tail_len"])
        tail_sha256 = hdr["tail_sha256"]
        ids_fmt = hdr.get("ids_fmt", "nl")
        off_len = int(hdr["offsets_len"])
        len_len = int(hdr["lengths_len"])
        ts_len = int(hdr["ts_len"])
        ids_z_len = int(hdr["ids_z_len"])
        meta_z_len = int(hdr["meta_z_len"])
        res_z_len = int(hdr["residue_z_len"])
        expected_crc = int(hdr["body_crc32"])
    except (KeyError, TypeError, ValueError):
        _note_mismatch(cache_path, "missing_header_fields")
        return None
    if (
        not isinstance(last_prefix_id, str)
        or not last_prefix_id
        or not isinstance(tail_sha256, str)
        or row_count <= 0
        or prefix_end <= 0
        or tail_len != min(_TAIL_WITNESS_BYTES, prefix_end)
        or off_len != row_count * 8
        or len_len != row_count * 8
        or ts_len != row_count * 8
        or min(ids_z_len, meta_z_len, res_z_len) < 0
    ):
        _note_mismatch(cache_path, "invalid_header_bounds")
        return None
    total_body = off_len + len_len + ts_len + ids_z_len + meta_z_len + res_z_len
    if body_start + total_body != len(raw):
        _note_mismatch(cache_path, "truncated_body")
        return None

    # Fast witness check 1: inode, device, and monotonic file size.
    if (journal_stat.st_ino, journal_stat.st_dev) != (ino, dev):
        _note_mismatch(cache_path, "inode_dev_mismatch")
        return None
    if journal_stat.st_size < prefix_end:
        _note_mismatch(cache_path, "size_shrunk")
        return None

    # Fast witness check 2: SHA-256 of final min(4096, prefix_end) bytes.
    try:
        _actual_len, actual_sha = _read_tail_sha256(journal_handle, prefix_end)
    except OSError:
        _note_mismatch(cache_path, "tail_read_error")
        return None
    if actual_sha != tail_sha256:
        _note_mismatch(cache_path, "tail_sha256_mismatch")
        return None

    # Integrity check of sidecar body BEFORE trusting offsets/lengths to seek
    # or read from the journal (prevents corrupt huge ``last_len`` reads).
    mv = memoryview(raw)
    if (zlib.crc32(mv[body_start:]) & 0xFFFFFFFF) != expected_crc:
        _note_mismatch(cache_path, "body_crc32_mismatch")
        return None

    pos = body_start
    off_view = mv[pos : pos + off_len]
    pos += off_len
    len_view = mv[pos : pos + len_len]
    pos += len_len
    ts_view = mv[pos : pos + ts_len]
    pos += ts_len
    ids_z_view = mv[pos : pos + ids_z_len]
    pos += ids_z_len
    meta_z_view = mv[pos : pos + meta_z_len]
    pos += meta_z_len
    res_z_bytes = raw[pos : pos + res_z_len]

    # Fast witness check 3: final prefix row parses to last_prefix_id (bounded read).
    max_witness_line_bytes = 16 * 1024 * 1024
    (last_off,) = struct.unpack_from("<Q", off_view, off_len - 8)
    (last_len,) = struct.unpack_from("<Q", len_view, len_len - 8)
    if last_len == 0 or last_len > max_witness_line_bytes or last_off + last_len > prefix_end:
        _note_mismatch(cache_path, "last_row_bounds")
        return None
    try:
        journal_handle.seek(last_off)
        last_line = journal_handle.read(last_len)
        if len(last_line) != last_len:
            _note_mismatch(cache_path, "last_row_short_read")
            return None
        last_obj = json.loads(last_line)
    except (OSError, ValueError):
        _note_mismatch(cache_path, "last_row_parse_error")
        return None
    if not isinstance(last_obj, dict) or last_obj.get("id") != last_prefix_id:
        _note_mismatch(cache_path, "last_id_mismatch")
        return None

    try:
        offsets = _le_bytes_to_array("Q", off_view)
        lengths = _le_bytes_to_array("Q", len_view)
        ts = _le_bytes_to_array("d", ts_view)
        ids_raw = zlib.decompress(ids_z_view)
        if ids_fmt == "nl":
            ids = ids_raw.decode("utf-8").split("\n")
        elif ids_fmt == "json":
            parsed_ids = json.loads(ids_raw)
            if not isinstance(parsed_ids, list) or not all(isinstance(x, str) for x in parsed_ids):
                _note_mismatch(cache_path, "bad_ids_json")
                return None
            ids = parsed_ids
        else:
            _note_mismatch(cache_path, "bad_ids_fmt")
            return None
        if len(ids) != row_count or ids[-1] != last_prefix_id:
            _note_mismatch(cache_path, "ids_count_mismatch")
            return None
        meta = json.loads(zlib.decompress(meta_z_view))
        if not isinstance(meta, dict):
            _note_mismatch(cache_path, "bad_meta")
            return None
        compactions_raw = meta["compactions"]
        residue_index_raw = meta["residue_index"]
        injection_ids_raw = meta["injection_ids"]
        admitted_ids_raw = meta["admitted_command_ids"]
        latest_by_type_raw = meta["latest_by_type"]
        latest_custom_raw = meta["latest_custom_entries"]
        latest_user_raw = meta.get("latest_user")
        if (
            not isinstance(compactions_raw, list)
            or not all(_is_wire_entry(c) for c in compactions_raw)
            or not isinstance(residue_index_raw, list)
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in residue_index_raw)
            or not isinstance(injection_ids_raw, list)
            or not all(isinstance(x, str) for x in injection_ids_raw)
            or not isinstance(admitted_ids_raw, list)
            or not all(isinstance(x, str) for x in admitted_ids_raw)
            or not isinstance(latest_by_type_raw, dict)
            or not all(
                isinstance(k, str) and _is_wire_entry(v) for k, v in latest_by_type_raw.items()
            )
            or not isinstance(latest_custom_raw, dict)
            or not all(
                isinstance(k, str) and _is_wire_entry(v) for k, v in latest_custom_raw.items()
            )
            or (latest_user_raw is not None and not _is_wire_entry(latest_user_raw))
        ):
            _note_mismatch(cache_path, "bad_meta_shape")
            return None
        # Optional v1 folds: absent on older v1 sidecars (handled by bounded
        # fallback readers); if present they must validate strictly so corrupt
        # metadata fails closed to a cold scan.
        pt_fold: ProfileTrustFold | None = None
        if "profile_trust_fold" in meta:
            pt_raw = meta["profile_trust_fold"]
            if (
                not isinstance(pt_raw, dict)
                or set(pt_raw.keys()) != _PROFILE_TRUST_FOLD_KEYS
                or not all(isinstance(v, bool) for v in pt_raw.values())
                or (not pt_raw["has_record"] and pt_raw["record_tainted"])
                or (pt_raw["untrusted_since_assistant"] and not pt_raw["legacy_tainted"])
            ):
                _note_mismatch(cache_path, "bad_profile_trust_fold")
                return None
            pt_fold = ProfileTrustFold(
                has_record=pt_raw["has_record"],
                record_tainted=pt_raw["record_tainted"],
                untrusted_since_assistant=pt_raw["untrusted_since_assistant"],
                legacy_tainted=pt_raw["legacy_tainted"],
            )
        input_driver_known = False
        input_driver: str | None = None
        if "input_driver_known" in meta or "input_driver" in meta:
            known_raw = meta.get("input_driver_known")
            if not isinstance(known_raw, bool):
                _note_mismatch(cache_path, "bad_input_driver_known")
                return None
            if known_raw:
                if "input_driver" not in meta:
                    _note_mismatch(cache_path, "missing_input_driver")
                    return None
                drv_raw = meta["input_driver"]
                if drv_raw is not None and not (
                    isinstance(drv_raw, str) and drv_raw in INPUT_SURFACES
                ):
                    _note_mismatch(cache_path, "bad_input_driver")
                    return None
                input_driver_known = True
                input_driver = drv_raw
            elif meta.get("input_driver") is not None:
                _note_mismatch(cache_path, "unexpected_input_driver")
                return None
        prefix_prunes_known = False
        prefix_prunes: dict[str, str | dict[str, Any]] | None = None
        if "prefix_prunes_known" in meta or "prefix_prunes" in meta:
            known_prunes = meta.get("prefix_prunes_known")
            if not isinstance(known_prunes, bool):
                _note_mismatch(cache_path, "bad_prefix_prunes_known")
                return None
            if known_prunes:
                if "prefix_prunes" not in meta:
                    _note_mismatch(cache_path, "missing_prefix_prunes")
                    return None
                prunes_raw = meta["prefix_prunes"]
                if not isinstance(prunes_raw, dict) or not all(
                    isinstance(k, str) and isinstance(v, (str, dict)) for k, v in prunes_raw.items()
                ):
                    _note_mismatch(cache_path, "bad_prefix_prunes")
                    return None
                prefix_prunes_known = True
                prefix_prunes = dict(prunes_raw)
            elif meta.get("prefix_prunes") is not None:
                _note_mismatch(cache_path, "unexpected_prefix_prunes")
                return None
        # Validate zlib framing eagerly on load so a valid-CRC32 sidecar with
        # corrupt ``residue_z`` falls back to cold scan instead of crashing
        # lazily during ``history_projection()``.
        if res_z_bytes:
            res_raw = zlib.decompress(res_z_bytes)
            if len(res_raw) <= 4 * 1024 * 1024:
                res_list = json.loads(res_raw)
                if not isinstance(res_list, list) or not all(_is_wire_entry(x) for x in res_list):
                    _note_mismatch(cache_path, "bad_residue_shape")
                    return None
        return LoadedPrefix(
            offsets=offsets,
            lengths=lengths,
            ts=ts,
            ids=ids,
            compactions=list(compactions_raw),
            residue_index=list(residue_index_raw),
            residue_zlib=res_z_bytes,
            injection_ids=set(injection_ids_raw),
            has_message=bool(meta["has_message"]),
            has_assistant=bool(meta["has_assistant"]),
            has_non_bookkeeping=bool(meta["has_non_bookkeeping"]),
            has_channel_activity=bool(meta["has_channel_activity"]),
            latest_by_type=dict(latest_by_type_raw),
            latest_custom_entries=dict(latest_custom_raw),
            latest_user=latest_user_raw,
            admitted_command_ids=set(admitted_ids_raw),
            prefix_end=prefix_end,
            identity=(ino, dev),
            skip_bytes=int(meta["skip_bytes"]),
            residue_bytes=int(meta["residue_bytes"]),
            first_context_tokens=int(meta.get("first_context_tokens", 0)),
            last_prefix_id=last_prefix_id,
            profile_trust_fold=pt_fold,
            input_driver=input_driver,
            input_driver_known=input_driver_known,
            prefix_prunes=prefix_prunes,
            prefix_prunes_known=prefix_prunes_known,
        )
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, struct.error, zlib.error):
        _note_mismatch(cache_path, "decode_error")
        return None


def evict_prefix_cache(
    config_dir: str | Path,
    *,
    max_bytes: int = PREFIX_CACHE_MAX_BYTES,
    exclude_path: Path | None = None,
) -> int:
    """Trim ``<config_dir>/cache/transcript_prefix/`` to ``max_bytes``, oldest-first.

    Regular ``*.prefix.v1.bin`` files only (``S_ISREG`` via ``lstat``); never
    follows symlinks and never removes directories. Returns files evicted.
    """
    cache_root = Path(config_dir) / "cache" / _CACHE_DIRNAME
    try:
        entries = list(os.scandir(cache_root))
    except OSError:
        return 0
    files: list[tuple[int, int, Path]] = []
    total = 0
    for entry in entries:
        if not entry.name.endswith(_SUFFIX):
            continue
        path = Path(entry.path)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        total += st.st_size
        files.append((st.st_mtime_ns, st.st_size, path))
    if total <= max(0, max_bytes):
        return 0
    files.sort(key=lambda item: item[0])
    removed = 0
    limit = max(0, max_bytes)
    for _mtime_ns, size, path in files:
        if total <= limit:
            break
        if exclude_path is not None and path == exclude_path:
            continue
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                continue
            path.unlink(missing_ok=True)
        except OSError:
            continue
        total -= size
        removed += 1
    return removed
