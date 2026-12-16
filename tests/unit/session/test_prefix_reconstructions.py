"""Regression tests for zero-materialisation prefix reconstructions.

Covers the three hot-path readers that previously fell back to
``Transcript.entries()`` on compacted transcripts:

1. ``Session._reconstruct_profile_trust`` (O(1) 4-bool prefix fold + bounded
   older-v1 sidecar fallback).
2. ``Session._reconstruct_input_driver`` (O(1) prefix driver fold + bounded
   older-v1 sidecar fallback using ``prefix.residue`` + ``_prefix_users_newest_first``).
3. ``Session._patience_rows`` / ``entries_since_ms`` (in-RAM ``prefix.ts``
   cutoff slice, never full materialisation).
"""

from __future__ import annotations

import itertools
import json
import random
import struct
import zlib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness.types import ModelSpec
from local_operator.session import prefix_cache
from local_operator.session.attention import ATTENTION_CUSTOM_TYPE
from local_operator.session.input_classifiers import (
    INPUT_SURFACE_KEY,
    REMOTE_PROMPT_KEY,
    ProfileTrustFold,
)
from local_operator.session.session import Session
from local_operator.session.transcript import (
    ENTRY_COMPACTION,
    ENTRY_CUSTOM,
    ENTRY_MESSAGE,
    PROFILE_TRUST_CUSTOM_TYPE,
    Transcript,
    TranscriptEntry,
    entries_since_ms,
    flush_pending_prefix_saves,
)
from local_operator.wakes import patience
from tests.e2e.harness import ScriptedStream, text_turn

MODEL = ModelSpec(provider="test", model_id="prefix-test-model", context_window=100_000)


# ---------------------------------------------------------------------------
# Entry constructors & sidecar manipulation helpers
# ---------------------------------------------------------------------------


def _msg_entry(
    eid: str,
    role: str,
    text: str = "x",
    *,
    ts: float = 100.0,
    provider_payload: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> TranscriptEntry:
    payload: dict[str, Any] = {
        "role": role,
        "content": [{"type": "text", "text": text}],
    }
    if role == "tool":
        payload["tool_call_id"] = f"call-{eid}"
        payload["tool_name"] = "bash"
    if provider_payload is not None:
        payload["provider_payload"] = provider_payload
    if extra:
        payload.update(extra)
    return TranscriptEntry(id=eid, ts=ts, type=ENTRY_MESSAGE, payload=payload)


def _custom_msg_entry(
    eid: str,
    custom_type: str,
    *,
    attribution: str = "system",
    details: dict[str, Any] | None = None,
    ts: float = 100.0,
    extra: dict[str, Any] | None = None,
) -> TranscriptEntry:
    payload: dict[str, Any] = {
        "kind": "custom",
        "custom_type": custom_type,
        "attribution": attribution,
        "details": details if details is not None else {},
    }
    if extra:
        payload.update(extra)
    return TranscriptEntry(id=eid, ts=ts, type=ENTRY_MESSAGE, payload=payload)


def _custom_entry(
    eid: str,
    custom_type: str,
    details: Any,
    *,
    ts: float = 100.0,
) -> TranscriptEntry:
    return TranscriptEntry(
        id=eid,
        ts=ts,
        type=ENTRY_CUSTOM,
        payload={"custom_type": custom_type, "details": details},
    )


def _compaction_entry(eid: str, first_kept: str, *, ts: float = 200.0) -> TranscriptEntry:
    return TranscriptEntry(
        id=eid,
        ts=ts,
        type=ENTRY_COMPACTION,
        payload={"first_kept_entry_id": first_kept, "summary": "summary"},
    )


def _make_symbol_entry(eid: str, sym: str, ts: float) -> TranscriptEntry:
    if sym == "pt_true":
        return _custom_entry(eid, PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": True}, ts=ts)
    if sym == "pt_false":
        return _custom_entry(eid, PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": False}, ts=ts)
    if sym == "pt_corrupt":
        return _custom_entry(eid, PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": "yes"}, ts=ts)
    if sym == "pt_missing_details":
        return _custom_entry(eid, PROFILE_TRUST_CUSTOM_TYPE, "bad", ts=ts)
    if sym == "owner":
        return _msg_entry(eid, "user", "hi", ts=ts)
    if sym == "untrusted_remote":
        return _msg_entry(
            eid, "user", "from peer", ts=ts, provider_payload={REMOTE_PROMPT_KEY: True}
        )
    if sym == "untrusted_injected":
        return _msg_entry(
            eid, "user", "injected", ts=ts, provider_payload={RENDERED_INJECTION_KEY: True}
        )
    if sym == "untrusted_custom":
        return _custom_msg_entry(eid, "peer_message", attribution="user", ts=ts)
    if sym == "untrusted_ask":
        return _custom_msg_entry(
            eid,
            "ask_response",
            attribution="user",
            details={"status": "answered", "answered_by": {"surface": "remote"}},
            ts=ts,
        )
    if sym == "benign":
        return _custom_msg_entry(eid, "wake_prompt", attribution="user", ts=ts)
    if sym == "consent":
        return _custom_msg_entry(
            eid,
            "ask_response",
            attribution="user",
            details={"status": "answered", "answered_by": {"surface": "tui"}},
            ts=ts,
        )
    if sym == "assistant":
        return _msg_entry(eid, "assistant", "reply", ts=ts)
    if sym == "corrupt_assistant":
        # Extra forbidden field makes Message.model_validate fail -> _entry_to_message returns None.
        return _msg_entry(
            eid, "assistant", "broken", ts=ts, extra={"unexpected_forbidden_field": 123}
        )
    if sym == "tool":
        return _msg_entry(eid, "tool", "ok", ts=ts)
    raise ValueError(f"unknown symbol {sym!r}")


def _write_compacted_journal(
    root: Path,
    sid: str,
    prefix_rows: list[TranscriptEntry],
    resident_rows: list[TranscriptEntry],
    *,
    anchor_id: str | None = None,
) -> Path:
    """Write ``<root>/sessions/<sid>/transcript.jsonl`` with a valid compaction cut.

    ``prefix_rows`` sit strictly before ``anchor_id``; ``resident_rows`` sit at
    and after ``anchor_id`` (with a compaction marker appended to keep the
    anchor resident).
    """
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    if not resident_rows:
        # Insert a neutral custom anchor + compaction so the suffix is valid.
        anchor = _custom_entry("auto-anchor", "session_state", {}, ts=500.0)
        suffix = [anchor, _compaction_entry("auto-comp", anchor.id, ts=501.0)]
    else:
        kept_id = anchor_id or resident_rows[0].id
        has_comp = any(r.type == ENTRY_COMPACTION for r in resident_rows)
        suffix = (
            list(resident_rows)
            if has_comp
            else [*resident_rows, _compaction_entry("auto-comp", kept_id, ts=900.0)]
        )
    all_rows = [*prefix_rows, *suffix]
    (sdir / "transcript.jsonl").write_text(
        "".join(row.to_json() + "\n" for row in all_rows), encoding="utf-8"
    )
    return sdir


def _rewrite_sidecar_meta(cache_path: Path, mutator: Any) -> None:
    """Rewrite ``meta_z`` inside a v1 sidecar keeping witness + CRC32 valid."""
    raw = cache_path.read_bytes()
    magic_len = len(prefix_cache._MAGIC)
    assert raw[:magic_len] == prefix_cache._MAGIC
    (hdr_len,) = struct.unpack_from("<I", raw, magic_len)
    body_start = magic_len + 4 + hdr_len
    hdr = json.loads(raw[magic_len + 4 : body_start])

    pos = body_start
    off_b = raw[pos : pos + hdr["offsets_len"]]
    pos += hdr["offsets_len"]
    len_b = raw[pos : pos + hdr["lengths_len"]]
    pos += hdr["lengths_len"]
    ts_b = raw[pos : pos + hdr["ts_len"]]
    pos += hdr["ts_len"]
    ids_z = raw[pos : pos + hdr["ids_z_len"]]
    pos += hdr["ids_z_len"]
    meta_z = raw[pos : pos + hdr["meta_z_len"]]
    pos += hdr["meta_z_len"]
    res_z = raw[pos : pos + hdr["residue_z_len"]]

    meta = json.loads(zlib.decompress(meta_z))
    mutator(meta)
    new_meta_z = zlib.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"), 1)

    crc = 0
    for part in (off_b, len_b, ts_b, ids_z, new_meta_z, res_z):
        crc = zlib.crc32(part, crc)
    hdr["meta_z_len"] = len(new_meta_z)
    hdr["body_crc32"] = crc & 0xFFFFFFFF
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    blob = b"".join(
        (
            prefix_cache._MAGIC,
            struct.pack("<I", len(hdr_bytes)),
            hdr_bytes,
            off_b,
            len_b,
            ts_b,
            ids_z,
            new_meta_z,
            res_z,
        )
    )
    cache_path.write_bytes(blob)


def _strip_optional_v1_folds(cache_path: Path) -> None:
    """Convert a new v1 sidecar into an older v1 sidecar lacking the new folds."""

    def _drop(meta: dict[str, Any]) -> None:
        meta.pop("profile_trust_fold", None)
        meta.pop("input_driver_known", None)
        meta.pop("input_driver", None)

    _rewrite_sidecar_meta(cache_path, _drop)


def _track_decoded_rows(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    decoded: list[str] = []
    original = TranscriptEntry.from_json

    def _observe(line: str, **kwargs: Any) -> TranscriptEntry | None:
        entry = original(line, **kwargs)
        if entry is not None:
            decoded.append(entry.id)
        return entry

    monkeypatch.setattr(TranscriptEntry, "from_json", staticmethod(_observe))
    return decoded


def _trust_of(tr: Any) -> bool:
    stub: Any = SimpleNamespace(_transcript=tr)
    return Session._reconstruct_profile_trust(stub)


def _driver_of(tr: Any) -> str:
    stub: Any = SimpleNamespace(_transcript=tr)
    return Session._reconstruct_input_driver(stub)


def _patience_of(tr: Any, cutoff_ms: int) -> list[Any]:
    stub: Any = SimpleNamespace(_transcript=tr)
    return Session._patience_rows(stub, cutoff_ms)


def _eager_profile_trust(sdir: Path) -> bool:
    prev = Transcript._force_eager
    Transcript._force_eager = True
    try:
        with closing(Transcript(sdir, read_only=True)) as eager:
            return _trust_of(eager)
    finally:
        Transcript._force_eager = prev


def _eager_input_driver(sdir: Path) -> str:
    prev = Transcript._force_eager
    Transcript._force_eager = True
    try:
        with closing(Transcript(sdir, read_only=True)) as eager:
            return _driver_of(eager)
    finally:
        Transcript._force_eager = prev


def _eager_patience_facts(sdir: Path, cutoff_ms: int) -> patience.EpisodeFacts:
    prev = Transcript._force_eager
    Transcript._force_eager = True
    try:
        with closing(Transcript(sdir, read_only=True)) as eager:
            return patience.scan_entries(eager.entries(), cutoff_ms=cutoff_ms)
    finally:
        Transcript._force_eager = prev


# ---------------------------------------------------------------------------
# 1. _reconstruct_profile_trust: exhaustive & randomized parity + 0-read O(1)
# ---------------------------------------------------------------------------


def test_profile_trust_exhaustive_short_sequences_all_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive parity over all 3-symbol sequences + splits across cold, new-v1, old-v1."""
    alphabet = (
        "pt_true",
        "pt_false",
        "pt_corrupt",
        "owner",
        "untrusted_remote",
        "benign",
        "assistant",
    )
    case_idx = 0
    for seq in itertools.product(alphabet, repeat=3):
        for cut in (1, 2, 3):
            case_idx += 1
            sid = f"exh-{case_idx}"
            prefix = [_make_symbol_entry(f"p{i}", s, 10.0 + i) for i, s in enumerate(seq[:cut])]
            resident = [_make_symbol_entry(f"r{i}", s, 50.0 + i) for i, s in enumerate(seq[cut:])]
            sdir = _write_compacted_journal(tmp_path, sid, prefix, resident)
            expected = _eager_profile_trust(sdir)
            cache_path = prefix_cache.cache_path_for_session_dir(sdir)
            assert cache_path is not None

            # Mode A: cold binary scan (O(1) fold, 0 prefix disk reads)
            with closing(Transcript(sdir)) as cold:
                assert cold.has_prefix is True
                assert cold.prefix_profile_trust_fold() is not None
                with monkeypatch.context() as mp:
                    decoded = _track_decoded_rows(mp)
                    got = _trust_of(cold)
                    assert got is expected, f"cold mismatch on {seq} cut={cut}"
                    assert decoded == [], f"cold O(1) path read disk rows {decoded}"
                assert cold.full_materialisations == 0
            assert flush_pending_prefix_saves(5.0)
            assert cache_path.exists()

            # Mode B: warm new-v1 sidecar (O(1) fold, 0 prefix disk reads)
            with closing(Transcript(sdir)) as warm:
                assert warm.has_prefix is True
                assert warm.prefix_profile_trust_fold() is not None
                with monkeypatch.context() as mp:
                    decoded = _track_decoded_rows(mp)
                    got = _trust_of(warm)
                    assert got is expected, f"warm new-v1 mismatch on {seq} cut={cut}"
                    assert decoded == [], f"warm new-v1 O(1) path read disk rows {decoded}"
                assert warm.full_materialisations == 0

            # Mode C: simulated older v1 sidecar lacking profile_trust_fold
            _strip_optional_v1_folds(cache_path)
            with closing(Transcript(sdir)) as legacy:
                assert legacy.has_prefix is True
                assert legacy.prefix_profile_trust_fold() is None
                got = _trust_of(legacy)
                assert got is expected, f"warm old-v1 mismatch on {seq} cut={cut}"
                assert legacy.full_materialisations == 0


def test_profile_trust_randomized_parity_including_corrupt_rows_and_text_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Randomized parity across all symbol classes (including corrupt assistant & consent)."""
    rng = random.Random(20261216)
    full_alphabet = (
        "pt_true",
        "pt_false",
        "pt_corrupt",
        "pt_missing_details",
        "owner",
        "untrusted_remote",
        "untrusted_injected",
        "untrusted_custom",
        "untrusted_ask",
        "benign",
        "consent",
        "assistant",
        "corrupt_assistant",
        "tool",
    )
    for trial in range(120):
        length = rng.randint(2, 10)
        seq = [rng.choice(full_alphabet) for _ in range(length)]
        cut = rng.randint(1, length)
        sid = f"rnd-{trial}"
        prefix = [_make_symbol_entry(f"p{i}", s, 10.0 + i) for i, s in enumerate(seq[:cut])]
        resident = [_make_symbol_entry(f"r{i}", s, 50.0 + i) for i, s in enumerate(seq[cut:])]
        sdir = _write_compacted_journal(tmp_path, sid, prefix, resident)
        expected = _eager_profile_trust(sdir)
        cache_path = prefix_cache.cache_path_for_session_dir(sdir)
        assert cache_path is not None

        # Cold binary
        with closing(Transcript(sdir)) as cold:
            assert cold.has_prefix is True
            got = _trust_of(cold)
            assert got is expected, f"trial={trial} cold mismatch seq={seq} cut={cut}"
            assert cold.full_materialisations == 0
        assert flush_pending_prefix_saves(5.0)

        # Warm new-v1
        with closing(Transcript(sdir)) as warm:
            got = _trust_of(warm)
            assert got is expected, f"trial={trial} warm mismatch seq={seq} cut={cut}"
            assert warm.full_materialisations == 0

        # Warm old-v1
        _strip_optional_v1_folds(cache_path)
        with closing(Transcript(sdir)) as old:
            assert old.prefix_profile_trust_fold() is None
            got = _trust_of(old)
            assert got is expected, f"trial={trial} old-v1 mismatch seq={seq} cut={cut}"
            assert old.full_materialisations == 0

    # Also verify the text-loader fallback (_load_rows) computes the exact same fold.
    sdir_txt = _write_compacted_journal(
        tmp_path,
        "text-loader",
        [
            _make_symbol_entry("p0", "untrusted_remote", 10.0),
            _make_symbol_entry("p1", "corrupt_assistant", 11.0),
            _make_symbol_entry("p2", "owner", 12.0),
        ],
        [_make_symbol_entry("r0", "tool", 50.0)],
    )
    expected_txt = _eager_profile_trust(sdir_txt)
    assert expected_txt is True  # corrupt_assistant did NOT clear untrusted_since_assistant
    with monkeypatch.context() as mp:
        mp.setattr(Transcript, "_try_fast_binary_open", lambda self: False)
        with closing(Transcript(sdir_txt)) as txt_tr:
            assert txt_tr.has_prefix is True
            assert txt_tr.prefix_profile_trust_fold() is not None
            got_txt = _trust_of(txt_tr)
            assert got_txt is expected_txt
            assert txt_tr.full_materialisations == 0


def test_profile_trust_old_v1_zero_disk_reads_when_latest_record_is_tainted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older v1 sidecar with latest profile_trust=True/corrupt returns True with 0 disk reads."""
    for name, details in (("true", {"untrusted": True}), ("corrupt", {"untrusted": 1})):
        sdir = _write_compacted_journal(
            tmp_path,
            f"old-pt-{name}",
            [
                _custom_entry("pt0", PROFILE_TRUST_CUSTOM_TYPE, details, ts=10.0),
                *(_msg_entry(f"t{i}", "tool", "x", ts=11.0 + i) for i in range(25)),
            ],
            [_msg_entry("r0", "assistant", "ok", ts=100.0)],
        )
        with closing(Transcript(sdir)):
            pass
        assert flush_pending_prefix_saves(5.0)
        cache_path = prefix_cache.cache_path_for_session_dir(sdir)
        assert cache_path is not None
        _strip_optional_v1_folds(cache_path)

        with closing(Transcript(sdir)) as old, monkeypatch.context() as mp:
            assert old.prefix_profile_trust_fold() is None
            decoded = _track_decoded_rows(mp)
            assert _trust_of(old) is True
            assert decoded == []
            assert old.full_materialisations == 0


# ---------------------------------------------------------------------------
# 2. _reconstruct_input_driver: parity, 0-read fast path & bounded old-v1 fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "prefix_rows", "resident_rows", "expected_driver", "old_v1_expect_zero_reads"),
    [
        (
            "attn_newer_than_user",
            [
                _msg_entry("u0", "user", "a", provider_payload={INPUT_SURFACE_KEY: "tui"}),
                _msg_entry("t0", "tool", "ok"),
                _custom_entry("a0", ATTENTION_CUSTOM_TYPE, {"origin": "mobile"}),
                _msg_entry("t1", "tool", "ok"),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "mobile",
            True,  # latest_user idx <= attn_idx -> 0 disk reads even on old-v1!
        ),
        (
            "stamped_user_newer_than_attn",
            [
                _custom_entry("a0", ATTENTION_CUSTOM_TYPE, {"origin": "desktop"}),
                _msg_entry("t0", "tool", "ok"),
                _msg_entry("u1", "user", "phone", provider_payload={INPUT_SURFACE_KEY: "mobile"}),
                _msg_entry("t1", "tool", "ok"),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "mobile",
            False,
        ),
        (
            "unstamped_user_newer_than_attn_falls_back_to_attn",
            [
                _msg_entry("u0", "user", "old", provider_payload={INPUT_SURFACE_KEY: "tui"}),
                _custom_entry("a0", ATTENTION_CUSTOM_TYPE, {"origin": "desktop"}),
                _msg_entry("u1", "user", "unstamped"),
                _msg_entry("t1", "tool", "ok"),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "desktop",
            False,
        ),
        (
            "corrupt_and_unknown_origin_skipped",
            [
                _msg_entry("u0", "user", "first", provider_payload={INPUT_SURFACE_KEY: "remote"}),
                _custom_entry("a0", ATTENTION_CUSTOM_TYPE, {"origin": "invalid_surface"}),
                _custom_entry("a1", ATTENTION_CUSTOM_TYPE, {"origin": 42}),
                _custom_entry("a2", ATTENTION_CUSTOM_TYPE, "not-a-dict"),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "remote",
            False,
        ),
        (
            "legacy_pre_adr0009_no_stamps",
            [
                _msg_entry("u0", "user", "legacy prompt"),
                _msg_entry("a0", "assistant", "legacy reply"),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "unknown",
            False,
        ),
        (
            "no_users_only_attn",
            [
                _msg_entry("a0", "assistant", "hello"),
                _custom_entry("at0", ATTENTION_CUSTOM_TYPE, {"origin": "tui"}),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "tui",
            True,
        ),
        (
            "no_users_no_attn",
            [_msg_entry("a0", "assistant", "hello")],
            [_msg_entry("r0", "assistant", "ok")],
            "unknown",
            True,
        ),
        (
            "custom_message_with_user_role_stamped",
            [
                _custom_msg_entry(
                    "cm0",
                    "wake_prompt",
                    attribution="user",
                    extra={
                        "role": "user",
                        "provider_payload": {INPUT_SURFACE_KEY: "mobile"},
                    },
                ),
            ],
            [_msg_entry("r0", "assistant", "ok")],
            "mobile",
            False,
        ),
        (
            "resident_stamp_wins_over_prefix",
            [_custom_entry("at0", ATTENTION_CUSTOM_TYPE, {"origin": "mobile"})],
            [_msg_entry("r0", "user", "desk", provider_payload={INPUT_SURFACE_KEY: "desktop"})],
            "desktop",
            True,
        ),
    ],
)
def test_input_driver_parity_across_all_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    prefix_rows: list[TranscriptEntry],
    resident_rows: list[TranscriptEntry],
    expected_driver: str,
    old_v1_expect_zero_reads: bool,
) -> None:
    sdir = _write_compacted_journal(tmp_path, f"drv-{name}", prefix_rows, resident_rows)
    assert _eager_input_driver(sdir) == expected_driver
    cache_path = prefix_cache.cache_path_for_session_dir(sdir)
    assert cache_path is not None

    # Cold open: O(1) fold -> 0 prefix disk reads
    with closing(Transcript(sdir)) as cold, monkeypatch.context() as mp:
        decoded = _track_decoded_rows(mp)
        assert _driver_of(cold) == expected_driver
        assert decoded == []
        assert cold.full_materialisations == 0
    assert flush_pending_prefix_saves(5.0)

    # Warm new-v1 sidecar: O(1) fold -> 0 prefix disk reads
    with closing(Transcript(sdir)) as warm, monkeypatch.context() as mp:
        decoded = _track_decoded_rows(mp)
        assert _driver_of(warm) == expected_driver
        assert decoded == []
        assert warm.full_materialisations == 0

    # Warm older-v1 sidecar: bounded fallback, 0 full materialisations
    _strip_optional_v1_folds(cache_path)
    with closing(Transcript(sdir)) as old, monkeypatch.context() as mp:
        decoded = _track_decoded_rows(mp)
        assert _driver_of(old) == expected_driver
        assert old.full_materialisations == 0
        if old_v1_expect_zero_reads:
            assert decoded == []
        elif name == "unstamped_user_newer_than_attn_falls_back_to_attn":
            # Must NOT read u0 (at index < attn_idx)!
            assert "u0" not in decoded


def test_duck_typed_doubles_preserve_compatibility() -> None:
    """Non-Transcript test doubles without new helpers keep working identically."""

    class _Double:
        has_prefix = True
        prefix_rows = 2

        def __init__(self, pre: list[TranscriptEntry], live: list[TranscriptEntry]) -> None:
            self._pre = pre
            self._live = live

        def live_entries(self) -> list[TranscriptEntry]:
            return list(self._live)

        def entries(self) -> list[TranscriptEntry]:
            return [*self._pre, *self._live]

    pre = [
        _custom_entry("pt0", PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": True}, ts=10.0),
        _msg_entry("u0", "user", "hi", ts=200.0, provider_payload={INPUT_SURFACE_KEY: "mobile"}),
    ]
    live = [_msg_entry("a0", "assistant", "ok", ts=300.0)]
    dbl = _Double(pre, live)
    assert _trust_of(dbl) is True
    assert _driver_of(dbl) == "mobile"
    assert [r.id for r in _patience_of(dbl, 150_000)] == ["pt0", "u0", "a0"]
    assert [r.id for r in _patience_of(dbl, 350_000)] == ["a0"]


# ---------------------------------------------------------------------------
# 3. _patience_rows / entries_since_ms: parity & bounded prefix slice
# ---------------------------------------------------------------------------


def test_patience_rows_compaction_inside_and_before_window_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = [
        _msg_entry("u_very_old", "user", "ancient", ts=100.0),
        _msg_entry("u_exact_cutoff", "user", "boundary", ts=200.0),
        _msg_entry("u_zero_ts", "user", "zero ts", ts=0.0),
        _msg_entry("u_in_window", "user", "recent reply", ts=250.0),
        _custom_msg_entry(
            "fire_in_window",
            "wake_prompt",
            attribution="user",
            details={"kind": "patience", "hidden": True, "episode_id": "p1", "attempt": 1},
            ts=260.0,
        ),
    ]
    resident = [
        _msg_entry("a_anchor", "assistant", "ok", ts=300.0),
        _compaction_entry("c0", "a_anchor", ts=301.0),
        _msg_entry("a_zero", "assistant", "zero", ts=0.0),
    ]
    sdir = _write_compacted_journal(tmp_path, "pat-window", prefix, resident)

    with closing(Transcript(sdir)) as tr:
        assert tr.has_prefix is True
        stub = SimpleNamespace(_transcript=tr)

        # Case 1: cutoff_ms == 200_000 (exact boundary on u_exact_cutoff).
        # Must NOT read u_very_old or u_exact_cutoff; must read u_zero_ts..fire_in_window.
        with monkeypatch.context() as mp:
            decoded = _track_decoded_rows(mp)
            rows = Session._patience_rows(stub, 200_000)  # type: ignore[arg-type]
            assert decoded == ["u_zero_ts", "u_in_window", "fire_in_window"]
            assert patience.scan_entries(rows, cutoff_ms=200_000) == _eager_patience_facts(
                sdir, 200_000
            )
            assert tr.full_materialisations == 0

        # Case 2: compaction BEFORE patience window (resident a_anchor ts=300s <= cutoff 300s).
        with monkeypatch.context() as mp:
            decoded = _track_decoded_rows(mp)
            rows = Session._patience_rows(stub, 300_000)  # type: ignore[arg-type]
            assert decoded == []
            assert patience.scan_entries(rows, cutoff_ms=300_000) == _eager_patience_facts(
                sdir, 300_000
            )
            assert tr.full_materialisations == 0

        # Case 3: cutoff_ms == 260_000 (resident > cutoff, last prefix row == cutoff -> 0 reads).
        with monkeypatch.context() as mp:
            decoded = _track_decoded_rows(mp)
            rows = _patience_of(tr, 260_000)
            assert decoded == []
            assert patience.scan_entries(rows, cutoff_ms=260_000) == _eager_patience_facts(
                sdir, 260_000
            )
            assert tr.full_materialisations == 0

        # Case 4: cutoff_ms == 50_000 (older than all rows -> slice read, 0 materialisations).
        rows = _patience_of(tr, 50_000)
        assert patience.scan_entries(rows, cutoff_ms=50_000) == _eager_patience_facts(sdir, 50_000)
        assert tr.full_materialisations == 0

        # Case 5: empty resident suffix with prefix -> still returns exact in-window prefix slice.
        tr._entries = []
        with monkeypatch.context() as mp:
            decoded = _track_decoded_rows(mp)
            rows = entries_since_ms(tr, 200_000)
            assert [r.id for r in rows] == ["u_zero_ts", "u_in_window", "fire_in_window"]
            assert decoded == ["u_zero_ts", "u_in_window", "fire_in_window"]
            assert tr.full_materialisations == 0


# ---------------------------------------------------------------------------
# 4. Corrupt/stale sidecar validation, fail-closed errors & compact_file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"profile_trust_fold": None},
        {"profile_trust_fold": []},
        {"profile_trust_fold": {"has_record": True}},
        {
            "profile_trust_fold": {
                "has_record": True,
                "record_tainted": False,
                "untrusted_since_assistant": False,
                "legacy_tainted": False,
                "extra": True,
            }
        },
        {
            "profile_trust_fold": {
                "has_record": 1,  # int, not bool!
                "record_tainted": False,
                "untrusted_since_assistant": False,
                "legacy_tainted": False,
            }
        },
        {
            "profile_trust_fold": {
                "has_record": False,
                "record_tainted": True,  # impossible invariant
                "untrusted_since_assistant": False,
                "legacy_tainted": False,
            }
        },
        {
            "profile_trust_fold": {
                "has_record": False,
                "record_tainted": False,
                "untrusted_since_assistant": True,
                "legacy_tainted": False,  # impossible invariant (u => L)
            }
        },
        {"input_driver_known": "yes", "input_driver": "tui"},
        {"input_driver_known": True, "input_driver": "bogus_surface"},
        {"input_driver_known": True, "input_driver": 123},
        {"input_driver_known": False, "input_driver": "tui"},
        {"_drop_known_only": True, "input_driver": "tui"},
        {"_drop_driver_only": True, "input_driver_known": True},
    ],
)
def test_corrupt_optional_meta_fields_fail_closed_to_cold_scan(
    tmp_path: Path, bad_patch: dict[str, Any]
) -> None:
    sdir = _write_compacted_journal(
        tmp_path,
        "corrupt-meta",
        [
            _msg_entry("u0", "user", "ok", provider_payload={INPUT_SURFACE_KEY: "mobile"}),
            _custom_entry("pt0", PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": False}),
        ],
        [_msg_entry("a0", "assistant", "done")],
    )
    with closing(Transcript(sdir)):
        pass
    assert flush_pending_prefix_saves(5.0)
    cache_path = prefix_cache.cache_path_for_session_dir(sdir)
    assert cache_path is not None

    def _corrupt(meta: dict[str, Any]) -> None:
        patch = dict(bad_patch)
        if patch.pop("_drop_known_only", False):
            meta.pop("input_driver_known", None)
        if patch.pop("_drop_driver_only", False):
            meta.pop("input_driver", None)
        meta.update(patch)

    _rewrite_sidecar_meta(cache_path, _corrupt)
    mismatches_before = prefix_cache.mismatch_count
    with (sdir / "transcript.jsonl").open("rb") as fh:
        st = (sdir / "transcript.jsonl").stat()
        assert prefix_cache.load_prefix_cache(cache_path, fh, st) is None
    assert prefix_cache.mismatch_count == mismatches_before + 1

    # Opening Transcript recovers cleanly via cold scan with exact answers.
    with closing(Transcript(sdir)) as recovered:
        assert recovered.has_prefix is True
        assert recovered.prefix_profile_trust_fold() == ProfileTrustFold(
            has_record=True,
            record_tainted=False,
            untrusted_since_assistant=False,
            legacy_tainted=False,
        )
        assert _trust_of(recovered) is False
        assert _driver_of(recovered) == "mobile"
        assert recovered.full_materialisations == 0


def test_stale_prefix_during_old_v1_fallback_fails_closed(tmp_path: Path) -> None:
    """_StalePrefix during fallback streaming: profile_trust -> True, input_driver -> 'unknown'."""
    sdir = _write_compacted_journal(
        tmp_path,
        "stale-fallback",
        [
            _custom_entry("pt0", PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": False}, ts=10.0),
            _msg_entry("u0", "user", "hi", ts=11.0, provider_payload={INPUT_SURFACE_KEY: "mobile"}),
            _msg_entry("t0", "tool", "res", ts=12.0),
        ],
        [_msg_entry("a0", "assistant", "ok", ts=100.0)],
    )
    with closing(Transcript(sdir)):
        pass
    assert flush_pending_prefix_saves(5.0)
    cache_path = prefix_cache.cache_path_for_session_dir(sdir)
    assert cache_path is not None
    _strip_optional_v1_folds(cache_path)

    with closing(Transcript(sdir)) as old:
        assert old.prefix_profile_trust_fold() is None
        # Mutate the journal on disk so streaming prefix rows raises _StalePrefix.
        jpath = sdir / "transcript.jsonl"
        jpath.write_bytes(jpath.read_bytes().replace(b'"t0"', b'"XX"').replace(b'"u0"', b'"YY"'))
        stub = SimpleNamespace(_transcript=old)
        assert Session._reconstruct_profile_trust(stub) is True  # type: ignore[arg-type]
        assert Session._reconstruct_input_driver(stub) == "unknown"  # type: ignore[arg-type]
        assert old.full_materialisations == 0


@pytest.mark.asyncio
async def test_compact_file_preserves_new_v1_folds_and_does_not_fabricate_on_old_v1(
    tmp_path: Path,
) -> None:
    """Filtered sidecar rewrite preserves known folds and omits unknown ones."""
    for mode in ("new_v1", "old_v1"):
        sdir = _write_compacted_journal(
            tmp_path,
            f"compact-{mode}",
            [
                _custom_entry("todo0", "todo_snapshot", {"items": ["a" * 500]}, ts=10.0),
                _msg_entry(
                    "u0",
                    "user",
                    "hi",
                    ts=11.0,
                    provider_payload={INPUT_SURFACE_KEY: "desktop", REMOTE_PROMPT_KEY: True},
                ),
                _custom_entry("todo1", "todo_snapshot", {"items": ["b"]}, ts=12.0),
            ],
            [_msg_entry("a0", "assistant", "ok", ts=100.0)],
        )
        # First open writes the new-v1 sidecar.
        with closing(Transcript(sdir)):
            pass
        assert flush_pending_prefix_saves(5.0)
        cache_path = prefix_cache.cache_path_for_session_dir(sdir)
        assert cache_path is not None
        if mode == "old_v1":
            _strip_optional_v1_folds(cache_path)

        with closing(Transcript(sdir)) as tr:
            assert tr.has_prefix is True
            reclaimed = await tr.compact_file(min_reclaim_bytes=1)
            assert reclaimed > 0

        # Reload sidecar and verify exact preservation / non-fabrication.
        with closing(Transcript(sdir)) as after:
            if mode == "new_v1":
                assert after.prefix_profile_trust_fold() == ProfileTrustFold(
                    has_record=False,
                    record_tainted=False,
                    untrusted_since_assistant=True,
                    legacy_tainted=True,
                )
                assert after._prefix is not None
                assert after._prefix.input_driver_known is True
                assert after._prefix.input_driver == "desktop"
            else:
                # Must NOT have fabricated known=True/driver=None or clean fold!
                assert after.prefix_profile_trust_fold() is None
                assert after._prefix is not None
                assert after._prefix.input_driver_known is False
            stub = SimpleNamespace(_transcript=after)
            assert Session._reconstruct_profile_trust(stub) is True  # type: ignore[arg-type]
            assert Session._reconstruct_input_driver(stub) == "desktop"  # type: ignore[arg-type]
            assert after.full_materialisations == 0


# ---------------------------------------------------------------------------
# 5. Scale proof + real Session end-to-end verification (6,000+ prefix rows)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scale_6000_prefix_rows_real_session_zero_materialisations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6,000+ prefix tool rows behind compaction: 0 materialisations & near-0 row decodes."""
    prefix: list[TranscriptEntry] = [
        _msg_entry("u0", "user", "start", ts=100.0, provider_payload={INPUT_SURFACE_KEY: "mobile"}),
        _custom_entry("pt0", PROFILE_TRUST_CUSTOM_TYPE, {"untrusted": False}, ts=101.0),
    ]
    prefix.extend(_msg_entry(f"t{i}", "tool", "payload", ts=102.0 + i * 0.01) for i in range(6050))
    prefix.append(_msg_entry("u_recent", "user", "still in patience window", ts=995.0))
    prefix.append(_msg_entry("a_recent", "assistant", "working", ts=996.0))
    resident = [
        _msg_entry("a_anchor", "assistant", "kept", ts=1000.0),
        _compaction_entry("c_main", "a_anchor", ts=1001.0),
    ]
    sdir = _write_compacted_journal(tmp_path, "scale-6k", prefix, resident)

    # First boot: cold open -> saves new-v1 sidecar. Second boot: warm new-v1 sidecar.
    for phase in ("cold", "warm"):
        tr = Transcript(sdir)
        assert tr.has_prefix is True
        assert tr.prefix_rows == len(prefix)
        session = Session(
            model=MODEL,
            model_source="config",
            stream_fn=ScriptedStream([text_turn("ok")]),
            tools=[],
            transcript=tr,
            system_blocks_provider=lambda: [],
            session_id="scale-6k",
            cwd=str(tmp_path),
        )
        try:
            with monkeypatch.context() as mp:
                decoded = _track_decoded_rows(mp)
                assert session._profile_episode_tainted() is False
                assert session._run_origin() == "mobile"
                assert decoded == [], f"{phase}: trust+driver must do 0 prefix disk reads"

                # Patience window cuts at 990s: only u_recent (995s) and a_recent (996s) lie inside.
                rows = session._patience_rows(990_000)
                assert decoded == ["u_recent", "a_recent"], f"{phase}: unexpected reads {decoded}"
                facts = patience.scan_entries(rows, cutoff_ms=990_000)
                assert facts.last_inbound_ms == 995_000
                assert tr.full_materialisations == 0
        finally:
            await session.dispose()
        assert flush_pending_prefix_saves(5.0)


def test_text_loader_fallback_produces_identical_prefix_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``_try_fast_binary_open`` falls back to text ``_load_rows``, folds stay exact."""
    prefix = [
        _msg_entry("u0", "user", "hi", ts=10.0, provider_payload={INPUT_SURFACE_KEY: "desktop"}),
        _msg_entry("a0", "assistant", "ok", ts=11.0),
        _custom_msg_entry("p0", "peer_message", details={"text": "remote"}, ts=12.0),
    ]
    resident = [
        _msg_entry("a_anchor", "assistant", "kept", ts=20.0),
        _compaction_entry("c_main", "a_anchor", ts=21.0),
    ]
    sdir = _write_compacted_journal(tmp_path, "text-loader-fold", prefix, resident)

    monkeypatch.setattr(Transcript, "_try_fast_binary_open", lambda self: False)
    with closing(Transcript(sdir)) as tr:
        assert tr.has_prefix is True
        assert tr.prefix_profile_trust_fold() == ProfileTrustFold(
            has_record=False,
            record_tainted=False,
            untrusted_since_assistant=True,
            legacy_tainted=True,
        )
        decoded = _track_decoded_rows(monkeypatch)
        assert _trust_of(tr) is True
        assert _driver_of(tr) == "desktop"
        assert decoded == []
        assert tr.full_materialisations == 0
