"""Phase 10 regressions: file provenance, GC/residue, projects, compression, auth backoff."""

from __future__ import annotations

import json
import logging
import os
import stat
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from local_operator import session_factory
from local_operator.agents import AgentRegistry
from local_operator.aida import proactive
from local_operator.config import ConfigManager
from local_operator.harness.types import (
    AgentTool,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
)
from local_operator.network import identity, store
from local_operator.projects import (
    ProjectEdit,
    ProjectRegistry,
    active_projects_fingerprint,
)
from local_operator.session import compression
from local_operator.session import file_provenance as F
from local_operator.session import prefix_cache
from local_operator.session.attention import ATTENTION_CUSTOM_TYPE
from local_operator.session.model_selection import (
    SELECTED_MODEL_CUSTOM_TYPE,
    SELECTION_VERSION,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript, flush_pending_prefix_saves
from local_operator.skills.discovery import Skill
from local_operator.skills.embeddings import (
    EMBED_AUTH_BACKOFF_TTL_S,
    ApiEmbedder,
    EmbeddingAuthError,
    LocalEmbedder,
    is_embedding_auth_backed_off,
    record_embedding_auth_backoff,
)
from local_operator.skills.index import SkillIndex


def _make_provenance_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "config"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("HOME", str(tmp_path))
    owner = identity.load_or_mint(root)
    directory = root / "sessions" / "p10123456789"
    transcript = Transcript(directory, defer_materialise=True)
    provenance = F.OwnerProvenance(transcript, config_root=root, cwd=work, home=tmp_path)
    return root, work, directory, transcript, provenance, owner


# ---------------------------------------------------------------------------
# 1. file_provenance & network/store: zero-fsync reads, empty fast-path, cache, offload, bounds
# ---------------------------------------------------------------------------


def test_empty_candidates_capture_makes_zero_disk_and_fsync_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, _work, _directory, transcript, provenance, _owner = _make_provenance_rig(
        tmp_path, monkeypatch
    )
    try:
        fsync_calls = 0
        orig_fsync = os.fsync

        def counting_fsync(fd: int) -> None:
            nonlocal fsync_calls
            fsync_calls += 1
            return orig_fsync(fd)

        monkeypatch.setattr(os, "fsync", counting_fsync)
        monkeypatch.setattr(
            F,
            "_capture_origin",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("_capture_origin called")),
        )
        monkeypatch.setattr(
            F,
            "_directory_identity",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("_directory_identity called")),
        )

        t1 = provenance.capture("tool_call", [])
        t2 = provenance.capture("assistant", ())
        t3 = provenance.admit("hello world with no file paths at all", "cmd-empty")

        assert fsync_calls == 0
        for ticket in (t1, t2, t3):
            assert ticket.files == ()
            assert ticket.unknown == ()
            assert ticket.context is None
    finally:
        transcript.close()


def test_failing_candidate_generator_still_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, work, _directory, transcript, provenance, _owner = _make_provenance_rig(
        tmp_path, monkeypatch
    )
    try:
        real = work / "ok.txt"
        real.write_text("hi")

        def broken_gen():
            yield F.Candidate(str(real), "literal")
            raise RuntimeError("parser exploded")

        ticket = provenance.capture("user", broken_gen())
        assert ticket.files == ()
        assert ticket.unknown == ("file_provenance_capture_unavailable",)
    finally:
        transcript.close()


def test_read_private_json_verified_enforces_security_invariants_without_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "meta.json"
    target.write_text(json.dumps({"schema": 1, "ok": True}), encoding="utf-8")
    os.chmod(target, 0o600)

    fsync_calls = 0
    orig_fsync = os.fsync

    def counting_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        return orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)

    assert store._read_private_json_verified(target) == {"schema": 1, "ok": True}
    assert fsync_calls == 0

    assert store._read_private_json_durable(target) == {"schema": 1, "ok": True}
    assert fsync_calls >= 2  # file + parent dir

    # Symlink rejected
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        store._read_private_json_verified(link)
    link.unlink()

    # Group/world readable mode rejected
    os.chmod(target, 0o644)
    with pytest.raises(OSError, match="file_device_state_unconfirmed"):
        store._read_private_json_verified(target)
    os.chmod(target, 0o600)

    # Hardlink (st_nlink == 2) rejected
    alias = tmp_path / "alias.json"
    os.link(target, alias)
    try:
        with pytest.raises(OSError, match="file_device_state_unconfirmed"):
            store._read_private_json_verified(target)
    finally:
        alias.unlink()

    # Duplicate keys rejected
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    os.chmod(dup, 0o600)
    with pytest.raises(ValueError, match="file_device_state_duplicate_key"):
        store._read_private_json_verified(dup)

    # Byte limit enforced
    with pytest.raises(ValueError, match="file_device_state_over_limit"):
        store._read_private_json_verified(target, max_bytes=4)


@pytest.mark.asyncio
async def test_origin_cache_avoids_repeated_walks_and_invalidates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, work, directory, transcript, provenance, _owner = _make_provenance_rig(
        tmp_path, monkeypatch
    )
    try:
        target = work / "report.txt"
        target.write_text("payload")
        first_msg = Message.user(str(target))
        provenance.bind(first_msg.id, provenance.capture("user", F.text_candidates(str(target))))
        await transcript.append_messages([first_msg], _file_captures=provenance.take([first_msg]))
        receipt = transcript.latest_custom("file_provenance_v1")
        assert receipt is not None
        opaque = receipt["proofs"][0]["id"]

        origin_calls = 0
        orig_capture_origin = F._capture_origin

        def counting_origin(tr: Any, cfg: Path) -> F.FrozenOrigin:
            nonlocal origin_calls
            origin_calls += 1
            return orig_capture_origin(tr, cfg)

        fsync_calls = 0
        orig_fsync = os.fsync

        def counting_fsync(fd: int) -> None:
            nonlocal fsync_calls
            fsync_calls += 1
            return orig_fsync(fd)

        monkeypatch.setattr(F, "_capture_origin", counting_origin)
        monkeypatch.setattr(os, "fsync", counting_fsync)

        # First non-empty capture after initialization populates the stat-keyed cache.
        t1 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        assert len(t1.files) == 1
        assert origin_calls == 1
        assert fsync_calls == 0

        # Consecutive non-empty capture reuses cached FrozenOrigin (0 walks, 0 fsync).
        t2 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        assert len(t2.files) == 1
        assert t2.context == t1.context
        assert origin_calls == 1
        assert fsync_calls == 0

        # lookup_proof reads authoritatively from disk with 0 fsyncs.
        proof = F.lookup_proof(root, directory.name, opaque)
        assert proof is not None and proof["state"] == "committed"
        assert fsync_calls == 0

        # Rotating the identity invalidates the origin cache immediately.
        replacement = identity.mint(work / "replacement")
        identity.save(replacement, root)
        t3 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        assert origin_calls == 2
        assert t3.context is None  # meta.json owner mismatch fails closed
    finally:
        transcript.close()


@pytest.mark.asyncio
async def test_file_provenance_hook_offloads_to_thread_and_cleans_up_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, work, directory, transcript, _provenance, _owner = _make_provenance_rig(
        tmp_path, monkeypatch
    )
    target = work / "written.txt"
    capture_threads: list[tuple[str, threading.Thread]] = []
    loop_thread = threading.current_thread()
    orig_capture = F.OwnerProvenance.capture

    def recording_capture(self: F.OwnerProvenance, source: str, candidates: Any, **kwargs: Any):
        mat = list(candidates)
        if mat:
            capture_threads.append((source, threading.current_thread()))
        return orig_capture(self, source, mat, **kwargs)

    monkeypatch.setattr(F.OwnerProvenance, "capture", recording_capture)

    async def execute(call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _ctx: Any):
        Path(args["path"]).write_text("from tool")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="write",
            content=[TextContent(text="ok")],
            details={"path": args["path"]},
        )

    tool = AgentTool(
        name="write",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=execute,
    )
    turns = iter(
        [
            [
                StreamToolCallDelta(
                    index=0,
                    id="call-1",
                    name="write",
                    argument_delta=json.dumps({"path": str(target)}),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta=f"Wrote {target}"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    def stream_fn(_req: Any, _sig: Any):
        events = next(turns)

        async def gen():
            for ev in events:
                yield ev

        return gen()

    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=100000),
        stream_fn=stream_fn,
        tools=[tool],
        transcript=transcript,
        cwd=str(work),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        await session.prompt("please write the output file")
        # All non-empty captures inside _file_provenance_hook ran off the loop thread.
        hook_sources = [t for src, t in capture_threads if src != "user"]
        assert hook_sources, "expected non-empty assistant/tool captures"
        assert all(t is not loop_thread for t in hook_sources)

        # Proof still minted durably on disk.
        proof_ids = [
            p["id"]
            for entry in transcript.entries()
            if entry.payload.get("custom_type") == F.RECEIPT
            for p in entry.payload["details"]["proofs"]
        ]
        assert proof_ids
        assert all(F.lookup_proof(root, directory.name, pid) is not None for pid in proof_ids)

        # Turn-end cleanup cleared all per-turn dicts.
        owner = session._file_owner()
        assert owner.calls == {}
        assert owner.native_calls == {}
        assert owner.call_sources == {}
        assert owner.call_references == {}
        assert owner.messages == {}

        # FIFO bound caps leaked admissions/messages if turns abort repeatedly.
        for idx in range(F._MAX_PENDING_ENTRIES + 25):
            owner.admit("plain text", f"aborted-{idx}")
        assert len(owner.admissions) <= F._MAX_PENDING_ENTRIES
    finally:
        await session.dispose()
        transcript.close()


# ---------------------------------------------------------------------------
# 2A. _PrefixSink.prefix_prunes, completion_attention collapse, residue release
# ---------------------------------------------------------------------------


def _jrow(entry_id: str, entry_type: str, payload: dict[str, Any], ts: float = 1.0) -> str:
    return json.dumps(
        {"id": entry_id, "ts": ts, "type": entry_type, "payload": payload},
        separators=(",", ":"),
    )


def _write_compacted_session_with_prunes(root: Path, sid: str) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    rows: list[str] = [
        _jrow(
            "sm0",
            "custom",
            {
                "custom_type": SELECTED_MODEL_CUSTOM_TYPE,
                "details": {"selector": "test/m", "version": SELECTION_VERSION},
            },
            ts=1.0,
        ),
        _jrow(
            "u0",
            "message",
            {"role": "user", "content": [{"type": "text", "text": "early"}]},
            ts=2.0,
        ),
        _jrow(
            "a0",
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input": 100, "output": 10, "context_tokens": 100},
            },
            ts=3.0,
        ),
    ]
    # 40 historical completion_attention markers before the cut.
    for idx in range(40):
        origin = "desktop" if idx < 39 else "mobile"
        rows.append(
            _jrow(
                f"att{idx}",
                "custom",
                {"custom_type": ATTENTION_CUSTOM_TYPE, "details": {"origin": origin}},
                ts=10.0 + idx,
            )
        )
    # Prefix prune targeting a kept suffix tool row + another targeting a prefix row.
    rows.append(
        _jrow(
            "p_suffix",
            "prune",
            {"target": "k_tool", "notice": "[pruned-from-prefix]"},
            ts=60.0,
        )
    )
    rows.append(
        _jrow(
            "p_old",
            "prune",
            {"target": "t_old", "notice": "[pruned-old]"},
            ts=61.0,
        )
    )
    # Kept suffix starting at anchor k0.
    rows.extend(
        [
            _jrow(
                "k0",
                "message",
                {"role": "user", "content": [{"type": "text", "text": "kept user"}]},
                ts=100.0,
            ),
            _jrow(
                "k_asst",
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "calling tool"}],
                    "tool_calls": [{"id": "tc1", "name": "read", "arguments": {"path": "x"}}],
                    "usage": {"input": 120, "output": 20, "context_tokens": 120},
                },
                ts=101.0,
            ),
            _jrow(
                "k_tool",
                "message",
                {
                    "role": "tool",
                    "tool_call_id": "tc1",
                    "tool_name": "read",
                    "content": [{"type": "text", "text": "HUGE ORIGINAL TOOL OUTPUT"}],
                },
                ts=102.0,
            ),
            _jrow(
                "c1",
                "compaction",
                {"summary": "compacted prefix", "first_kept_entry_id": "k0", "tokens_before": 500},
                ts=103.0,
            ),
            _jrow(
                "u_tail",
                "message",
                {"role": "user", "content": [{"type": "text", "text": "after compaction"}]},
                ts=104.0,
            ),
        ]
    )
    (sdir / "transcript.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return sdir


def _rewrite_sidecar_meta(cache_path: Path, mutate: Any) -> None:
    import struct

    raw = cache_path.read_bytes()
    magic_len = len(prefix_cache._MAGIC)
    (hdr_len,) = struct.unpack_from("<I", raw, magic_len)
    body_start = magic_len + 4 + hdr_len
    hdr = json.loads(raw[magic_len + 4 : body_start])

    pos = body_start
    off_bytes = raw[pos : pos + hdr["offsets_len"]]
    pos += hdr["offsets_len"]
    len_bytes = raw[pos : pos + hdr["lengths_len"]]
    pos += hdr["lengths_len"]
    ts_bytes = raw[pos : pos + hdr["ts_len"]]
    pos += hdr["ts_len"]
    ids_z = raw[pos : pos + hdr["ids_z_len"]]
    pos += hdr["ids_z_len"]
    meta_z = raw[pos : pos + hdr["meta_z_len"]]
    pos += hdr["meta_z_len"]
    res_z = raw[pos : pos + hdr["residue_z_len"]]

    meta = json.loads(zlib.decompress(meta_z))
    mutate(meta)
    new_meta_z = zlib.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"), 1)
    hdr["meta_z_len"] = len(new_meta_z)
    crc = 0
    for part in (off_bytes, len_bytes, ts_bytes, ids_z, new_meta_z, res_z):
        crc = zlib.crc32(part, crc)
    hdr["body_crc32"] = crc & 0xFFFFFFFF
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    cache_path.write_bytes(
        b"".join(
            (
                prefix_cache._MAGIC,
                struct.pack("<I", len(hdr_bytes)),
                hdr_bytes,
                off_bytes,
                len_bytes,
                ts_bytes,
                ids_z,
                new_meta_z,
                res_z,
            )
        )
    )


def test_build_llm_history_with_prefix_prunes_never_decodes_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _write_compacted_session_with_prunes(tmp_path, "p10-prefix-prunes")
    # Cold open writes witnessed sidecar with prefix_prunes & collapsed completion_attention.
    with closing(Transcript(sdir)) as cold:
        assert cold.has_prefix
        assert cold._prefix is not None
        assert cold._prefix.prefix_prunes == {
            "k_tool": "[pruned-from-prefix]",
            "t_old": "[pruned-old]",
        }
        # 40 historical completion_attention rows collapsed to 1 newest valid row.
        attn_rows = [
            e for e in cold._prefix.residue if e.payload.get("custom_type") == ATTENTION_CUSTOM_TYPE
        ]
        assert len(attn_rows) == 1
        assert attn_rows[0].id == "att39"
    assert flush_pending_prefix_saves(5.0)

    # Build eager reference.
    Transcript._force_eager = True
    try:
        with closing(Transcript(sdir)) as eager:
            eager_history = [m.model_dump_json() for m in eager.build_llm_history()]
            eager_prunes = eager.pending_prunes()
    finally:
        Transcript._force_eager = False

    # Warm open from sidecar: build_llm_history & pending_prunes must NOT decode residue.
    decode_calls = 0
    orig_decode = prefix_cache.decode_residue_entries

    def counting_decode(*args: Any, **kwargs: Any) -> Any:
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(*args, **kwargs)

    monkeypatch.setattr(prefix_cache, "decode_residue_entries", counting_decode)

    with closing(Transcript(sdir)) as warm:
        assert warm.has_prefix
        assert warm._prefix is not None
        assert warm._prefix._residue_cache is None
        assert warm._prefix.prefix_prunes_known is True

        warm_history = [m.model_dump_json() for m in warm.build_llm_history()]
        warm_prunes = warm.pending_prunes()

        assert decode_calls == 0
        assert warm._prefix._residue_cache is None
        assert warm_history == eager_history
        assert warm_prunes == eager_prunes
        assert any("[pruned-from-prefix]" in row for row in warm_history)
        assert not any("HUGE ORIGINAL TOOL OUTPUT" in row for row in warm_history)


def test_legacy_v1_sidecar_without_prefix_prunes_does_not_pin_residue_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _write_compacted_session_with_prunes(tmp_path, "p10-legacy-prunes")
    with closing(Transcript(sdir)):
        pass
    assert flush_pending_prefix_saves(5.0)
    cache_path = prefix_cache.cache_path_for_session_dir(sdir)
    assert cache_path is not None
    _rewrite_sidecar_meta(
        cache_path,
        lambda m: (m.pop("prefix_prunes_known", None), m.pop("prefix_prunes", None)),
    )

    decode_calls = 0
    orig_decode = prefix_cache.decode_residue_entries

    def counting_decode(*args: Any, **kwargs: Any) -> Any:
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(*args, **kwargs)

    monkeypatch.setattr(prefix_cache, "decode_residue_entries", counting_decode)

    with closing(Transcript(sdir)) as warm:
        assert warm.has_prefix and warm._prefix is not None
        assert warm._prefix.prefix_prunes_known is False
        assert warm._prefix._residue_cache is None

        history = [m.model_dump_json() for m in warm.build_llm_history()]
        assert any("[pruned-from-prefix]" in row for row in history)
        assert not any("HUGE ORIGINAL TOOL OUTPUT" in row for row in history)
        # Never pinned _residue_cache or instantiated TranscriptEntry list!
        assert decode_calls == 0
        assert warm._prefix._residue_cache is None


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"prefix_prunes_known": "yes", "prefix_prunes": {}},
        {"prefix_prunes_known": True},
        {"prefix_prunes_known": True, "prefix_prunes": ["not", "a", "dict"]},
        {"prefix_prunes_known": True, "prefix_prunes": {"k": 123}},
        {"prefix_prunes_known": False, "prefix_prunes": {"k": "v"}},
    ],
)
def test_corrupt_prefix_prunes_meta_fails_closed_to_cold_scan(
    tmp_path: Path, bad_patch: dict[str, Any]
) -> None:
    sdir = _write_compacted_session_with_prunes(tmp_path, "p10-corrupt-prunes")
    with closing(Transcript(sdir)):
        pass
    assert flush_pending_prefix_saves(5.0)
    cache_path = prefix_cache.cache_path_for_session_dir(sdir)
    assert cache_path is not None

    def _corrupt(meta: dict[str, Any]) -> None:
        meta.pop("prefix_prunes_known", None)
        meta.pop("prefix_prunes", None)
        meta.update(bad_patch)

    _rewrite_sidecar_meta(cache_path, _corrupt)
    with (sdir / "transcript.jsonl").open("rb") as fh:
        assert (
            prefix_cache.load_prefix_cache(cache_path, fh, (sdir / "transcript.jsonl").stat())
            is None
        )

    with closing(Transcript(sdir)) as recovered:
        assert recovered.has_prefix
        assert recovered.pending_prunes() == {
            "k_tool": "[pruned-from-prefix]",
            "t_old": "[pruned-old]",
        }


@pytest.mark.asyncio
async def test_session_boot_with_v2_selected_model_keeps_residue_compressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    sdir = _write_compacted_session_with_prunes(root, "p10-boot-residue")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("HOME", str(tmp_path))
    with closing(Transcript(sdir)):
        pass
    assert flush_pending_prefix_saves(5.0)

    decode_calls = 0
    orig_decode = prefix_cache.decode_residue_entries

    def counting_decode(*args: Any, **kwargs: Any) -> Any:
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(*args, **kwargs)

    monkeypatch.setattr(prefix_cache, "decode_residue_entries", counting_decode)

    def _noop_stream(_r: Any, _s: Any):
        async def _gen():
            if False:
                yield StreamEndEvent(stop_reason="stop")

        return _gen()

    transcript = Transcript(sdir)
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=100000),
        stream_fn=_noop_stream,
        tools=[],
        transcript=transcript,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        assert transcript.has_prefix and transcript._prefix is not None
        # Boot-time release drops decoded residue while keeping compressed zlib bytes.
        assert transcript._prefix._residue_cache is None
        assert transcript._prefix._residue_zlib is not None

        # Post-boot hot paths (history replay, prunes, model restore, input driver,
        # profile trust) must NEVER trigger decode_residue_entries().
        decode_calls = 0
        assert transcript.build_llm_history()
        assert transcript.pending_prunes() == {
            "k_tool": "[pruned-from-prefix]",
            "t_old": "[pruned-old]",
        }
        session._restore_selected_model()
        assert transcript.resolve_prefix_input_driver() == "mobile"
        assert transcript.prefix_profile_trust_fold() is not None
        assert decode_calls == 0
        assert transcript._prefix._residue_cache is None

        # Even if an explicit full projection reads residue later, release drops it.
        _ = transcript._prefix.residue
        assert transcript._prefix._residue_cache is not None
        transcript.release_prefix_residue_cache()
        assert transcript._prefix._residue_cache is None
        assert transcript._prefix._residue_zlib is not None
    finally:
        await session.dispose()
        transcript.close()


# ---------------------------------------------------------------------------
# 2B. ProjectRegistry(lazy=True, lite=True) & proactive._trigger_project_still_stale
# ---------------------------------------------------------------------------


def test_lazy_lite_project_registry_hydrates_full_and_preserves_fingerprint(
    tmp_path: Path,
) -> None:
    writer = ProjectRegistry(tmp_path)
    created = writer.create_project(ProjectEdit(name="alpha", description="First project"))
    writer.update_project(created.id, ProjectEdit(progress="update 1"), reporter="operator")
    writer.update_project(created.id, ProjectEdit(progress="update 2"), reporter="operator")
    full_from_writer = writer.get_project(created.id)
    assert len(full_from_writer.updates) == 2

    lite_reg = ProjectRegistry(tmp_path, lazy=True, lite=True)
    assert lite_reg._loaded is False

    # Addressed get_project hydrates full row without triggering full-page _load().
    hydrated = lite_reg.get_project(created.id)
    assert lite_reg._loaded is False
    assert hydrated._updates_omitted is False
    assert len(hydrated.updates) == 2

    # list_projects keeps lite rows with accurate _updates_count for fingerprints.
    listed = lite_reg.list_projects()
    assert len(listed) == 1
    assert listed[0]._updates_omitted is True
    assert listed[0].updates == []
    assert listed[0]._updates_count == 2
    assert active_projects_fingerprint(listed) == active_projects_fingerprint([full_from_writer])

    # get_project_by_name also hydrates full row.
    by_name = lite_reg.get_project_by_name("alpha")
    assert by_name is not None
    assert by_name._updates_omitted is False
    assert len(by_name.updates) == 2

    # Mutations on a lite registry preserve existing updates.
    updated = lite_reg.update_project(
        created.id, ProjectEdit(progress="update 3"), reporter="operator"
    ).project
    assert updated._updates_omitted is False
    assert len(updated.updates) == 3


def test_proactive_staleness_check_uses_lazy_lite_without_full_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = ProjectRegistry(tmp_path)
    proj = writer.create_project(ProjectEdit(name="stale-proj", description="test"))
    # Make project look old so progress_is_stale returns True.
    row_path = tmp_path / "projects" / f"{proj.id}.json"
    data = json.loads(row_path.read_text(encoding="utf-8"))
    old = time.time() - 7 * 86400
    data["created_at"] = old
    data["updated_at"] = old
    row_path.write_text(json.dumps(data), encoding="utf-8")

    load_calls = 0
    orig_load = ProjectRegistry._load

    def counting_load(self: ProjectRegistry, *args: Any, **kwargs: Any) -> Any:
        nonlocal load_calls
        load_calls += 1
        return orig_load(self, *args, **kwargs)

    monkeypatch.setattr(ProjectRegistry, "_load", counting_load)

    assert proactive._trigger_project_still_stale(tmp_path, proj.id) is True
    assert load_calls == 0


# ---------------------------------------------------------------------------
# 3. Startup compression freshness + budget & 900s maintenance stamp TTL
# ---------------------------------------------------------------------------


class _EnabledCompressionConfig:
    def get_nested_value(self, path: Any, default: Any = None) -> Any:
        return default


def test_compress_from_config_respects_freshness_and_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir(parents=True)
    run_calls = 0
    orig_run = compression.run_compression

    def counting_run(*args: Any, **kwargs: Any) -> compression.CompressionResult:
        nonlocal run_calls
        run_calls += 1
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(compression, "run_compression", counting_run)

    # First startup call runs and writes a fresh sweep stamp.
    first = compression.compress_from_config(
        _EnabledCompressionConfig(),
        tmp_path,
        budget_s=compression.SWEEP_BUDGET_S,
        respect_freshness=True,
    )
    assert first.skipped is None
    assert run_calls == 1

    # Second startup call within FRESH_SWEEP_S skips immediately.
    second = compression.compress_from_config(
        _EnabledCompressionConfig(),
        tmp_path,
        budget_s=compression.SWEEP_BUDGET_S,
        respect_freshness=True,
    )
    assert second.skipped == "sweep fresh"
    assert run_calls == 1

    # Explicit non-startup / default call (respect_freshness=False) still runs.
    third = compression.compress_from_config(_EnabledCompressionConfig(), tmp_path)
    assert third.skipped is None
    assert run_calls == 2

    # A budget-exhausted stamp is NOT considered fresh so backlog draining continues.
    compression._stamp_compression_sweep(sessions, budget_exhausted=True)
    fourth = compression.compress_from_config(
        _EnabledCompressionConfig(),
        tmp_path,
        budget_s=compression.SWEEP_BUDGET_S,
        respect_freshness=True,
    )
    assert fourth.skipped is None
    assert run_calls == 3


def test_store_maintenance_uses_900s_ttl_and_passes_compression_budget_and_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import resume as resume_mod
    from local_operator.analytics import backfill as analytics_backfill
    from local_operator.session import census as census_mod
    from local_operator.session import cleanup as cleanup_mod
    from local_operator.tools import group_reaper

    assert session_factory._STORE_MAINTENANCE_STAMP_TTL_SECONDS == 900.0

    seen_kwargs: dict[str, Any] = {}

    def fake_compress(*_args: Any, **kwargs: Any) -> compression.CompressionResult:
        seen_kwargs.update(kwargs)
        return compression.CompressionResult(skipped="test")

    monkeypatch.setattr(census_mod, "run_store_census", lambda *_a, **_k: None)
    monkeypatch.setattr(cleanup_mod, "cleanup_from_config", lambda *_a, **_k: None)
    monkeypatch.setattr(compression, "compress_from_config", fake_compress)
    monkeypatch.setattr(group_reaper, "sweep_orphan_groups", lambda *_a, **_k: None)
    monkeypatch.setattr(resume_mod, "backfill_session_origins", lambda *_a, **_k: 0)
    monkeypatch.setattr(resume_mod, "backfill_session_titles", lambda *_a, **_k: 0)
    monkeypatch.setattr(analytics_backfill, "backfill_analytics_session_names", lambda *_a, **_k: 0)
    monkeypatch.setattr(analytics_backfill, "backfill_analytics_session_daily", lambda *_a, **_k: 0)

    session_factory._run_store_maintenance(
        cast("ConfigManager", _EnabledCompressionConfig()), tmp_path, None
    )
    assert seen_kwargs["budget_s"] == compression.SWEEP_BUDGET_S
    assert seen_kwargs["respect_freshness"] is True


# ---------------------------------------------------------------------------
# 4. Cross-process embedding HTTP 401/403 negative cache / auth backoff
# ---------------------------------------------------------------------------


def _sample_skill(tmp_path: Path, name: str = "deploy") -> Skill:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(f"---\nname: {name}\ndescription: deploy service\n---\nbody\n")
    return Skill(
        name=name,
        description="deploy service to production cluster",
        file_path=skill_file,
        base_dir=skill_dir,
        source=str(skill_dir.parent),
    )


@pytest.mark.asyncio
async def test_embedding_auth_backoff_skips_second_https_call_and_invalidates_on_key_change(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_dir = tmp_path / "cache"
    skill = _sample_skill(tmp_path)
    bad_key = "sk-bad-secret-value-do-not-persist"
    good_key = "sk-good-secret-value-rotated"
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        http_calls.append(auth)
        if bad_key in auth:
            return httpx.Response(401, json={"error": {"message": "User not found"}})
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        # Process 1: doomed 401 records cross-process auth-backoff stamp.
        bad_backend_1 = ApiEmbedder(
            base_url="https://openrouter.ai/api/v1",
            api_key=bad_key,
            model="text-embedding-3-small",
            client=client,
        )
        index_1 = SkillIndex([skill], bad_backend_1, cache_dir=cache_dir)
        with pytest.raises(EmbeddingAuthError):
            await index_1.build()
        assert len(http_calls) == 1

        stamp_path = cache_dir / "embedding-auth-backoff.json"
        assert stamp_path.exists()
        assert stat.S_IMODE(stamp_path.stat().st_mode) == 0o600
        raw_stamp = stamp_path.read_text(encoding="utf-8")
        assert bad_key not in raw_stamp, "raw API key must never be persisted to disk"
        assert is_embedding_auth_backed_off(cache_dir, bad_backend_1) is True

        # Process 2 (fresh SkillIndex, same bad key): skips HTTPS completely, no WARNING.
        bad_backend_2 = ApiEmbedder(
            base_url="https://openrouter.ai/api/v1",
            api_key=bad_key,
            model="text-embedding-3-small",
            client=client,
        )
        index_2 = SkillIndex([skill], bad_backend_2, cache_dir=cache_dir)
        with caplog.at_level(logging.WARNING, logger="local_operator.skills.index"):
            caplog.clear()
            picked = await index_2.select("deploy service to production cluster")
        assert len(http_calls) == 1, "second process within TTL must not send HTTPS request"
        assert picked == [skill]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

        # Key rotation immediately bypasses the stamp and succeeds via HTTPS.
        good_backend = ApiEmbedder(
            base_url="https://openrouter.ai/api/v1",
            api_key=good_key,
            model="text-embedding-3-small",
            client=client,
        )
        assert is_embedding_auth_backed_off(cache_dir, good_backend) is False
        index_3 = SkillIndex([skill], good_backend, cache_dir=cache_dir)
        await index_3.build()
        assert len(http_calls) == 2

        # Different model or base_url also bypasses immediately.
        other_model = ApiEmbedder(
            base_url="https://openrouter.ai/api/v1",
            api_key=bad_key,
            model="text-embedding-3-large",
            client=client,
        )
        other_url = ApiEmbedder(
            base_url="https://api.openai.com/v1",
            api_key=bad_key,
            model="text-embedding-3-small",
            client=client,
        )
        assert is_embedding_auth_backed_off(cache_dir, other_model) is False
        assert is_embedding_auth_backed_off(cache_dir, other_url) is False

        # TTL expiration allows retry.
        assert (
            is_embedding_auth_backed_off(
                cache_dir,
                bad_backend_1,
                now=time.time() + EMBED_AUTH_BACKOFF_TTL_S + 1.0,
            )
            is False
        )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_setup_knowledge_skips_remote_embedder_when_backed_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    bad_key = "sk-or-test-backed-off"
    monkeypatch.setenv("OPENROUTER_API_KEY", bad_key)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    fake_backend = ApiEmbedder(
        base_url="https://openrouter.ai/api/v1",
        api_key=bad_key,
    )
    assert record_embedding_auth_backoff(config_dir / "cache", fake_backend, status_code=401)

    warnings: list[str] = []
    with caplog.at_level(logging.WARNING, logger="local_operator.session_factory"):
        caplog.clear()
        hooks = await session_factory._setup_knowledge(
            config_dir,
            AgentRegistry(config_dir),
            warnings,
            cwd=str(tmp_path),
            defer_index_build=False,
        )

    assert hooks.index is not None
    assert isinstance(hooks.index.backend, LocalEmbedder)
    assert not [w for w in warnings if "embedding backend failed" in w.lower()]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------------------
# 5. Wave 1 review regressions: TUI /project hydration, project_sync count, origin_stat_key
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tui_projects_payload_hydrates_lite_rows_with_updates_and_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.app import App

    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.projects_detail import (
        DetailAttachmentRow,
        DetailSentenceRow,
        DetailUpdateBodyRow,
        ProjectDetailPage,
    )

    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    artifact = tmp_path / "report.txt"
    artifact.write_text("evidence payload", encoding="utf-8")

    writer = ProjectRegistry(root)
    proj = writer.create_project(ProjectEdit(name="tui-proj", description="TUI detail check"))
    writer.update_project(
        proj.id, ProjectEdit(progress="first milestone done"), reporter="operator"
    )
    writer.update_project(
        proj.id,
        ProjectEdit(progress="attached report"),
        reporter="operator",
        attachments=[artifact],
    )

    lite_reg = ProjectRegistry(root, lazy=True, lite=True)
    listed = lite_reg.list_projects()
    assert len(listed) == 1
    assert listed[0]._updates_omitted is True
    assert listed[0].updates == []

    app_stub = OperatorApp.__new__(OperatorApp)
    monkeypatch.setattr(app_stub, "_project_registry", lambda: lite_reg)
    monkeypatch.setattr(app_stub, "_projects_live_overlay", lambda: None)

    views, hidden = OperatorApp._projects_payload(app_stub)
    assert hidden == 0
    assert len(views) == 1
    project_dict = views[0]["project"]
    updates = project_dict["updates"]
    assert len(updates) == 2
    assert updates[0]["text"] == "first milestone done"
    assert updates[1]["text"] == "attached report"
    assert len(updates[1]["attachments"]) == 1
    assert updates[1]["attachments"][0]["missing"] is False

    # Detail widget renders real updates and attachment rows (not the empty placeholder).
    from rich.style import Style

    class _DetailHarness(App[None]):
        pass

    async with _DetailHarness().run_test():
        detail_page = ProjectDetailPage(lambda *_a: None, lambda _k: Style())
        detail_rows = detail_page._update_rows(project_dict)
    assert not any(isinstance(r, DetailSentenceRow) for r in detail_rows)
    assert any(isinstance(r, DetailUpdateBodyRow) for r in detail_rows)
    assert any(isinstance(r, DetailAttachmentRow) for r in detail_rows)

    # Concurrent deletion between list_projects() and get_project() falls back safely.
    def _gone(_pid: str) -> Any:
        raise KeyError("deleted concurrently")

    monkeypatch.setattr(lite_reg, "get_project", _gone)
    fallback_views, _ = OperatorApp._projects_payload(app_stub)
    assert len(fallback_views) == 1


def test_project_sync_build_sync_prompt_reports_exact_update_count_on_lite_rows(
    tmp_path: Path,
) -> None:
    from local_operator.session.project_sync import build_sync_prompt

    writer = ProjectRegistry(tmp_path)
    proj = writer.create_project(ProjectEdit(name="sync-proj", description="Sync count check"))
    for step in ("step one", "step two", "step three"):
        writer.update_project(proj.id, ProjectEdit(progress=step), reporter="operator")

    full_proj = writer.get_project(proj.id)
    assert len(full_proj.updates) == 3

    lite_reg = ProjectRegistry(tmp_path, lazy=True, lite=True)
    lite_proj = lite_reg.list_projects()[0]
    assert lite_proj._updates_omitted is True
    assert lite_proj.updates == []
    assert lite_proj._updates_count == 3

    lite_prompt = build_sync_prompt([lite_proj])
    full_prompt = build_sync_prompt([full_proj])
    assert "updates=3" in lite_prompt
    assert "updates=0" not in lite_prompt
    assert lite_prompt == full_prompt


@pytest.mark.asyncio
async def test_origin_stat_key_invalidates_on_origin_json_and_sessions_parent_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, work, directory, transcript, provenance, _owner = _make_provenance_rig(
        tmp_path, monkeypatch
    )
    try:
        target = work / "tracked.txt"
        target.write_text("data", encoding="utf-8")
        first_msg = Message.user(str(target))
        provenance.bind(first_msg.id, provenance.capture("user", F.text_candidates(str(target))))
        await transcript.append_messages([first_msg], _file_captures=provenance.take([first_msg]))

        origin_calls = 0
        orig_capture_origin = F._capture_origin

        def counting_origin(tr: Any, cfg: Path) -> F.FrozenOrigin:
            nonlocal origin_calls
            origin_calls += 1
            return orig_capture_origin(tr, cfg)

        monkeypatch.setattr(F, "_capture_origin", counting_origin)

        # Populate cache, then verify consecutive hit.
        t1 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        t2 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        assert len(t1.files) == 1 and len(t2.files) == 1
        assert origin_calls == 1
        key_before = provenance._origin_stat_key()
        assert key_before is not None

        # Creating/editing origin.json invalidates the cached FrozenOrigin.
        origin_file = directory / "origin.json"
        origin_file.write_text(json.dumps({"origin": "tui"}), encoding="utf-8")
        key_after_origin = provenance._origin_stat_key()
        assert key_after_origin is not None and key_after_origin != key_before
        t3 = provenance.capture("user", [F.Candidate(str(target), "literal")])
        assert len(t3.files) == 1
        assert origin_calls == 2

        # A symlinked origin.json refuses cache reuse altogether.
        other = work / "other-origin.json"
        other.write_text("{}", encoding="utf-8")
        origin_file.unlink()
        origin_file.symlink_to(other)
        assert provenance._origin_stat_key() is None
        origin_file.unlink()

        # Replacing sessions/ (directory.parent) with a symlink refuses cache reuse.
        sessions_dir = directory.parent
        moved = root / "sessions-moved"
        sessions_dir.rename(moved)
        sessions_dir.symlink_to(moved, target_is_directory=True)
        try:
            assert provenance._origin_stat_key() is None
        finally:
            sessions_dir.unlink()
            moved.rename(sessions_dir)
    finally:
        transcript.close()
