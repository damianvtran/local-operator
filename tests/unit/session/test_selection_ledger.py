"""The expendable ledger is source evidence, never a cached registry verdict."""

import json
import os
import random

import pytest

from local_operator.session import model_selection as selection
from local_operator.session.tail_anchor import (
    anchor_path,
    build_anchor,
    read_anchor,
    read_selection_payloads,
    read_settled_selection_payloads,
    update_selection_after_commit,
    validate_anchor,
)
from local_operator.session.transcript import Transcript


@pytest.mark.asyncio
async def test_head_selection_ledger_equals_full_scan_without_backward_walk(tmp_path, monkeypatch):
    """A cold process must not parse the megabytes after a birth selection."""
    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/default"})
    # Imported custom rows exercise the shared durable writer without generating
    # thousands of individual fsyncs. The selection remains near BOF.
    from local_operator.session.transcript import TranscriptEntry

    rows = [
        TranscriptEntry(
            f"pad-{i}", 1, "custom", {"custom_type": "padding", "details": {"blob": "x" * 8192}}
        )
        for i in range(512)
    ]
    await transcript.append_imported(rows)
    expected = selection.selection_from_payloads(selection._forward_payloads(tmp_path))
    assert expected is not None
    anchor = read_anchor(tmp_path)
    assert anchor is not None and anchor.selection_payloads is not None
    monkeypatch.setattr(
        selection, "_settled_selection", lambda *_: pytest.fail("whole-journal backward walk")
    )
    assert selection._read_selection(tmp_path) == expected
    transcript.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker",
    [{"auth_route_default": True}, {}, {"auth_route_default": False}],
    ids=["automatic", "legacy", "explicit"],
)
async def test_auth_route_provenance_matches_on_both_cold_readers(tmp_path, monkeypatch, marker):
    transcript = Transcript(tmp_path)
    await transcript.append_custom(
        "selected_model", {"version": 2, "selector": "test/default", **marker}
    )
    # Exercise an incremental ledger append after the snapshot has been persisted.
    await transcript.append_custom("padding", {})
    transcript.close()

    expected = selection.selection_from_payloads(selection._forward_payloads(tmp_path))
    assert expected is not None
    assert expected.auth_route_default is (marker.get("auth_route_default") is True)
    payloads = read_selection_payloads(tmp_path)
    assert payloads is not None, "the persisted selection anchor must validate"
    assert payloads[0]["details"].get("auth_route_default") is marker.get("auth_route_default")

    with monkeypatch.context() as cached:
        cached.setattr(selection, "_settled_selection", lambda *a, **k: pytest.fail("cache miss"))
        cached.setattr(selection, "_forward_payloads", lambda *a, **k: pytest.fail("cache miss"))
        assert selection.read_model_selection(tmp_path) == expected

    anchor_path(tmp_path).unlink()
    selection._reset_for_tests()  # Force a second cold process's read, not a memo hit.
    assert selection.read_model_selection(tmp_path) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3, 4])
async def test_old_selection_projection_is_ignored_and_rebuilt_on_append(tmp_path, version):
    transcript = Transcript(tmp_path)
    await transcript.append_custom(
        "selected_model", {"version": 2, "selector": "test/default", "auth_route_default": True}
    )
    anchor_file = anchor_path(tmp_path)
    record = json.loads(anchor_file.read_text())
    proof = build_anchor(tmp_path)
    assert proof is not None and proof.checkpoint_absent
    # Same real journal generation, but projected by a writer that omitted the marker.
    record["version"] = version
    record["checkpoint_absent"] = proof.checkpoint_absent
    record["selection_payloads"][0]["details"].pop("auth_route_default", None)
    anchor_file.write_text(json.dumps(record))

    loaded = read_anchor(tmp_path)
    assert loaded is not None
    assert (validate_anchor(tmp_path, loaded) is not None) is (version == 4)
    assert read_selection_payloads(tmp_path) is None
    stored = selection.read_model_selection(tmp_path)
    assert stored is not None and stored.auth_route_default is True
    assert json.loads(anchor_file.read_text())["version"] == version  # Never migrate on read.

    await transcript.append_custom("padding", {})
    transcript.close()
    payloads = read_selection_payloads(tmp_path)
    assert payloads is not None and payloads[0]["details"]["auth_route_default"] is True
    assert (validate_anchor(tmp_path, read_anchor(tmp_path)) is not None) is (version == 4)


@pytest.mark.asyncio
async def test_ledger_legacy_provenance_and_registry_changes(tmp_path, monkeypatch):
    transcript = Transcript(tmp_path)
    await transcript.append_custom(
        "selected_model", {"selector": "test/default", "boot": "test/birth"}
    )
    await transcript.append_custom(
        "frontend_state_checkpoint_v1",
        {
            "state": {
                "selected_model": {
                    "provider": "test",
                    "model_id": "default",
                    "reasoning_effort": "high",
                }
            }
        },
    )

    def oracle():
        return selection.selection_from_payloads(selection._forward_payloads(tmp_path))

    assert selection._read_selection(tmp_path) == oracle()
    stored = oracle()
    assert stored is not None and stored.boot_selector == "test/birth"
    import local_operator.providers.registry as registry

    original = registry.get_provider_definition
    monkeypatch.setattr(
        registry,
        "get_provider_definition",
        lambda provider: None if provider == "test" else original(provider),
    )
    assert selection._read_selection(tmp_path) == oracle() is None
    transcript.close()


@pytest.mark.asyncio
async def test_ledger_failure_does_not_fail_commit_and_truncate_falls_back(tmp_path, monkeypatch):
    from local_operator.session import tail_anchor

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    before = transcript.path.read_bytes()
    monkeypatch.setattr(
        tail_anchor, "write_anchor", lambda *_: (_ for _ in ()).throw(OSError("disk full"))
    )
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/second"})
    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "second"
    transcript.path.write_bytes(before)
    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "first"
    transcript.close()


@pytest.mark.asyncio
async def test_ledger_concurrent_commits_compaction_and_missing_sidecar(tmp_path):
    import asyncio

    transcript = Transcript(tmp_path)
    await asyncio.gather(
        *(
            transcript.append_custom(
                "selected_model", {"version": 2, "selector": f"test/model-{i}"}
            )
            for i in range(12)
        )
    )
    await transcript.append_custom("subagent_roster", {"pad": "x" * 16384})
    await transcript.append_custom("subagent_roster", {"pad": "new"})

    def oracle():
        return selection.selection_from_payloads(selection._forward_payloads(tmp_path))

    assert selection._read_selection(tmp_path) == oracle()
    old_inode = transcript.path.stat().st_ino
    assert await transcript.compact_file(min_reclaim_bytes=1) > 0
    assert transcript.path.stat().st_ino != old_inode
    assert selection._read_selection(tmp_path) == oracle()
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/final"})
    assert selection._read_selection(tmp_path) == oracle()
    anchor_path(tmp_path).unlink()
    assert selection._read_selection(tmp_path) == oracle()
    transcript.close()


@pytest.mark.asyncio
async def test_failed_journal_fsync_cannot_publish_selection(tmp_path, monkeypatch):
    import os

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    before = transcript.path.read_bytes()
    old_anchor = read_anchor(tmp_path)
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda *_: (_ for _ in ()).throw(OSError("fsync failed")))
    with pytest.raises(OSError, match="fsync failed"):
        await transcript.append_custom(
            "selected_model", {"version": 2, "selector": "test/rejected"}
        )
    monkeypatch.setattr(os, "fsync", real_fsync)
    assert transcript.path.read_bytes() == before
    assert read_anchor(tmp_path) == old_anchor
    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "first"
    transcript.close()


@pytest.mark.asyncio
async def test_no_selection_and_torn_tail_are_exact(tmp_path):
    from local_operator.session.tail_anchor import update_selection_after_commit

    transcript = Transcript(tmp_path)
    await transcript.append_custom("other", {"pad": "hello"})
    assert selection._read_selection(tmp_path) is None
    with transcript.path.open("ab") as handle:
        handle.write(b'{"id":"torn","type":"custom","payload":{"custom_type":"selected_model",')
    update_selection_after_commit(tmp_path)
    assert (
        selection._read_selection(tmp_path)
        == selection.selection_from_payloads(selection._forward_payloads(tmp_path))
        is None
    )
    transcript.close()


@pytest.mark.asyncio
async def test_selection_only_record_never_grants_a_replay_cut(tmp_path):
    from local_operator.session.tail_anchor import proves_absent
    from local_operator.session.transcript import read_replay_suffix

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/default"})
    anchor = read_anchor(tmp_path)
    assert anchor is not None and not anchor.checkpoint_absent
    assert not proves_absent(tmp_path)
    with_ledger = read_replay_suffix(tmp_path, checkpoint_types="frontend_state_checkpoint_v1")
    anchor_path(tmp_path).unlink()
    without_ledger = read_replay_suffix(tmp_path, checkpoint_types="frontend_state_checkpoint_v1")
    assert with_ledger == without_ledger
    transcript.close()


@pytest.mark.asyncio
async def test_real_prewarm_preserves_selection_hit(tmp_path, monkeypatch):
    """R1: the absence-proof writer must not erase independent source evidence."""
    from local_operator.session.index_prewarm import write_tail_anchor

    directory = tmp_path / "sessions" / "prewarm-ledger"
    transcript = Transcript(directory)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    await transcript.append_custom("padding", {"blob": "x" * (4 << 20)})
    expected = selection.selection_from_payloads(selection._forward_payloads(directory))
    assert write_tail_anchor(tmp_path, directory.name)
    anchor = read_anchor(directory)
    assert anchor is not None and anchor.checkpoint_absent
    monkeypatch.setattr(selection, "_settled_selection", lambda *_: pytest.fail("full settle scan"))
    monkeypatch.setattr(selection, "_forward_payloads", lambda *_: pytest.fail("full forward scan"))
    assert selection._read_selection(directory) == expected
    transcript.close()


@pytest.mark.asyncio
async def test_ordinary_same_size_rewrite_invalidates_selection_and_writer_prefix(tmp_path):
    """R2: a stable terminal row is not proof an earlier selector is unchanged."""
    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    await transcript.append_custom("padding", {"blob": "unchanged terminal row"})
    stored = selection.read_model_selection(tmp_path)
    assert stored is not None and stored.model_id == "first"
    before = transcript.path.stat()
    data = transcript.path.read_bytes()
    rewritten = data.replace(b"test/first", b"test/other")
    assert len(data) == len(rewritten) and rewritten != data
    with transcript.path.open("r+b") as handle:
        handle.write(rewritten)
    after = transcript.path.stat()
    assert (after.st_ino, after.st_size) == (before.st_ino, before.st_size)
    assert (after.st_mtime_ns, after.st_ctime_ns) != (before.st_mtime_ns, before.st_ctime_ns)
    expected = selection.selection_from_payloads(selection._forward_payloads(tmp_path))
    assert selection.read_model_selection(tmp_path) == expected
    assert expected is not None and expected.model_id == "other"
    # The next ordinary commit must bootstrap from changed source, not bless the
    # stale persistent prefix merely because that source has now grown.
    await transcript.append_custom("padding", {"blob": "after edit"})
    assert selection._read_selection(tmp_path) == expected
    transcript.close()


@pytest.mark.asyncio
async def test_generation_proof_keeps_normal_writer_incremental(tmp_path, monkeypatch):
    from local_operator.session import transcript as transcript_module

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    anchor = read_anchor(tmp_path)
    assert anchor is not None
    prefix = anchor.size
    starts = []
    original = transcript_module._iter_complete_lines_forward

    def tracked(handle, start, **kwargs):
        starts.append(start)
        yield from original(handle, start, **kwargs)

    monkeypatch.setattr(transcript_module, "_iter_complete_lines_forward", tracked)
    await transcript.append_custom("padding", {"blob": "ordinary append"})
    assert starts == [prefix], "a normal commit must not reparse its whole prefix"
    source = transcript.path.stat()
    anchor = read_anchor(tmp_path)
    assert anchor is not None
    assert anchor.selection_mtime_ns == source.st_mtime_ns
    assert anchor.selection_ctime_ns == source.st_ctime_ns
    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "first"
    transcript.close()


@pytest.mark.asyncio
async def test_missing_generation_falls_back_and_recovered_state_survives_prewarm(tmp_path):
    from local_operator.session.index_prewarm import write_tail_anchor

    directory = tmp_path / "sessions" / "recovered"
    transcript = Transcript(directory)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    await transcript.append_custom(
        "selected_model", {"version": 2, "selector": "unknown-provider/no"}
    )
    expected = selection.selection_from_payloads(selection._forward_payloads(directory))
    assert expected is not None and expected.recovered
    assert write_tail_anchor(tmp_path, directory.name)
    assert selection._read_selection(directory) == expected
    path = anchor_path(directory)
    raw = json.loads(path.read_text())
    raw.pop("selection_ctime_ns")
    path.write_text(json.dumps(raw))
    assert read_selection_payloads(directory) is None
    assert selection._read_selection(directory) == expected
    transcript.close()


@pytest.mark.asyncio
async def test_archived_session_answers_selection_without_a_ledger(tmp_path):
    """A compressed journal has no plain inode, so the ledger must stand aside.

    This is the behaviour the archive-awareness guard's allow-list row claims: the
    plain stat fails, the reader answers None, and the model-selection fallback
    pays today's exact scan through the codec resolver.
    """
    from local_operator.harness.types import Message
    from local_operator.session import compression

    transcript = Transcript(tmp_path)
    await transcript.append_custom(
        "selected_model", {"version": 2, "selector": "test/second-choice"}
    )
    await transcript.append_message(Message.user("hello"))
    transcript.close()

    outcome = compression.compress_session(tmp_path)
    assert outcome.status == "compressed", outcome
    assert not (tmp_path / "transcript.jsonl").is_file()

    assert read_selection_payloads(tmp_path) is None
    assert read_settled_selection_payloads(tmp_path) is None
    assert not (tmp_path / "tail-anchor.json").exists()
    assert not (tmp_path / "tail-anchor.v1.json").exists()
    selected = selection.read_model_selection(tmp_path)
    assert selected is not None and selected.model_id == "second-choice"


# ---------------------------------------------------------------------------
# The selection WATERMARK memo: an unchanged journal answers from the stat
# alone, a grown one from the appended bytes alone, and anything else falls
# back to today's exact path (see tail_anchor.read_settled_selection_payloads)
# ---------------------------------------------------------------------------

PROVIDER_A = "test/conversation-a"
PROVIDER_B = "test/default-b"
CHECKPOINT_TYPE = "frontend_state_checkpoint_v1"


def _custom(payload: object, *, kind: str = "custom") -> dict[str, object]:
    return {"id": "r", "ts": 1787000000.0, "type": kind, "payload": payload}


def _sel(selector: object, *, version: int | None = 2, **extra: object) -> dict[str, object]:
    details: dict[str, object] = dict(extra)
    if selector is not None:
        details["selector"] = selector
    if version is not None:
        details["version"] = version
    return _custom({"custom_type": "selected_model", "details": details})


def _checkpoint(provider: str = "test", model_id: str = "default-b") -> dict[str, object]:
    return _custom(
        {
            "custom_type": CHECKPOINT_TYPE,
            "details": {"state": {"selected_model": {"provider": provider, "model_id": model_id}}},
        }
    )


def _message(text: str = "hello") -> dict[str, object]:
    return _custom({"kind": "message", "role": "assistant", "content": [{"text": text}]})


def _spell(rows: list[object]) -> str:
    """Rows exactly as ``TranscriptEntry.to_json`` spells them, plus raw lines."""
    return "".join(
        (row if isinstance(row, str) else json.dumps(row, separators=(",", ":"))) + "\n"
        for row in rows
    )


def _write(directory, rows: list[object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(_spell(rows), encoding="utf-8")


ROW_KINDS = (
    "valid_v2",
    "valid_v2",
    "invalid_v2",
    "legacy_valid",
    "legacy_invalid",
    "unknown_version",
    "checkpoint",
    "message",
    "malformed",
    "details_not_mapping",
)


def _random_rows(rnd: random.Random, count: int) -> list[object]:
    rows: list[object] = []
    for _ in range(count):
        kind = rnd.choice(ROW_KINDS)
        if kind == "valid_v2":
            extra = {"boot": "test/mock"} if rnd.random() < 0.4 else {}
            if rnd.random() < 0.3:
                extra["effort"] = "high"
            rows.append(_sel(rnd.choice([PROVIDER_A, PROVIDER_B]), version=2, **extra))
        elif kind == "invalid_v2":
            rows.append(_sel(rnd.choice(["missing-provider/model", "no-slash", None]), version=2))
        elif kind == "legacy_valid":
            rows.append(_sel(rnd.choice([PROVIDER_A, PROVIDER_B]), version=None))
        elif kind == "legacy_invalid":
            rows.append(_sel("missing-provider/model", version=None))
        elif kind == "unknown_version":
            rows.append(_sel(PROVIDER_B, version=rnd.choice([1, 3])))
        elif kind == "checkpoint":
            rows.append(_checkpoint())
        elif kind == "message":
            rows.append(_message())
        elif kind == "malformed":
            rows.append('{"id":"torn","type":"custom","payload":{"custom_type":"selected"')
        else:
            rows.append(_custom({"custom_type": "selected_model", "details": "nope"}))
    return rows


@pytest.mark.parametrize("seed", range(20))
def test_watermark_memo_matches_the_fold_over_randomised_journals(tmp_path, monkeypatch, seed):
    """Differential: the memo may change WHAT is read, never WHAT is answered.

    Journals mix every row shape the fold distinguishes; each is asked as the
    writer recorded it (unchanged) and again after an APPEND nobody told the
    record about. The oracle is the forward fold over the whole journal.
    """
    from local_operator.session import tail_anchor

    rnd = random.Random(seed)
    directory = tmp_path / "sessions" / f"random-{seed:02d}"
    _write(directory, _random_rows(rnd, rnd.randint(1, 14)))
    update_selection_after_commit(directory)
    # Disable the exact-generation ledger: the claim under test is the memo's.
    monkeypatch.setattr(tail_anchor, "read_selection_payloads", lambda *_: None)

    def oracle():
        return selection.selection_from_payloads(selection._forward_payloads(directory))

    assert selection._read_selection(directory) == oracle()

    # A plain append (another process, a restore, a failed sidecar write): the
    # record's stamps move and only the appended bytes may be re-read.
    extra = _random_rows(rnd, rnd.randint(0, 4))
    if extra:
        with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(_spell(extra))
    assert selection._read_selection(directory) == oracle()


def test_the_writer_records_the_watermark_at_the_newest_version_2_row(tmp_path):
    """The record names the byte offset of the row the fold can settle on."""
    directory = tmp_path / "sessions" / "watermark-offset"
    _write(
        directory,
        [
            _message("first"),
            _sel(PROVIDER_A),
            _checkpoint(),
            _sel(PROVIDER_B),
            _message("after"),
        ],
    )
    update_selection_after_commit(directory)
    anchor = read_anchor(directory)
    assert anchor is not None and anchor.selection_watermark is not None
    data = (directory / "transcript.jsonl").read_bytes()
    newest = json.dumps(_sel(PROVIDER_B), separators=(",", ":")).encode("utf-8")
    assert anchor.selection_watermark == data.index(newest)
    assert anchor.selection_watermark_payloads == (
        {"custom_type": "selected_model", "details": {"version": 2, "selector": PROVIDER_B}},
    )
    memo = read_settled_selection_payloads(directory)
    assert memo is not None
    settled = selection.selection_from_payloads(memo)
    assert settled is not None and settled.model_id == "default-b" and settled.authoritative


@pytest.mark.asyncio
async def test_watermark_memo_answers_an_unchanged_reopen_with_no_journal_read(
    tmp_path, monkeypatch
):
    """The saving, stated as a test: an unchanged journal costs ONE stat."""
    from local_operator.session import tail_anchor

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/mock"})
    await transcript.append_custom("padding", {"blob": "x" * (2 << 20)})
    transcript.close()
    expected = selection.selection_from_payloads(selection._forward_payloads(tmp_path))
    anchor = read_anchor(tmp_path)
    assert anchor is not None and anchor.selection_watermark == 0

    monkeypatch.setattr(tail_anchor, "read_selection_payloads", lambda *_: None, raising=True)
    monkeypatch.setattr(selection, "_settled_selection", lambda *a, **k: pytest.fail("full scan"))
    monkeypatch.setattr(selection, "_forward_payloads", lambda *a, **k: pytest.fail("full fold"))
    monkeypatch.setattr(
        tail_anchor,
        "_appended_selection_payloads",
        lambda *a, **k: pytest.fail("read the journal for an unchanged reopen"),
    )
    assert selection._read_selection(tmp_path) == expected


@pytest.mark.asyncio
async def test_watermark_memo_reads_only_the_appended_bytes(tmp_path, monkeypatch):
    """A journal that GREW is answered from ``[recorded size, EOF)`` alone."""
    from local_operator.session import transcript as transcript_module

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    await transcript.append_custom("padding", {"blob": "x" * (1 << 20)})
    transcript.close()
    anchor = read_anchor(tmp_path)
    assert anchor is not None and anchor.selection_watermark == 0

    # Appended directly, so the record's generation stamps move and the
    # exact-generation ledger cannot answer: only the memo can.
    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write(_spell([_sel("test/second")]))
    size = transcript.path.stat().st_size

    seen: list[tuple[int, int | None]] = []
    real = transcript_module._iter_complete_lines_forward

    def tracking(handle, start, **kwargs):
        seen.append((start, kwargs.get("end_of_file")))
        return real(handle, start, **kwargs)

    monkeypatch.setattr(transcript_module, "_iter_complete_lines_forward", tracking)
    monkeypatch.setattr(selection, "_settled_selection", lambda *a, **k: pytest.fail("full scan"))
    monkeypatch.setattr(selection, "_forward_payloads", lambda *a, **k: pytest.fail("full fold"))

    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "second"
    assert seen == [(anchor.size, size)], "read below the recorded boundary"
    assert read_anchor(tmp_path) == anchor, "a read rewrote the record"


@pytest.mark.asyncio
async def test_watermark_memo_keeps_the_answer_when_an_append_has_no_new_selection(
    tmp_path, monkeypatch
):
    """No version-2 row in the appended bytes: the previous answer stands — and
    an INVALID version-2 row there raises ``recovered``, exactly as the fold does."""
    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    transcript.close()

    monkeypatch.setattr(selection, "_settled_selection", lambda *a, **k: pytest.fail("full scan"))
    monkeypatch.setattr(selection, "_forward_payloads", lambda *a, **k: pytest.fail("full fold"))

    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write(_spell([_message(), _checkpoint()]))
    plain = selection._read_selection(tmp_path)
    assert plain is not None and plain.model_id == "first" and plain.recovered is False

    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write(_spell([_sel("missing-provider/model")]))
    recovered = selection._read_selection(tmp_path)
    assert recovered is not None and recovered.model_id == "first" and recovered.recovered is True
    # A newer VALID row in the appended bytes replaces it outright.
    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write(_spell([_sel("test/third")]))
    third = selection._read_selection(tmp_path)
    assert third is not None and third.model_id == "third" and third.recovered is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["truncate", "rewrite", "replace", "missing sidecar"])
async def test_watermark_memo_falls_back_to_the_exact_path_on_any_mismatch(
    tmp_path, monkeypatch, mutation
):
    """Truncation, an in-place rewrite, a new inode and a missing record all
    fall back to today's exact path — and no reader writes anything."""
    directory = tmp_path / "sessions" / f"mismatch-{mutation.replace(' ', '-')}"
    transcript = Transcript(directory)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    await transcript.append_custom("padding", {"blob": "x" * 4096})
    transcript.close()
    path = transcript.path
    data = path.read_bytes()
    assert read_settled_selection_payloads(directory) is not None

    if mutation == "truncate":
        path.write_bytes(data[: data.rindex(b"\n", 0, len(data) - 1) + 1])
    elif mutation == "rewrite":
        rewritten = data.replace(b"test/first", b"test/other")
        assert len(rewritten) == len(data)
        with path.open("r+b") as handle:
            handle.write(rewritten)
    elif mutation == "replace":
        fresh = directory / "fresh.tmp"
        fresh.write_bytes(data)
        os.replace(fresh, path)
    else:
        anchor_path(directory).unlink()
    before = anchor_path(directory).read_bytes() if anchor_path(directory).exists() else None

    assert read_settled_selection_payloads(directory) is None
    calls: list[int] = []
    real = selection._settled_selection

    def counting(d, **kwargs):
        calls.append(1)
        return real(d, **kwargs)

    monkeypatch.setattr(selection, "_settled_selection", counting)
    expected = selection.selection_from_payloads(selection._forward_payloads(directory))
    assert selection._read_selection(directory) == expected
    assert calls, "the exact settle scan did not run"
    after = anchor_path(directory).read_bytes() if anchor_path(directory).exists() else None
    assert after == before, "a reader wrote the record"
    if mutation == "rewrite":
        assert expected is not None and expected.model_id == "other"
    if mutation == "missing sidecar":
        assert after is None, "a reader created the record"


@pytest.mark.asyncio
async def test_read_only_never_takes_the_memo_and_never_writes(tmp_path, monkeypatch):
    """``read_only`` is display-only: today's exact path, and the record is
    left exactly as it was even when the journal grew."""
    from local_operator.session import tail_anchor

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    transcript.close()
    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write(_spell([_message()]))
    before = anchor_path(tmp_path).read_bytes()

    monkeypatch.setattr(
        tail_anchor,
        "read_settled_selection_payloads",
        lambda *_: pytest.fail("the read_only variant took the memo"),
    )
    selection._reset_for_tests()
    stored = selection.read_model_selection(tmp_path, read_only=True)
    assert stored is not None and stored.model_id == "first"
    assert anchor_path(tmp_path).read_bytes() == before


@pytest.mark.asyncio
async def test_a_missing_sidecar_is_todays_exact_path_and_is_never_recreated(tmp_path, monkeypatch):
    from local_operator.session import tail_anchor

    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    transcript.close()
    anchor_path(tmp_path).unlink()
    assert tail_anchor.read_settled_selection_payloads(tmp_path) is None
    calls: list[int] = []
    real = selection._settled_selection

    def counting(d, **kwargs):
        calls.append(1)
        return real(d, **kwargs)

    monkeypatch.setattr(selection, "_settled_selection", counting)
    stored = selection._read_selection(tmp_path)
    assert stored is not None and stored.model_id == "first"
    assert calls == [1]
    assert not anchor_path(tmp_path).exists(), "a reader wrote the sidecar"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "poison", ["negative", "past_eof", "not_int", "payloads_not_list", "payloads_not_dicts"]
)
async def test_a_malformed_memo_costs_only_the_memo(tmp_path, poison):
    """A corrupt memo field reads as NO memo; the record still proves what its
    other claims proved and the answer is today's exact path."""
    transcript = Transcript(tmp_path)
    await transcript.append_custom("selected_model", {"version": 2, "selector": "test/first"})
    transcript.close()
    expected = selection._read_selection(tmp_path)
    file = anchor_path(tmp_path)
    record = json.loads(file.read_text())
    size = record["size"]
    if poison == "negative":
        record["selection_watermark"] = -1
    elif poison == "past_eof":
        record["selection_watermark"] = size
    elif poison == "not_int":
        record["selection_watermark"] = "0"
    elif poison == "payloads_not_list":
        record["selection_watermark_payloads"] = "nope"
    else:
        record["selection_watermark_payloads"] = ["nope"]
    file.write_text(json.dumps(record))

    loaded = read_anchor(tmp_path)
    assert loaded is not None, "a bad memo must not cost the rest of the record"
    assert loaded.selection_watermark is None and loaded.selection_watermark_payloads is None
    assert read_settled_selection_payloads(tmp_path) is None
    assert selection._read_selection(tmp_path) == expected
    assert read_anchor(tmp_path) is not None, "the read repaired the record"
