"""The read model: an immutable projection named after the derivation it describes.

The canonical JSON stays the commit point and the only derivation authority, and
the companion is published OFF the write path (round-2 scope: building it inside
``write_index`` cost ~1.3 s per append refresh). Every test here therefore says
which publication it is looking at instead of assuming a marker in the document.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator import procstate
from local_operator.session import index_read_model as rm
from local_operator.session import transcript_index as ti

SID = "abc123abc123"


def _materialize(root: Path, index: ti.TranscriptIndex) -> str:
    """Publish a companion the way the background pass does, synchronously."""
    token = rm.publish(root, SID, index)
    assert token is not None
    rm.write_naming(root, SID, token, index.naming)
    return token


def _rows(count: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for turn in range(1, count + 1):
        rows.append(
            {
                "id": f"u{turn}",
                "ts": float(turn),
                "type": "message",
                "payload": {"kind": "message", "role": "user", "content": [{"text": f"q{turn}"}]},
            }
        )
        rows.append(
            {
                "id": f"a{turn}",
                "ts": turn + 0.5,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": f"a{turn}"}],
                },
            }
        )
    return rows


def _journal(root: Path, rows: list[dict[str, object]] | None = None) -> Path:
    path = root / "sessions" / SID / "transcript.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in (rows or _rows(2))), encoding="utf-8")
    return path


@pytest.fixture
def publication(tmp_path):
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    _materialize(tmp_path, index)
    yield tmp_path, index
    ti._reset_for_tests()


def _pub(root: Path, sid: str = SID) -> rm.Publication:
    """The publication a read resolved, asserting it is ready (pyright cannot)."""
    probe = rm.header(root, sid)
    assert probe.state == "ready", probe.reason
    assert isinstance(probe.value, rm.Publication)
    return probe.value


def _source(index: ti.TranscriptIndex) -> tuple[int, int, float]:
    return rm.source_of(index)


# ---------------------------------------------------------------------------
# Publication shape and the canonical document
# ---------------------------------------------------------------------------


def test_the_canonical_document_names_no_marker_and_the_companion_hides_beside_it(publication):
    root, index = publication
    raw = json.loads(ti.index_path(root, SID).read_text())
    assert list(raw)[:4] == ["version", "sig", "scan", "journal_generation"]
    assert "read_model" not in raw, "publishing a companion must not rewrite the document"
    token = rm.token_for(index)
    directory = ti.index_path(root, SID).parent / "read-models" / SID
    assert (directory / f"{token}.sqlite").is_file()
    assert (directory / f"{token}.naming.json").is_file()
    head = ti._read_resume_head(root, SID)
    assert head is not None
    assert head[:3] == (index.sig, index.scan, index.journal_generation)


def test_a_naming_patch_reuses_the_companion_and_refreshes_only_the_sidecar(publication):
    root, _ = publication
    before = _pub(root)
    assert ti.patch_naming(root, SID, {"u2": {"name": "Named", "summary": "s"}})
    after = _pub(root)
    assert before.path == after.path, "a naming write must not mint another companion body"
    manifest = rm.checkpoint_manifest(root, SID)
    assert manifest.state == "ready"
    manifest_value = manifest.value
    assert manifest_value is not None
    assert manifest_value["checkpoints"][-1]["naming"]["name"] == "Named"


def test_repeated_manifest_polls_are_consistently_cached(publication, monkeypatch):
    """Q9: no alternating memo-hit/rebuild across consecutive polls."""
    root, _ = publication
    first = rm.checkpoint_manifest(root, SID)
    assert first.state == "ready"
    connects: list[int] = []
    real_connect = rm.sqlite3.connect

    def counting(*args, **kwargs):
        connects.append(1)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(rm.sqlite3, "connect", counting)
    for _ in range(5):
        assert rm.checkpoint_manifest(root, SID).value == first.value
    assert connects == [], "consecutive polls re-opened the companion"
    assert ti.patch_naming(root, SID, {"u2": {"name": "Fresh", "summary": "s"}})
    assert rm.checkpoint_manifest(root, SID).value["checkpoints"][-1]["naming"]["name"] == "Fresh"


# ---------------------------------------------------------------------------
# The companion is off the write path (round-2 scope, Q8/Q5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_checkpoints_seam_serves_repeated_polls_without_reopening(
    publication, monkeypatch
):
    """Q4/Q9 at the consumer seam: a companion-served poll must reach steady state.

    The read model being fast is not enough — `/checkpoints` goes through
    ``checkpoints_view``, and QA measured that seam alternating between a memo
    hit and a full rebuild (54/73 ms against base's 44/52). The invariant here is
    the one that makes the alternation impossible: after the first poll, no poll
    opens the companion again and every answer reports the SAME publication.
    """
    root, index = publication
    first = await ti.checkpoints_view(root, SID)
    assert first["index"]["state"] == "ready"
    connects: list[int] = []
    real_connect = rm.sqlite3.connect

    def counting(*args, **kwargs):
        connects.append(1)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(rm.sqlite3, "connect", counting)
    polls = [await ti.checkpoints_view(root, SID) for _ in range(20)]
    assert connects == [], "a warm poll re-opened the companion"
    assert {poll["index"]["built_at"] for poll in polls} == {first["index"]["built_at"]}
    assert {len(poll["checkpoints"]) for poll in polls} == {len(index.checkpoints)}
    # A naming patch is metadata, not a new derivation: the body is reused.
    assert ti.patch_naming(root, SID, {"u2": {"name": "Polls", "summary": "s"}})
    after = await ti.checkpoints_view(root, SID)
    assert after["checkpoints"][-1]["naming"]["name"] == "Polls"
    # The canonical document was rewritten (naming is authoritative there), so
    # THIS poll may rebuild once; the polls after it must not.
    connects.clear()
    warm = [await ti.checkpoints_view(root, SID) for _ in range(5)]
    assert connects == []
    assert {poll["index"]["built_at"] for poll in warm} == {after["index"]["built_at"]}


def test_the_canonical_write_never_builds_a_companion(tmp_path, monkeypatch):
    _journal(tmp_path)
    calls: list[int] = []

    def forbidden(*args, **kwargs):
        calls.append(1)
        raise AssertionError("the canonical write built a companion")

    monkeypatch.setattr(rm, "publish", forbidden)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    ti.write_index(tmp_path, SID, index)
    assert calls == []
    assert rm.header(tmp_path, SID).state == "missing"


def test_an_append_refresh_publishes_at_base_speed_and_materializes_afterwards(
    tmp_path, monkeypatch
):
    """Q8: the refresh must not wait for a companion; the background pass may."""
    _journal(tmp_path)
    first = ti.refresh_index(tmp_path, SID)
    assert first is not None
    _materialize(tmp_path, first)
    appended = tmp_path / "sessions" / SID / "transcript.jsonl"
    with appended.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_rows(3)[-1]) + "\n")
    real_publish = rm.publish
    built: list[str] = []

    def slow(*args, **kwargs):
        built.append(rm.token_for(args[2]))
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(rm, "publish", slow)
    second = ti.refresh_index(tmp_path, SID)
    assert second is not None
    assert built == [], "the append refresh published a companion on its critical path"
    token = rm.token_for(second)
    assert token != rm.token_for(first)
    assert rm.header(tmp_path, SID).state == "missing"
    _materialize(tmp_path, second)
    assert rm.checkpoint_manifest(tmp_path, SID).state == "ready"


@pytest.mark.asyncio
async def test_an_exact_parsed_hit_materializes_without_a_second_hydration(tmp_path, monkeypatch):
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    reads: list[int] = []
    real_read = ti._read_raw

    def counted(*args, **kwargs):
        reads.append(1)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(ti, "_read_raw", counted)
    first = await ti.checkpoints_view(tmp_path, SID)
    assert first["index"]["state"] == "ready"
    # The refresh above published this document from THIS process, so the parse
    # memo (keyed by the head's identity) serves it: at most base's one hydration,
    # and in practice none.
    assert len(reads) <= 1, "the first view hydrated the index more than once"
    hydrations = len(reads)
    task = next(iter(rm._MIGRATIONS.values()), None)
    if task is not None:
        await task
    served = await ti.checkpoints_view(tmp_path, SID)
    assert served["checkpoints"] == first["checkpoints"]
    assert len(reads) == hydrations, "the materialised companion re-hydrated the index"


# ---------------------------------------------------------------------------
# Failure memory (round-2 R3) and the tokened invalidation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_torn_tail_source_is_remembered_across_four_opens(tmp_path, monkeypatch):
    """R3: the negative entry is keyed on the SOURCE, which the write cannot move."""
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    attempts: list[int] = []

    def broken(*args, **kwargs):
        attempts.append(1)
        raise ValueError("torn tail: coverage incomplete")

    monkeypatch.setattr(rm, "publish", broken)
    for _ in range(4):
        rm.schedule_materialize(tmp_path, SID, index)
        task = next(iter(rm._MIGRATIONS.values()), None)
        if task is not None:
            await task
    # Publication now waits for the session to go QUIET (a burst must attempt
    # nothing), so the one remembered failure only shows up after the idle timer.
    await asyncio.sleep(rm._MATERIALIZE_IDLE_S + 1.0)
    assert len(attempts) == 1, attempts
    document = ti.index_path(tmp_path, SID).stat().st_mtime_ns
    assert rm.header(tmp_path, SID).state == "missing"
    # The source has not changed, so even the NEXT schedule is refused...
    rm.schedule_materialize(tmp_path, SID, index)
    assert next(iter(rm._MIGRATIONS.values()), None) is None
    # ...and a moved source is tried again.
    journal = tmp_path / "sessions" / SID / "transcript.jsonl"
    os.utime(journal, ns=(journal.stat().st_atime_ns, journal.stat().st_mtime_ns + 1_000_000))
    moved = ti.refresh_index(tmp_path, SID)
    assert moved is not None
    assert ti.index_path(tmp_path, SID).stat().st_mtime_ns >= document


@pytest.mark.parametrize("mutation", ["append", "truncate", "rewrite", "replace"])
def test_a_changed_journal_has_no_companion_for_its_new_derivation(publication, mutation):
    root, index = publication
    path = root / "sessions" / SID / "transcript.jsonl"
    before = path.stat()
    content = path.read_bytes()
    if mutation == "append":
        path.write_bytes(content + b"\n")
    elif mutation == "truncate":
        path.write_bytes(content[:20])
    elif mutation == "rewrite":
        path.write_bytes(content.replace(b"hello", b"other"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    else:
        replacement = path.with_suffix(".new")
        replacement.write_bytes(content)
        replacement.replace(path)
    # The document and its companion describe the PREVIOUS derivation, and the
    # journal witness in ``header`` is what says so (round-3 N1): nothing is served
    # from them, and the consumer takes base's refresh path instead.
    assert rm.checkpoint_manifest(root, SID).state == "stale"
    assert rm.header(root, SID).state == "stale"


# ---------------------------------------------------------------------------
# Projection content and its fail-closed checks
# ---------------------------------------------------------------------------


def test_manifest_projection_matches_complete_canonical_output(publication):
    root, index = publication
    actual = rm.checkpoint_manifest(root, SID)
    assert actual.state == "ready"
    assert actual.value == ti._manifest_state(
        SID, "ready", index, ti.index_path(root, SID).stat().st_mtime
    )


@pytest.mark.parametrize("ids,eof", [(["u1", "a1"], True), (["a1"], False), (["u1"], False)])
def test_frame_projection_matches_existing_derivation(publication, ids, eof):
    from local_operator.session import open_frame as frame

    root, index = publication
    source = (index.sig["inode"], index.sig["size"], index.sig["mtime"])
    result = rm.frame_facts(
        root, SID, collected_ids=ids, reaches_eof=eof, order_ids=["a1", "absent"], source=source
    )
    assert result.state == "ready", result.reason
    bounds = frame.page_seq_bounds(index, [{"id": id_} for id_ in ids], reaches_eof=eof)
    expected = frame.publish_runs(index, first_seq=bounds[0], last_seq=bounds[1]) if bounds else []
    assert result.value.runs == expected
    assert result.value.ordinals == {
        id_: index.journal_rows[id_] for id_ in ("a1",) if id_ in index.journal_rows
    }
    assert result.value.missing_ids == ["absent"]
    assert result.value.rows == {
        id_: index.journal_rows[id_] for id_ in (*ids, "a1") if id_ in index.journal_rows
    }


def test_summary_and_frame_facts_reject_a_foreign_source(publication):
    root, _ = publication
    assert rm.summary(root, SID, (1, 2, 3.0)).state != "ready"
    assert rm.summary(root, SID, None).state != "ready"
    facts = rm.frame_facts(
        root, SID, collected_ids=["u1"], reaches_eof=False, order_ids=[], source=(1, 2, 3.0)
    )
    assert facts.state != "ready"


def test_companion_metadata_mismatch_is_never_ready(publication):
    import sqlite3

    root, _ = publication
    pub = _pub(root)
    with sqlite3.connect(pub.path) as db:
        (payload,) = db.execute("SELECT payload FROM meta").fetchone()
        meta = json.loads(payload)
        meta["journal_generation"] = "moved"
        db.execute("UPDATE meta SET payload=?", (json.dumps(meta),))
    assert rm.checkpoint_manifest(root, SID).state == "corrupt"


def test_missing_checkpoint_is_not_complete_ready(publication):
    import sqlite3

    root, _ = publication
    pub = _pub(root)
    with sqlite3.connect(pub.path) as db:
        db.execute("DELETE FROM checkpoints WHERE position=0")
    assert rm.checkpoint_manifest(root, SID).state == "corrupt"


def test_corrupt_companion_never_becomes_an_empty_ready_manifest(publication):
    root, _ = publication
    _pub(root).path.write_bytes(b"not sqlite")
    assert rm.checkpoint_manifest(root, SID).state == "corrupt"


def test_duplicate_checkpoint_ids_use_the_last_position(tmp_path):
    """A duplicated checkpoint id keeps the LAST position, like the derivation.

    Caveat: `MAX(position)` -> `MIN(position)` survives this test, because the
    reference derivation applies the same last-position rule and the duplicate is
    never the row a page's bounds depend on. What is checked is that the
    projection keeps every checkpoint row and agrees with the derivation.
    """
    from dataclasses import replace

    from local_operator.session import open_frame as frame

    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    # The token names the DERIVATION, so a variant is published before the first
    # companion exists for this source (a real store cannot produce two
    # derivations for one signature).
    # The duplicate carries a LATER ordinal, so "last position wins" and "first
    # position wins" produce different bounds. A same-seq copy discriminates
    # nothing.
    duplicate = replace(
        index,
        checkpoints=[
            *index.checkpoints,
            replace(
                index.checkpoints[0],
                seq=index.checkpoints[-1].seq + 100,
                ts=index.checkpoints[-1].ts + 1.0,
                turn=index.checkpoints[-1].turn + 1,
            ),
        ],
    )
    _materialize(tmp_path, duplicate)
    root = tmp_path
    source = (index.sig["inode"], index.sig["size"], index.sig["mtime"])
    facts = rm.frame_facts(
        root, SID, collected_ids=["u1"], reaches_eof=False, order_ids=[], source=source
    )
    assert facts.state == "ready", facts.reason
    bounds = frame.page_seq_bounds(duplicate, [{"id": "u1"}], reaches_eof=False)
    assert bounds is not None
    facts_value = facts.value
    assert facts_value is not None
    assert facts_value.runs == frame.publish_runs(
        duplicate, first_seq=bounds[0], last_seq=bounds[1]
    )
    manifest = rm.checkpoint_manifest(root, SID)
    manifest_value = manifest.value
    assert manifest_value is not None
    assert len(manifest_value["checkpoints"]) == len(duplicate.checkpoints)


def test_the_following_run_boundary_is_materialized(publication):
    """A bounded page's runs match the full derivation exactly.

    NOT a mutation discriminator, and it does not claim to be: replacing the
    `first_seq >` helper query with `>=` survives this test, because the run tail
    is materialised from `first_seq <= min(seqs) - 1` onward and the boundary is
    owned by `frame.page_seq_bounds`. The equality with the resident derivation is
    what is checked here; see the round-3 remediation comment for the measured
    non-discrimination.
    """
    from local_operator.session import open_frame as frame

    root, index = publication
    assert len(index.runs) >= 2
    source = (index.sig["inode"], index.sig["size"], index.sig["mtime"])
    page = [{"id": index.checkpoints[0].id}]
    facts = rm.frame_facts(
        root,
        SID,
        collected_ids=[page[0]["id"]],
        reaches_eof=False,
        order_ids=[],
        source=source,
    )
    assert facts.state == "ready", facts.reason
    bounds = frame.page_seq_bounds(index, page, reaches_eof=False)
    assert bounds is not None
    expected = frame.publish_runs(index, first_seq=bounds[0], last_seq=bounds[1])
    assert bounds[1] is not None, "the fixture must have a following run to publish"
    facts_value = facts.value
    assert facts_value is not None
    assert facts_value.runs == expected

    # THE BOUNDARY THAT DISCRIMINATES `>` FROM `>=` needs a store whose run tail
    # is CAPPED: below ``OPEN_FRAME_MAX_ROWS`` the projection loads every run and
    # the helper query is redundant, so only a capped selection shows the
    # difference between "the run after this page" and "a run at this page's own
    # last ordinal". That fixture is built separately below.


def test_the_following_run_helper_is_the_strict_boundary(tmp_path):
    """A capped run tail still matches the full derivation.

    Same caveat as ``test_the_following_run_boundary_is_materialized``: the
    `first_seq >` helper query is redundant inside the cap, so `>=` survives here
    too. Recorded rather than silently overstated.
    """
    from local_operator.session import open_frame as frame

    turns = frame.OPEN_FRAME_MAX_ROWS + 20
    rows: list[dict[str, object]] = []
    for turn in range(1, turns + 1):
        rows.append(
            {
                "id": f"u{turn:05d}",
                "ts": float(turn),
                "type": "message",
                "payload": {"kind": "message", "role": "user", "content": [{"text": "q"}]},
            }
        )
        rows.append(
            {
                "id": f"a{turn:05d}",
                "ts": turn + 0.5,
                "type": "message",
                "payload": {"kind": "message", "role": "assistant", "content": [{"text": "a"}]},
            }
        )
    _journal(tmp_path, rows)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    _materialize(tmp_path, index)
    assert len(index.runs) > frame.OPEN_FRAME_MAX_ROWS
    source = (index.sig["inode"], index.sig["size"], index.sig["mtime"])
    # A page whose last row opens a run: that run must NOT be published as the
    # following one, and the capped selection must not silently drop the tail.
    last_user = [c for c in index.checkpoints if c.kind == "user"][-1]
    assert any(run.first_seq == last_user.seq for run in index.runs)
    page = [{"id": last_user.id}]
    facts = rm.frame_facts(
        tmp_path,
        SID,
        collected_ids=[last_user.id],
        reaches_eof=False,
        order_ids=[],
        source=source,
    )
    assert facts.state == "ready", facts.reason
    bounds = frame.page_seq_bounds(index, page, reaches_eof=False)
    assert bounds is not None
    assert bounds[1] is None
    facts_value = facts.value
    assert facts_value is not None
    assert facts_value.runs == frame.publish_runs(index, first_seq=bounds[0], last_seq=bounds[1])


def test_restored_mtime_is_explicit_existing_witness_limit(publication):
    root, _ = publication
    path = root / "sessions" / SID / "transcript.jsonl"
    before = path.stat()
    path.write_bytes(path.read_bytes().replace(b"hello", b"other"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    # The cache preserves the existing inode/size/mtime protocol; a stronger
    # witness is a scan/page/cache migration, not a guessed ctime here.
    assert rm.checkpoint_manifest(root, SID).state == "ready"


# ---------------------------------------------------------------------------
# Writer mechanics: lock, fsync, collection
# ---------------------------------------------------------------------------


def test_the_cross_process_lock_is_actually_taken(publication, monkeypatch):
    """R4: a no-op flock must fail this."""
    import fcntl

    root, index = publication
    calls: list[tuple[int, int]] = []
    real_flock = fcntl.flock

    def counting(fd, operation):
        calls.append((fd, operation))
        return real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", counting)
    ti.write_index(root, SID, index)
    assert calls and calls[0][1] == fcntl.LOCK_EX


def test_a_stale_writer_preserves_a_patch_that_landed_after_it(publication):
    """R4: dies when the merge is removed — the lock alone is not the guarantee.

    A writer that derived its index BEFORE a naming patch must not publish that
    older naming back over the patch. This is the observable half of "merge under
    the lock": a merge that reads the document it is about to replace.
    """
    root, index = publication
    assert ti.patch_naming(root, SID, {"u1": {"name": "Later", "summary": "s"}})
    stale = dataclasses.replace(index, naming={"prompt_version": 1, "items": {}})
    ti.write_index(root, SID, stale)
    written = json.loads(ti.index_path(root, SID).read_text())
    assert written["naming"]["items"]["u1"]["name"] == "Later", "a stale write dropped a patch"


def test_the_naming_merge_happens_inside_the_lock(publication, monkeypatch):
    """R4: a merge outside the lock loses a patch that lands mid-write."""
    root, index = publication
    entered = threading.Event()
    release = threading.Event()
    real_merge = ti.preserved_naming

    def slow_merge(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return real_merge(*args, **kwargs)

    monkeypatch.setattr(ti, "preserved_naming", slow_merge)
    writer = threading.Thread(target=lambda: ti.write_index(root, SID, index), daemon=True)
    writer.start()
    patcher: threading.Thread | None = None
    try:
        assert entered.wait(10)
        patcher = threading.Thread(
            target=lambda: ti.patch_naming(root, SID, {"u1": {"name": "Raced", "summary": "s"}}),
            daemon=True,
        )
        patcher.start()
        patcher.join(3)
        assert patcher.is_alive(), "the patch did not wait for the writer's lock"
    finally:
        release.set()
        writer.join(10)
        if patcher is not None:
            patcher.join(10)
    assert json.loads(ti.index_path(root, SID).read_text())["naming"]["items"]["u1"]["name"] == (
        "Raced"
    )


def test_a_read_only_fsync_cannot_lose_the_document(publication, monkeypatch):
    """Q10: fsync on a read-only handle is EBADF on Windows and was swallowed."""
    import fcntl

    root, index = publication
    path = ti.index_path(root, SID)
    real_fsync = os.fsync

    def strict(fd):
        mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
        if mode == os.O_RDONLY:
            raise OSError(9, "Bad file descriptor")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", strict)
    updated = dataclasses.replace(index, checkpoints=index.checkpoints[:1])
    ti.write_index(root, SID, updated)
    written = json.loads(path.read_text())
    assert written["checkpoints"] == [
        c.to_payload() for c in updated.checkpoints
    ], "the canonical document was not replaced"


def test_a_failed_replace_keeps_the_previous_document_and_reports(publication, monkeypatch, caplog):
    root, _ = publication
    path = ti.index_path(root, SID)
    before = path.read_bytes()
    real_replace = Path.replace

    def refuse(self, destination):
        if Path(destination) == path:
            raise OSError(28, "No space left on device")
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", refuse)
    parsed = ti.read_index(root, SID)
    assert parsed is not None
    ti.write_index(root, SID, parsed)
    assert path.read_bytes() == before
    assert "could not write the transcript index" in caplog.text
    assert any(record.levelname == "ERROR" for record in caplog.records)


def test_a_stale_parse_is_not_merged_over_a_newer_patch(publication):
    """The reuse must be identity-checked, or a patch disappears (round-1 R4 class).

    ``patch_naming`` hands its parsed document to ``write_index`` to save a full
    decode (round-3 M3). If the file moved between that parse and the lock, the
    handed-over document is stale and the merge must fall back to a fresh read.
    """
    root, _ = publication
    stale_raw = ti._read_raw(root, SID)
    assert stale_raw is not None
    receipt = stale_raw.get("_publication_identity")
    assert isinstance(receipt, tuple)
    # A patch lands AFTER the parse: the document now names a user the stale copy
    # does not know about.
    assert ti.patch_naming(root, SID, {"u2": {"name": "Later", "summary": "s"}})
    parsed = ti.read_index(root, SID)
    assert parsed is not None
    parsed.naming = {"prompt_version": 1, "items": {}}
    ti.write_index(root, SID, parsed, previous=(receipt, stale_raw))
    written = json.loads(ti.index_path(root, SID).read_text())
    assert written["naming"]["items"]["u2"]["name"] == "Later", "a stale parse dropped a patch"


def test_a_stale_head_still_yields_the_naming_sidecar(publication):
    """Round-4 MAJOR-1: the sidecar must be readable exactly when it matters.

    The append case is the one this helper was written for and it is also the case
    where ``header()`` reports ``stale``, so a ``ready`` gate made it unreachable
    and put the whole-document decode back on the write path.
    """
    root, index = publication
    assert ti.patch_naming(root, SID, {"u1": {"name": "Kept", "summary": "s"}})
    path = root / "sessions" / SID / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert rm.header(root, SID).state == "stale"
    sidecar = rm.naming_for_root(root, SID)
    assert sidecar is not None and sidecar["items"]["u1"]["name"] == "Kept"

    # And the WRITE path uses it: with the document read forbidden, a write must
    # still merge the patch instead of raising or dropping it.
    def forbidden(*args, **kwargs):
        raise AssertionError("write_index decoded the whole document on a stale head")

    fresh = dataclasses.replace(index, naming={"prompt_version": 1, "items": {}})
    original = ti._read_raw
    ti._read_raw = forbidden
    try:
        ti.write_index(root, SID, fresh)
    finally:
        ti._read_raw = original
    written = json.loads(ti.index_path(root, SID).read_text())
    assert written["naming"]["items"]["u1"]["name"] == "Kept"


@pytest.mark.asyncio
async def test_a_burst_publishes_nothing_and_coalesces(tmp_path, monkeypatch):
    """QA round 4, cell 2: a burst must not attempt a single publication.

    The rule the daemon measurement produced: while opens are running, this hook
    may only RECORD and re-arm. One timer per session (a later derivation replaces
    the pending one), nothing built, nothing attempted.
    """
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    rm.reset_for_tests()
    built: list[str] = []
    real_publish = rm.publish

    def spy(root, sid, idx):
        built.append(sid)
        return real_publish(root, sid, idx)

    monkeypatch.setattr(rm, "publish", spy)
    for _ in range(13):
        rm.schedule_materialize(tmp_path, SID, index)
    await asyncio.sleep(0.6)  # well inside the idle window
    assert built == [], "a publication was attempted inside the burst"
    assert len(rm._PENDING) == 1 and len(rm._TIMERS) == 1, (rm._PENDING, rm._TIMERS)
    # Quiet long enough, and the one coalesced derivation publishes.
    await asyncio.sleep(rm._MATERIALIZE_IDLE_S + 1.5)
    assert built == [SID], built
    assert rm.header(tmp_path, SID).state == "ready"


@pytest.mark.asyncio
async def test_an_append_between_arming_and_firing_still_publishes(tmp_path, monkeypatch):
    """R6-2: the drop is safe only because a NEWER derivation re-arms and publishes.

    The timer is armed for D1, the journal grows, D2 is derived and offered. If the
    drop swallowed the newer derivation the guard would be losing a write; it must
    publish D2 and leave the head ready for D2's own companion.
    """
    _journal(tmp_path)
    first = ti.refresh_index(tmp_path, SID)
    assert first is not None
    rm.reset_for_tests()
    built: list[str] = []
    real_publish = rm.publish

    def spy(root, sid, idx):
        built.append(rm.token_for(idx)[:8])
        return real_publish(root, sid, idx)

    monkeypatch.setattr(rm, "publish", spy)
    rm.schedule_materialize(tmp_path, SID, first)  # armed for D1
    assert rm._PENDING and rm._TIMERS
    path = tmp_path / "sessions" / SID / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "id": "u99",
                    "ts": 99.0,
                    "type": "message",
                    "payload": {"kind": "message", "role": "user", "content": [{"text": "late"}]},
                }
            )
            + "\n"
        )
    second = ti.refresh_index(tmp_path, SID)
    assert second is not None
    assert rm.token_for(second) != rm.token_for(first), "fixture did not move the derivation"
    rm.schedule_materialize(tmp_path, SID, second)  # replaces the pending derivation
    assert len(rm._PENDING) == 1, "the newer derivation was queued instead of replacing"
    await asyncio.sleep(rm._MATERIALIZE_IDLE_S + 1.2)
    assert built == [rm.token_for(second)[:8]], built
    assert rm.header(tmp_path, SID).state == "ready"


@pytest.mark.asyncio
async def test_a_stale_companion_is_replaced_not_shadowed(publication):
    """R6-2: `_companion_exists` is DERIVATION-specific, and this pins that.

    A helper optimised to "any companion exists for this session" would make every
    later derivation unschedulable, and the suite above would not notice. D1's
    companion on disk must not stop D2 from arming or publishing.
    """
    root, first = publication
    assert rm._companion_exists(root, SID, first)
    path = root / "sessions" / SID / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "id": "u98",
                    "ts": 99.0,
                    "type": "message",
                    "payload": {"kind": "message", "role": "user", "content": [{"text": "late"}]},
                }
            )
            + "\n"
        )
    second = ti.refresh_index(root, SID)
    assert second is not None
    assert rm.token_for(second) != rm.token_for(first)
    assert rm._companion_exists(root, SID, first), "D1's companion must still be there"
    rm.schedule_materialize(root, SID, second)
    assert rm._PENDING, "a stale companion for D1 shadowed the D2 derivation"
    rm._publish_when_idle(ti._key(root, SID), SID)
    # The build runs on its own thread; wait for it rather than assert on a race.
    deadline = time.monotonic() + 10
    while not rm._companion_exists(root, SID, second) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert rm._companion_exists(root, SID, second), "D2 was never published"


@pytest.mark.asyncio
async def test_a_timer_armed_before_a_publication_does_not_republish(tmp_path, monkeypatch):
    """QA round 5: a warm open must never re-publish a companion it just used.

    The cold half of an open arms the idle timer; the publication it needs then
    lands (from the same derivation) before the timer fires. Firing blind would
    call `publish` again, and that call is not a rewrite: `publish` returns at its
    own "already published for this exact derivation" check after a token over the
    derivation, `_path`'s two resolves (the companion path and the cache
    directory), and one `stat` — measured by review round 6 at 6-7 ms and
    scale-invariant (the "~5 s of work" this docstring used to claim was the
    queueing behind the build, not that check). The guard is kept because the
    arming state can be stale: it was read when the decision was made, and a
    future publish path that builds before checking would inherit it.
    """
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    rm.reset_for_tests()
    built: list[str] = []
    real_publish = rm.publish

    def spy(root, sid, idx):
        built.append(sid)
        return real_publish(root, sid, idx)

    monkeypatch.setattr(rm, "publish", spy)
    rm.schedule_materialize(tmp_path, SID, index)  # arms the timer
    assert rm._PENDING and rm._TIMERS
    real_publish(tmp_path, SID, index)  # the companion lands first
    assert rm._companion_exists(tmp_path, SID, index)
    await asyncio.sleep(rm._MATERIALIZE_IDLE_S + 1.0)
    assert built == [], "the idle timer republished a companion that already existed"
    assert rm.header(tmp_path, SID).state == "ready"


@pytest.mark.asyncio
async def test_a_busy_session_keeps_deferring_without_churn(tmp_path, monkeypatch):
    """A session with a refresh in flight is never published, and re-arms once."""
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    rm.reset_for_tests()
    built: list[str] = []
    monkeypatch.setattr(rm, "publish", lambda *a, **k: built.append(str(a[1])))
    key = ti._key(tmp_path, SID)
    armed: list[int] = []
    real_arm = rm._arm

    def counting(k, sid, loop):
        armed.append(1)
        return real_arm(k, sid, loop)

    monkeypatch.setattr(rm, "_arm", counting)
    # Pretend this session is mid-refresh for the whole experiment.
    # The registry is typed for a real refresh (loop, task); this fake stands in
    # for one and only needs to be PRESENT for the hook's busy check.
    ti._IN_FLIGHT[key] = cast(
        "tuple[asyncio.AbstractEventLoop, asyncio.Task[None]]",
        (asyncio.get_running_loop(), asyncio.get_running_loop().create_future()),
    )
    try:
        rm.schedule_materialize(tmp_path, SID, index)
        await asyncio.sleep(rm._MATERIALIZE_IDLE_S * 3)
        assert built == [], "a busy session was published"
        # One arm per quiet period, not a churn: three idle windows, three arms.
        assert 2 <= len(armed) <= 6, armed
        assert len(rm._TIMERS) == 1
    finally:
        ti._IN_FLIGHT.pop(key, None)


@pytest.mark.asyncio
async def test_publish_when_idle_defers_during_paint_hold_and_publishes_after_release(
    tmp_path, monkeypatch
):
    """Background ``read-model-<sid>`` defers while any young paint hold is active."""
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    rm.reset_for_tests()
    monkeypatch.setattr(rm, "_MATERIALIZE_IDLE_S", 0.05)

    built: list[str] = []
    real_publish = rm.publish

    def spy(root, sid, idx):
        built.append(sid)
        return real_publish(root, sid, idx)

    monkeypatch.setattr(rm, "publish", spy)

    release_hold = ti.hold_paint(tmp_path, "other-session")
    try:
        rm.schedule_materialize(tmp_path, SID, index)
        await asyncio.sleep(0.18)
        assert built == [], "materialization must defer while a paint hold is active"
        assert rm._PENDING and rm._TIMERS
    finally:
        release_hold()

    # Once the paint hold clears, the re-armed timer fires and publishes cleanly.
    deadline = time.monotonic() + 3.0
    while not built and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert built == [SID]
    deadline = time.monotonic() + 3.0
    while rm.header(tmp_path, SID).state != "ready" and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert rm.header(tmp_path, SID).state == "ready"


def test_exec_chunked_yields_cooperatively_on_multi_chunk_builds(monkeypatch):
    """``_exec_chunked`` sleeps briefly between full chunks only (0 sleeps for single-chunk)."""
    sleeps: list[float] = []
    yields: list[int] = []
    monkeypatch.setattr(rm.time, "sleep", lambda s: sleeps.append(s))

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE t(x INTEGER)")
        # Single chunk (< chunk_size): zero sleeps, zero yields.
        rm._exec_chunked(
            db,
            "INSERT INTO t VALUES (?)",
            [(1,), (2,)],
            lambda: yields.append(1),
            chunk_size=4,
        )
        assert sleeps == []
        assert yields == []
        assert db.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 2

        # Multi-chunk (5 rows at chunk_size=2 -> 2 full chunks + 1 tail): yields + sleeps twice.
        rm._exec_chunked(
            db,
            "INSERT INTO t VALUES (?)",
            [(3,), (4,), (5,), (6,), (7,)],
            lambda: yields.append(1),
            chunk_size=2,
        )
        assert len(sleeps) == 2
        assert sleeps == [rm._CHUNK_YIELD_S, rm._CHUNK_YIELD_S]
        assert len(yields) >= 2
        assert db.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 7


def test_collection_keeps_the_referenced_token(publication):
    """Round-2 defect: `collect` was handed a dict member where it wanted a token."""
    root, index = publication
    token = rm.token_for(index)
    for _ in range(4):
        ti.write_index(root, SID, index)
    directory = ti.index_path(root, SID).parent / "read-models" / SID
    assert (directory / f"{index_read_token(root)}.sqlite").is_file()
    assert _pub(root).token_id == index_read_token(root)
    assert token == index_read_token(root)
    kept = sorted(path.stem for path in directory.glob("*.sqlite"))
    assert len(kept) <= rm._RETAIN_PREVIOUS + 1


def index_read_token(root: Path) -> str:
    head = ti._read_resume_head(root, SID)
    assert head is not None
    return rm._token_for(
        {
            "version": ti.TRANSCRIPT_INDEX_VERSION,
            "sig": head[0],
            "scan": head[1].to_payload(),
            "journal_generation": head[2],
        }
    )


def test_read_models_of_deleted_sessions_are_reclaimed(publication):
    root, index = publication
    directory = ti.index_path(root, SID).parent / "read-models"
    orphan = directory / "deleted-session"
    orphan.mkdir(parents=True)
    stale = orphan / ("0" * 32 + ".sqlite")
    stale.write_bytes(b"x")
    old = 1_600_000_000
    os.utime(stale, (old, old))
    os.utime(orphan, (old, old))
    ti.write_index(root, SID, index)
    # The FILES go; the empty directory stays. Removing it would make this cache
    # module a directory remover, which the store's guard treats as a
    # session-deletion surface wherever it appears.
    assert not list(orphan.glob("*.sqlite"))
    assert not list(orphan.glob("*.json"))


def test_publication_survives_a_platform_without_fcntl(publication, monkeypatch):
    import builtins

    root, _ = publication
    real_import = builtins.__import__

    def no_fcntl(name, *args, **kwargs):
        if name == "fcntl":
            raise ImportError("fcntl is POSIX-only")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_fcntl)
    assert ti.patch_naming(root, SID, {"u2": {"name": "Portable", "summary": "yes"}})
    raw = json.loads(ti.index_path(root, SID).read_text())
    assert raw["naming"]["items"]["u2"]["name"] == "Portable"


def test_the_paint_cost_does_not_stat_the_cache(publication, monkeypatch):
    root, _ = publication
    journal = (root / "sessions" / SID / "transcript.jsonl").stat()
    calls: list[object] = []
    real_stat = ti._stat_or_none

    def counting(path):
        calls.append(path)
        return real_stat(path)

    monkeypatch.setattr(ti, "_stat_or_none", counting)
    has_previous, _rederive, hydration = ti._cached_refresh_cost(root, SID, journal)
    assert has_previous and hydration > 0
    assert calls == []


def test_the_companion_stays_a_small_fraction_of_the_index(tmp_path):
    """Size guard: facts, not a second copy of the index.

    Built text-heavy on purpose: a conversation's bytes are mostly message text,
    and the projection must store the WITNESSES of those rows (ordinals, roles,
    packed records), never a second copy of the prose.
    """
    rows: list[dict[str, object]] = []
    for turn in range(1, 801):
        rows.append(
            {
                "id": f"u{turn:04d}",
                "ts": float(turn),
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"text": f"question {turn} " * 8}],
                },
            }
        )
        rows.append(
            {
                "id": f"a{turn:04d}",
                "ts": turn + 0.5,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": f"answer {turn} " * 20}],
                },
            }
        )
    _journal(tmp_path, rows)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    _materialize(tmp_path, index)
    # What a reader decodes for this publication: the head alone for a classic
    # document, head + snapshot + committed delta for an incremental store.
    head = ti._read_resume_head(tmp_path, SID)
    assert head is not None
    index_bytes = head[3]
    companion_bytes = rm.header(tmp_path, SID).value.path.stat().st_size
    share = companion_bytes / index_bytes
    print(f"index={index_bytes} companion={companion_bytes} share={share:.1%}")
    assert share < 0.5, f"companion is {share:.1%} of the index"


# ---------------------------------------------------------------------------
# The journal-order half: the same projection, for a read that serves no runs
# ---------------------------------------------------------------------------


def _ready_order_facts(root: Path, index: ti.TranscriptIndex, ids: list[str], order_ids: list[str]):
    result = rm.order_facts(
        root, SID, collected_ids=ids, order_ids=order_ids, source=rm.source_of(index)
    )
    assert result.state == "ready", result.reason
    return result.value


def test_the_order_projection_is_exactly_the_resident_join(publication):
    """The resident join is the CONTROL, and the projection must produce it.

    ``journal_order=1`` without ``open_frame=1`` is answered from the companion
    now, so a page a client paints and the same page answered by an in-process
    index have to be the same payload — including the opener closure (``a1``'s
    coordinate carries ``u1``'s) and the explicit missing id. A projection that
    merely resembles the join is the class of bug the read model's own review
    found: a fact that is almost right is a row moved after paint.
    """
    root, index = publication
    source = rm.source_of(index)
    page = [{"id": "u2"}, {"id": "a2"}]
    control = {"entries": [dict(row) for row in page]}
    ti._remember(ti._key(root, SID), index, ti.index_path(root, SID).stat().st_mtime)
    assert ti.apply_journal_order(root, SID, control, source, ["a1", "absent"]) is True
    ti._reset_for_tests()

    projected = {"entries": [dict(row) for row in page]}
    facts = _ready_order_facts(root, index, ["u2", "a2"], ["a1", "absent"])
    assert rm.apply_order(projected, facts)
    assert projected == control


def test_the_order_projection_carries_an_openers_coordinate_on_its_own(publication):
    """An assistant the page holds still brings its real opening user with it.

    Sparse corrections used to state an assistant's coordinate while its opener
    had none, and the client then ordered a known row against an unknown suffix.
    The closure is part of the answer, not a nicety: without it the projection is
    a fact the resident join would have stated and this one would not.
    """
    root, index = publication
    facts = _ready_order_facts(root, index, ["a1"], ["a1"])
    assert facts.ordinals == {"a1": index.journal_rows["a1"]}
    assert facts.openers["a1"] == ("u1", index.journal_rows["u1"])
    # Annotated because ``apply_order`` writes the coordinate axes into this
    # same dict, and a literal-inferred type would describe only what was here
    # before it ran.
    answer: dict[str, Any] = {"entries": [{"id": "a1"}]}
    assert rm.apply_order(answer, facts)
    assert answer["journal_ordinals"]["u1"] == index.journal_rows["u1"]


def test_the_order_projection_rejects_a_page_this_derivation_never_witnessed(publication):
    """A row the projection does not hold rejects the join, never answers empty."""
    root, index = publication
    result = rm.order_facts(
        root, SID, collected_ids=["absent"], order_ids=["a1"], source=rm.source_of(index)
    )
    assert result.state != "ready"


def test_the_order_projection_rejects_a_foreign_source(publication):
    root, _ = publication
    for source in ((1, 2, 3.0), None):
        result = rm.order_facts(root, SID, collected_ids=["u1"], order_ids=[], source=source)
        assert result.state != "ready", source


def test_the_order_projection_refuses_a_companion_of_an_older_schema(publication):
    """A schema this reader does not know is unsupported, never misread.

    The schema number is the one promise the companion makes about its own
    meaning: an older projection may hold the same tables with rows whose fields
    mean something else. It must therefore degrade to the caller's policy — the
    answer an absent companion gives — rather than answer coordinates from it.
    """
    import sqlite3

    root, index = publication
    pub = _pub(root)
    with sqlite3.connect(pub.path) as db:
        (payload,) = db.execute("SELECT payload FROM meta").fetchone()
        meta = json.loads(payload)
        meta["schema"] = rm.SCHEMA - 1
        db.execute("UPDATE meta SET payload=?", (json.dumps(meta),))
    result = rm.order_facts(
        root, SID, collected_ids=["u1"], order_ids=["a1"], source=rm.source_of(index)
    )
    assert result.state != "ready", result.state


def test_the_order_projection_is_unavailable_without_a_companion(publication):
    """An older or deleted companion degrades to the caller's own policy."""
    root, index = publication
    rm.header(root, SID).value.path.unlink()
    result = rm.order_facts(
        root, SID, collected_ids=["u1"], order_ids=["a1"], source=rm.source_of(index)
    )
    assert result.state == "missing", result.state


def test_the_order_projection_rejects_a_row_a_later_append_added(tmp_path):
    """A companion is a fact about ONE journal, and an append moves it.

    The pre-append projection answers for the rows its own derivation witnessed
    and nothing else: an id from the appended suffix rejects the join rather than
    borrowing the older derivation's coordinates. Serving the older answer with
    the new row in it is precisely the stale-ready shape the caller's policy
    exists to avoid, so it is rejected here rather than narrowed.
    """
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.transcript import Transcript

    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    _materialize(tmp_path, index)
    appended = asyncio.run(
        Transcript(tmp_path / "sessions" / SID).append_message(
            Message(role="user", content=[TextContent(text="appended")])
        )
    )
    new_id = str(getattr(appended, "id", "") or "")
    assert new_id and new_id not in index.journal_rows
    result = rm.order_facts(
        tmp_path, SID, collected_ids=[new_id], order_ids=[], source=rm.source_of(index)
    )
    assert result.state != "ready", "a pre-append projection answered for an appended row"


# ---------------------------------------------------------------------------
# The append-prefix rule (ADR docs/design/transcript-index-off-process.md step 2)
# ---------------------------------------------------------------------------


def _append(path: Path, *rows: dict[str, object]) -> tuple[int, int, float]:
    """Append in place (same inode) and return the grown journal's source."""
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime


def _custom(id_: str, custom_type: str, **details: object) -> dict[str, object]:
    return {
        "id": id_,
        "ts": 99.0,
        "type": "custom",
        "payload": {"custom_type": custom_type, "details": details},
    }


def _all_reads(root: Path, source: Any, *, prefix_ok: bool, collected: list[str]) -> list[str]:
    return [
        rm.summary(root, SID, source, prefix_ok=prefix_ok).state,
        rm.order_facts(
            root, SID, collected_ids=collected, order_ids=[], source=source, prefix_ok=prefix_ok
        ).state,
        rm.frame_facts(
            root,
            SID,
            collected_ids=collected,
            reaches_eof=True,
            order_ids=[],
            source=source,
            prefix_ok=prefix_ok,
        ).state,
    ]


def test_a_run_neutral_append_matches_the_grown_derivation(publication):
    """Every prefix answer equals the resident derivation of the grown journal."""
    from local_operator.session import open_frame as frame

    root, _ = publication
    path = root / "sessions" / SID / "transcript.jsonl"
    source = _append(
        path,
        _custom("s1", "frontend_state_checkpoint_v1", state={}),
        _custom("b1", "session_spend.v1"),
    )
    collected = ["u2", "a2", "s1", "b1"]
    assert _all_reads(root, source, prefix_ok=False, collected=collected) == ["stale"] * 3
    summary = rm.summary(root, SID, source, prefix_ok=True)
    facts = rm.frame_facts(
        root,
        SID,
        collected_ids=collected,
        reaches_eof=True,
        order_ids=["b1", "u1", "absent"],
        source=source,
        prefix_ok=True,
    )
    order = rm.order_facts(
        root,
        SID,
        collected_ids=collected,
        order_ids=["b1", "absent"],
        source=source,
        prefix_ok=True,
    )
    assert (summary.state, facts.state, order.state) == ("ready",) * 3, (
        summary.reason,
        facts.reason,
        order.reason,
    )
    grown = ti.refresh_index(root, SID)
    assert grown is not None
    assert summary.value.scan.rows == grown.scan.rows
    assert summary.value.runs == grown.runs[-1:]
    bounds = frame.page_seq_bounds(grown, [{"id": id_} for id_ in collected], reaches_eof=True)
    assert bounds is not None
    assert facts.value.runs == frame.publish_runs(grown, first_seq=bounds[0], last_seq=bounds[1])
    assert facts.value.rows == {id_: grown.journal_rows[id_] for id_ in (*collected, "u1", "b1")}
    assert facts.value.missing_ids == ["absent"] and order.value.missing_ids == ["absent"]
    assert facts.value.generation == grown.journal_generation
    assert order.value.rows == {id_: grown.journal_rows[id_] for id_ in (*collected, "b1")}


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            {
                "id": "u9",
                "ts": 9.0,
                "type": "message",
                "payload": {"kind": "message", "role": "user", "content": [{"text": "q"}]},
            },
            id="message-opens-a-run",
        ),
        pytest.param(_custom("m1", "completion_attention", token="t", anchor="u2"), id="marker"),
        pytest.param(_custom("u1", "session_spend.v1"), id="repeats-a-covered-id"),
        pytest.param({"id": "c1", "ts": 9.0, "type": "compaction", "payload": {}}, id="compaction"),
    ],
)
def test_an_append_that_can_move_a_fact_is_never_prefix_ready(publication, row):
    root, _ = publication
    source = _append(root / "sessions" / SID / "transcript.jsonl", row)
    assert "ready" not in _all_reads(root, source, prefix_ok=True, collected=["u2", "a2"])


def test_a_torn_or_oversized_tail_and_an_in_place_rewrite_are_refused(publication, monkeypatch):
    root, _ = publication
    path = root / "sessions" / SID / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id":"half","type":"custom"')  # no newline: a write in flight
    st = path.stat()
    torn = (st.st_ino, st.st_size, st.st_mtime)
    assert "ready" not in _all_reads(root, torn, prefix_ok=True, collected=["u2"])

    with path.open("a", encoding="utf-8") as handle:
        handle.write(',"payload":{"custom_type":"x"}}\n')
    st = path.stat()
    whole = (st.st_ino, st.st_size, st.st_mtime)
    assert _all_reads(root, whole, prefix_ok=True, collected=["u2"]) == ["ready"] * 3
    monkeypatch.setattr(rm, "_PREFIX_TAIL_MAX_BYTES", 8)
    assert "ready" not in _all_reads(root, whole, prefix_ok=True, collected=["u2"])
    monkeypatch.undo()

    # Same inode, rewritten in place and longer: the covered last row moved, so
    # the prefix is not proved and nothing answers from it.
    data = path.read_bytes()
    with path.open("r+b") as handle:
        handle.write(data.replace(b'"q1"', b'"Q1-rewritten"'))
    st = path.stat()
    rewritten = (st.st_ino, st.st_size, st.st_mtime)
    assert "ready" not in _all_reads(root, rewritten, prefix_ok=True, collected=["u2"])


def _settled_tail_journal(root: Path) -> Path:
    """One run whose completion marker settled it: ``start, u1, a1, marker``."""
    return _journal(
        root,
        [
            _custom("s1", "attention_started", token="t1"),
            *_rows(1),
            _custom("m1", "completion_attention", token="t1", kind="complete", anchor="a1"),
        ],
    )


def test_a_start_appended_to_a_settled_run_answers_as_the_resident_scan(tmp_path):
    """Review round 1, M1 / QA Q1: ``attention_started`` is not answer-neutral.

    ``_Derivation.emit`` settles the tail run only while its marker follows the
    last start, so a start appended after a settled run reopens it. The prefix
    read must not keep serving the companion's settled tail.
    """
    from local_operator.session import open_frame as frame

    path = _settled_tail_journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None and index.runs[-1].settled
    _materialize(tmp_path, index)
    ti._reset_for_tests()
    source = _append(path, _custom("s2", "attention_started", token="t2"))
    collected = ["u1", "a1", "m1", "s2"]
    # Every companion read happens BEFORE the resident refresh below, which
    # republishes and would leave these reads nothing to answer from.
    summary = rm.summary(tmp_path, SID, source, prefix_ok=True)
    facts = rm.frame_facts(
        tmp_path,
        SID,
        collected_ids=collected,
        reaches_eof=True,
        order_ids=[],
        source=source,
        prefix_ok=True,
    )
    states = _all_reads(tmp_path, source, prefix_ok=True, collected=collected)
    ti._reset_for_tests()
    grown = ti.refresh_index(tmp_path, SID)
    assert grown is not None and not grown.runs[-1].settled
    # Answering is allowed only with the resident scan's answer (open run).
    if summary.state == "ready":
        assert summary.value.runs == grown.runs[-1:]
    if facts.state == "ready":
        bounds = frame.page_seq_bounds(grown, [{"id": id_} for id_ in collected], reaches_eof=True)
        assert bounds is not None
        assert facts.value.runs == frame.publish_runs(
            grown, first_seq=bounds[0], last_seq=bounds[1]
        )
    # Today the rule falls back on a start row.
    assert "ready" not in states, states


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_custom("b1", "session_spend.v1", usd=0.1), id="spend"),
        pytest.param(_custom("f1", "frontend_state_checkpoint_v1", state={}), id="checkpoint"),
        pytest.param(_custom("x1", "a_custom_type_nobody_wrote_yet.v9"), id="unknown-custom"),
    ],
)
def test_an_accepted_tail_row_is_answer_neutral_on_a_settled_run(tmp_path, row):
    """Every accepted kind leaves summary, run facts and order exactly resident.

    Pinned on a SETTLED tail run, the shape where a row that moved settlement
    would show (M1). An unknown custom type is accepted because the resident
    classifier itself calls it ``other`` -- the rule asks that classifier, so
    the day it learns the type as a start or marker this read refuses it.
    """
    from local_operator.session import open_frame as frame

    path = _settled_tail_journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    _materialize(tmp_path, index)
    ti._reset_for_tests()
    source = _append(path, row)
    collected = ["u1", "a1", "m1", str(row["id"])]
    summary = rm.summary(tmp_path, SID, source, prefix_ok=True)
    facts = rm.frame_facts(
        tmp_path,
        SID,
        collected_ids=collected,
        reaches_eof=True,
        order_ids=[str(row["id"])],
        source=source,
        prefix_ok=True,
    )
    order = rm.order_facts(
        tmp_path, SID, collected_ids=collected, order_ids=[], source=source, prefix_ok=True
    )
    assert (summary.state, facts.state, order.state) == ("ready",) * 3
    ti._reset_for_tests()
    grown = ti.refresh_index(tmp_path, SID)
    assert grown is not None and grown.runs[-1].settled
    assert summary.value.runs == grown.runs[-1:]
    assert summary.value.scan.rows == grown.scan.rows
    bounds = frame.page_seq_bounds(grown, [{"id": id_} for id_ in collected], reaches_eof=True)
    assert bounds is not None
    assert facts.value.runs == frame.publish_runs(grown, first_seq=bounds[0], last_seq=bounds[1])
    assert facts.value.rows == {id_: grown.journal_rows[id_] for id_ in collected}
    assert order.value.rows == {id_: grown.journal_rows[id_] for id_ in collected}


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            {"id": "z1", "ts": 9.0, "type": "brand_new_row_type", "payload": {}}, id="unknown-type"
        ),
        pytest.param(
            {
                "id": "h1",
                "ts": 9.0,
                "type": "message",
                "payload": {"kind": "custom", "custom_type": "wake", "content": "x"},
            },
            id="injected-message",
        ),
        pytest.param(_custom("s9", "attention_started", token="t9"), id="start"),
    ],
)
def test_a_row_the_classifier_does_not_call_neutral_falls_back(publication, row):
    root, _ = publication
    source = _append(root / "sessions" / SID / "transcript.jsonl", row)
    assert "ready" not in _all_reads(root, source, prefix_ok=True, collected=["u2", "a2"])


def test_an_other_row_is_answer_neutral_to_the_derivation():
    """The one assumption ``_ANSWER_NEUTRAL_KINDS`` rests on, pinned directly.

    Feeding ``other`` rows into ``_Derivation`` -- after a settled run and mid
    run -- must leave every emitted checkpoint, message and run unchanged. If the
    derivation ever starts reading ``other`` rows this fails, and the prefix
    rule must narrow with it.
    """
    assert rm._ANSWER_NEUTRAL_KINDS == frozenset({"other"})
    rows = [
        _custom("s1", "attention_started", token="t1"),
        *_rows(1),
        _custom("m1", "completion_attention", token="t1", kind="complete", anchor="a1"),
        _custom("s2", "attention_started", token="t2"),
        *[{**r, "id": f"{r['id']}b"} for r in _rows(1)],
    ]
    filler = _custom("o", "session_spend.v1")

    def derive(with_other: bool) -> Any:
        state = ti._Derivation()
        ordinal = 0
        for row in rows:
            for item in ([row, {**filler, "id": f"o{ordinal}"}] if with_other else [row]):
                line = json.dumps(item).encode()
                classified = ti._classify(ordinal, 0, 0, line[: ti._ROW_HEAD_BYTES], line)
                if str(item["id"]).startswith("o"):
                    assert classified.kind == "other"
                state.consume(classified)
                ordinal += 1
        checkpoints, messages, runs = state.emit(
            prior_checkpoints=[], prior_messages=[], turn_base=0
        )
        # Ordinals shift by construction; compare everything ordinal-free.
        strip = lambda items: [  # noqa: E731
            {
                f.name: getattr(i, f.name)
                for f in dataclasses.fields(i)
                if "seq" not in f.name and "ordinal" not in f.name
            }
            for i in items
        ]
        return strip(checkpoints), strip(messages), strip(runs)

    assert derive(True) == derive(False)


# ---------------------------------------------------------------------------
# Dead-writer temp reclamation
#
# A KILLED builder never reaches its `finally`, so `<token>.<pid>.tmp` and the
# SQLite `-journal` beside it leaked forever (~961 files on one operator store).
# These pin the sweep's invariant: name-matched, not ours, older than the grace,
# and the writer provably gone (dead pid, or a pid reused by a later process).
# ---------------------------------------------------------------------------

_OLD = 1_600_000_000  # 2020: far older than any grace and any live process


def _read_models(root: Path) -> Path:
    return ti.index_path(root, SID).parent / "read-models"


def _dead_pid() -> int:
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    if procstate.pid_liveness(child.pid) is not False:
        pytest.skip("the reaped child's pid was reused before the probe")
    return child.pid


def _leak(directory: Path, name: str, mtime: float) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"leaked")
    os.utime(path, (mtime, mtime))
    return path


def _sleeper():
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_a_killed_writers_temps_are_reclaimed_by_collect(publication):
    root, index = publication
    pid = _dead_pid()
    own = _read_models(root) / SID
    other = _read_models(root) / "another-session"
    leaked = [
        _leak(own, f"{'a' * 32}.{pid}.tmp", _OLD),
        _leak(own, f"{'a' * 32}.{pid}.tmp-journal", _OLD),
        _leak(own, f"{'b' * 32}.naming.{pid}.naming.tmp", _OLD),
        # The per-write names ``atomic_files.unique_temp`` builds now
        # (``<pid>.<thread>.<hex>``): a killed writer leaves these too.
        _leak(own, f"{'e' * 32}.sqlite.{pid}.12345.0badf00d.tmp", _OLD),
        _leak(own, f"{'e' * 32}.sqlite.{pid}.12345.0badf00d.tmp-journal", _OLD),
        _leak(own, f"{'f' * 32}.naming.json.{pid}.12345.0badf00d.tmp", _OLD),
        # Another LIVE session's directory: _sweep_orphans skips it (its index
        # exists), so only the temp sweep can reach these.
        _leak(other, f"{'c' * 32}.{pid}.tmp", _OLD),
        _leak(other, f"{'c' * 32}.{pid}.tmp-journal", _OLD),
    ]
    (ti.index_path(root, "another-session")).parent.mkdir(parents=True, exist_ok=True)
    ti.index_path(root, "another-session").write_text("{}", encoding="utf-8")
    companion = _leak(other, f"{'d' * 32}.sqlite", _OLD)
    rm.collect(root, SID, rm.token_for(index))
    assert [path.name for path in leaked if path.exists()] == []
    # A companion is never a temp, however old.
    assert companion.exists()


def test_a_young_temp_is_kept_even_when_its_writer_is_dead(publication):
    root, index = publication
    young = _leak(_read_models(root) / SID, f"{'a' * 32}.{_dead_pid()}.tmp", time.time())
    rm.collect(root, SID, rm.token_for(index))
    assert young.exists()


def test_this_processs_own_temps_are_never_swept(publication):
    root, index = publication
    directory = _read_models(root) / SID
    mine = [
        _leak(directory, f"{'a' * 32}.{os.getpid()}.tmp", _OLD),
        _leak(directory, rm.unique_temp(directory / f"{'b' * 32}.sqlite").name, _OLD),
    ]
    rm.collect(root, SID, rm.token_for(index))
    assert all(path.exists() for path in mine)


def test_a_live_foreign_writers_temp_is_kept(publication, monkeypatch):
    root, index = publication
    child = _sleeper()
    try:
        # Grace 0 so a file written AFTER the peer started already qualifies by
        # age; it must still survive because its writer is alive and is the
        # process that wrote it (started before the file).
        time.sleep(1.1)
        monkeypatch.setattr(rm, "_ORPHAN_GRACE_S", -5.0)
        live = _leak(_read_models(root) / SID, f"{'a' * 32}.{child.pid}.tmp", time.time())
        rm.collect(root, SID, rm.token_for(index))
        assert live.exists()
    finally:
        child.kill()
        child.wait()


def test_a_temp_whose_pid_was_reused_by_a_later_process_is_reclaimed(publication):
    root, index = publication
    child = _sleeper()
    try:
        if procstate.birth_token(child.pid) is None:
            pytest.skip("this platform reports no process start time")
        # The file predates the process now holding its pid: the writer is gone.
        reused = _leak(_read_models(root) / SID, f"{'a' * 32}.{child.pid}.tmp", _OLD)
        rm.collect(root, SID, rm.token_for(index))
        assert not reused.exists()
    finally:
        child.kill()
        child.wait()


def test_retention_of_companions_is_unchanged_by_the_temp_sweep(publication):
    root, index = publication
    directory = _read_models(root) / SID
    stale = [_leak(directory, f"{n:032x}.sqlite", _OLD + n) for n in range(1, 6)]
    rm.collect(root, SID, rm.token_for(index))
    kept = sorted(path.stem for path in directory.glob("*.sqlite"))
    assert rm.token_for(index) in kept
    assert len(kept) == rm._RETAIN_PREVIOUS + 1
    # The newest stale one is the retained predecessor (_RETAIN_PREVIOUS == 1).
    assert [p.exists() for p in stale] == [False, False, False, False, True]


def test_a_finished_build_removes_its_journal_sibling(tmp_path, monkeypatch):
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    real = rm._head_token
    seen: list[Path] = []

    def head_token(root, sid):
        # Stand in for SQLite having left its rollback journal beside the temp
        # (it does when the process dies mid-transaction or the journal outlives
        # a failed close); the `finally` must not leave it behind.
        for temp in (_read_models(tmp_path) / SID).glob(f"*.{os.getpid()}.*.tmp"):
            journal = Path(f"{temp}-journal")
            journal.write_bytes(b"journal")
            seen.append(journal)
        return real(root, sid)

    monkeypatch.setattr(rm, "_head_token", head_token)
    rm.publish(tmp_path, SID, index)
    assert seen, "the build never reached its compare-and-publish"
    assert [path.name for path in seen if path.exists()] == []
    ti._reset_for_tests()


def test_retain_previous_is_one_and_orphan_sweep_rotates_past_limit(tmp_path):
    """_RETAIN_PREVIOUS is 1 and _sweep_orphans advances its cursor across >limit dirs."""
    assert rm._RETAIN_PREVIOUS == 1
    rm._ORPHAN_SWEEP_CURSOR = 0

    rm_root = _read_models(tmp_path)
    rm_root.mkdir(parents=True, exist_ok=True)
    # Create 10 live/orphan dirs and sweep with limit=3 -> must reach all orphans across passes.
    # Leading 6 dirs are LIVE (have index_path), trailing 4 are ORPHAN (no index_path).
    ti._index_dir(tmp_path).mkdir(parents=True, exist_ok=True)
    live_sids = [f"a_live_{i:02d}" for i in range(6)]
    orphan_sids = [f"z_orphan_{i:02d}" for i in range(4)]
    for sid in live_sids:
        ti.index_path(tmp_path, sid).write_text("{}")
        _leak(rm_root / sid, "tok.sqlite", _OLD)
    orphan_files = [_leak(rm_root / sid, "tok.sqlite", _OLD) for sid in orphan_sids]

    # With limit=3 and no rotating cursor, only a_live_00..02 would ever be scanned.
    for _ in range(4):
        rm._sweep_orphans(tmp_path, rm_root, "current_sid", limit=3)

    assert all(not f.exists() for f in orphan_files), "rotating cursor must reach trailing orphans"
    assert all((rm_root / sid / "tok.sqlite").exists() for sid in live_sids)


# ---------------------------------------------------------------------------
# Retry telemetry and same-content reselect avoidance
# ---------------------------------------------------------------------------


def test_a_clean_read_reports_zero_retries(publication):
    root, _index = publication
    calls: list[str] = []
    retries: list[int] = []

    def select(db: sqlite3.Connection, pub: rm.Publication, meta: dict[str, Any]) -> str:
        calls.append(pub.token_id)
        return "selected"

    result = rm._read(root, SID, select, retries_out=retries)
    assert result.state == "ready" and result.value == "selected"
    assert len(calls) == 1 and retries == [0]


def test_a_retry_on_the_same_content_address_reuses_the_selection(publication, monkeypatch):
    """A moved head that re-derives the same token must not re-run the select."""
    root, _index = publication
    calls: list[str] = []
    real_current = rm._current
    checks = 0

    def current(pub: rm.Publication) -> bool:
        nonlocal checks
        checks += 1
        # The pre-select check passes; the post-select check sees the head
        # document "move" with the same derivation; every later check passes.
        if checks == 2:
            return False
        return real_current(pub)

    def select(db: sqlite3.Connection, pub: rm.Publication, meta: dict[str, Any]) -> dict[str, Any]:
        calls.append(pub.token_id)
        rows = db.execute(
            "SELECT position, payload FROM condensed_runs ORDER BY position"
        ).fetchall()
        return {"token": pub.token_id, "positions": [int(pos) for pos, _blob in rows]}

    monkeypatch.setattr(rm, "_current", current)
    retries: list[int] = []
    result = rm._read(root, SID, select, retries_out=retries)
    assert result.state == "ready"
    assert retries == [1], "the retry loop fired once"
    assert len(calls) == 1, "the same content address reused the first selection"
    assert result.value["token"] == calls[0]


def test_a_retry_after_a_real_publication_move_re_selects(publication, monkeypatch):
    """A different derivation token re-runs the select against the new companion."""
    root, _index = publication
    calls: list[str] = []
    moved = False

    def select(db: sqlite3.Connection, pub: rm.Publication, meta: dict[str, Any]) -> str:
        nonlocal moved
        calls.append(pub.token_id)
        if not moved:
            moved = True
            # The publication advances mid-select: an append, a refresh and a
            # new companion head.
            path = root / "sessions" / SID / "transcript.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "id": "u9",
                            "ts": 9.0,
                            "type": "message",
                            "payload": {
                                "kind": "message",
                                "role": "user",
                                "content": [{"text": "late"}],
                            },
                        }
                    )
                    + "\n"
                )
            fresh = ti.refresh_index(root, SID)
            assert fresh is not None
            assert rm.publish(root, SID, fresh) is not None
        return pub.token_id

    retries: list[int] = []
    result = rm._read(root, SID, select, retries_out=retries)
    assert result.state == "ready"
    assert retries == [1]
    assert len(calls) == 2, "a moved publication re-selected from its new companion"
    assert calls[0] != calls[1]
    assert result.value == calls[1]


def test_a_witnessed_selection_is_not_reused_across_a_replaced_companion(publication, monkeypatch):
    """Same token but a new companion file: the witness must be re-read, not reused."""
    root, _index = publication
    calls: list[str] = []
    real_current = rm._current
    real_file_identity = rm._file_identity
    checks = 0
    identity_calls = 0

    def current(pub: rm.Publication) -> bool:
        nonlocal checks
        checks += 1
        if checks == 2:
            return False
        return real_current(pub)

    def file_identity(path: Path) -> tuple[int, int, int, int]:
        nonlocal identity_calls
        identity_calls += 1
        identity = real_file_identity(path)
        # Call 1-2 bracket the select; call 3 is the retry's reuse probe, which
        # sees a replaced companion file; later calls see the original again.
        if identity_calls == 3:
            return (identity[0], identity[1] + 1, identity[2], identity[3])
        return identity

    def select(db: sqlite3.Connection, pub: rm.Publication, meta: dict[str, Any]) -> str:
        calls.append(pub.token_id)
        return "selected"

    monkeypatch.setattr(rm, "_current", current)
    monkeypatch.setattr(rm, "_file_identity", file_identity)
    retries: list[int] = []
    result = rm._read(root, SID, select, witness_file=True, retries_out=retries)
    assert result.state == "ready"
    assert retries == [1]
    assert len(calls) == 2, "a replaced companion file is re-selected, never reused"


def test_condensed_window_reports_its_retry_count(publication):
    root, index = publication
    retries: list[int] = []
    result = rm.condensed_window(
        root, SID, limit_turns=4, source=rm.source_of(index), retries_out=retries
    )
    assert result.state == "ready"
    assert isinstance(result.value, rm.CondensedWindowSelection)
    assert retries == [0]


def _append_message_row(root: Path) -> None:
    path = root / "sessions" / SID / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "u9",
                    "ts": 9.0,
                    "type": "message",
                    "payload": {
                        "kind": "message",
                        "role": "user",
                        "content": [{"text": "late"}],
                    },
                }
            )
            + "\n"
        )


def _inject_append_on_selector_live_read(root: Path, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Append a message row right after the selector's OWN live journal read.

    The append lands between the selector's live read and its return, so the
    post-select ``current()`` check fails and the read retries: the window the
    retry loop exists for. ``list[bool]`` records whether it fired.
    """
    real_signature = rm._journal_signature
    fired: list[bool] = []

    def racing_signature(root_arg: Path, sid_arg: str) -> tuple[int, int, float] | None:
        signature = real_signature(root_arg, sid_arg)
        frame = inspect.currentframe()
        caller = frame.f_back if frame is not None else None
        if not fired and caller is not None and caller.f_code.co_name == "select":
            fired.append(True)
            _append_message_row(root)
        return signature

    monkeypatch.setattr(rm, "_journal_signature", racing_signature)
    return fired


def test_reuse_never_serves_a_manifest_state_stale_against_an_append_during_select(
    publication, monkeypatch
):
    """A live-journal selector must re-run after an append, not reuse its selection.

    ``checkpoint_manifest``'s selector reads the live journal signature to choose
    ``ready`` vs ``building``. Reuse on a same-content retry would answer the
    pre-append ``ready`` where a fresh select sees the appended non-neutral row
    and answers ``building``.
    """
    root, _index = publication
    fired = _inject_append_on_selector_live_read(root, monkeypatch)
    result = rm.checkpoint_manifest(root, SID, prefix_ok=True)
    assert fired == [True], "the selector's own live read triggered the append"
    assert result.state == "building"


def test_reuse_never_serves_cold_tail_facts_stale_against_an_append_during_select(
    publication, monkeypatch
):
    """``is_prefix`` is a live-journal fact: an append during select forbids reuse."""
    root, _index = publication
    fired = _inject_append_on_selector_live_read(root, monkeypatch)
    result = rm.cold_tail_facts(root, SID, prefix_ok=True)
    assert fired == [True], "the selector's own live read triggered the append"
    assert result.state == "ready"
    facts = result.value
    assert isinstance(facts, rm.TailFacts)
    assert facts.is_prefix is True, "the appended row must be seen, not the pre-append False"


@pytest.mark.asyncio
async def test_publish_when_idle_defers_behind_an_interactive_open_window(tmp_path, monkeypatch):
    """A recent interactive open (no paint hold needed) defers the background build."""
    ti._reset_for_tests()
    rm.reset_for_tests()
    _journal(tmp_path)
    index = ti.refresh_index(tmp_path, SID)
    assert index is not None
    rm.reset_for_tests()
    monkeypatch.setattr(rm, "_MATERIALIZE_IDLE_S", 0.05)
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.3)

    built: list[str] = []
    real_publish = rm.publish

    def spy(root, sid, idx):
        built.append(sid)
        return real_publish(root, sid, idx)

    monkeypatch.setattr(rm, "publish", spy)

    # An interactive open just happened (no per-session hold is live).
    ti.note_interactive_open("other-session")
    try:
        rm.schedule_materialize(tmp_path, SID, index)
        await asyncio.sleep(0.15)
        assert built == [], "materialization must defer while the window is fresh"
        assert rm._PENDING and rm._TIMERS
    finally:
        # Clear only the interactive window: a full reset would cancel the
        # re-armed timer this test is about to let fire.
        ti._INTERACTIVE_AT = 0.0
        ti._INTERACTIVE_SESSION = None

    deadline = time.monotonic() + 3.0
    while not built and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert built == [SID]
