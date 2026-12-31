"""The bounded index warm: one test per guard, plus the selection rule.

Every guard here answers "not now" for a reason the operator can read (the
reason string names the measurement), and each is injected rather than simulated:
a test cannot make a disk full or a host busy, and a guard nobody can exercise is
a guard nobody knows works.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import cast

import pytest

from local_operator.session import index_prewarm as prewarm
from local_operator.session.transcript_index import probe_index


@pytest.fixture(autouse=True)
def quiet_host(monkeypatch):
    """Neutralise BOTH resource guards for the tests about the queue.

    Not a convenience: both guards really do fire in this environment — the
    pytest tmp volume reported 862 MB free and this host's load per CPU was
    around 10 while these ran — so every test that expects a scan must say which
    disk and which host it is scanning on. Each guard's own behaviour is pinned
    by its own test below, which overrides this fixture.
    """
    monkeypatch.setattr(prewarm, "free_bytes", lambda _root=None: 1 << 40)
    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: 0.0)


def journal(tmp_path, session_id: str, *, mtime: float) -> str:
    """One session directory with a journal, stamped at ``mtime``."""
    directory = tmp_path / "sessions" / session_id
    directory.mkdir(parents=True)
    path = directory / "transcript.jsonl"
    path.write_text(
        '{"id":"u1","ts":1.0,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[{"text":"hello"}]}}\n',
        encoding="utf-8",
    )
    os.utime(path, (mtime, mtime))
    return session_id


async def build_index(root, session_id: str) -> None:
    """Write a CURRENT index cache for ``session_id`` through the real scanner."""
    from local_operator.session.transcript_index import refresh_index

    await asyncio.to_thread(refresh_index, root, session_id)
    assert probe_index(root, session_id).state == "ready"


@pytest.mark.asyncio
async def test_journals_owing_either_job_are_the_candidates(tmp_path):
    """Newest first, both reasons, stop at the limit."""
    root = tmp_path
    old = journal(root, "old", mtime=1_000.0)
    new = journal(root, "new", mtime=3_000.0)
    fresh = journal(root, "fresh", mtime=2_000.0)
    # A CURRENT cache for one of them: the warm must not spend a scan on it.
    await build_index(root, fresh)

    # EITHER REASON QUALIFIES (review round 1, F4): ``fresh`` owes no refresh, but
    # its tail anchor is not current either, so the queue still visits it. The list
    # used to be index-only, which silently starved the anchor pass.
    assert prewarm.sessions_needing_warm(root, limit=2) == [new, fresh]
    assert prewarm.sessions_needing_warm(root, limit=5) == [new, fresh, old]


@pytest.mark.asyncio
async def test_the_warm_scans_the_candidates_and_leaves_a_current_cache(tmp_path):
    root = tmp_path
    ids = [journal(root, f"s{index}", mtime=1_000.0 + index) for index in range(3)]
    assert [probe_index(root, sid).state for sid in ids] == ["stale"] * 3

    started = await prewarm.warm_index_cache(root, limit=3)

    assert started == 3
    assert [probe_index(root, sid).state for sid in ids] == ["ready"] * 3


@pytest.mark.asyncio
async def test_the_disk_guard_skips_the_whole_warm(tmp_path, monkeypatch):
    """Under the floor nothing is listed, nothing is scanned, and the reason says why."""
    root = tmp_path
    journal(root, "s1", mtime=1_000.0)
    monkeypatch.setattr(
        prewarm, "free_bytes", lambda _root=None: prewarm.PREWARM_MIN_FREE_BYTES - 1
    )

    def fail(*_args, **_kwargs):  # pragma: no cover - a guard test must not reach it
        raise AssertionError("the warm scanned with too little disk free")

    monkeypatch.setattr(prewarm, "start_refresh", fail)
    disk_reason = prewarm.skip_reason(root)
    assert disk_reason is not None and disk_reason.startswith("disk: ")
    assert await prewarm.warm_index_cache(root, limit=3) == 0
    assert prewarm.start_index_prewarm(root) is None


@pytest.mark.asyncio
async def test_a_busy_host_degrades_the_warm_to_one_journal(tmp_path, monkeypatch):
    """Load PACES the queue now; it does not refuse it (the pre-warm degradation).

    The old rule refused the whole warm at or above ``PREWARM_MAX_LOAD_PER_CPU``,
    which on this fleet is the working day: QA measured the refusal (``load: 1.28 per
    CPU ...``, 0 caches) on a host that then never warmed anything. A busy host now
    gets ONE journal per pass — the work is a single scan that yields the loop between
    journals — and ``skip_reason`` answers only for DISK pressure.
    """
    root = tmp_path
    for index in range(3):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: prewarm.PREWARM_MAX_LOAD_PER_CPU)

    assert prewarm.skip_reason(root) is None, "load must not refuse the whole warm"
    pace = prewarm.pace_reason()
    assert pace is not None and pace.startswith("load: ")
    assert (
        await prewarm.warm_index_cache(root, limit=3) == 1
    ), "a busy host warms exactly one journal, not none"
    # ... and the startup hook still schedules the (degraded) pass rather than
    # declining to create a task.
    assert prewarm.start_index_prewarm(root) is not None


@pytest.mark.asyncio
async def test_the_per_session_warm_schedules_the_refresh_and_never_raises(tmp_path, monkeypatch):
    """``start_session_warm`` is the per-session path: schedule, return, no wait."""
    root = tmp_path
    journal(root, "s1", mtime=1_000.0)
    started: list[str] = []

    monkeypatch.setattr(prewarm, "start_refresh", lambda _root, sid: started.append(sid))

    assert prewarm.start_session_warm(root, "s1") is True
    assert started == ["s1"]

    # A machine under disk pressure takes no work and reports it instead of raising.
    monkeypatch.setattr(
        prewarm, "free_bytes", lambda _root=None: prewarm.PREWARM_MIN_FREE_BYTES - 1
    )
    assert prewarm.start_session_warm(root, "s1") is False


@pytest.mark.asyncio
async def test_a_host_that_gets_busy_mid_warm_drops_the_rest_of_the_queue(tmp_path, monkeypatch):
    """The queue is the first thing to go: it is the work nobody is waiting on."""
    root = tmp_path
    for index in range(3):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    measured = {"load": 0.0}
    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: measured["load"])

    real_start = prewarm.start_refresh
    calls = []

    def measured_start(_root, session_id):
        # ``start_refresh`` is the SYNCHRONOUS single-flight entry point that
        # returns its task; the scan it starts is what takes the time.
        calls.append(session_id)
        # The host gets busy after the FIRST journal.
        measured["load"] = prewarm.PREWARM_MAX_LOAD_PER_CPU
        return real_start(_root, session_id)

    monkeypatch.setattr(prewarm, "start_refresh", measured_start)
    started = await prewarm.warm_index_cache(root, limit=3)

    assert len(calls) == 1, f"the queue kept going under load: {calls}"
    assert started == 1


@pytest.mark.asyncio
async def test_an_unmeasurable_disk_or_load_does_not_drop_the_warm(tmp_path, monkeypatch):
    """``None`` is "cannot tell", not "full" or "busy": the guard protects a disk we can see."""
    root = tmp_path
    monkeypatch.setattr(prewarm, "free_bytes", lambda _root=None: None)
    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: None)

    assert prewarm.skip_reason(root) is None


@pytest.mark.asyncio
async def test_starting_the_warm_never_blocks_and_never_raises(tmp_path, monkeypatch):
    """The daemon's startup is what an attach waits on: the warm may not be in it."""
    root = tmp_path
    for index in range(4):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    # A refresh that cannot finish until ``hold`` opens, so the warm stays
    # pending while the assertion below runs.
    hold = asyncio.Event()
    real_start = prewarm.start_refresh
    began_refreshes: list[str] = []

    def slow_start(_root, session_id):
        # SYNCHRONOUS, because ``start_refresh`` is: it returns its task, and the
        # task is what waits here. The record is taken HERE, before the task is
        # created, so it marks the moment the warm REACHED the refresh queue — not
        # the moment a refresh got past the gate. Recording after ``hold`` (as an
        # earlier revision did) could never fire before ``hold.set()`` below, so
        # the assertion held for every implementation, inline or not.
        began_refreshes.append(session_id)

        async def scan():
            await hold.wait()
            task, _started = real_start(_root, session_id)
            await task

        return asyncio.get_running_loop().create_task(scan()), True

    monkeypatch.setattr(prewarm, "start_refresh", slow_start)
    task = prewarm.start_index_prewarm(root)

    # The question this used to ask with a 50 ms wall clock — "did startup wait
    # for the warm?" — is now asked of the work itself: no journal had reached
    # ``start_refresh`` when the starter returned. ``start_index_prewarm`` is
    # synchronous and only SCHEDULES ``warm_index_cache``; the loop has not run
    # that task yet, so the queue cannot have been entered. HOW IT FAILS: a
    # starter that drove the queue inline (called ``warm_index_cache``'s body or
    # ``start_refresh`` itself before returning) appends a session id in
    # ``slow_start`` before this line and fails on any host, fast or loaded; the
    # wall clock instead failed whenever a loaded runner spent 50 ms on anything.
    assert task is not None
    assert began_refreshes == [], "start_index_prewarm ran the warm inline instead of scheduling it"
    hold.set()
    await task
    # And a failure inside the queue is the task's, never the caller's.
    monkeypatch.setattr(
        prewarm, "start_refresh", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    journal(root, "s9", mtime=9_000.0)
    assert await prewarm.warm_index_cache(root, limit=1) == 0


async def journal_with_checkpoint_row(root: Path, session_id: str, *, mtime: float) -> None:
    """A journal that HAS a checkpoint row — the shape the anchor never describes.

    ``build_anchor`` returns ``None`` for it by design (there is nothing to prove),
    so before F11 the selector called it "not current" forever.
    """
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
    from local_operator.session.transcript import Transcript

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(directory, defer_materialise=False)
    await transcript.append_message(Message(role="user", content=[TextContent(text="hi")]))
    await transcript.append_custom(
        FRONTEND_CHECKPOINT_CUSTOM_TYPE, {"state": {"session_id": session_id, "sequence": 1}}
    )
    os.utime(directory / "transcript.jsonl", (mtime, mtime))


@pytest.mark.asyncio
async def test_a_journal_that_needs_no_anchor_stops_being_a_candidate(tmp_path, monkeypatch):
    """F11: the degraded pass must reach the journal the anchor exists for.

    With one slot per pass, a newest journal that already carries the checkpoint row
    and whose index is current consumed the slot EVERY pass — the reviewer measured
    three passes in a row with the same candidate and the checkpointless journal never
    reached. Settling the answer in-process is what unblocks the queue.
    """
    root = tmp_path
    mtime = 1_000.0
    for name in ("older", "newest"):
        directory = root / "sessions" / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "transcript.jsonl").write_text("", encoding="utf-8")
        os.utime(directory / "transcript.jsonl", (mtime, mtime))
        mtime += 1_000.0
    await journal_with_checkpoint_row(root, "newest", mtime=3_000.0)
    # Its INDEX is current too, so the ANCHOR is the only reason it could be a
    # candidate — which is exactly F11's condition.
    await build_index(root, "newest")

    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: prewarm.PREWARM_MAX_LOAD_PER_CPU)
    # The REAL anchor writer runs (the fixture journals are tiny): settling the
    # answer is what this test is about, and a stub would not settle it. The index
    # refresh is stubbed because the scan is not the subject here.
    # A joinable task with ``was_started=True``: the counter this asserts on is the
    # refresh's, and ``warm_index_cache`` awaits the task it is handed.
    monkeypatch.setattr(prewarm, "start_refresh", lambda _root, _sid: (asyncio.sleep(0), True))

    first = await prewarm.warm_index_cache(root, limit=3)
    assert first == 1
    newest = root / "sessions" / "newest"
    stat = (newest / "transcript.jsonl").stat()
    assert prewarm._NO_ANCHOR_NEEDED.get(str(newest)) == (
        stat.st_ino,
        stat.st_size,
    ), "the journal that needs no anchor was not settled"
    # The settled journal is no longer a candidate: the queue moves on to the older,
    # checkpointless one instead of spinning on the newest again.
    assert prewarm.sessions_needing_warm(root, limit=3)[0] == "older"


def test_the_anchor_write_is_single_flight(tmp_path, monkeypatch):
    """F15: two callers, one scan.

    The write is reachable from the startup queue AND from a warm request, and its
    expensive half is a whole-file scan for a checkpointless journal — the very scan
    the record exists to make unnecessary.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path
    directory = root / "sessions" / "s1"
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text('{"id":"a"}\n', encoding="utf-8")
    scans: list[Path] = []

    def slow_build(target):
        scans.append(Path(target))
        threading.Event().wait(0.05)
        return None, None

    monkeypatch.setattr(prewarm, "build_anchor_settled", slow_build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _i: prewarm.write_tail_anchor(root, "s1"), range(2)))

    assert len(scans) == 1, f"the scan ran {len(scans)} times"
    assert results == [False, False], "no sidecar belongs on this journal"


# ---------------------------------------------------------------------------
# #4362 QA O1: boot must not hydrate journals the companion already answers, and
# the "no anchor needed" answer must survive the process that found it.
# ---------------------------------------------------------------------------


async def companion_backed(root: Path, session_id: str, *, mtime: float, pad: int = 4096) -> None:
    """A checkpoint-carrying journal with a CURRENT index and a published companion.

    ``pad`` bytes of one extra row make it larger than a bare
    :func:`journal_with_checkpoint_row`, so a test can put the companion-first line
    between the two shapes.
    """
    from local_operator.session import index_read_model
    from local_operator.session.transcript_index import refresh_index

    await journal_with_checkpoint_row(root, session_id, mtime=mtime)
    path = root / "sessions" / session_id / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            '{"id":"pad","ts":2.0,"type":"message","payload":{"kind":"message",'
            '"role":"user","content":[{"text":"' + "p" * pad + '"}]}}\n'
        )
    os.utime(path, (mtime, mtime))
    index = await asyncio.to_thread(refresh_index, root, session_id)
    assert index is not None
    token = index_read_model.publish(root, session_id, index)
    assert token is not None
    index_read_model.write_naming(root, session_id, token, index.naming)
    assert index_read_model.header(root, session_id).state == "ready"


def fresh_process(monkeypatch) -> None:
    """What a serve restart forgets: the in-process settlements."""
    monkeypatch.setattr(prewarm, "_NO_ANCHOR_NEEDED", {})


@pytest.mark.asyncio
async def test_serve_start_does_not_hydrate_large_companion_backed_journals(tmp_path, monkeypatch):
    """Large + ready companion: 0 hydrations, on every start; small ones still warm.

    Fails on base: the large journals' anchor question is unsettled in a new
    process, so each start selects them and ``start_refresh`` hydrates their whole
    index. The small journal carries a checkpoint row and a current index, the
    shape base re-warms on every start, and it must keep being warmed.
    """
    from local_operator.session import transcript_index

    root = tmp_path
    await companion_backed(root, "big1", mtime=5_000.0)
    await companion_backed(root, "big2", mtime=4_000.0)
    small_id = "small"
    await journal_with_checkpoint_row(root, small_id, mtime=3_000.0)
    await build_index(root, small_id)
    big = (root / "sessions" / "big1" / "transcript.jsonl").stat().st_size
    small = (root / "sessions" / small_id / "transcript.jsonl").stat().st_size
    assert small < big
    # The 64 MiB line scaled to the fixture: the bigs are over it, small is under.
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", small + 1)
    refreshed: list[str] = []

    def record(_root, sid):
        refreshed.append(sid)
        return asyncio.sleep(0), True

    monkeypatch.setattr(prewarm, "start_refresh", record)
    for start in range(2):  # the first start after upgrade, then a restart
        fresh_process(monkeypatch)
        refreshed.clear()
        await prewarm.warm_index_cache(root, limit=8)
        assert "big1" not in refreshed and "big2" not in refreshed, (start, refreshed)
        assert refreshed == [small_id], (start, refreshed)


@pytest.mark.asyncio
async def test_a_stale_companion_still_warms_the_large_journal(tmp_path, monkeypatch):
    """Only a READY companion skips: a moved journal's refresh is real catch-up work."""
    from local_operator.session import transcript_index

    root = tmp_path
    await companion_backed(root, "big", mtime=5_000.0)
    path = root / "sessions" / "big" / "transcript.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            '{"id":"u9","ts":9.0,"type":"message","payload":{"kind":"message",'
            '"role":"user","content":[{"text":"more"}]}}\n'
        )
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", 1)
    refreshed: list[str] = []
    monkeypatch.setattr(
        prewarm,
        "start_refresh",
        lambda _r, sid: (refreshed.append(sid), (asyncio.sleep(0), True))[1],
    )
    await prewarm.warm_index_cache(root, limit=8)
    assert refreshed == ["big"]


@pytest.mark.asyncio
async def test_no_anchor_needed_is_honoured_after_a_restart(tmp_path, monkeypatch):
    """The settlement is persisted: a new process neither re-selects nor re-scans.

    Fails on base: ``_NO_ANCHOR_NEEDED`` was the only record, so a restart made the
    journal a candidate again.
    """
    from local_operator.session import transcript_index

    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", 1)
    root = tmp_path
    # A READY companion too: the record is honoured only while it reads ``ready``
    # (PR #4398 QA, Q1), so without one the journal is rightly re-selected.
    await companion_backed(root, "s", mtime=3_000.0)
    assert prewarm.sessions_needing_warm(root) == ["s"]
    assert prewarm.write_tail_anchor(root, "s") is False

    fresh_process(monkeypatch)
    assert prewarm.sessions_needing_warm(root) == [], "the settlement did not outlive the process"
    scans: list[object] = []
    monkeypatch.setattr(prewarm, "build_anchor_settled", lambda d: scans.append(d) or (None, None))
    assert prewarm.write_tail_anchor(root, "s") is False
    assert scans == [], "a settled journal was scanned again"


def _settled(root: Path, sid: str) -> bool:
    # The PIN's verdict alone. ``_anchor_current`` also asks for a ready companion
    # (Q1), which these journals deliberately do not have.
    return prewarm._settled_on_disk(root / "sessions" / sid)


@pytest.mark.asyncio
async def test_the_persisted_settlement_survives_appends_and_dies_with_rewrites(
    tmp_path, monkeypatch
):
    """Valid while the pinned prefix is intact; refused for every rewrite shape.

    An append keeps it: a checkpoint row below the pin is still there (the reason is
    append-monotone). Replacement (new inode), truncation, a truncate-and-regrow
    over the pinned row, and a same-size in-place rewrite each refuse it.
    """
    from local_operator.session import transcript_index

    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", 1)
    root = tmp_path
    await journal_with_checkpoint_row(root, "s", mtime=3_000.0)
    directory = root / "sessions" / "s"
    path = directory / "transcript.jsonl"
    prewarm.write_tail_anchor(root, "s")
    record = root / "cache" / prewarm.SETTLED_DIRNAME / "s.json"
    assert record.is_file()
    original = path.read_bytes()

    def reset() -> None:
        path.write_bytes(original)  # same inode, original bytes
        fresh_process(monkeypatch)
        prewarm.write_tail_anchor(root, "s")
        # Stamp the order a fine-grained clock produces (record after journal).
        later = path.stat().st_ctime_ns + 1_000_000
        os.utime(record, ns=(later, later))
        assert _settled(root, "s")

    reset()
    fresh_process(monkeypatch)
    # Growth by append: still settled.
    with path.open("ab") as handle:
        handle.write(
            b'{"id":"x","ts":5.0,"type":"message","payload":{"kind":"message",'
            b'"role":"user","content":[{"text":"x"}]}}\n'
        )
    assert _settled(root, "s"), "an append must not unsettle a checkpoint-carrying journal"

    # Replaced (compaction swaps the inode).
    reset()
    fresh_process(monkeypatch)
    replacement = directory / "replacement.jsonl"
    replacement.write_bytes(original)
    os.replace(replacement, path)
    assert not _settled(root, "s")

    # Truncated below the pin.
    reset()
    fresh_process(monkeypatch)
    with path.open("r+b") as handle:
        handle.truncate(len(original) // 2)
    assert not _settled(root, "s")

    # Truncate-and-regrow over the pinned row: same inode, longer, different bytes.
    reset()
    fresh_process(monkeypatch)
    with path.open("r+b") as handle:
        handle.truncate(0)
        handle.write(b'{"id":"y"}\n' * (len(original) // 11 + 2))
    assert not _settled(root, "s")

    # Same-size in-place rewrite: only the metadata clock can see it.
    reset()
    fresh_process(monkeypatch)
    os.chmod(path, 0o600)
    # Pin the clock rather than trust it: the journal's metadata moved AT the
    # record's time, and "at or past" must refuse (the reader's own rule).
    changed = path.stat().st_ctime_ns
    os.utime(record, ns=(changed, changed))
    assert not _settled(root, "s")


async def _settled_then(root: Path, monkeypatch, sid: str) -> list[str]:
    """Settle ``sid`` (record on disk, companion ready), restart, prove it is skipped.

    Returns the list ``start_refresh`` appends to, so the caller can break the
    companion and watch the next boot.
    """
    from local_operator.session import transcript_index

    await companion_backed(root, sid, mtime=5_000.0)
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", 1)
    refreshed: list[str] = []
    monkeypatch.setattr(
        prewarm,
        "start_refresh",
        lambda _r, s: (refreshed.append(s), (asyncio.sleep(0), True))[1],
    )
    await prewarm.warm_index_cache(root, limit=8)
    assert refreshed == []
    assert (root / "cache" / prewarm.SETTLED_DIRNAME / f"{sid}.json").is_file()
    fresh_process(monkeypatch)
    # The control: settled + ready companion is NOT a candidate after a restart.
    assert prewarm.sessions_needing_warm(root) == []
    return refreshed


@pytest.mark.asyncio
async def test_a_missing_companion_is_rebuilt_at_boot_despite_the_record(tmp_path, monkeypatch):
    """PR #4398 QA Q1: settled record + ready index + MISSING companion => refreshed.

    Failed before the fix: ``_anchor_current`` honoured the record without asking
    about the companion, so the journal was never selected, the companion was never
    rebuilt, and the first click paid the resident hydration (3.5 s in QA's rig).
    """
    import shutil as _shutil

    from local_operator.session import index_read_model

    root = tmp_path
    refreshed = await _settled_then(root, monkeypatch, "big")
    _shutil.rmtree(index_read_model._directory(root) / "big")
    assert index_read_model.header(root, "big").state != "ready"

    assert prewarm.sessions_needing_warm(root) == ["big"]
    await prewarm.warm_index_cache(root, limit=8)
    assert refreshed == ["big"]


@pytest.mark.asyncio
async def test_a_schema_bump_rebuilds_every_settled_companion(tmp_path, monkeypatch):
    """The production shape of Q1: a read-model ``SCHEMA`` bump renames every token.

    The index json stays current and the record still holds, yet the companion the
    new code looks for does not exist; the boot pass must rebuild it.
    """
    from local_operator.session import index_read_model

    root = tmp_path
    refreshed = await _settled_then(root, monkeypatch, "big")
    monkeypatch.setattr(index_read_model, "SCHEMA", index_read_model.SCHEMA + 1)
    assert index_read_model.header(root, "big").state != "ready"

    assert prewarm.sessions_needing_warm(root) == ["big"]
    await prewarm.warm_index_cache(root, limit=8)
    assert refreshed == ["big"]


@pytest.mark.asyncio
async def test_no_record_is_written_or_read_below_the_companion_line(tmp_path, monkeypatch):
    """PR #4398 review m1/m2: the record exists only for companion-first journals.

    Below the line the selector never honours it, so writing one only grows
    ``cache/prewarm_settled`` by a file per checkpointed session; and a stray one
    (written by an older build, or before the journal shrank under the line) must
    not let ``write_tail_anchor`` skip its scan.
    """
    from local_operator.session import transcript_index

    root = tmp_path
    await journal_with_checkpoint_row(root, "s", mtime=3_000.0)
    size = (root / "sessions" / "s" / "transcript.jsonl").stat().st_size
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", size + 1)
    record = root / "cache" / prewarm.SETTLED_DIRNAME / "s.json"

    assert prewarm.write_tail_anchor(root, "s") is False
    assert not record.exists(), "a small journal got a durable record"

    # A record written while the line was lower is ignored, not trusted.
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", 1)
    fresh_process(monkeypatch)
    prewarm.write_tail_anchor(root, "s")
    assert record.is_file()
    monkeypatch.setattr(transcript_index, "COMPANION_FIRST_MIN_BYTES", size + 1)
    fresh_process(monkeypatch)
    scans: list[object] = []
    monkeypatch.setattr(prewarm, "build_anchor_settled", lambda d: scans.append(d) or (None, None))
    prewarm.write_tail_anchor(root, "s")
    assert len(scans) == 1, "a small journal's scan was skipped on a durable record"


def test_only_append_monotone_reasons_are_pinned(tmp_path):
    """A checkpointless journal gets an anchor, never a pin; one with the row, a pin."""
    from local_operator.session.tail_anchor import build_anchor_settled

    directory = tmp_path / "sessions" / "s"
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text('{"id":"a"}\n', encoding="utf-8")
    anchor, pin = build_anchor_settled(directory)
    assert anchor is not None and pin is None


@pytest.mark.asyncio
async def test_a_checkpoint_carrying_journal_is_pinned(tmp_path):
    from local_operator.session.tail_anchor import build_anchor_settled

    await journal_with_checkpoint_row(tmp_path, "s", mtime=3_000.0)
    directory = tmp_path / "sessions" / "s"
    anchor, pin = build_anchor_settled(directory)
    assert anchor is None and pin is not None
    assert pin.reason == "checkpoint_present"
    assert pin.size == (directory / "transcript.jsonl").stat().st_size


# ---------------------------------------------------------------------------
# The replay preheat: spawn-free, cache-reusing, single-flighted, guarded.
# ---------------------------------------------------------------------------


async def replay_ready_journal(root: Path, session_id: str, *, mtime: float, rows: int = 4) -> None:
    """A journal that materializes a REAL replay (via the real suffix read).

    Written through ``Transcript`` so the rows carry the fields the suffix reader
    and ``replay_entries`` expect — a hand-written message line would parse but
    would not exercise the same path the preheat shares with a reader.
    """
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.transcript import Transcript

    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(directory, defer_materialise=False)
    try:
        for index in range(rows):
            await transcript.append_message(
                Message(role="user", content=[TextContent(text=f"turn {index}")])
            )
    finally:
        # RELEASE THE WRITER LOCK NOW, not whenever ``__del__`` runs. A
        # ``Transcript`` holds the session's writer lock until it is closed, and
        # ``compress_session`` refuses a locked session as "session in use".
        # Leaving the release to finalisation made an archive fixture pass
        # locally and fail on CI's 3.12 runner (PR #3009, run 40431878619).
        transcript.close()
    os.utime(directory / "transcript.jsonl", (mtime, mtime))


@pytest.mark.asyncio
async def test_the_startup_preheat_materializes_a_replay_the_next_open_hits(tmp_path):
    """The point of the pass: the newest journals are cached so an open is a HIT.

    Asserted at the SEAM both sides share — the replay cache and the key a cold
    open builds — rather than by inspecting the preheat's own bookkeeping, so a
    preheat that warmed the wrong key would fail this.
    """
    from local_operator.session import replay_cache

    root = tmp_path
    journal(root, "older", mtime=1_000.0)
    await replay_ready_journal(root, "newest", mtime=2_000.0)
    replay_cache.replay_cache().clear()

    # THE SELECTION, first: the newest uncached journal is a candidate, and it is
    # asked BEFORE the pass so the answer is about the empty cache this start has.
    assert "newest" in prewarm.sessions_needing_replay(root)

    started = await prewarm.warm_replay_cache(root)

    assert started >= 1
    key = prewarm._cold_replay_key(root / "sessions" / "newest")
    assert key is not None
    assert replay_cache.cached_replay(key) is not None, "the newest journal was not materialized"
    # And the pass is IDEMPOTENT on the cache it just filled: a second start finds
    # nothing to do, which is what keeps an already-warm process from re-parsing.
    assert "newest" not in prewarm.sessions_needing_replay(root)


@pytest.mark.asyncio
async def test_the_replay_preheat_spawns_no_runtime(tmp_path, monkeypatch):
    """The read is durable rows, so a preheat at core start must not spawn a runtime.

    A REAL NEGATIVE CONTROL, not a description. The spawn seam is guarded at the
    TWO places every runtime creation goes through — ``launch._spawn_runtime``
    (the subprocess) and ``LocalOwner.engage`` (the dial that leads to it) — and
    both are replaced with one that records the call and fails. The test then
    proves the control is ARMED and the preheat actually ran:

    * the patch is live: invoking the replaced seams THROUGH THE PATCHED
      ATTRIBUTES (``launch._spawn_runtime`` / ``LocalOwner.engage``, not the raw
      closures) raises — so this proves ``setattr`` landed, not merely that some
      closure raises — and it is then RESET, because arming it necessarily moved
      the flag the final assertion reads;
    * the preheat materialized a real replay with the flag still untouched.

    Why these two and not the facade's own ``warm_runtime``/``_ensure_bound``: the
    failure mode this guards is a preheat that reaches a runtime by some path the
    test did not anticipate, so the control belongs on the seam that cannot be
    bypassed — the fork itself, and the owner dial that leads to it.
    """
    from local_operator.session import replay_cache
    from local_operator.session.owner import LocalOwner
    from local_operator.session.runtime import launch
    from local_operator.session.runtime.launch import WarmErrand

    spawned = {"called": False}

    def forbid_spawn(*_args, **_kwargs):
        spawned["called"] = True
        raise AssertionError("the replay preheat spawned a runtime process")

    async def forbid_engage(*_args, **_kwargs):
        spawned["called"] = True
        raise AssertionError("the replay preheat dialled a session owner")

    # The TWO seams every runtime creation goes through: the subprocess fork and the
    # attempt to dial an owner to bind a runtime. ``LocalOwner`` is the CONCRETE
    # class ``owner_for`` defaults to, so patching its ``engage`` catches a stray dial
    # (`SessionOwner` is only the Protocol and a patch there would never fire).
    monkeypatch.setattr(launch, "_spawn_runtime", forbid_spawn)
    monkeypatch.setattr(LocalOwner, "engage", forbid_engage)

    # ARMED: reach the seams THROUGH the patched attributes, so a setattr that did
    # not land would fail here rather than leave the control silently inert. A real
    # ``LocalOwner`` instance carries the typed ``self`` the annotation wants, and
    # ``cast`` names the deliberate bad argument: this call exists to prove the
    # patched seam RAISES, so a valid ``warm`` would defeat its own purpose.
    with pytest.raises(AssertionError):
        launch._spawn_runtime("s", "cwd", defer_materialise=False)
    with pytest.raises(AssertionError):
        await LocalOwner.engage(object.__new__(LocalOwner), cwd="cwd", warm=cast(WarmErrand, None))
    # The armed probes above are the ONLY thing allowed to have moved the flag, and
    # they have: reset it so the assertion below is about the PREHEAT alone.
    spawned["called"] = False

    root = tmp_path
    await replay_ready_journal(root, "newest", mtime=1_000.0)
    replay_cache.replay_cache().clear()

    assert await prewarm.warm_replay_cache(root) >= 1
    assert spawned["called"] is False


@pytest.mark.asyncio
async def test_the_replay_preheat_is_skipped_under_the_disk_guard(tmp_path, monkeypatch):
    """The replay pass reuses the SAME guard the index pass uses, before any work."""
    from local_operator.session import replay_cache

    root = tmp_path
    await replay_ready_journal(root, "newest", mtime=1_000.0)
    replay_cache.replay_cache().clear()
    monkeypatch.setattr(
        prewarm, "free_bytes", lambda _root=None: prewarm.PREWARM_MIN_FREE_BYTES - 1
    )

    assert await prewarm.warm_replay_cache(root) == 0
    key = prewarm._cold_replay_key(root / "sessions" / "newest")
    assert key is not None
    assert replay_cache.cached_replay(key) is None


@pytest.mark.asyncio
async def test_the_replay_preheat_counts_only_entries_the_cache_holds(tmp_path, monkeypatch):
    """An over-budget replay is REFUSED, so it must not be counted as materialized.

    ``publish_replay`` returns an over-budget value with ``retained == 0`` and
    stores nothing, so the preheat's number must follow the CACHE, not the read:
    counting the refusal would report a warm cache that is empty, on exactly the
    large journals the figure is watched for.
    """
    from local_operator.session import replay_cache

    root = tmp_path
    await replay_ready_journal(root, "big", mtime=1_000.0)
    replay_cache.replay_cache().clear()

    # Route the preheat's builder through the bound's REAL refusal: publish with a
    # zero byte budget, so ``retained_bytes`` returns ``None`` and the entry is
    # handed back UNCACHED — the exact shape the bound produces on a real oversize
    # journal, without needing an 8-MiB fixture.
    monkeypatch.setattr(replay_cache, "REPLAY_CACHE_BYTES", 0, raising=False)
    assert await prewarm.warm_replay_cache(root) == 0
    assert replay_cache.replay_cache().entry_count == 0


@pytest.mark.asyncio
async def test_a_reader_joining_an_in_flight_preheat_does_not_parse_twice(tmp_path, monkeypatch):
    """ONE read for a preheat and a reader that race — the reader JOINS.

    The preheat publishes through ``load_cold_replay``, the reader's own
    single-flight, so a user who opens the session mid-preheat shares that task
    instead of paying a second parse. Counted at the ONE place a parse can happen
    (``build_cold_replay``), with the read held open long enough for the reader to
    arrive.
    """
    from local_operator.session import replay_cache

    root = tmp_path
    await replay_ready_journal(root, "s1", mtime=1_000.0)
    replay_cache.replay_cache().clear()

    builds = {"count": 0}
    real_build = replay_cache.build_cold_replay

    def counted(directory, **kwargs):  # noqa: ANN001, ANN003
        builds["count"] += 1
        time.sleep(0.2)  # hold the leader open so the reader can join
        return real_build(directory, **kwargs)

    monkeypatch.setattr(prewarm, "build_cold_replay", counted)

    preheat = asyncio.create_task(prewarm.warm_replay_cache(root, limit=1))
    await asyncio.sleep(0.05)  # let the preheat become the leader
    key = prewarm._cold_replay_key(root / "sessions" / "s1")
    assert key is not None

    async def open_read():
        return await replay_cache.load_cold_replay(
            key,
            lambda: asyncio.to_thread(
                counted,
                root / "sessions" / "s1",
                key=key,
                want_checkpoint=True,
                through_id=None,
                strict_cut=False,
            ),
        )

    await asyncio.gather(preheat, open_read())
    assert builds["count"] == 1, f"the journal was parsed {builds['count']} times"
    assert replay_cache.cached_replay(key) is not None


@pytest.mark.asyncio
async def test_the_model_warm_resolves_the_newest_journals_newest_first(tmp_path, monkeypatch):
    """The model warm runs the open's own resolution over the journals opened next.

    The resolution itself is stubbed: what is pinned here is WHICH journals reach
    it and in what order, plus the bound. That the resolution is the open's own
    call is pinned by the next test.
    """
    root = tmp_path
    for index in range(5):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    seen: list[str] = []

    def resolve(_root, sid):
        seen.append(sid)
        return True

    monkeypatch.setattr(prewarm, "_resolve_model", resolve)

    assert await prewarm.warm_model_metadata(root, limit=3) == 3
    assert seen == ["s4", "s3", "s2"]


def test_the_model_warm_runs_the_cold_opens_resolution(tmp_path, monkeypatch):
    """``_resolve_model`` is ``resolve_conversation_model`` on the session's directory.

    The same call ``cold_model.synthesise_cold_state`` makes, so the memo entries
    the warm leaves behind are the ones the first open looks up.
    """
    from local_operator.model import catalogue
    from local_operator.session import cold_model

    calls: list[tuple[Path, Path | None]] = []
    monkeypatch.setattr(
        cold_model,
        "resolve_conversation_model",
        lambda config_dir, session_dir=None, **_kw: calls.append((config_dir, session_dir)),
    )
    assert prewarm._resolve_model(tmp_path, "s1") is True
    assert calls == [(tmp_path, tmp_path / "sessions" / "s1")]
    # A leg that reports it could not answer makes the resolution report False.
    monkeypatch.setattr(
        cold_model,
        "resolve_conversation_model",
        lambda *_a, **_k: catalogue.note_unavailable("radient.listing"),
    )
    assert prewarm._resolve_model(tmp_path, "s1") is False


@pytest.mark.asyncio
async def test_the_model_warm_honours_the_guards_and_survives_a_failure(tmp_path, monkeypatch):
    """Disk refuses it outright, load drops the rest, and one failure skips one journal."""
    root = tmp_path
    for index in range(3):
        journal(root, f"s{index}", mtime=1_000.0 + index)

    def boom(_root, sid):
        if sid == "s2":
            raise RuntimeError("listing exploded")
        return True

    monkeypatch.setattr(prewarm, "_resolve_model", boom)
    # The newest journal fails; the warm carries on and counts only what resolved.
    assert await prewarm.warm_model_metadata(root, limit=3) == 2

    monkeypatch.setattr(prewarm, "load_per_cpu", lambda: 5.0)
    # Busy host: the first journal is still allowed, the rest are dropped.
    monkeypatch.setattr(prewarm, "_resolve_model", lambda *_a: True)
    assert await prewarm.warm_model_metadata(root, limit=3) == 1

    monkeypatch.setattr(
        prewarm, "free_bytes", lambda _root=None: prewarm.PREWARM_MIN_FREE_BYTES - 1
    )
    assert await prewarm.warm_model_metadata(root, limit=3) == 0


@pytest.mark.asyncio
async def test_the_startup_prewarm_also_starts_the_model_warm(tmp_path, monkeypatch):
    """The daemon's one startup call schedules the model warm as its OWN task.

    Its own task rather than a step of the index queue: queued behind the index
    and replay passes, a first click seconds after boot would still pay the fetch.
    """
    root = tmp_path
    journal(root, "s1", mtime=1_000.0)
    started = asyncio.Event()
    release = asyncio.Event()

    async def held_index(_root):
        await release.wait()
        return 0

    async def model_warm(_root):
        started.set()
        return 1

    monkeypatch.setattr(prewarm, "warm_index_cache", held_index)
    monkeypatch.setattr(prewarm, "warm_model_metadata", model_warm)
    task = prewarm.start_index_prewarm(root)
    assert task is not None
    # The index pass is still parked, and the model warm has already run.
    await asyncio.wait_for(started.wait(), 1)
    assert not task.done()
    release.set()
    await task


@pytest.mark.asyncio
async def test_the_model_warm_skips_the_daemons_own_and_non_user_sessions(tmp_path, monkeypatch):
    """QA round 1, Q-1: the boot sessions are newest by mtime and must not win the slot.

    Aida and the Librarian are named by their own ``state.json`` (neither has an
    ``origin.json``); a subagent is named by its origin marker. The user's own
    conversation — and a fork, which IS a user origin — remain candidates.
    """
    from local_operator.aida import state as aida_state
    from local_operator.librarian import state as librarian_state
    from local_operator.resume import ORIGIN_FORK, ORIGIN_SUBAGENT, mark_session_origin

    root = tmp_path
    journal(root, "user-old", mtime=1_000.0)
    journal(root, "forked", mtime=1_500.0)
    journal(root, "child", mtime=2_000.0)
    journal(root, "aida-sid", mtime=3_000.0)
    journal(root, "librarian-sid", mtime=4_000.0)
    mark_session_origin(root / "sessions" / "child", ORIGIN_SUBAGENT)
    mark_session_origin(root / "sessions" / "forked", ORIGIN_FORK, parent="user-old")
    aida_state.write_state(root, {"session_id": "aida-sid"})
    librarian_state.write_state(root, {"session_id": "librarian-sid"})

    assert prewarm._newest_journals(root, limit=8) == ["forked", "user-old"]


@pytest.mark.asyncio
async def test_the_model_warm_stops_on_the_first_unavailable_listing(tmp_path, monkeypatch):
    """Offline at boot: one attempt, not eight (review MINOR-1)."""
    root = tmp_path
    for index in range(4):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    seen: list[str] = []

    def offline(_root, sid):
        seen.append(sid)
        return False

    monkeypatch.setattr(prewarm, "_resolve_model", offline)
    assert await prewarm.warm_model_metadata(root, limit=4) == 1
    assert seen == ["s3"]


@pytest.mark.asyncio
async def test_the_model_warm_stops_when_its_budget_is_spent(tmp_path, monkeypatch):
    """A total deadline across the pass, checked between journals (review MINOR-1)."""
    root = tmp_path
    for index in range(4):
        journal(root, f"s{index}", mtime=1_000.0 + index)
    clock = [100.0]
    monkeypatch.setattr(prewarm.time, "monotonic", lambda: clock[0])

    def slow(_root, _sid):
        clock[0] += 6.0
        return True

    monkeypatch.setattr(prewarm, "_resolve_model", slow)
    # 6 s per journal against a 10 s budget: two run, the third is refused.
    assert await prewarm.warm_model_metadata(root, limit=4, budget_s=10.0) == 2


@pytest.mark.asyncio
async def test_teardown_cancels_a_warm_parked_in_a_request(tmp_path, monkeypatch):
    """``cancel_prewarm`` ends a pass whose worker is stuck, without waiting for it.

    The worker is a DAEMON thread, so the stuck call cannot hold interpreter exit
    either; the awaiting task is what is cancelled here.
    """
    import threading

    root = tmp_path
    journal(root, "s1", mtime=1_000.0)
    parked = threading.Event()
    release = threading.Event()

    def stuck(_root, _sid):
        parked.set()
        release.wait(5)
        return True

    monkeypatch.setattr(prewarm, "_resolve_model", stuck)
    monkeypatch.setattr(prewarm, "warm_index_cache", lambda _root: asyncio.sleep(0, 0))
    task = prewarm.start_index_prewarm(root)
    assert task is not None
    await asyncio.to_thread(parked.wait, 5)
    began = time.perf_counter()
    await prewarm.cancel_prewarm()
    assert time.perf_counter() - began < 1.0
    assert not prewarm._TASKS
    workers = [t for t in threading.enumerate() if t.name == "lop-model-prewarm"]
    assert workers and all(t.daemon for t in workers)
    release.set()


@pytest.mark.asyncio
async def test_the_model_warm_never_selects_an_archived_journal(tmp_path, monkeypatch):
    """An archived conversation stays out of the warm: it must not be decompressed.

    The ARCHIVE ARM pins an INVARIANT, not a fix: the earlier selection already
    excluded an archive, because ``_is_archived(entry)`` skipped it before any
    stat, so that arm passes on both. The third session below is the
    discriminator, and it fails on that code. What #2992 changed is HOW: selection now goes
    through ``compression.transcript_source``, the archive-aware resolver the
    ``test_transcript_reads_are_archive_aware`` guard requires, and skips a codec.

    That resolver also changed one answer, pinned by the third session: a
    session holding BOTH a plain journal and an archive (the shape a crash
    between ``_compress_session_locked``'s quarantine rename and its unlink
    leaves) is now SELECTED, because every reader resolves it to the plain
    journal — so it is exactly a conversation the user can open uncompressed.
    """
    from local_operator.session import compression

    monkeypatch.setattr(compression, "_free_bytes", lambda _path: 10**12)
    root = tmp_path
    journal(root, "plain", mtime=1_000.0)
    journal(root, "archived", mtime=2_000.0)
    archived = root / "sessions" / "archived"
    old = time.time() - 30 * 86400
    os.utime(archived / "transcript.jsonl", (old, old))
    outcome = compression.compress_session(archived)
    assert outcome.status == "compressed", outcome.reason
    assert compression.archive_path(archived) is not None

    both = root / "sessions" / "both"
    journal(root, "both", mtime=old)
    outcome = compression.compress_session(both)
    assert outcome.status == "compressed", outcome.reason
    archive = compression.archive_path(both)
    assert archive is not None
    plain_bytes = (root / "sessions" / "plain" / "transcript.jsonl").read_bytes()
    (both / "transcript.jsonl").write_bytes(plain_bytes)
    os.utime(both / "transcript.jsonl", (3_000.0, 3_000.0))
    assert compression.archive_path(both) == archive, "the archive must still sit beside it"

    assert prewarm._newest_journals(root, limit=8) == ["both", "plain"]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["limit-1", "busy-host"])
async def test_the_replay_warm_files_its_one_slot_for_the_users_journal(
    tmp_path, monkeypatch, shape
):
    """PR #3009 review MAJOR-1: the replay warm's slot must go to a USER journal.

    On a booted store the newest journals are the ones the boot itself writes
    (Aida, the Librarian), and a loaded host cuts the pass to ONE journal. The
    replay selection used to lack the model warm's exclusions, so that one slot,
    and the cold record it files, went to a service session nobody opens; QA saw
    the user's first open after a restart miss 5/5 under real load. A subagent
    and an archive-only session are newer still and must not win the slot either.
    """
    from local_operator.aida import state as aida_state
    from local_operator.librarian import state as librarian_state
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
    from local_operator.session import compression, replay_cache
    from local_operator.session.cold_metadata import cold_metadata_path

    monkeypatch.setattr(compression, "_free_bytes", lambda _path: 10**12)
    root = tmp_path
    await replay_ready_journal(root, "user0000001", mtime=1_000.0)
    await replay_ready_journal(root, "archived001", mtime=500.0)
    outcome = compression.compress_session(root / "sessions" / "archived001")
    assert outcome.status == "compressed", outcome.reason
    archive = compression.archive_path(root / "sessions" / "archived001")
    assert archive is not None
    # The archive is the NEWEST file in the store, so mtime order alone would pick it.
    os.utime(archive, (5_000.0, 5_000.0))
    await replay_ready_journal(root, "child000001", mtime=2_000.0)
    mark_session_origin(root / "sessions" / "child000001", ORIGIN_SUBAGENT)
    await replay_ready_journal(root, "aida0000001", mtime=3_000.0)
    await replay_ready_journal(root, "libr0000001", mtime=4_000.0)
    aida_state.write_state(root, {"session_id": "aida0000001"})
    librarian_state.write_state(root, {"session_id": "libr0000001"})
    replay_cache.replay_cache().clear()

    if shape == "busy-host":
        monkeypatch.setattr(prewarm, "load_per_cpu", lambda: 5.0)
        assert await prewarm.warm_replay_cache(root) == 1
    else:
        assert await prewarm.warm_replay_cache(root, limit=1) == 1

    filed = sorted(p.stem for p in cold_metadata_path(root, "x").parent.glob("*.json"))
    assert filed == ["user0000001"]


def test_the_replay_selection_skips_cached_entries_before_spending_its_limit(tmp_path):
    """The shared predicate runs BEFORE the limit, and the RAM-cache skip is kept.

    A journal this process already holds is not a candidate and must not consume
    the budget, so the next user journal still gets the slot (the reason the
    replay path does not call ``_newest_journals``, which cuts first).
    """
    from local_operator.session import replay_cache

    root = tmp_path
    journal(root, "older", mtime=1_000.0)
    journal(root, "newer", mtime=2_000.0)
    replay_cache.replay_cache().clear()
    key = prewarm._cold_replay_key(root / "sessions" / "newer")
    assert key is not None
    replay_cache.publish_replay(
        key, messages=[], checkpoint=None, checkpoints={}, order={}, seed_usage=None, bytes_read=0
    )
    try:
        assert prewarm.sessions_needing_replay(root, limit=1) == ["older"]
    finally:
        replay_cache.replay_cache().clear()


@pytest.mark.asyncio
async def test_start_session_warm_and_index_prewarm_dispatch_onto_background_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing ``executors`` routes ``start_session_warm`` and ``start_index_prewarm``
    onto ``lop-io-bg`` rather than spilling onto ``lop-io-default``."""
    import threading

    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti

    monkeypatch.setattr(index_read_model, "schedule_materialize", lambda *_a, **_kw: None)

    root = tmp_path
    journal(root, "s1", mtime=1_000.0)
    journal(root, "s2", mtime=2_000.0)

    refresh_threads: list[str] = []
    anchor_threads: list[str] = []
    select_threads: list[str] = []

    real_refresh = ti.refresh_index
    real_anchor = prewarm.write_tail_anchor
    real_select = prewarm.sessions_needing_warm

    def spy_refresh(cfg, sid):
        refresh_threads.append(threading.current_thread().name)
        return real_refresh(cfg, sid)

    def spy_anchor(cfg, sid):
        anchor_threads.append(threading.current_thread().name)
        return real_anchor(cfg, sid)

    def spy_select(cfg, **kwargs):
        select_threads.append(threading.current_thread().name)
        return real_select(cfg, **kwargs)

    monkeypatch.setattr(ti, "refresh_index", spy_refresh)
    monkeypatch.setattr(prewarm, "write_tail_anchor", spy_anchor)
    monkeypatch.setattr(prewarm, "sessions_needing_warm", spy_select)
    monkeypatch.setattr(prewarm, "warm_model_metadata", lambda *_a, **_kw: asyncio.sleep(0, 0))
    monkeypatch.setattr(prewarm, "warm_replay_cache", lambda *_a, **_kw: asyncio.sleep(0, 0))

    executors = ServerExecutors(interactive_workers=1, background_workers=2)
    try:
        assert prewarm.start_session_warm(root, "s1", executors=executors) is True
        in_flight = ti.in_flight_refresh(root, "s1")
        if in_flight is not None:
            await asyncio.wait_for(in_flight, timeout=10.0)
        for pending in list(prewarm._TASKS):
            await asyncio.wait_for(pending, timeout=10.0)

        assert refresh_threads and all(
            t.startswith("lop-io-bg") for t in refresh_threads
        ), refresh_threads
        assert anchor_threads and all(
            t.startswith("lop-io-bg") for t in anchor_threads
        ), anchor_threads
        assert ti._REFRESH_EXECUTORS.get() is None

        refresh_threads.clear()
        anchor_threads.clear()
        task = prewarm.start_index_prewarm(root, executors=executors)
        assert task is not None
        await asyncio.wait_for(task, timeout=10.0)
        assert select_threads and all(
            t.startswith("lop-io-bg") for t in select_threads
        ), select_threads
        assert refresh_threads and all(
            t.startswith("lop-io-bg") for t in refresh_threads
        ), refresh_threads
        assert anchor_threads and all(
            t.startswith("lop-io-bg") for t in anchor_threads
        ), anchor_threads
    finally:
        await prewarm.cancel_prewarm()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_background_prewarm_workers_defer_while_the_interactive_window_is_live(
    tmp_path, monkeypatch
):
    """A background replay prewarm gives way while an interactive open is live."""
    from types import SimpleNamespace

    from local_operator.session import transcript_index

    transcript_index._reset_for_tests()
    await replay_ready_journal(tmp_path, "s-defer", mtime=1_000.0)
    monkeypatch.setattr(transcript_index, "_INTERACTIVE_WINDOW_S", 0.4)
    built: list[float] = []

    def fake_build(directory, **kwargs):  # noqa: ANN001, ANN003
        built.append(time.monotonic())
        return SimpleNamespace(retained=0)

    monkeypatch.setattr(prewarm, "build_cold_replay", fake_build)

    transcript_index._reset_for_tests()
    transcript_index.note_interactive_open("other-session")
    stamped = time.monotonic()
    assert await prewarm.warm_replay_cache(tmp_path, limit=1) == 0
    assert built and built[0] - stamped >= 0.25, "the prewarm built inside the live window"

    transcript_index._reset_for_tests()
    started = time.monotonic()
    assert await prewarm.warm_replay_cache(tmp_path, limit=1) == 0
    assert time.monotonic() - started < 0.3, "the prewarm deferred with no open live"


@pytest.mark.asyncio
async def test_interactive_cold_join_does_not_wait_for_the_prewarm_deferral(tmp_path, monkeypatch):
    """F1: the prewarm's deferral must sit OUTSIDE the future an open joins.

    ``load_cold_replay`` shares one future per replay key: a cold open racing the
    preheat joins the prewarm's build. A deferral inside that build would make
    the interactive open sleep out the window its own ``hold_paint`` stamped.
    """
    from local_operator.session import replay_cache
    from local_operator.session import transcript_index as ti

    root = tmp_path
    await replay_ready_journal(root, "s1", mtime=1_000.0)
    replay_cache.replay_cache().clear()
    ti._reset_for_tests()
    directory = root / "sessions" / "s1"
    key = prewarm._cold_replay_key(directory)
    assert key is not None

    builds: list[str] = []
    real_build = replay_cache.build_cold_replay

    def counted(directory, **kwargs):  # noqa: ANN001, ANN003
        builds.append(str(directory))
        return real_build(directory, **kwargs)

    monkeypatch.setattr(prewarm, "build_cold_replay", counted)
    monkeypatch.setattr(prewarm, "sessions_needing_replay", lambda root, limit=1: ["s1"])
    monkeypatch.setattr(prewarm, "_cold_replay_key", lambda _directory: key)
    monkeypatch.setattr(prewarm, "_cold_record_plan", lambda root, sid, key: (None, False))

    release = ti.hold_paint(root, "s1", note_activity=True)
    preheat = asyncio.create_task(prewarm.warm_replay_cache(root, limit=1))
    try:
        await asyncio.sleep(0.05)
        started = time.monotonic()
        # The clicked open's own deferral is exempt for its conversation.
        await ti.defer_to_interactive_open_async(session_id="s1")
        reader = await replay_cache.load_cold_replay(
            key,
            lambda: asyncio.to_thread(
                counted,
                directory,
                key=key,
                want_checkpoint=True,
                through_id=None,
                strict_cut=False,
            ),
        )
        elapsed = time.monotonic() - started
        assert elapsed < 0.5, f"the interactive join waited the prewarm defer ({elapsed:.3f}s)"
        assert builds == [str(directory)], builds
        assert reader is not None
    finally:
        release()
        preheat.cancel()
        await asyncio.gather(preheat, return_exceptions=True)


def test_prewarm_workers_call_the_sync_deferral_and_interactive_reads_do_not(tmp_path, monkeypatch):
    """Every background prewarm worker defers; interactive index reads never do."""
    from contextlib import nullcontext

    from local_operator.model import catalogue
    from local_operator.session import cold_model
    from local_operator.session import transcript_index as ti

    ti._reset_for_tests()
    sid = journal(tmp_path, "s-defer-sync", mtime=1_000.0)
    monkeypatch.setattr(prewarm, "build_cold_replay", lambda directory, **kw: "replay")

    prewarm_deferrals: list[float] = []
    monkeypatch.setattr(
        prewarm, "defer_to_interactive_open", lambda **kw: prewarm_deferrals.append(1.0) or 0.0
    )
    key = prewarm._cold_replay_key(tmp_path / "sessions" / sid)
    assert key is not None
    prewarm.sessions_needing_warm(tmp_path)
    prewarm.sessions_needing_replay(tmp_path)
    prewarm.write_tail_anchor(tmp_path, sid)
    prewarm._cold_record_plan(tmp_path, sid, key)
    monkeypatch.setattr(cold_model, "resolve_conversation_model", lambda *a: None)
    monkeypatch.setattr(catalogue, "collect_unavailable", lambda: nullcontext(None))
    prewarm._resolve_model(tmp_path, sid)
    assert len(prewarm_deferrals) == 5, prewarm_deferrals

    # The plain index reads (the interactive/open readers) never defer ...
    ti_deferrals: list[float] = []
    monkeypatch.setattr(
        ti, "defer_to_interactive_open", lambda **kw: ti_deferrals.append(1.0) or 0.0
    )
    ti._reset_for_tests()
    ti.note_interactive_open(sid)
    assert ti.read_index(tmp_path, sid) is None
    assert ti.probe_index(tmp_path, sid).state == "stale"
    assert ti_deferrals == [], "an interactive index read deferred"
