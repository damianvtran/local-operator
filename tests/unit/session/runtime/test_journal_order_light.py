"""A runtime numbers its rows without building or keeping its transcript index."""

import asyncio
import os
import threading
from types import SimpleNamespace

import pytest

from local_operator.harness.types import Message
from local_operator.session import journal_order
from local_operator.session import transcript_index as ti
from local_operator.session.index_builder import EXIT_BUSY
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import Transcript

SID = "order-light-fixture"


@pytest.fixture(autouse=True)
def _clean_index_state():
    ti._reset_for_tests()
    yield
    ti._reset_for_tests()


def _handle(transcript):
    handle = object.__new__(ServingSessionHandle)
    handle._session = SimpleNamespace(
        transcript=transcript, subscribe=lambda callback: lambda: None
    )
    return handle


def _source(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime


async def _journal(tmp_path, rows=3):
    transcript = Transcript(tmp_path / "sessions" / SID)
    for number in range(rows):
        await transcript.append_message(Message.user(f"row {number}"))
    return transcript


def _forbid_build(monkeypatch):
    """Every way this process could come to hold a whole index."""
    built = []

    def refused(*args, **kwargs):
        built.append(args)
        raise AssertionError("the runtime built its whole transcript index")

    monkeypatch.setattr(ti, "start_refresh", refused)
    monkeypatch.setattr(ti, "refresh_index", refused)
    return built


async def _until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize("viewers", [False, True])
async def test_rows_after_a_published_index_never_build_one(tmp_path, monkeypatch, viewers):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    ti._reset_for_tests()
    real_refresh = ti.refresh_index
    frames = []
    with monkeypatch.context() as patch:
        built = _forbid_build(patch)
        unsubscribe = _handle(transcript).subscribe_events(
            frames.append, has_viewers=lambda: viewers
        )
        try:
            sent = [await transcript.append_message(Message.user(f"new {n}")) for n in range(5)]
            await _until(lambda: sum(len(f.get("rows", [])) for f in frames) == 5)
        finally:
            unsubscribe()
        assert built == []
        assert (str(tmp_path), SID) not in ti._RESIDENT
    index = real_refresh(tmp_path, SID)
    assert index is not None
    numbered = {row["id"]: row["journal_seq"] for frame in frames for row in frame["rows"]}
    assert numbered == {entry.id: index.journal_rows[entry.id] for entry in sent}
    assert {frame["journal_generation"] for frame in frames} == {index.journal_generation}


@pytest.mark.asyncio
async def test_no_index_and_no_viewer_means_no_build(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    looked = asyncio.Event()
    real_lookup = journal_order.JournalOrder.lookup
    loop = asyncio.get_running_loop()

    def lookup(self, sources):
        try:
            return real_lookup(self, sources)
        finally:
            loop.call_soon_threadsafe(looked.set)

    monkeypatch.setattr(journal_order.JournalOrder, "lookup", lookup)
    built = _forbid_build(monkeypatch)
    frames = []
    unsubscribe = _handle(transcript).subscribe_events(frames.append, has_viewers=lambda: False)
    try:
        await transcript.append_message(Message.user("nobody is watching"))
        await asyncio.wait_for(looked.wait(), timeout=10)
        await asyncio.sleep(0.05)
    finally:
        unsubscribe()
    assert built == [] and frames == []


@pytest.mark.asyncio
async def test_lookup_counts_lines_exactly_as_the_index_does(tmp_path):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    order = journal_order.JournalOrder(tmp_path, SID)
    first = await transcript.append_message(Message.user("first"))
    first_source = _source(transcript.path)
    with transcript.path.open("ab") as handle:
        handle.write(b"\nnot json\n")  # Both still take a number.
    second = await transcript.append_message(Message.user("second"))
    second_source = _source(transcript.path)

    one = order.lookup({first.id: first_source})
    # The cursor now sits past ``first``: a later ask continues from there.
    two = order.lookup({second.id: second_source})
    index = ti.refresh_index(tmp_path, SID)
    assert one is not None and two is not None and index is not None
    assert one.number(first.id, first_source) == index.journal_rows[first.id]
    assert two.number(second.id, second_source) == index.journal_rows[second.id]
    assert one.generation == two.generation == index.journal_generation


@pytest.mark.asyncio
async def test_a_row_still_being_written_has_no_number(tmp_path):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    whole = transcript.path.read_bytes()
    with transcript.path.open("ab") as handle:
        handle.write(b'{"id":"torn","ts":1')
    order = journal_order.JournalOrder(tmp_path, SID)
    source = _source(transcript.path)
    answer = order.lookup({"torn": source})
    assert answer is not None and answer.number("torn", source) is None
    assert answer.source == source and answer.scan_end == len(whole)
    with transcript.path.open("ab") as handle:
        handle.write(b',"type":"custom","payload":{}}\n')
    source = _source(transcript.path)
    answer = order.lookup({"torn": source})
    assert answer is not None and answer.number("torn", source) == whole.count(b"\n")
    assert answer.scan_end == source[1]


@pytest.mark.asyncio
async def test_a_rewritten_journal_is_never_numbered_from_the_old_index(tmp_path):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    order = journal_order.JournalOrder(tmp_path, SID)
    sent = await transcript.append_message(Message.user("before the rewrite"))
    source = _source(transcript.path)
    assert order.lookup({sent.id: source}) is not None
    replacement = transcript.path.with_suffix(".new")
    replacement.write_bytes(b"".join(transcript.path.read_bytes().splitlines(True)[1:]))
    os.replace(replacement, transcript.path)
    assert order.lookup({sent.id: _source(transcript.path)}) is None


@pytest.mark.asyncio
async def test_a_same_size_in_place_rewrite_is_not_numbered(tmp_path):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    order = journal_order.JournalOrder(tmp_path, SID)
    assert order.lookup({}) is not None  # The cursor now sits at the published end.
    content = transcript.path.read_bytes()
    rewritten = content.replace(b"row 1", b"row X", 1)
    assert len(rewritten) == len(content) and rewritten != content
    transcript.path.write_bytes(rewritten)
    st = transcript.path.stat()
    os.utime(transcript.path, (st.st_atime, st.st_mtime + 10))
    assert order.lookup({}) is None  # The same cursor's re-check refuses it.
    assert journal_order.JournalOrder(tmp_path, SID).lookup({}) is None


@pytest.mark.asyncio
async def test_a_shrunken_journal_reconciles_instead_of_looping(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)

    def short(self, sources):
        inode, size, mtime = next(iter(sources.values()))
        return journal_order.OrderAnswer("generation", (inode, size - 1, mtime), {})

    monkeypatch.setattr(journal_order.JournalOrder, "lookup", short)
    frames = []
    unsubscribe = _handle(transcript).subscribe_events(frames.append)
    try:
        await transcript.append_message(Message.user("then the file shrank"))
        await _until(lambda: frames)
        assert frames == [{"type": "journal_order_ready", "reconcile": True}]
    finally:
        unsubscribe()


@pytest.mark.asyncio
async def test_the_keeper_publishes_from_a_child_process(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    _forbid_build(monkeypatch)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        await keeper.build_now()
    finally:
        keeper.close()
    head = ti._read_resume_head(tmp_path, SID)
    assert head is not None
    assert head[1].rows == 3 and head[1].offset == transcript.path.stat().st_size


@pytest.mark.asyncio
async def test_a_row_the_new_index_already_covers_is_still_numbered(tmp_path):
    transcript = await _journal(tmp_path)
    sent = [await transcript.append_message(Message.user(f"new {n}")) for n in range(3)]
    source = _source(transcript.path)
    index = ti.refresh_index(tmp_path, SID)  # Published after the append, before the read.
    later = await transcript.append_message(Message.user("after it"))
    order = journal_order.JournalOrder(tmp_path, SID)
    asked = {sent[1].id: source, sent[2].id: source, later.id: _source(transcript.path)}
    answer = order.lookup(asked)
    assert index is not None and answer is not None
    assert answer.rows == {
        sent[1].id: index.journal_rows[sent[1].id],
        sent[2].id: index.journal_rows[sent[2].id],
        later.id: len(index.journal_rows),
    }


@pytest.mark.asyncio
async def test_a_row_that_lands_while_the_file_is_read_is_numbered_too(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    real_lookup = journal_order.JournalOrder.lookup

    def lookup(self, sources):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        return real_lookup(self, sources)

    monkeypatch.setattr(journal_order.JournalOrder, "lookup", lookup)
    frames = []
    unsubscribe = _handle(transcript).subscribe_events(frames.append)
    try:
        first = await transcript.append_message(Message.user("asked about"))
        await asyncio.wait_for(entered.wait(), timeout=10)
        second = await transcript.append_message(Message.user("landed meanwhile"))
        release.set()
        await _until(lambda: sum(len(f.get("rows", [])) for f in frames) == 2)
    finally:
        release.set()
        unsubscribe()
    numbered = {row["id"]: row["journal_seq"] for f in frames for row in f.get("rows", [])}
    assert numbered == {first.id: 3, second.id: 4}
    assert not any(frame.get("reconcile") for frame in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("viewers", [False, True])
async def test_append_between_eof_and_stat_stays_pending(tmp_path, monkeypatch, viewers):
    transcript = await _journal(tmp_path)
    ti.refresh_index(tmp_path, SID)
    ti._reset_for_tests()
    built = _forbid_build(monkeypatch)
    loop = asyncio.get_running_loop()
    eof, release = asyncio.Event(), threading.Event()
    stats = []

    def fstat(fd):
        # The first stat opens the scan. Stop the reader at its closing stat
        # so the second commit is visible to stat but absent from the read.
        if len(stats) == 1:
            loop.call_soon_threadsafe(eof.set)
            assert release.wait(10)
        st = os.fstat(fd)
        stats.append(st.st_size)
        return st

    monkeypatch.setattr(journal_order, "os", SimpleNamespace(fstat=fstat))
    frames = []
    unsubscribe = _handle(transcript).subscribe_events(frames.append, has_viewers=lambda: viewers)
    try:
        first = await transcript.append_message(Message.user("scanned"))
        await asyncio.wait_for(eof.wait(), timeout=10)
        second = await transcript.append_message(Message.user("after EOF"))
        release.set()
        await _until(
            lambda: any(f.get("reconcile") for f in frames)
            or sum(len(f.get("rows", [])) for f in frames) >= 2
        )
    finally:
        release.set()
        unsubscribe()
    assert stats[0] < stats[1] == transcript.path.stat().st_size
    assert not any(f.get("reconcile") for f in frames)
    assert [(row["id"], row["journal_seq"]) for f in frames for row in f["rows"]] == [
        (first.id, 3),
        (second.id, 4),
    ]
    assert built == []


@pytest.mark.asyncio
async def test_a_second_builder_gives_up_while_one_runs(tmp_path):
    await _journal(tmp_path)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    lock = tmp_path / "cache" / "transcript-index-builder.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ti._build_lock(lock, 0.0) as held:
            assert held
            with pytest.raises(journal_order.IndexBuildError, match=f"exited {EXIT_BUSY}"):
                await keeper.build_now()
        assert ti._read_resume_head(tmp_path, SID) is None
    finally:
        keeper.close()


@pytest.mark.asyncio
async def test_a_quiet_session_publishes_once_and_never_during_a_burst(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    size = transcript.path.stat().st_size
    monkeypatch.setattr(journal_order, "_IDLE_S", 0.05)
    monkeypatch.setattr(journal_order, "SMALL_JOURNAL_BYTES", size)
    runs = []

    async def run_child(self):
        runs.append(None)
        ti.refresh_index(tmp_path, SID)

    monkeypatch.setattr(journal_order.IndexKeeper, "_run_child", run_child)
    keeper = journal_order.IndexKeeper(tmp_path, SID)

    async def go_idle():
        keeper.note_append(transcript.path.stat().st_size)
        await _until(lambda: keeper._timer is None)
        assert keeper._idle is not None
        await keeper._idle

    try:
        keeper.note_append(size - 1)
        assert keeper._timer is None  # A small journal is cheap to index anywhere.
        for _ in range(50):
            keeper.note_append(size)
        assert runs == []
        await go_idle()
        assert len(runs) == 1
        await go_idle()
        assert len(runs) == 1  # Nothing new to publish.
        await transcript.append_message(Message.user("one more"))
        await go_idle()
        assert len(runs) == 2
    finally:
        keeper.close()


def test_a_large_journal_with_a_tiny_tail_is_owed_publication(tmp_path, monkeypatch):
    # The old 128 MB tail gate is gone: a one-row tail is published at any size.
    large = 128 << 20
    fake = SimpleNamespace(stat=lambda: SimpleNamespace(st_ino=7, st_size=large + 7))
    monkeypatch.setattr(ti, "_journal_path", lambda root, sid: fake)
    monkeypatch.setattr(
        ti,
        "_read_resume_head",
        lambda root, sid: (
            {"size": large, "mtime": 1.0, "inode": 7, "last_id": "row"},
            ti.ScanState(rows=4, offset=large, window_offset=0, window_rows=0),
            "generation",
            1,
        ),
    )
    assert journal_order.IndexKeeper(tmp_path, SID)._publication_owed() is True


def test_builder_child_gets_a_curated_environment_and_owns_its_session(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-not-a-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-not-a-secret")
    monkeypatch.setenv("LANG", "C.UTF-8")
    env = journal_order._builder_env()
    assert "OPENAI_API_KEY" not in env and "GITHUB_TOKEN" not in env
    assert env.get("LANG") == "C.UTF-8"


@pytest.mark.asyncio
async def test_builder_spawn_passes_the_curated_env_and_detaches(tmp_path, monkeypatch):
    import subprocess

    from local_operator import macos_disclaim

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-not-a-secret")
    captured: dict[str, object] = {}

    class FakeProcess:
        pid = 424242
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    def fake_spawn(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["kwargs"] = kwargs
        captured["off_main_thread"] = threading.current_thread() is not threading.main_thread()
        return FakeProcess()

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", fake_spawn)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        await keeper._run_child()
    finally:
        keeper.close()
    assert captured["off_main_thread"] is True, "spawn_disclaimed must run off MainThread"
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["record_spawn_chain"] is False


@pytest.mark.asyncio
async def test_cancelled_builder_child_is_terminated_and_reaped(tmp_path, monkeypatch):
    from local_operator import macos_disclaim

    class FakeProcess:
        pid = 424243
        returncode = None

        def __init__(self):
            self.waiting = threading.Event()
            self.done = threading.Event()
            self.terminated = False
            self.reaped = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15
            self.done.set()

        def kill(self):
            self.returncode = -9
            self.done.set()

        def wait(self, timeout=None):
            self.waiting.set()
            self.done.wait(timeout=timeout)
            self.reaped = True
            return self.returncode if self.returncode is not None else -15

    proc = FakeProcess()

    def fake_spawn(argv, **kwargs):
        return proc

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", fake_spawn)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        task = asyncio.create_task(keeper._run_child())
        assert await asyncio.to_thread(proc.waiting.wait, 10.0)
        # Ensure run_detached_index_builder has finished spawn handoff and is
        # parked on awaiting the shielded exit_future before cancelling.
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        keeper.close()
    assert proc.terminated and proc.reaped and proc.returncode == -15
    # Verify the reap-idx-424243 daemon thread exited cleanly (no thread leak).
    deadline = asyncio.get_running_loop().time() + 2.0
    while any(t.name == f"reap-idx-{proc.pid}" and t.is_alive() for t in threading.enumerate()):
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_cancelled_builder_during_inflight_spawn_terminates_and_reaps_without_leak(
    tmp_path, monkeypatch
):
    from local_operator import macos_disclaim

    entered = threading.Event()
    release = threading.Event()

    class FakeProcess:
        pid = 424244
        returncode = None

        def __init__(self):
            self.terminated = False
            self.reaped = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.reaped = True
            return self.returncode if self.returncode is not None else -15

    proc = FakeProcess()

    def slow_spawn(argv, **kwargs):
        entered.set()
        release.wait(timeout=10.0)
        return proc

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", slow_spawn)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        task = asyncio.create_task(keeper._run_child())
        assert await asyncio.to_thread(entered.wait, 10.0)
        task.cancel()
        # Let the cancel propagate into the coroutine before spawn returns.
        await asyncio.sleep(0.02)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        keeper.close()
    assert proc.terminated and proc.reaped and proc.returncode == -15


@pytest.mark.asyncio
async def test_double_cancel_during_inflight_spawn_still_reaps_late_builder(tmp_path, monkeypatch):
    from local_operator import macos_disclaim

    entered = threading.Event()
    release = threading.Event()
    reaped_event = threading.Event()

    class FakeProcess:
        pid = 424246
        returncode = None

        def __init__(self):
            self.terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            reaped_event.set()
            return self.returncode if self.returncode is not None else -15

    proc = FakeProcess()

    def slow_spawn(argv, **kwargs):
        entered.set()
        release.wait(timeout=10.0)
        return proc

    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", slow_spawn)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        task = asyncio.create_task(keeper._run_child())
        assert await asyncio.to_thread(entered.wait, 10.0)
        # First cancel enters the in-flight cancel handler; second cancel
        # interrupts awaiting the shielded spawn_task before spawn returns.
        task.cancel()
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert await asyncio.to_thread(reaped_event.wait, 5.0)
    finally:
        release.set()
        keeper.close()
    assert proc.terminated and proc.returncode == -15


@pytest.mark.asyncio
async def test_cancelled_builder_escalates_to_kill_when_terminate_ignored(tmp_path, monkeypatch):
    import subprocess

    from local_operator import macos_disclaim

    monkeypatch.setattr(journal_order, "_REAP_TIMEOUT_S", 0.05)

    class StubbornProcess:
        pid = 424245
        returncode = None

        def __init__(self):
            self.waiting = threading.Event()
            self.killed_event = threading.Event()
            self.terminated = False
            self.killed = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True
            self.returncode = -9
            self.killed_event.set()

        def wait(self, timeout=None):
            self.waiting.set()
            if not self.killed_event.wait(timeout=timeout):
                raise subprocess.TimeoutExpired(["fake"], timeout or 0.0)
            return -9

    proc = StubbornProcess()
    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", lambda argv, **kw: proc)
    keeper = journal_order.IndexKeeper(tmp_path, SID)
    try:
        task = asyncio.create_task(keeper._run_child())
        assert await asyncio.to_thread(proc.waiting.wait, 10.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        keeper.close()
    assert proc.terminated and proc.killed and proc.returncode == -9


@pytest.mark.asyncio
async def test_no_viewer_answer_means_no_child_for_a_large_journal(tmp_path, monkeypatch):
    transcript = await _journal(tmp_path)
    monkeypatch.setattr(journal_order, "SMALL_JOURNAL_BYTES", 1)
    built = _forbid_build(monkeypatch)
    frames = []
    unsubscribe = _handle(transcript).subscribe_events(frames.append)
    try:
        await transcript.append_message(Message.user("nobody said who is watching"))
        await asyncio.sleep(0.1)
    finally:
        unsubscribe()
    assert built == [] and frames == []


def test_only_a_viewer_that_receives_order_events_counts():
    def client(**changes):
        fields = {"kind": "attach", "wants_events": True, "journal_order": True}
        return SimpleNamespace(**{**fields, **changes})

    server = object.__new__(RuntimeServer)
    for clients, expected in (
        ({}, False),
        ({1: client(kind="control"), 2: client(journal_order=False)}, False),
        ({3: client()}, True),
        ({3: client(), 4: client(kind="control")}, True),
    ):
        object.__setattr__(server, "_clients", clients)
        assert server._has_order_viewers() is expected
