"""Cross-process sole-writer and generation-fenced release regressions."""

from __future__ import annotations

import errno
import json
import multiprocessing
import os
import threading
from pathlib import Path

import pytest

from local_operator import procstate
from local_operator import session_lease as lease_mod
from local_operator.session_lease import (
    LEASE_NAME,
    Claim,
    SessionLease,
    SessionLeaseHeldError,
    acquire_session_lease,
    lease_holder,
    reap_proven_dead_session_claim,
)


def _contend(directory: str, start, release, results) -> None:
    start.wait()
    try:
        lease = acquire_session_lease(Path(directory))
    except SessionLeaseHeldError:
        results.put("held")
    else:
        results.put("won")
        # Keep the winning process alive until the sibling has probed it.
        release.wait(10)
        lease.release()


def test_two_processes_cannot_both_acquire_one_transcript(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "same"
    session_dir.mkdir(parents=True)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    release = ctx.Event()
    results = ctx.Queue()
    processes = [
        ctx.Process(target=_contend, args=(str(session_dir), start, release, results))
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=10) for _ in processes]
    release.set()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    assert sorted(outcomes) == ["held", "won"]


def _recover_stale(directory: str, start, release, results) -> None:
    start.wait()
    try:
        lease = acquire_session_lease(Path(directory))
    except SessionLeaseHeldError:
        results.put("held")
    else:
        results.put("won")
        release.wait(10)
        lease.release()


def _write_stale_claim(session_dir: Path, pid: int = 2_147_483_646) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / LEASE_NAME).write_text(
        f'{{"schema":1,"session_id":"same","generation":"stale","pid":{pid}}}',
        encoding="utf-8",
    )
    (session_dir / ".session.pid").write_text(str(pid), encoding="utf-8")


@pytest.mark.parametrize("stale", [False, True], ids=["fresh", "stale"])
@pytest.mark.parametrize("partial", [False, True], ids=["empty-write", "partial-write"])
def test_failed_claim_write_never_changes_authority(
    tmp_path: Path, monkeypatch, stale: bool, partial: bool
) -> None:
    session_dir = tmp_path / "same"
    path = session_dir / LEASE_NAME
    if stale:
        _write_stale_claim(session_dir)
    before = path.read_bytes() if stale else None
    original_write = os.write
    claim_fd = None

    def fail_claim_write(fd: int, data: bytes | memoryview) -> int:
        nonlocal claim_fd
        # Leave the recovery lock's diagnostic write alone. A partial write
        # succeeds first, then the next syscall (needed to complete it) fails.
        if bytes(data).startswith(b'{"schema":'):
            claim_fd = fd
            if partial:
                return original_write(fd, data[:8])
        if fd == claim_fd:
            raise OSError(errno.ENOSPC, "injected claim write failure")
        return original_write(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(lease_mod.os, "write", fail_claim_write)
        with pytest.raises(OSError, match="injected claim write failure") as exc:
            acquire_session_lease(session_dir)
    assert exc.value.errno == errno.ENOSPC
    assert (path.read_bytes() if path.exists() else None) == before
    assert sorted(child.name for child in session_dir.iterdir()) == (
        [LEASE_NAME, ".session.pid"] if stale else []
    )
    lease = acquire_session_lease(session_dir)
    assert lease_holder(session_dir) == (lease.pid, "live")
    lease.release()


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EOPNOTSUPP], ids=["full", "unsupported"])
def test_failed_stale_publication_retains_birth_evidence_for_retry(
    tmp_path: Path, monkeypatch, error: int
) -> None:
    pid = os.getpid()
    _write_stale_claim(tmp_path, pid=pid)
    path = tmp_path / LEASE_NAME
    mirror = tmp_path / ".session.pid"
    claim = json.loads(path.read_bytes())
    claim.update(birth_scheme="test-birth", birth_token="previous-owner")
    path.write_text(json.dumps(claim), encoding="utf-8")
    before = path.read_bytes()
    inode = path.stat().st_ino
    monkeypatch.setattr(procstate, "birth_scheme", lambda: "test-birth")
    monkeypatch.setattr(
        lease_mod, "process_sample", lambda _pid: procstate.ProcessSample(False, "current-owner")
    )
    # The PID itself is really live. Only the recorded birth evidence proves
    # this isn't its lease; a bare mirror would prevent even an unfaulted retry.
    assert lease_mod._pid_state(pid) == "live"
    assert lease_holder(tmp_path) == (None, "none")
    original_link = os.link
    original_replace = os.replace

    def fail_late_link(source: Path, destination: Path) -> None:
        # Before the fix, the initial link gets a real EEXIST. Inject only at
        # the second link, after the old claim has been displaced.
        if destination == path and not path.exists():
            raise OSError(error, "injected publication failure")
        original_link(source, destination)

    def fail_replacement(source: Path, destination: Path) -> None:
        if destination == path:
            assert path.read_bytes() == before
            raise OSError(error, "injected publication failure")
        original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(lease_mod.os, "link", fail_late_link)
        patch.setattr(lease_mod.os, "replace", fail_replacement)
        with pytest.raises(OSError, match="injected publication failure") as exc:
            acquire_session_lease(tmp_path)
    assert exc.value.errno == error
    assert path.exists(), "lost the stale claim's birth evidence"
    assert path.stat().st_ino == inode
    assert path.read_bytes() == before
    assert mirror.read_text(encoding="utf-8") == str(pid)
    assert sorted(child.name for child in tmp_path.iterdir()) == [
        LEASE_NAME,
        lease_mod.RECOVERY_LOCK_NAME,
        ".session.pid",
    ]
    lease = acquire_session_lease(tmp_path)
    assert json.loads(path.read_bytes())["generation"] == lease.generation
    lease.release()


def test_claim_is_synced_before_it_becomes_authoritative(tmp_path: Path, monkeypatch) -> None:
    session_dir = tmp_path / "same"
    path = session_dir / LEASE_NAME
    original_fsync = os.fsync
    synced = []

    def sync_before_publication(fd: int) -> None:
        assert not path.exists(), "authority became visible before its claim was synced"
        original_fsync(fd)
        synced.append(fd)

    monkeypatch.setattr(lease_mod.os, "fsync", sync_before_publication)
    lease = acquire_session_lease(session_dir)
    claim = json.loads(path.read_bytes())
    assert len(synced) == 1
    assert claim["generation"] == lease.generation
    assert claim["pid"] == lease.pid
    assert sorted(child.name for child in session_dir.iterdir()) == [LEASE_NAME, ".session.pid"]
    lease.release()


def test_legacy_mirror_written_during_staging_is_respected(tmp_path: Path, monkeypatch) -> None:
    mirror = tmp_path / ".session.pid"
    original_fsync = os.fsync

    def sync_and_start_legacy_writer(fd: int) -> None:
        original_fsync(fd)
        mirror.write_text(str(os.getpid()), encoding="utf-8")

    monkeypatch.setattr(lease_mod.os, "fsync", sync_and_start_legacy_writer)
    with pytest.raises(SessionLeaseHeldError) as exc:
        acquire_session_lease(tmp_path)
    assert exc.value.pid == os.getpid()
    assert list(tmp_path.iterdir()) == [mirror]


@pytest.mark.parametrize("content", [b"", b'{"schema":1,'], ids=["empty", "truncated"])
def test_unparseable_claim_stays_contended(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / LEASE_NAME
    path.write_bytes(content)
    # Even a dead legacy mirror cannot authorize taking an unparseable claim.
    mirror = tmp_path / ".session.pid"
    mirror.write_text("2147483646", encoding="utf-8")
    assert lease_holder(tmp_path) == (None, "uncertain")
    with pytest.raises(SessionLeaseHeldError) as exc:
        acquire_session_lease(tmp_path)
    assert exc.value.pid is None
    assert path.read_bytes() == content
    assert mirror.read_text(encoding="utf-8") == "2147483646"
    assert sorted(child.name for child in tmp_path.iterdir()) == [LEASE_NAME, ".session.pid"]


def test_unreadable_claim_stays_contended(tmp_path: Path, monkeypatch) -> None:
    _write_stale_claim(tmp_path)
    path = tmp_path / LEASE_NAME
    before = path.read_bytes()
    original_read_text = Path.read_text

    def unreadable(claim_path: Path, *args, **kwargs) -> str:
        if claim_path == path:
            raise PermissionError(errno.EACCES, "injected unreadable claim")
        return original_read_text(claim_path, *args, **kwargs)

    def no_space(_fd: int, _data: bytes | memoryview) -> int:
        raise OSError(errno.ENOSPC, "injected full disk")

    monkeypatch.setattr(Path, "read_text", unreadable)
    monkeypatch.setattr(lease_mod.os, "write", no_space)
    assert lease_holder(tmp_path) == (None, "uncertain")
    with pytest.raises(SessionLeaseHeldError) as exc:
        acquire_session_lease(tmp_path)
    assert exc.value.pid is None
    assert path.read_bytes() == before
    assert sorted(child.name for child in tmp_path.iterdir()) == [LEASE_NAME, ".session.pid"]


def _unsupported_link(_source: Path, _destination: Path) -> None:
    raise OSError(errno.ENOTSUP, "hard links unavailable")


def test_unsupported_hard_links_fail_closed_for_fresh_claim(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lease_mod.os, "link", _unsupported_link)
    with pytest.raises(OSError, match="hard links unavailable") as exc:
        acquire_session_lease(tmp_path)
    assert exc.value.errno == errno.ENOTSUP
    assert list(tmp_path.iterdir()) == []


def test_stale_recovery_does_not_require_hard_links(tmp_path: Path, monkeypatch) -> None:
    _write_stale_claim(tmp_path)
    monkeypatch.setattr(lease_mod.os, "link", _unsupported_link)
    lease = acquire_session_lease(tmp_path)
    assert lease_holder(tmp_path) == (lease.pid, "live")
    assert json.loads((tmp_path / LEASE_NAME).read_bytes())["generation"] == lease.generation
    lease.release()


def test_fresh_publication_does_not_replace_exclusive_open_winner(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / LEASE_NAME
    successor = json.dumps({"schema": 1, "generation": "old-build", "pid": os.getpid()}).encode()
    original_link = os.link

    def old_build_wins(source: Path, destination: Path) -> None:
        with path.open("xb") as claim:
            claim.write(successor)
        original_link(source, destination)

    monkeypatch.setattr(lease_mod.os, "link", old_build_wins)
    with pytest.raises(SessionLeaseHeldError) as exc:
        acquire_session_lease(tmp_path)
    assert exc.value.pid == os.getpid()
    assert path.read_bytes() == successor
    assert list(tmp_path.iterdir()) == [path]


def test_stale_recovery_fences_old_build_and_reaper(tmp_path: Path, monkeypatch) -> None:
    dead_pid = 2_147_483_646
    _write_stale_claim(tmp_path, pid=dead_pid)
    path = tmp_path / LEASE_NAME
    before = path.read_bytes()
    original_replace = os.replace

    def contend_at_publication(source: Path, destination: Path) -> None:
        assert destination == path
        assert path.read_bytes() == before
        # Prior builds use O_EXCL for fresh acquisition and this same kernel
        # lock for stale displacement. Daemon reap also needs the lock.
        with pytest.raises(FileExistsError):
            path.open("xb").close()
        with lease_mod._stale_recovery_right(tmp_path) as old_build_may_recover:
            assert not old_build_may_recover
        assert not reap_proven_dead_session_claim(tmp_path, dead_pid)
        original_replace(source, destination)
        # Even on the far side of the syscall an exclusive creation loses.
        with pytest.raises(FileExistsError):
            path.open("xb").close()

    monkeypatch.setattr(lease_mod.os, "replace", contend_at_publication)
    lease = acquire_session_lease(tmp_path)
    assert lease_holder(tmp_path) == (lease.pid, "live")
    assert sorted(child.name for child in tmp_path.iterdir()) == [
        LEASE_NAME,
        lease_mod.RECOVERY_LOCK_NAME,
        ".session.pid",
    ]
    lease.release()


def test_recovery_does_not_unlink_a_recreated_stage_path(tmp_path: Path, monkeypatch) -> None:
    _write_stale_claim(tmp_path)
    original_replace = os.replace
    recreated: list[Path] = []

    def rename_and_recreate(source: Path, destination: Path) -> None:
        original_replace(source, destination)
        with source.open("xb") as other:
            other.write(b"not this claimant's stage")
        recreated.append(source)

    monkeypatch.setattr(lease_mod.os, "replace", rename_and_recreate)
    lease = acquire_session_lease(tmp_path)
    assert len(recreated) == 1
    assert recreated[0].read_bytes() == b"not this claimant's stage"
    lease.release()


def test_two_stale_recoverers_cannot_replace_a_fresh_successor(tmp_path: Path, monkeypatch) -> None:
    """Both contenders inspect the old claim before either may recover it."""
    session_dir = tmp_path / "sessions" / "same"
    _write_stale_claim(session_dir)
    barrier = threading.Barrier(2)
    original_read = lease_mod._read_claim
    inspected: set[int] = set()
    inspected_lock = threading.Lock()

    def synchronized_read(path: Path) -> Claim:
        # Reads through the shared parser and compares the two fields this gate
        # inspects; the claim now also records its writer's birth fields, which
        # a token-less claim leaves absent (see ``_write_stale_claim``).
        claim = original_read(path)
        ident = threading.get_ident()
        if (claim.generation, claim.pid) == ("stale", 2_147_483_646):
            with inspected_lock:
                first_inspection = ident not in inspected
                inspected.add(ident)
            if first_inspection:
                barrier.wait(timeout=5)
        return claim

    monkeypatch.setattr(lease_mod, "_read_claim", synchronized_read)
    start = threading.Barrier(3)
    outcomes: list[SessionLease | SessionLeaseHeldError] = []

    def recover() -> None:
        start.wait(timeout=5)
        try:
            outcomes.append(acquire_session_lease(session_dir))
        except SessionLeaseHeldError as exc:
            outcomes.append(exc)

    contenders = [threading.Thread(target=recover) for _ in range(2)]
    for contender in contenders:
        contender.start()
    start.wait(timeout=5)
    for contender in contenders:
        contender.join(timeout=5)
        assert not contender.is_alive()

    winners = [outcome for outcome in outcomes if isinstance(outcome, SessionLease)]
    assert len(winners) == 1
    assert sum(isinstance(outcome, SessionLeaseHeldError) for outcome in outcomes) == 1
    assert winners[0].generation in (session_dir / LEASE_NAME).read_text(encoding="utf-8")
    winners[0].release()


def test_many_processes_recover_one_stale_claim_exactly_once(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "same"
    _write_stale_claim(session_dir)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    release = ctx.Event()
    results = ctx.Queue()
    processes = [
        ctx.Process(target=_recover_stale, args=(str(session_dir), start, release, results))
        for _ in range(8)
    ]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=10) for _ in processes]
    assert outcomes.count("won") == 1
    assert outcomes.count("held") == len(processes) - 1
    release.set()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0


def test_daemon_reap_removes_only_proven_dead_exact_claim(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "dead"
    dead_pid = 2_147_483_646
    _write_stale_claim(session_dir, pid=dead_pid)
    assert reap_proven_dead_session_claim(session_dir, dead_pid)
    assert not (session_dir / LEASE_NAME).exists()
    assert not (session_dir / ".session.pid").exists()


def test_daemon_reap_never_removes_live_successor(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "successor"
    dead_pid = 2_147_483_646
    _write_stale_claim(session_dir, pid=dead_pid)
    successor = acquire_session_lease(session_dir)
    assert not reap_proven_dead_session_claim(session_dir, dead_pid)
    assert (session_dir / LEASE_NAME).exists()
    successor.release()


def test_a_zombie_owner_does_not_hold_the_claim(tmp_path: Path) -> None:
    """An exited-but-unreaped owner is a dead owner, and its claim is takeable.

    ``os.kill(pid, 0)`` succeeds against a zombie, so a liveness probe built on
    it alone reported the corpse of a killed runtime as a working owner — and
    because both acquisition and the recovery helper require a holder to be
    PROVEN dead, nothing could ever move that claim. The operator's session was
    then un-attachable from every interface while its transcript sat intact.
    """
    from tests.unreaped import unreaped_child

    session_dir = tmp_path / "sessions" / "zombie-owner"
    with unreaped_child() as zombie_pid:
        _write_stale_claim(session_dir, pid=zombie_pid)
        # Must not raise: the claim is recovered, not respected.
        lease = acquire_session_lease(session_dir)
        try:
            assert lease.pid == os.getpid()
            claim = json.loads((session_dir / LEASE_NAME).read_text(encoding="utf-8"))
            assert claim["pid"] == os.getpid()
            assert claim["generation"] == lease.generation
            assert (session_dir / ".session.pid").read_text(encoding="utf-8") == str(os.getpid())
        finally:
            lease.release()


def test_daemon_reap_removes_a_zombie_owners_claim(tmp_path: Path) -> None:
    """The reaper's own gate: it removes a claim only for a proven-dead owner.

    A zombie is that proof — the process has exited — so the same discovery
    pass that reaps the record must be able to reap the claim it was holding.
    """
    from tests.unreaped import unreaped_child

    session_dir = tmp_path / "sessions" / "zombie-reap"
    with unreaped_child() as zombie_pid:
        _write_stale_claim(session_dir, pid=zombie_pid)
        assert reap_proven_dead_session_claim(session_dir, zombie_pid)
        assert not (session_dir / LEASE_NAME).exists()
        assert not (session_dir / ".session.pid").exists()


def test_a_live_owner_still_holds_its_claim_against_a_zombie_probe(
    tmp_path: Path,
) -> None:
    """The other half of the rule: the zombie probe must not free a LIVE claim.

    Asking the process table a new question is exactly the kind of change that
    can turn a refusal into a takeover, so this pins the refusal that must
    survive it: a holder that is running is not stealable, by acquisition or by
    the reaper.
    """
    session_dir = tmp_path / "sessions" / "live-owner"
    session_dir.mkdir(parents=True)
    live_pid = os.getppid()  # a running process that is not this one
    _write_stale_claim(session_dir, pid=live_pid)
    with pytest.raises(SessionLeaseHeldError):
        acquire_session_lease(session_dir)
    assert not reap_proven_dead_session_claim(session_dir, live_pid)
    assert json.loads((session_dir / LEASE_NAME).read_text(encoding="utf-8"))["pid"] == live_pid


def test_stale_release_cannot_unlink_successor_claim(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "same"
    first = acquire_session_lease(session_dir)
    path = session_dir / LEASE_NAME
    path.unlink()
    (session_dir / ".session.pid").unlink()
    successor = acquire_session_lease(session_dir)

    first.release()

    assert path.exists()
    assert successor.generation in path.read_text(encoding="utf-8")
    successor.release()


def test_proven_dead_owner_is_recovered(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "same"
    _write_stale_claim(session_dir)
    stale = SessionLease(session_dir, "stale", 2_147_483_646)

    current = acquire_session_lease(session_dir, pid=os.getpid())

    stale.release()
    assert (session_dir / LEASE_NAME).exists()
    current.release()
