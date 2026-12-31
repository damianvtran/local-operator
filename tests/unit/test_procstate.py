"""The shared liveness probe: a zombie is not a live process.

Three modules act on this one answer, so the cost of getting it wrong is not a
misleading log line but a disagreement between them: discovery reaping a record
whose owner is gone while the lease keeps reporting that same owner as live is
a session that `lop sessions` calls "stored" and no interface will open. The
last test in this file asserts that agreement directly, because that, not the
probe's return value, is what the incident was made of.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from local_operator import procstate
from tests.unreaped import unreaped_child


def test_a_live_process_is_not_a_zombie() -> None:
    assert procstate.is_zombie(os.getpid()) is False
    # pid 1 is this platform's init (launchd/systemd) and never a zombie.
    assert procstate.is_zombie(1) is False


def test_zero_and_negative_pids_are_not_zombies() -> None:
    """Guarded rather than probed: ``ps -p 0`` would answer about a whole group."""
    assert procstate.is_zombie(0) is False
    assert procstate.is_zombie(-1) is False


def test_a_pid_that_does_not_exist_is_not_a_zombie() -> None:
    """Fails closed with no exception — the caller decides, the probe does not."""
    assert procstate.is_zombie(2_147_483_600) is False


def test_a_killed_child_is_a_zombie_until_it_is_reaped() -> None:
    """Signal 0 cannot see the difference; this probe is what does.

    The first assertion is the whole reason the module exists: it passes for a
    process that has already exited.
    """
    with unreaped_child() as pid:
        os.kill(pid, 0)  # succeeds against a corpse: no exception
        assert procstate.is_zombie(pid) is True
    # Reaped: the pid is genuinely gone, and the probe says so.
    assert procstate.is_zombie(pid) is False


def test_an_unprobeable_pid_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doubt must read as "alive".

    A probe that answered "zombie" because it could not look would let a second
    writer take a transcript a working runtime is still appending to. That trade
    is the one this module must never make.
    """

    def _boom(*args: object, **kwargs: object) -> object:
        raise OSError("cannot probe")

    monkeypatch.setattr(procstate.subprocess, "run", _boom)
    # macOS answers through sysctl first; make it decline so the `ps` fallback
    # is the path taken into the failure, as it is on any host sysctl cannot read.
    monkeypatch.setattr(procstate, "_sysctl_samples", lambda _pids: None)
    # A pid with no /proc entry (and none on macOS), so the POSIX fork is the
    # path taken into the failure.
    assert procstate.is_zombie(2_147_483_600) is False


def test_the_lease_the_scan_and_the_attach_guard_agree_about_a_zombie(
    tmp_path: Path,
) -> None:
    """THE REGRESSION, at the level it hurt: three callers, one answer.

    Each of these knew a different thing about the same corpse. Discovery
    already probed for zombies, so it reaped the record and `lop sessions`
    showed the session as merely "stored"; the lease did not, so its claim
    stayed held; and the attach guard read the claim marker and told the user
    the session was "already open in pid N". The session was therefore
    un-attachable from the TUI, from `lop exec --resume` and from the phone,
    while appearing idle everywhere else.
    """
    from local_operator.resume import live_runtime_pid
    from local_operator.session.runtime.registry import pid_alive
    from local_operator.session_lease import _pid_state

    session_id = "agreeszombie"
    session_dir = tmp_path / "sessions" / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.jsonl").write_text("")
    with unreaped_child() as pid:
        (session_dir / ".session.pid").write_text(str(pid), encoding="utf-8")
        (session_dir / ".execution-lease").write_text(
            json.dumps(
                {"schema": 1, "session_id": session_id, "generation": "zombie", "pid": pid},
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        # Discovery: gone, so the record is reapable and the row is "stored".
        assert pid_alive(pid, check_zombie=True) is False
        # The lease: proven dead, so the claim may be taken over.
        assert _pid_state(pid) == "dead"
        # The attach guard: nobody is running it, so offer the session.
        assert live_runtime_pid(tmp_path, session_id) is None


# ---------------------------------------------------------------------------
# macOS: the sysctl probe answers what `ps` answers, without spawning anything
# ---------------------------------------------------------------------------
#
# Why these exist: a `ps` spawn measured 255-300 ms under fleet load (2026-10-09)
# and every user-facing open of a conversation with a live owner paid it inside
# `resume.live_runtime_pid`. `_sysctl_samples` reads the same `kinfo_proc` fields
# instead. The tokens it produces are compared against claims `ps` already wrote,
# so the equivalence below is a correctness property: a differing token for a
# live writer reads as "the writer is gone".

darwin_only = pytest.mark.skipif(procstate._PLATFORM != "darwin", reason="macOS sysctl probe")


class _NoSpawn:
    """Stands in for `procstate.subprocess`: any spawn is a test failure."""

    def run(self, argv: object, **_kwargs: object) -> object:
        raise AssertionError(f"the macOS probe must not spawn a process: {argv}")


@darwin_only
def test_sysctl_and_ps_give_identical_samples_for_live_and_zombie_pids() -> None:
    with unreaped_child() as corpse:
        pids = [os.getpid(), os.getppid(), 1, corpse]
        by_ps = procstate._ps_samples(pids)
        by_sysctl = procstate._sysctl_samples(pids)
        assert by_sysctl is not None
        assert by_ps[corpse].zombie is True
        assert by_sysctl[os.getpid()].real_uid == os.getuid()
        assert by_sysctl[os.getpid()].effective_uid == os.geteuid()
        assert by_ps[os.getpid()].real_uid is by_ps[os.getpid()].effective_uid is None
        assert by_sysctl == by_ps, "a token that differs from ps's reads as a dead writer"


@darwin_only
def test_the_kernel_record_gives_an_exact_start_and_leaves_the_token_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordering a start against a file needs the microseconds ``ps`` cannot print."""
    import subprocess
    import time

    before = time.time_ns() // 1000
    child = subprocess.Popen(["/bin/sleep", "60"])
    after = time.time_ns() // 1000
    try:
        exact = procstate.process_sample(child.pid)
        assert exact is not None and exact.started_us is not None
        assert before <= exact.started_us <= after
        assert exact.birth == procstate._lstart_token(exact.started_us // 1_000_000)

        monkeypatch.setattr(procstate, "_sysctl_samples", lambda _pids: None)
        rounded = procstate.process_sample(child.pid)
        assert rounded is not None and rounded.started_us is None
        assert rounded == exact, "the exact start is not part of a process's identity"
    finally:
        child.kill()
        child.wait()


@darwin_only
def test_the_macos_probe_answers_without_spawning(monkeypatch: pytest.MonkeyPatch) -> None:
    with unreaped_child() as corpse:
        monkeypatch.setattr(procstate, "subprocess", _NoSpawn())
        assert procstate.is_zombie(corpse) is True
        assert procstate.is_zombie(os.getpid()) is False
        assert procstate.birth_token(os.getpid()) == procstate.self_birth_token()
        # A pid with no process is ABSENT, the same contract `ps` honours.
        assert procstate.process_samples([2_147_483_600]) == {}


@darwin_only
def test_a_declining_sysctl_probe_falls_back_to_ps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doubt degrades to the old cost, never to a guess about the pid."""
    monkeypatch.setattr(procstate, "_sysctl_samples", lambda _pids: None)
    asked: list[object] = []
    real_run = procstate.subprocess.run

    def _spy(argv: object, **kwargs: object) -> object:
        asked.append(argv)
        return real_run(argv, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(procstate.subprocess, "run", _spy)
    sample = procstate.process_sample(os.getpid())
    assert sample is not None and sample.zombie is False
    assert asked and asked[0][0] == "/bin/ps"  # type: ignore[index]


def test_start_epochs_reads_the_ps_lstart_token_as_utc(monkeypatch):
    """The lstart token is C-locale UTC; its epoch must not drift with TZ/locale.

    A cache sweeper compares this against a file's mtime to spot a reused pid
    (index_read_model._sweep_dead_writer_temps), so a TZ-shifted reading would
    call a live writer a stranger.
    """
    monkeypatch.setattr(procstate, "birth_scheme", lambda: procstate.BIRTH_SCHEME_PS_LSTART)
    monkeypatch.setattr(
        procstate,
        "process_samples",
        lambda pids: {
            7: procstate.ProcessSample(zombie=False, birth=procstate._lstart_token(1_795_202_040)),
            8: procstate.ProcessSample(zombie=False, birth="garbage"),
        },
    )
    assert procstate.start_epochs([7, 8]) == {7: 1_795_202_040.0, 8: None}


@pytest.mark.skipif(procstate.is_windows(), reason="Windows has no birth probe")
def test_start_epochs_of_a_fresh_process_is_now():
    import subprocess
    import sys
    import time

    before = time.time()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        started = procstate.start_epochs([child.pid])[child.pid]
        assert started is not None
        # One-second lstart resolution floors the start; allow that and nothing more.
        assert before - 1.5 <= started <= time.time() + 0.5
    finally:
        child.kill()
        child.wait()


@darwin_only
def test_native_local_lstart_is_the_text_ps_prints() -> None:
    """The bash group ledger stores ``ps``'s own LOCAL-time text and compares it byte
    for byte, so the in-process reading must equal it for any process, zombies too."""
    with unreaped_child() as corpse:
        for pid in (os.getpid(), os.getppid(), 1, corpse):
            printed = subprocess.run(
                ["ps", "-o", "lstart=", "-p", str(pid)],
                capture_output=True,
                text=True,
                env={**os.environ, "LC_ALL": "C"},
            ).stdout.strip()
            assert printed and procstate.native_local_lstart(pid) == printed
    assert procstate.native_local_lstart(2_147_483_600) == "", "gone is an answer, not doubt"


@darwin_only
def test_native_parent_and_command_matches_ps_or_declines() -> None:
    plain = ["/bin/sh", "-c", "read x; exit", "two  spaces", "", "--flag=a b"]
    escaped = ["/bin/sh", "-c", "read x; exit", "caf\u00e9"]
    for argv, answered in ((plain, True), (escaped, False)):
        child = subprocess.Popen(argv, stdin=subprocess.PIPE)
        try:
            printed = subprocess.run(
                ["ps", "-ww", "-o", "ppid=,command=", "-p", str(child.pid)],
                capture_output=True,
                text=True,
            ).stdout.strip()
            ppid, _, command = printed.partition(" ")
            native = procstate.native_parent_and_command(child.pid)
            assert native == ((int(ppid), command.strip()) if answered else None)
        finally:
            child.communicate(b"")
    # launchd belongs to root, whose arguments the kernel shows only to root.
    if os.getuid() != 0:
        assert procstate.native_parent_and_command(1) is None
