"""The heavy-job line and small-job lane (``heavy_lease``, 2026-12-22).

Memory is faked at the module's two probes and time at ``acquire``'s ``sleep``,
so nothing here depends on the host; the locks are real, because they are the
mechanism under test.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator import heavy_audit, heavy_lease
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.tools import builtin

if sys.platform == "win32":  # pragma: no cover
    pytest.skip("the lease needs flock", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[3]
SMALL = heavy_lease.SMALL_JOB_MB


class Host:
    """The memory the lane sees: free megabytes and each group's RSS."""

    def __init__(self) -> None:
        self.free: int | None = 64_000
        self.rss: dict[int, int] = {}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Host:
    fake = Host()
    monkeypatch.setattr(heavy_lease, "_free_memory_mb", lambda: fake.free)
    monkeypatch.setattr(heavy_lease, "_group_rss_mb", lambda pgid: fake.rss.get(pgid))
    return fake


def _large(directory: Path, memory_mb: int | None = 4000) -> heavy_lease.Lease:
    lease = heavy_lease.try_acquire(directory, 1, command="pnpm build", memory_mb=memory_mb)
    assert lease is not None
    return lease


def _attempt(
    directory: Path,
    *,
    small: bool = False,
    memory_mb: int | None = 4000,
    slots: int = 1,
    ticket: heavy_lease.Ticket | None = None,
) -> heavy_lease.Lease | None:
    """One admission attempt, then give up."""

    async def no_sleep(_: float) -> None:
        return None

    result = asyncio.run(
        heavy_lease.acquire(
            directory,
            slots,
            wait_seconds=0.0,
            reason="t",
            memory_mb=memory_mb,
            small_mb=SMALL if small else None,
            sleep=no_sleep,
            environ={},
            ticket=ticket,
        )
    )
    if isinstance(result, heavy_lease.Refusal):
        return None
    assert isinstance(result, heavy_lease.Lease)
    return result


# -- the line ---------------------------------------------------------------


def test_waiters_are_served_in_arrival_order(tmp_path: Path, host: Host) -> None:
    """The later waiter polls far more often and still never overtakes."""
    served: list[str] = []

    async def waiter(name: str, pause: float) -> None:
        async def sleep(_: float) -> None:
            await asyncio.sleep(pause)

        lease = await heavy_lease.acquire(
            tmp_path, 1, wait_seconds=30, reason=name, sleep=sleep, environ={}
        )
        assert isinstance(lease, heavy_lease.Lease)
        served.append(name)
        await asyncio.sleep(0.02)
        lease.release()

    async def run() -> None:
        held = _large(tmp_path)
        tasks = []
        for name, pause in (("first", 0.05), ("second", 0.002), ("third", 0.001)):
            tasks.append(asyncio.create_task(waiter(name, pause)))
            await asyncio.sleep(0.05)
        held.release()
        await asyncio.gather(*tasks)

    asyncio.run(run())
    assert served == ["first", "second", "third"]
    assert os.listdir(tmp_path / "queue") == []


def test_a_newcomer_does_not_take_a_free_slot_from_the_first_in_line(
    tmp_path: Path, host: Host
) -> None:
    first = heavy_lease.join_line(tmp_path)
    assert first is not None
    assert _attempt(tmp_path) is None  # the slot is free, but it is not its turn
    lease = _attempt(tmp_path, ticket=first)
    assert lease is not None
    lease.release()


_WAITER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from local_operator import heavy_lease
    ticket = heavy_lease.join_line(Path(sys.argv[1]))
    print("in line", flush=True)
    time.sleep(60)
""")


def test_a_killed_waiter_leaves_the_line_and_a_stopped_one_stops_blocking_it(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", _WAITER, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"in line\n"
        assert [w.pid for w in heavy_lease.waiting_line(tmp_path)] == [proc.pid]
        assert _attempt(tmp_path) is None
        # Stopped, not dead: it still holds its lock, only its heartbeat is old.
        (name,) = os.listdir(tmp_path / "queue")
        old = time.time() - heavy_lease._TICKET_STALE_SECONDS - 1
        os.utime(tmp_path / "queue" / name, (old, old))
        lease = _attempt(tmp_path)
        assert lease is not None
        lease.release()
        assert (tmp_path / "queue" / name).exists()  # its place is kept
        os.utime(tmp_path / "queue" / name)
        assert _attempt(tmp_path) is None  # and counts again once it moves
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        lease = _attempt(tmp_path)
        assert lease is not None
        lease.release()
        assert not (tmp_path / "queue" / name).exists()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        if proc.stdout is not None:
            proc.stdout.close()


def test_a_cancelled_waiter_leaves_the_line(tmp_path: Path, host: Host) -> None:
    async def run() -> None:
        held = _large(tmp_path)
        task = asyncio.create_task(
            heavy_lease.acquire(tmp_path, 1, wait_seconds=30, reason="t", environ={})
        )
        while not heavy_lease.waiting_line(tmp_path):
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        held.release()

    asyncio.run(run())
    assert heavy_lease.waiting_line(tmp_path) == []
    lease = _attempt(tmp_path)
    assert lease is not None
    lease.release()


def test_the_foreground_bound_keeps_the_place_and_the_waited_time(
    tmp_path: Path, host: Host
) -> None:
    async def run() -> tuple[Any, Any]:
        held = _large(tmp_path)
        queued = await heavy_lease.acquire(
            tmp_path, 1, wait_seconds=30, reason="t", foreground_seconds=0.05, environ={}
        )
        assert isinstance(queued, heavy_lease.Queued) and queued.place == (1, 1)
        later = heavy_lease.join_line(tmp_path)
        held.release()
        lease = await heavy_lease.acquire(
            tmp_path, 1, wait_seconds=30, reason="t", ticket=queued.ticket, environ={}
        )
        assert later is not None
        later.close()
        return queued, lease

    _, lease = asyncio.run(run())
    assert isinstance(lease, heavy_lease.Lease)
    lease.release()
    take = [
        row
        for row in map(json.loads, (tmp_path / "heavy-lease.jsonl").read_text().splitlines())
        if row["event"] == "take"
    ][-1]
    assert take["waited_s"] >= 0.05


# -- the small-job lane -------------------------------------------------------


def test_small_jobs_run_beside_a_large_one_while_memory_lasts(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path, 4000)
    host.free = 4000 + 2 * SMALL
    first, second = _attempt(tmp_path, small=True), _attempt(tmp_path, small=True)
    assert first is not None and second is not None
    assert first.lane and first.memory_mb == SMALL and first.slot >= heavy_lease._MAX_SLOTS
    # Both caps are promised although neither has used a byte yet.
    assert _attempt(tmp_path, small=True) is None
    for lease in (first, second, large):
        lease.release()


def test_the_lane_is_bounded_even_with_memory_to_spare(tmp_path: Path, host: Host) -> None:
    held = [_large(tmp_path)]
    for _ in range(heavy_lease._LANE_SLOTS):
        lease = _attempt(tmp_path, small=True)
        assert lease is not None
        held.append(lease)
    assert _attempt(tmp_path, small=True) is None
    for lease in held:
        lease.release()


def test_only_the_growth_a_holder_has_left_is_charged(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path, 4000)
    large.note_pgid(os.getpgid(0))
    host.free = 2000
    assert _attempt(tmp_path, small=True) is None  # rss unknown: the whole cap is charged
    host.rss[os.getpgid(0)] = 3500  # already gone from `free`; 500 MB left to grow
    lease = _attempt(tmp_path, small=True)
    assert lease is not None
    lease.release()
    large.release()


@pytest.mark.parametrize("free", [None, 0, SMALL - 1, 4000])
def test_an_exhausted_or_unmeasurable_host_admits_nothing_beside_a_large_job(
    tmp_path: Path, host: Host, free: int | None
) -> None:
    large = _large(tmp_path, 4000)
    host.free = free
    assert _attempt(tmp_path, small=True) is None
    assert _attempt(tmp_path) is None
    large.release()
    # Alone, one job may always run: that was so before the lane.
    lease = _attempt(tmp_path)
    assert lease is not None and not lease.lane
    lease.release()


def test_no_amount_of_memory_admits_a_second_large_job(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path)
    host.free = 1_000_000
    assert _attempt(tmp_path) is None
    large.release()


def test_a_large_job_starts_beside_the_lane_only_if_it_fits(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path)
    small = _attempt(tmp_path, small=True)
    assert small is not None and small.lane
    large.release()
    host.free = 4000 + SMALL - 1
    assert _attempt(tmp_path, memory_mb=4000) is None
    assert _attempt(tmp_path, memory_mb=None) is None  # unknown size never fits beside one
    host.free = 4000 + SMALL
    lease = _attempt(tmp_path, memory_mb=4000)
    assert lease is not None
    lease.release()
    small.release()


def test_the_lane_is_not_refilled_while_a_large_job_waits_for_it_to_empty(
    tmp_path: Path, host: Host
) -> None:
    large = _large(tmp_path)
    small = _attempt(tmp_path, small=True)
    assert small is not None
    large.release()
    host.free = 3 * SMALL  # room for more small jobs, not for a 4000 MB one
    waiting = heavy_lease.join_line(tmp_path)
    assert waiting is not None
    assert _attempt(tmp_path, small=True) is None
    small.release()
    lease = _attempt(tmp_path, ticket=waiting)
    assert lease is not None and not lease.lane
    lease.release()


def test_a_holder_of_unknown_size_closes_the_lane(tmp_path: Path, host: Host) -> None:
    unsized = _large(tmp_path, None)
    assert _attempt(tmp_path, small=True) is None
    unsized.release()
    # A lock whose record is missing is a holder too.
    large = _large(tmp_path)
    (tmp_path / "slot-0.json").unlink()
    assert _attempt(tmp_path, small=True) is None
    large.release()


def test_a_stopped_admission_holder_delays_the_head_but_never_the_host(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    fd = os.open(tmp_path / "admit.lock", os.O_RDONLY | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert _attempt(tmp_path) is None
        monkeypatch.setattr(heavy_lease, "_ADMISSION_STUCK_SECONDS", 0.05)
        lease = asyncio.run(
            heavy_lease.acquire(tmp_path, 1, wait_seconds=20, reason="t", environ={})
        )
        assert isinstance(lease, heavy_lease.Lease) and not lease.lane
        lease.release()
    finally:
        os.close(fd)


# -- mixed versions -----------------------------------------------------------


def _old_try_acquire(directory: Path, slots: int = 1) -> int | None:
    """What a pre-lane lop does: a non-blocking flock on slot-0..slots-1."""
    import fcntl

    for slot in range(slots):
        fd = os.open(directory / f"slot-{slot}.lock", os.O_RDONLY | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            os.close(fd)
    return None


def test_old_and_new_large_jobs_still_exclude_each_other(tmp_path: Path, host: Host) -> None:
    old = _old_try_acquire(tmp_path)
    assert old is not None
    (tmp_path / "slot-0.json").write_text(
        json.dumps({"slot": 0, "pid": os.getpid(), "command": "make test", "started_at": 1.0})
    )
    assert _attempt(tmp_path) is None
    assert _attempt(tmp_path, small=True) is None  # an old record states no size
    os.close(old)
    new = _attempt(tmp_path)
    assert new is not None
    assert _old_try_acquire(tmp_path) is None
    new.release()


def test_lane_jobs_neither_block_nor_mislead_an_old_version(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path)
    small = _attempt(tmp_path, small=True)
    assert small is not None
    large.release()
    assert small.slot >= 4  # the largest index an old version tries is 3
    old = _old_try_acquire(tmp_path, slots=4)
    assert old is not None
    os.close(old)
    # It lists every slot-N.json, so its status names the small job as well.
    assert [h.slot for h in heavy_lease.read_holders(tmp_path)] == [small.slot]
    small.release()


# -- crashes ------------------------------------------------------------------

_LANE_HOLDER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from local_operator import heavy_lease
    lease = heavy_lease.try_acquire(Path(sys.argv[1]), 1, memory_mb=1024, lane=True)
    print(lease.slot, flush=True)
    time.sleep(60)
""")


def test_a_killed_lane_holder_frees_its_slot_and_its_memory(tmp_path: Path, host: Host) -> None:
    large = _large(tmp_path, 4000)
    host.free = 4000 + SMALL
    proc = subprocess.Popen(
        [sys.executable, "-c", _LANE_HOLDER, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        slot = int(proc.stdout.readline())
        assert _attempt(tmp_path, small=True) is None
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        lease = _attempt(tmp_path, small=True)
        assert lease is not None and lease.slot == slot
        lease.release()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        if proc.stdout is not None:
            proc.stdout.close()
    large.release()
    rows = [json.loads(x) for x in (tmp_path / "heavy-lease.jsonl").read_text().splitlines()]
    assert [r["slot"] for r in rows if r["event"] == "stale-reclaim"] == [slot]


# -- nesting --------------------------------------------------------------------


def test_a_heavy_job_nested_in_a_lane_job_is_refused_at_once(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = _large(tmp_path)
    small = _attempt(tmp_path, small=True)
    assert small is not None
    # Seen from a descendant: the record names another (live) pid.
    path = tmp_path / f"slot-{small.slot}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "pid": os.getppid()}))
    result = asyncio.run(
        heavy_lease.acquire(
            tmp_path,
            1,
            wait_seconds=30,
            reason="make test",
            environ={heavy_lease.HEAVY_LEASE_INHERITED_ENV: str(small.marker())},
        )
    )
    assert isinstance(result, heavy_lease.Refusal)
    assert result.message.startswith("HEAVY JOB NOT STARTED")
    assert heavy_lease._slot_locked(tmp_path, small.slot)  # the ancestor keeps its slot
    small.release()
    large.release()


# -- classification -------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "narrow"),
    [
        ("go test ./internal/a -run '^TestX$' -count=1", True),
        ("cd svc && go test -run TestX 2>&1 | tail -20", True),
        ("go test -p 1 ./a ./b -v", True),
        ("go test -p=2 -timeout 5m ./a", True),
        ("go test ./a", False),  # the whole package at full parallelism
        ("go test ./a ./b -run TestX", False),
        ("go test -p 8 ./a -run TestX", False),
        ("go test ./... -run TestX", False),
        ("go test -p 1 ./internal/...", False),
        ("go test $PKG -run TestX", False),
        ("go test -race ./a -run TestX", False),
        ("go test -coverpkg=./... ./a -run TestX", False),
        ("GOFLAGS=-race go test ./a -run TestX", False),
        ("go test ./a -run TestX && go build ./...", False),
        ("go build ./... && go test ./a -run TestX", False),
        ("cargo test -p core one_test", False),
    ],
)
def test_only_provably_narrow_runs_are_narrow(command: str, narrow: bool) -> None:
    heavy = heavy_lease.is_heavy(command)
    assert heavy is not None and heavy.narrow is narrow
    assert (heavy.small_mb(None, 4000) == SMALL) is narrow


def test_what_counts_as_small() -> None:
    build = heavy_lease.is_heavy("pnpm build")
    narrow = heavy_lease.is_heavy("go test ./a -run TestX")
    nested = heavy_lease.is_heavy("lop services heavy run -- pnpm build", memory_mb=1024)
    assert build is not None and narrow is not None and nested is not None
    assert build.small_mb(800, 800) == 800
    assert build.small_mb(SMALL, SMALL) == SMALL
    assert build.small_mb(SMALL + 1, SMALL + 1) is None
    # An exhausted host's tiny AUTO ceiling must not turn a build into a small job.
    assert build.small_mb(None, 300) is None
    # No enforced cap (the operator's guard is off): nothing is small.
    assert build.small_mb(800, None) is None and narrow.small_mb(None, None) is None
    assert narrow.small_mb(3000, 3000) is None  # the caller said it needs more
    assert nested.small_mb(1024, 1024) is None  # its payload escapes this call's cap


# -- status ---------------------------------------------------------------------


def test_status_and_queue_lines_show_age_position_and_small_jobs(
    tmp_path: Path, host: Host
) -> None:
    large = _large(tmp_path)
    path = tmp_path / "slot-0.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "started_at": time.time() - 2500}))
    small = _attempt(tmp_path, small=True)
    ticket = heavy_lease.join_line(tmp_path)
    assert small is not None and ticket is not None
    row = heavy_lease.status_line(tmp_path, 1)
    assert row.startswith("heavy jobs: 1/1 slots held + 1 small: ")
    assert (
        "(41m, long)" in row and "(0m, small)" in row and row.endswith("; 1 waiting (longest 0m)")
    )
    line = heavy_lease.queued_line(heavy_lease.read_holders(tmp_path, 1), 5, (2, 7))
    assert line.endswith("(pnpm build) for 41m (long), waited 5s, 2 of 7 in line")
    for thing in (ticket.close, small.release, large.release):
        thing()
    assert heavy_lease.long_hold_line(1700, 3) is not None
    assert heavy_lease.long_hold_line(1700, 0) is None and heavy_lease.long_hold_line(60, 3) is None


# -- the bash tool ---------------------------------------------------------------


@pytest.fixture
def lease_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: Host) -> Path:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    monkeypatch.setattr(builtin, "HEAVY_QUEUE_FOREGROUND_SECONDS", 0.2)
    directory = heavy_lease.lease_dir()
    directory.mkdir(parents=True)
    return directory


def _text(result: ToolResult) -> str:
    return "\n".join(getattr(part, "text", "") for part in result.content)


async def _until(check: Callable[[], object], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("background", [False, True])
def test_a_queued_call_returns_a_job_that_starts_by_itself(
    lease_env: Path, tmp_path: Path, background: bool
) -> None:
    async def run() -> None:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        began = time.monotonic()
        result = await builtin.execute_bash(
            "t",
            {"command": "echo ran; exit 3", "memory_mb": 2048, "background": background},
            None,
            None,
            context,
        )
        assert time.monotonic() - began < 30
        text = _text(result)
        assert not result.is_error and "QUEUED, not started yet" in text and "1 of 1" in text
        (waiting,) = heavy_lease.waiting_line(lease_env)
        assert f"heavy first {waiting.id} " in text and "It gives up in 59m" in text
        assert result.details is not None and result.details["heavy_job_queued"] is True
        job = jobs.get(result.details["job_id"])
        assert job is not None and job.status == "running" and not job.output_tail
        held.release()
        await _until(lambda: job.status != "running")
        assert job.status == "completed" and job.result_text is not None
        assert "exit code: 3" in job.result_text and "ran" in job.result_text
        assert "ran" in job.output_tail  # peekable from the first byte
        await _until(lambda: not heavy_lease.read_holders(lease_env))
        await jobs.dispose()

    asyncio.run(run())
    assert os.listdir(lease_env / "queue") == []


@pytest.mark.parametrize("command, offered", [("pnpm build", True), ("nohup pnpm build", False)])
def test_a_small_cap_is_suggested_only_where_the_lane_would_take_it(
    lease_env: Path, tmp_path: Path, command: str, offered: bool
) -> None:
    """Following the hint costs the place in line, so it must be able to help."""

    async def run() -> str:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        result = await builtin.execute_bash(
            "t", {"command": command, "background": True}, None, None, context
        )
        await jobs.dispose()  # still queued, so nothing is ever built
        held.release()
        return _text(result)

    text = asyncio.run(run())
    assert "QUEUED, not started yet" in text
    assert ("pass memory_mb=" in text) is offered


@pytest.mark.parametrize(
    "command, memory_mb, addopts, offered",
    [
        ("pytest -n 4 tests/test_a.py", None, "", True),
        ("cd . && python -m pytest tests/test_a.py::test_x -q", None, "-n auto", True),
        # Each of these would still queue with `-n 0`, for the reason named.
        ("pytest -n 4 tests", None, "", False),  # collects a directory
        ("pytest -n 4", None, "", False),  # the whole suite
        ("pytest -n 4 tests/test_a.py && pnpm build", None, "", False),  # the build
        ("pytest -n 4 tests/test_a.py", 2048, "", False),  # the declared memory
        ("pnpm build", None, "", False),  # no pytest at all
        # `pnpm py -n 0` still queues: the script's name takes the slot.
        ("pnpm py", None, "", False),
    ],
)
def test_serial_pytest_is_suggested_once_and_only_when_it_needs_no_slot(
    lease_env: Path,
    tmp_path: Path,
    command: str,
    memory_mb: int | None,
    addopts: str,
    offered: bool,
) -> None:
    (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = {addopts}\n")
    (tmp_path / "package.json").write_text('{"scripts": {"py": "pytest -n 4 tests/test_a.py"}}')

    async def run() -> tuple[str, str]:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        args = {"command": command, "background": True, "memory_mb": memory_mb}
        result = await builtin.execute_bash("t", args, None, None, context)
        assert result.details is not None
        job = jobs.get(result.details["job_id"])
        assert job is not None
        await asyncio.sleep(1.5)  # past the first once-a-second poll line
        tail = job.output_tail
        await jobs.dispose()  # still queued, so nothing ever runs
        held.release()
        return _text(result), tail

    text, tail = asyncio.run(run())
    assert "QUEUED, not started yet" in text
    assert text.count("With `-n 0`") == text.count("unless it needs the workers") == int(offered)
    assert "-n 0" not in tail
    if offered:
        assert "pass memory_mb=" not in text  # one suggestion, the better one
        assert heavy_lease.is_heavy(f"{command} -n 0", cwd=str(tmp_path)) is None


def test_serial_pytest_is_not_suggested_for_an_explicit_heavy_run() -> None:
    """``heavy run`` takes a slot for whatever it wraps, so ``-n 0`` cannot help."""
    command = "lop services heavy run -- pytest -n 4 tests/test_a.py"
    assert not heavy_lease.serial_pytest_skips_queue(command, None, None)
    # The question must not leak into the next, ordinary classification.
    assert heavy_lease.serial_pytest_skips_queue("pytest -n 4 a.py", None, None)
    assert heavy_lease.is_heavy("pytest -n 4 a.py") is not None


def test_cancelling_a_queued_job_leaves_the_line_and_runs_nothing(
    lease_env: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "ran"

    async def run() -> None:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        result = await builtin.execute_bash(
            "t", {"command": f"touch {marker}", "memory_mb": 2048}, None, None, context
        )
        assert result.details is not None
        await jobs.cancel(result.details["job_id"])
        await _until(lambda: not heavy_lease.waiting_line(lease_env))
        held.release()
        await asyncio.sleep(0.5)
        assert not heavy_lease.read_holders(lease_env)
        await jobs.dispose()

    asyncio.run(run())
    assert not marker.exists()


def test_a_queued_job_that_never_gets_a_slot_says_nothing_ran(
    lease_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, "1")

    async def run() -> str:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        result = await builtin.execute_bash(
            "t", {"command": "echo ran", "memory_mb": 2048}, None, None, context
        )
        assert result.details is not None
        job = jobs.get(result.details["job_id"])
        assert job is not None
        await _until(lambda: job.status != "running")
        held.release()
        await jobs.dispose()
        return job.result_text or ""

    assert asyncio.run(run()).startswith("HEAVY JOB QUEUE FULL")


def test_without_a_job_manager_the_call_waits_in_place(lease_env: Path, tmp_path: Path) -> None:
    async def run() -> ToolResult:
        held = _large(lease_env)
        call = asyncio.ensure_future(
            builtin.execute_bash("t", {"command": "echo ran", "memory_mb": 2048}, None, None, None)
        )
        await asyncio.sleep(0.6)
        assert not call.done()
        held.release()
        return await call

    assert "ran" in _text(asyncio.run(run()))


def test_a_small_call_runs_beside_a_large_one_under_the_lane_cap(
    lease_env: Path, tmp_path: Path, host: Host
) -> None:
    show = 'echo "cap=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB lease=$LOCAL_OPERATOR_HEAVY_LEASE"'

    async def run() -> tuple[str, str]:
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=AsyncJobManager())
        held = _large(lease_env)
        declared = await builtin.execute_bash(
            "t", {"command": show, "memory_mb": 1024}, None, None, context
        )
        # A narrow run declares nothing: the lane imposes its cap and says so.
        narrow = await builtin.execute_bash(
            "t",
            {"command": f"go() {{ {show}; }}; go test ./a -run TestX"},
            None,
            None,
            context,
        )
        held.release()
        return _text(declared), _text(narrow)

    declared, narrow = asyncio.run(run())
    assert "cap=1024 lease=4:" in declared and "small job" not in declared
    assert "cap=1024 lease=" in narrow and "ran as a small job under a 1024 MB" in narrow


@pytest.mark.parametrize("small", [True, False])
def test_the_lane_cap_follows_a_child_that_left_the_group(
    lease_env: Path, tmp_path: Path, host: Host, small: bool
) -> None:
    """A detached child (how Playwright starts its browser) held 420 MB under a
    200 MB cap beside a large job, and the call ended "exit 0"."""
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "detached.py"
    script.write_text(
        "import subprocess, sys\n"
        "child = 'import os,sys,time; open(sys.argv[1],\"w\").write(str(os.getpid()));'\\\n"
        "        'b = bytearray(os.urandom(1 << 20)) * 300; time.sleep(8)'\n"
        "sys.exit(subprocess.run([sys.executable, '-c', child, sys.argv[1]],\n"
        "                        start_new_session=True).returncode)\n"
    )
    command = f"{sys.executable} {script} {pid_file}"
    if small:
        # Heavy by what it runs, small by what it declares.
        command = f"go() {{ {command}; }}; go test ./a -run TestX"

    async def run() -> ToolResult:
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=AsyncJobManager())
        held = _large(lease_env) if small else None
        args = {"command": command, "memory_mb": 150 if small else 2048, "timeout": 60}
        result = await builtin.execute_bash("t", args, None, None, context)
        if held is not None:
            held.release()
        return result

    text = _text(asyncio.run(run()))
    pid = int(pid_file.read_text())
    if small:
        assert "MEMORY LIMIT EXCEEDED" in text
        asyncio.run(_until(lambda: not heavy_lease._pid_alive(pid), 10))
    else:
        assert "exit code: 0" in text


@pytest.mark.parametrize(
    "command",
    [
        "setsid go test ./a -run TestX",
        "nohup go test ./a -run TestX",
        "npx playwright test a.spec.ts",
        "go test ./a -run TestX; chrome --headless",
    ],
)
def test_a_line_that_detaches_or_starts_a_browser_is_never_small(command: str) -> None:
    heavy = heavy_lease.is_heavy(command, 1024)
    assert heavy is not None and heavy.small_mb(1024, 1024) is None


def test_an_automatic_cap_is_measured_when_the_slot_comes(
    lease_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sized while the job ahead held its memory, it stayed that small."""
    ceiling = [1976]
    sized: list[float | None] = []
    real = builtin._configured_memory_budget

    def budget(override: float | None) -> Any:
        sized.append(override)
        return real(override if override is not None else ceiling[0])

    monkeypatch.setattr(builtin, "_configured_memory_budget", budget)

    async def run() -> tuple[str, int | None]:
        jobs = AsyncJobManager()
        context = ToolContext(cwd=str(tmp_path), session_id="s1", jobs=jobs)
        held = _large(lease_env)
        show = 'go() { echo "cap=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB"; sleep 1; }; go build ./...'
        result = await builtin.execute_bash("t", {"command": show}, None, None, context)
        assert result.details is not None
        job = jobs.get(result.details["job_id"])
        assert job is not None
        await _until(lambda: len(sized) >= 2)  # the job's own pass, now waiting too
        ceiling[0] = 2100
        held.release()
        await _until(lambda: heavy_lease.read_holders(lease_env))
        recorded = heavy_lease.read_holders(lease_env)[0].memory_mb
        await _until(lambda: job.status != "running")
        await jobs.dispose()
        return job.result_text or "", recorded

    text, recorded = asyncio.run(run())
    assert "cap=2100" in text and recorded == 2100


def test_a_slot_freed_mid_attempt_is_not_taken_with_a_stale_cap(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = _large(tmp_path)
    real, freed = heavy_lease._slot_locked, []

    def locked(directory: Path, slot: int) -> bool:
        answer = real(directory, slot)
        if slot == 0 and answer:
            held.release()  # right after it was read as taken
            freed.append(slot)
        return answer

    monkeypatch.setattr(heavy_lease, "_slot_locked", locked)

    async def run() -> heavy_lease.Lease:
        lease = await heavy_lease.acquire(
            tmp_path, 1, wait_seconds=20, reason="r", memory_mb=1976, measure_mb=lambda: 9216
        )
        assert isinstance(lease, heavy_lease.Lease)
        return lease

    lease = asyncio.run(run())
    assert freed and heavy_lease.read_holders(tmp_path)[0].memory_mb == 9216
    lease.release()


# -- put first --------------------------------------------------------------


def _wait(directory: Path, label: str = "job", *, small: bool = False) -> heavy_lease.Ticket:
    ticket = heavy_lease.join_line(
        directory, small=small, label=label, session="", until=time.time() + 600
    )
    assert ticket is not None
    return ticket


def _put_first(directory: Path, ticket: heavy_lease.Ticket, reason: str = "prod fix") -> str:
    return heavy_lease.put_first(directory, ticket.id, reason, by="terminal").outcome


def _labels(directory: Path) -> list[str]:
    return [waiting.label for waiting in heavy_lease.waiting_line(directory)]


def _run_next(directory: Path, tickets: dict[str, heavy_lease.Ticket]) -> str:
    """Let everyone try once, last arrival first; the one admitted runs and ends."""
    for label in reversed(list(tickets)):
        ticket = tickets[label]
        tried = heavy_lease._try_admit(
            directory,
            1,
            ticket,
            lambda lane, cap: heavy_lease.try_acquire(
                directory, 1, lane=lane, memory_mb=cap, first=ticket.reason()
            ),
            memory_mb=4000,
            small_mb=None,
        )
        if tried.lease is not None:
            tried.lease.release()
            ticket.close()
            del tickets[label]
            return label
    raise AssertionError("nobody was admitted")


def test_a_job_put_first_goes_ahead_of_the_line_but_not_of_a_running_job(
    tmp_path: Path, host: Host
) -> None:
    running = _large(tmp_path)
    tickets = {name: _wait(tmp_path, name) for name in ("a", "b", "c")}
    assert _put_first(tmp_path, tickets["c"]) == "moved"
    assert _put_first(tmp_path, tickets["b"]) == "moved"
    assert running.held
    # Moved second but arrived earlier: those put first keep arrival order.
    assert _labels(tmp_path) == ["b", "c", "a"]
    with pytest.raises(AssertionError, match="nobody"):
        _run_next(tmp_path, tickets)
    running.release()
    assert [_run_next(tmp_path, tickets) for _ in range(3)] == ["b", "c", "a"]
    assert [name for name in os.listdir(tmp_path / "queue") if name.startswith("wait-")] == []
    rows = [e for e in heavy_audit.tail(tmp_path, 50) if e["event"] in ("first", "take")]
    assert [(e["event"], e.get("reason"), e.get("by")) for e in rows if e["event"] == "first"] == [
        ("first", "prod fix", "terminal")
    ] * 2
    assert [e.get("first") for e in rows if e["event"] == "take"] == [
        None,
        "prod fix",
        "prod fix",
        None,
    ]


def test_only_a_few_jobs_can_wait_as_first(tmp_path: Path, host: Host) -> None:
    tickets = [_wait(tmp_path, str(n)) for n in range(heavy_lease.FIRST_MAX + 2)]
    for ticket in tickets[1 : heavy_lease.FIRST_MAX + 1]:
        assert _put_first(tmp_path, ticket) == "moved"
    assert _put_first(tmp_path, tickets[1]) == "already"
    assert _put_first(tmp_path, tickets[-1]) == "full"
    assert _labels(tmp_path) == ["1", "2", "0", "3"]
    tickets[1].close()
    assert _put_first(tmp_path, tickets[-1]) == "moved"


def test_a_stream_of_first_jobs_does_not_keep_an_ordinary_job_out(
    tmp_path: Path, host: Host
) -> None:
    tickets = {"ordinary-1": _wait(tmp_path, "ordinary-1")}
    tickets["ordinary-2"] = _wait(tmp_path, "ordinary-2")
    order = []
    for n in range(6):
        name = f"urgent-{n}"
        tickets[name] = _wait(tmp_path, name)
        assert _put_first(tmp_path, tickets[name]) == "moved"
        order.append(_run_next(tmp_path, tickets))
    assert order == [
        "urgent-0",
        "urgent-1",
        "ordinary-1",
        "urgent-2",
        "urgent-3",
        "ordinary-2",
    ]


def test_yesterdays_first_jobs_do_not_delay_todays(tmp_path: Path, host: Host) -> None:
    """The turn is owed to a job that was passed, not to whoever waits later."""
    for n in range(heavy_lease.FIRST_MAX):
        tickets = {"urgent": _wait(tmp_path, "urgent")}
        assert _put_first(tmp_path, tickets["urgent"]) == "moved"
        assert _run_next(tmp_path, tickets) == "urgent"
    tickets = {name: _wait(tmp_path, name) for name in ("ordinary", "urgent")}
    assert _put_first(tmp_path, tickets["urgent"]) == "moved"
    assert _run_next(tmp_path, tickets) == "urgent"


def test_a_ticket_of_the_previous_build_is_not_moved(tmp_path: Path, host: Host) -> None:
    """It is empty, and its owner would wait behind its own renamed file."""
    old = heavy_lease.join_line(tmp_path)
    assert old is not None
    old.path.write_text("")
    assert _put_first(tmp_path, old) == "old"
    assert old.path.exists()


def test_a_pid_with_several_waiting_jobs_needs_the_id(tmp_path: Path, host: Host) -> None:
    tickets = [_wait(tmp_path, "a"), _wait(tmp_path, "b")]
    moved = heavy_lease.put_first(tmp_path, str(os.getpid()), "prod fix")
    assert (moved.outcome, len(moved.waiting)) == ("several", 2)
    assert heavy_lease.put_first(tmp_path, "0", "prod fix").outcome == "none"
    with pytest.raises(ValueError):
        heavy_lease.put_first(tmp_path, tickets[1].id, " \n")
    assert _labels(tmp_path) == ["a", "b"]


def test_a_moved_ticket_stays_alive_and_leaves_nothing_behind(tmp_path: Path, host: Host) -> None:
    ticket = _wait(tmp_path)
    before = ticket.path
    assert _put_first(tmp_path, ticket) == "moved"
    assert not before.exists()
    (moved,) = (tmp_path / "queue").glob("wait-*")
    os.utime(moved, (1, 1))
    ticket._touched = 0.0
    ticket.touch()
    assert [w.first for w in heavy_lease.waiting_line(tmp_path)] == [True]
    ticket.close()
    assert list((tmp_path / "queue").glob("wait-*")) == []


def test_a_waiter_says_when_it_gives_up() -> None:
    assert heavy_lease.queued_line([], 780, (2, 5), 3600).endswith(
        "waited 780s, 2 of 5 in line, gives up in 47m"
    )
    assert heavy_lease.queued_line([], 3570, None, 3600).endswith("gives up in 30s")


def test_a_secret_in_a_reason_is_stored_and_shown_nowhere(tmp_path: Path, host: Host) -> None:
    """The audit log outlives the session, and every session can read status."""
    secret = "ghp_" + "A1b2C3d4E5" * 3 + "F6g7H8"  # the shape only
    tickets = {"job": _wait(tmp_path, "job")}
    # Long enough that cutting before scrubbing would leave part of it.
    reason = "rollback " + "x" * 170 + f" {secret} now"
    assert _put_first(tmp_path, tickets["job"], reason) == "moved"
    shown = heavy_lease.status_line(tmp_path, 1) + heavy_lease.waiting_line(tmp_path)[0].reason
    lease = heavy_lease.try_acquire(tmp_path, 1, first=tickets["job"].reason())
    assert lease is not None
    shown += heavy_lease.status_line(tmp_path, 1)
    assert shown.count("rollback") == 4
    stored = [path.read_text() for path in tmp_path.rglob("*") if path.is_file()]
    assert sum("rollback" in text for text in stored) == 3  # ticket, slot record, audit log
    assert not [text for text in [shown, *stored] if secret[:12] in text]
    lease.release()
    tickets["job"].close()


def test_a_move_during_a_look_does_not_hide_the_job(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename lands after the names were listed; the job behind must not start."""
    tickets = {name: _wait(tmp_path, name) for name in ("moved", "behind")}
    real, pending = os.listdir, [True]

    def listdir(path: Any) -> list[str]:
        names = real(path)
        if pending and Path(path).name == "queue":
            pending.clear()
            assert _put_first(tmp_path, tickets["moved"]) == "moved"
        return names

    monkeypatch.setattr(os, "listdir", listdir)
    assert _run_next(tmp_path, tickets) == "moved"


def test_first_still_means_first_in_2040(
    tmp_path: Path, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    later = 14 * 365 * 24 * 3600
    now, now_ns = time.time, time.time_ns
    monkeypatch.setattr(time, "time", lambda: now() + later)
    monkeypatch.setattr(time, "time_ns", lambda: now_ns() + later * 10**9)
    # File times still come from the real clock, so no ticket may count as stale.
    monkeypatch.setattr(heavy_lease, "_TICKET_STALE_SECONDS", 2 * later)
    tickets = {name: _wait(tmp_path, name) for name in ("a", "b")}
    assert _put_first(tmp_path, tickets["b"]) == "moved"
    assert [(w.label, w.first) for w in heavy_lease.waiting_line(tmp_path)] == [
        ("b", True),
        ("a", False),
    ]
    assert heavy_lease.waiting_line(tmp_path)[0].arrived_at == pytest.approx(time.time(), abs=60)


def test_an_owners_note_waits_for_a_move_in_progress(tmp_path: Path, host: Host) -> None:
    """Both write the ticket; at once they left invalid JSON."""
    ticket = _wait(tmp_path, "job")
    with heavy_lease._first_lock(tmp_path) as alone:
        assert alone
        writer = threading.Thread(target=ticket.note, kwargs={"until": 5.0})
        writer.start()
        writer.join(0.3)
        assert writer.is_alive()
        assert heavy_lease.waiting_line(tmp_path)[0].until != 5.0
    writer.join(10)
    (waiting,) = heavy_lease.waiting_line(tmp_path)
    assert (waiting.label, waiting.until) == ("job", 5.0)
