"""The owner's job table: isolation, limits, and ending a whole process group."""

from __future__ import annotations

import base64
import contextlib
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network.credentials.forge import jobs as jobs_mod
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.jobs import ForgeJob, ForgeJobs
from tests.unit.network.forge_git_rig import DEVICE, WORKER, Rig

OTHER_WORKER = replace(WORKER, name="globex", owner="globex")
ENV = {"PATH": os.environ["PATH"]}


@pytest.fixture()
def jobs(tmp_path: Path) -> Iterator[ForgeJobs]:
    table = ForgeJobs(SimpleNamespace(root=tmp_path))
    yield table
    table.close()


def _start(
    jobs: ForgeJobs,
    fn: Callable[[ForgeJob], dict[str, Any]],
    worker: Any = WORKER,
    request_id: str = "",
) -> str:
    return jobs.start(worker, DEVICE, "verb", fn, request_id)["job"]


def _finish(jobs: ForgeJobs, job: str) -> dict[str, Any]:
    Rig.until(lambda: jobs.poll(job, DEVICE)["state"] in ("done", "failed"))
    return jobs.poll(job, DEVICE)


def _group_gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def _hang(job: ForgeJob) -> dict[str, Any]:
    # The leader ignores TERM and has a child of its own: neither may survive.
    job.run(["sh", "-c", "trap '' TERM; sleep 300 & wait; sleep 300"], env=ENV)
    return {}


def _running_group(jobs: ForgeJobs, job: str) -> int:
    held = jobs._jobs[job]
    Rig.until(lambda: held._proc is not None)
    assert held._proc is not None
    time.sleep(0.1)  # let the shell install its trap and start its child
    return held._proc.pid


def test_a_kill_ends_the_whole_group_within_two_seconds(jobs: ForgeJobs) -> None:
    job = _start(jobs, _hang)
    pgid = _running_group(jobs, job)
    began = time.monotonic()
    assert jobs.kill(worker_name="acme", device_id=DEVICE, cause="access_off") == 1
    assert time.monotonic() - began < 2.0
    Rig.until(lambda: _group_gone(pgid), timeout=max(0.01, 2.0 - (time.monotonic() - began)))
    view = jobs.poll(job, DEVICE)
    assert (view["state"], view["error"]["code"]) == ("failed", "access_off")


def test_kill_matches_only_the_named_worker_and_device(jobs: ForgeJobs) -> None:
    job = _start(jobs, _hang)
    pgid = _running_group(jobs, job)
    assert jobs.kill(worker_name="globex") == 0
    assert jobs.kill(device_id="e" * 64) == 0
    assert not _group_gone(pgid)
    assert jobs.kill(cause="panic") == 1


def test_a_process_left_behind_by_a_finished_command_is_ended_too(jobs: ForgeJobs) -> None:
    pids: list[int] = []

    def leave(job: ForgeJob) -> dict[str, Any]:
        done = job.run(["sh", "-c", "sleep 300 >/dev/null 2>&1 & echo $!"], env=ENV)
        pids.append(int(done.stdout))
        return {}

    assert _finish(jobs, _start(jobs, leave))["state"] == "done"

    def gone() -> bool:
        try:
            os.kill(pids[0], 0)
        except ProcessLookupError:
            return True
        return False

    Rig.until(gone, timeout=2.0)


def test_one_workers_hung_jobs_do_not_delay_another(jobs: ForgeJobs) -> None:
    hung = [_start(jobs, _hang) for _ in range(jobs_mod.THREADS_PER_WORKER + 2)]
    _running_group(jobs, hung[0])
    began = time.monotonic()
    assert _finish(jobs, _start(jobs, lambda job: {"ok": 1}, OTHER_WORKER))["result"] == {"ok": 1}
    assert time.monotonic() - began < 1.0
    assert jobs.poll(hung[-1], DEVICE)["state"] == "queued"
    assert jobs.kill(worker_name="acme") == len(hung)  # queued ones never start


def test_the_queue_is_bounded(jobs: ForgeJobs) -> None:
    release = threading.Event()

    def hold(job: ForgeJob) -> dict[str, Any]:
        release.wait(10)
        return {}

    running = [_start(jobs, hold) for _ in range(jobs_mod.THREADS_PER_WORKER)]
    Rig.until(lambda: all(jobs.poll(job, DEVICE)["state"] == "running" for job in running))
    for number in range(jobs_mod.MAX_QUEUED):
        jobs.start(WORKER, f"{number:064x}", "verb", hold, "")
    with pytest.raises(ForgeRefusal) as refused:
        _start(jobs, hold)
    assert refused.value.code == "forge_error"
    release.set()


def test_one_device_cannot_fill_the_queues(jobs: ForgeJobs) -> None:
    """Over all workers, and another device is served before its backlog on that worker."""
    release = threading.Event()
    second = replace(WORKER, name="second")
    other = "e" * 64
    order: list[tuple[str, str]] = []
    lock = threading.Lock()
    all_done = threading.Event()
    other_place: list[int] = []
    start_marker = threading.Event()
    started_count = [0]

    def hold(job: ForgeJob) -> dict[str, Any]:
        if not start_marker.is_set():
            with lock:
                started_count[0] += 1
                if started_count[0] == 2 * jobs_mod.THREADS_PER_WORKER:
                    start_marker.set()
        release.wait(10)
        with lock:
            order.append((job.worker_name, job.device_id))
            if job.worker_name == WORKER.name and job.device_id == other:
                other_place.append(sum(1 for worker, _ in order if worker == WORKER.name) - 1)
            if len(order) == expected:
                all_done.set()
        return {}

    running = [_start(jobs, hold) for _ in range(jobs_mod.THREADS_PER_WORKER)]
    running += [
        jobs.start(second, DEVICE, "verb", hold, "")["job"]
        for _ in range(jobs_mod.THREADS_PER_WORKER)
    ]
    assert start_marker.wait(10), "the initial jobs did not all start"
    for number in range(jobs_mod.MAX_WAITING_PER_DEVICE):
        jobs.start((WORKER, second)[number % 2], DEVICE, "verb", hold, "")
    for worker in (WORKER, second):
        with pytest.raises(ForgeRefusal) as refused:
            jobs.start(worker, DEVICE, "verb", hold, "")
        assert refused.value.code == "forge_error"
    job = jobs.start(WORKER, other, "verb", hold, "")["job"]
    expected = len(running) + jobs_mod.MAX_WAITING_PER_DEVICE + 1
    release.set()
    assert all_done.wait(10), "not every job finished"
    assert other_place and other_place[0] <= jobs_mod.THREADS_PER_WORKER + 1
    assert jobs.poll(job, other)["state"] == "done"


def test_one_device_cannot_push_out_anothers_download(jobs: ForgeJobs) -> None:
    def offer(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "file"
        path.write_bytes(b"data")
        return {"size": job.serve(path)}

    other = "e" * 64
    kept = jobs.start(WORKER, other, "verb", offer, "")["job"]
    Rig.until(lambda: jobs.poll(kept, other)["state"] == "done")
    mine = []
    for _ in range(jobs_mod.MAX_DOWNLOADS):
        mine.append(_start(jobs, offer))
        _finish(jobs, mine[-1])
    extra = [_start(jobs, offer) for _ in range(4)]
    assert jobs.chunk_get(kept, other, 0, 9)["eof"]
    Rig.until(lambda: jobs.poll(extra[0], DEVICE)["state"] == "running")
    # A slot frees for this device without touching the other device's download.
    assert jobs.chunk_get(mine[0], DEVICE, 0, 9)["eof"]
    Rig.until(lambda: any(jobs.poll(job, DEVICE)["state"] == "done" for job in extra))


def test_a_job_is_visible_only_to_the_device_that_started_it(jobs: ForgeJobs) -> None:
    job = _start(jobs, lambda job: {})
    other = "e" * 64
    calls = [
        lambda: jobs.poll(job, other),
        lambda: jobs.poll(job, ""),
        lambda: jobs.cancel(job, other),
        lambda: jobs.chunk_get(job, other, 0, 10),
        lambda: jobs.chunk_put(job, other, 0, b"x"),
    ]
    with pytest.raises(ForgeRefusal) as missing:
        jobs.poll("0" * 32, DEVICE)
    for call in calls:
        with pytest.raises(ForgeRefusal) as refused:
            call()
        assert str(refused.value) == str(missing.value)


def test_a_repeated_start_returns_the_first_job(jobs: ForgeJobs) -> None:
    runs: list[int] = []

    def once(job: ForgeJob) -> dict[str, Any]:
        runs.append(1)
        return {}

    first = _start(jobs, once, request_id="r1")
    _finish(jobs, first)
    assert _start(jobs, once, request_id="r1") == first
    assert _start(jobs, once) != _start(jobs, once)  # no id, no replay
    other = jobs.start(WORKER, "e" * 64, "verb", once, "r1")["job"]
    assert other != first  # ids belong to a device
    assert jobs.start(WORKER, DEVICE, "another", once, "r1")["job"] != first
    assert _start(jobs, once, OTHER_WORKER, "r1") != first


@pytest.mark.parametrize("ending", ["refused", "killed", "cancelled"])
def test_a_repeated_start_after_a_failure_runs_again(jobs: ForgeJobs, ending: str) -> None:
    runs: list[int] = []

    def fail_once(job: ForgeJob) -> dict[str, Any]:
        runs.append(1)
        if len(runs) > 1:
            return {"replayed": True}
        if ending == "refused":
            raise ForgeRefusal("forge_error", "the forge did not answer")
        return _hang(job)

    first = _start(jobs, fail_once, request_id="r1")
    if ending != "refused":
        _running_group(jobs, first)
        assert _start(jobs, fail_once, request_id="r1") == first
        jobs.kill() if ending == "killed" else jobs.cancel(first, DEVICE)
    _finish(jobs, first)
    again = _start(jobs, fail_once, request_id="r1")
    assert again != first
    assert _finish(jobs, again)["result"] == {"replayed": True}


def _receiving(jobs: ForgeJobs, size: int, limit: int = 100) -> tuple[str, list[bytes]]:
    got: list[bytes] = []

    def take(job: ForgeJob) -> dict[str, Any]:
        got.append(job.receive(size, limit).read_bytes())
        return {}

    job = _start(jobs, take)
    Rig.until(lambda: (view := jobs.poll(job, DEVICE))["receiving"] or view["state"] == "failed")
    return job, got


def test_upload_chunks_are_ordered_and_a_repeat_is_not_appended(jobs: ForgeJobs) -> None:
    job, got = _receiving(jobs, 6)
    assert jobs.chunk_put(job, DEVICE, 0, b"abc") == {"received": 3}
    assert jobs.chunk_put(job, DEVICE, 0, b"abc") == {"received": 3}
    with pytest.raises(ForgeRefusal):
        jobs.chunk_put(job, DEVICE, 5, b"f")
    assert jobs.chunk_put(job, DEVICE, 3, b"def") == {"received": 6}
    assert _finish(jobs, job)["state"] == "done"
    assert got == [b"abcdef"]


def test_the_upload_cap_holds_while_receiving(jobs: ForgeJobs) -> None:
    announced, _ = _receiving(jobs, 101)
    assert _finish(jobs, announced)["error"]["code"] == "too_large"
    job, got = _receiving(jobs, 4)
    with pytest.raises(ForgeRefusal) as refused:
        jobs.chunk_put(job, DEVICE, 0, b"12345")
    assert refused.value.code == "too_large"
    assert _finish(jobs, job)["error"]["code"] == "too_large"
    assert got == []
    big, _ = _receiving(jobs, 50)
    with pytest.raises(ForgeRefusal) as refused:
        jobs.chunk_put(big, DEVICE, 0, b"x" * (jobs_mod.SYNC_CHUNK_BYTES + 1))
    assert refused.value.code == "too_large"


@pytest.mark.parametrize("size", [None, "5", 0, -1, True, 2.0])
def test_a_malformed_upload_size_is_refused(jobs: ForgeJobs, size: Any) -> None:
    job, _ = _receiving(jobs, size)
    assert _finish(jobs, job)["error"]["code"] == "forge_error"


def test_a_stalled_upload_gives_its_thread_back(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "UPLOAD_IDLE_S", 0.2)
    job, _ = _receiving(jobs, 10)
    assert _finish(jobs, job)["error"]["code"] == "forge_error"


def test_stalled_uploads_do_not_delay_another_device(jobs: ForgeJobs) -> None:
    for _ in range(jobs_mod.THREADS_PER_WORKER):
        _receiving(jobs, 10)
    other = "e" * 64
    began = time.monotonic()
    job = jobs.start(WORKER, other, "verb", lambda job: {"ok": 1}, "")["job"]
    Rig.until(lambda: jobs.poll(job, other)["state"] == "done")
    assert time.monotonic() - began < 1.0


def test_a_poll_does_not_keep_a_stalled_upload_alive(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "UPLOAD_IDLE_S", 0.3)
    job, _ = _receiving(jobs, 10)
    folder = jobs.jobs_dir / job
    assert folder.exists()
    assert "part-way" in _finish(jobs, job)["error"]["message"]  # which polls all the while
    assert not folder.exists()


def test_one_upload_too_many_waits_for_its_turn(jobs: ForgeJobs) -> None:
    held = [_receiving(jobs, 3)[0] for _ in range(jobs_mod.MAX_UPLOADS_PER_DEVICE)]
    got: list[bytes] = []

    def take(job: ForgeJob) -> dict[str, Any]:
        got.append(job.receive(3, 9).read_bytes())
        return {}

    extra = _start(jobs, take)
    Rig.until(lambda: jobs._jobs[extra].state == "waiting")
    view = jobs.poll(extra, DEVICE)
    assert (view["state"], view["receiving"]) == ("running", False)
    with pytest.raises(ForgeRefusal):  # and it cannot be forced
        jobs.chunk_put(extra, DEVICE, 0, b"xyz")
    # Another device is not held up by it.
    other = jobs.start(WORKER, "e" * 64, "verb", lambda job: {"n": str(job.receive(3, 9))}, "")
    Rig.until(lambda: jobs.poll(other["job"], "e" * 64)["receiving"])

    jobs.chunk_put(held[0], DEVICE, 0, b"abc")
    _finish(jobs, held[0])
    Rig.until(lambda: jobs.poll(extra, DEVICE)["receiving"])
    jobs.chunk_put(extra, DEVICE, 0, b"xyz")
    assert _finish(jobs, extra)["state"] == "done" and got == [b"xyz"]
    jobs.cancel(held[1], DEVICE)


def test_a_job_nobody_asks_about_is_ended(jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs_mod, "ABANDONED_S", 0.5)
    asked, left = _start(jobs, _hang), _start(jobs, _hang)
    group = _running_group(jobs, left)

    def gone() -> bool:
        assert jobs.poll(asked, DEVICE)["state"] == "running"
        return _group_gone(group)

    Rig.until(gone, timeout=4.0)
    assert "given up" in _finish(jobs, left)["error"]["message"]
    jobs.cancel(asked, DEVICE)


def test_a_waiting_upload_nobody_asks_about_is_ended(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(jobs_mod.MAX_UPLOADS_PER_DEVICE):
        _receiving(jobs, 3)
    extra = _start(jobs, lambda job: {"n": str(job.receive(3, 9))})
    Rig.until(lambda: jobs._jobs[extra].state == "waiting")
    monkeypatch.setattr(jobs_mod, "ABANDONED_S", 0.05)
    time.sleep(0.1)
    _start(jobs, lambda job: {})  # any traffic sweeps, and so does an idle thread
    assert jobs._jobs[extra].state == "failed"


def test_ending_an_upload_leaves_nothing_behind(jobs: ForgeJobs) -> None:
    job, got = _receiving(jobs, 6)
    jobs.chunk_put(job, DEVICE, 0, b"abc")
    assert jobs.kill(cause="access_off") == 1
    assert _finish(jobs, job)["error"]["code"] == "access_off"
    with pytest.raises(ForgeRefusal):
        jobs.chunk_put(job, DEVICE, 3, b"def")
    assert got == [] and not (jobs.jobs_dir / job).exists()


def _serving(jobs: ForgeJobs, data: bytes) -> str:
    def make(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "out"
        path.write_bytes(data)
        return {"size": job.serve(path)}

    job = _start(jobs, make)
    assert _finish(jobs, job)["result"] == {"size": len(data)}
    return job


def test_a_download_is_read_in_chunks_and_released(jobs: ForgeJobs) -> None:
    job = _serving(jobs, b"0123456789")
    first = jobs.chunk_get(job, DEVICE, 0, 6)
    last = jobs.chunk_get(job, DEVICE, 6, 6)
    assert base64.b64decode(first["data"]) + base64.b64decode(last["data"]) == b"0123456789"
    assert (first["eof"], last["eof"], last["size"]) == (False, True, 10)
    for offset, limit in ((-1, 5), (True, 5), (0, 0), ("0", 5)):
        with pytest.raises(ForgeRefusal):
            jobs.chunk_get(job, DEVICE, offset, limit)  # type: ignore[arg-type]
    jobs.cancel(job, DEVICE)
    assert not (jobs.jobs_dir / job).exists()


def test_turning_access_off_also_drops_a_finished_download(jobs: ForgeJobs) -> None:
    job = _serving(jobs, b"data")
    jobs.kill(worker_name="acme", cause="access_off")
    with pytest.raises(ForgeRefusal):
        jobs.chunk_get(job, DEVICE, 0, 10)
    assert not (jobs.jobs_dir / job).exists()


def test_finished_downloads_are_bounded(jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs_mod, "MAX_DOWNLOADS", 2)

    def offer(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "file"
        path.write_bytes(b"x")
        return {"size": job.serve(path)}

    made = [_start(jobs, offer) for _ in range(4)]
    Rig.until(lambda: sum(jobs.poll(job, DEVICE)["state"] == "done" for job in made) == 2)
    done = [job for job in made if jobs.poll(job, DEVICE)["state"] == "done"]
    assert len(done) == 2
    # The first two that finish hold the slots; the others wait and run after they are read.
    assert jobs.chunk_get(done[0], DEVICE, 0, 1)["eof"] is True
    assert jobs.chunk_get(done[1], DEVICE, 0, 1)["eof"] is True
    for job in made:
        Rig.until(lambda job=job: jobs.poll(job, DEVICE)["state"] == "done")


def test_a_retried_final_chunk_returns_the_same_bytes_after_eof(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"x" * (1024 * 1024)
    monkeypatch.setattr(jobs_mod, "MAX_HELD_DOWNLOAD_BYTES", len(payload))
    job = _serving(jobs, payload)
    offset = 0
    while True:
        part = jobs.chunk_get(job, DEVICE, offset, jobs_mod.SYNC_CHUNK_BYTES)
        data = base64.b64decode(part["data"])
        assert data == payload[offset : offset + len(data)]
        if part["eof"]:
            final, final_offset = part, offset
            break
        offset += len(data)
    assert final_offset + len(data) == len(payload)
    assert not (jobs.jobs_dir / job / "out").exists()
    assert jobs._jobs[job]._download_size == 0

    retry = jobs.chunk_get(job, DEVICE, final_offset, jobs_mod.SYNC_CHUNK_BYTES)
    assert retry == final
    # The final chunk's bytes are released, so another full-size download fits the same cap.
    second = _serving(jobs, payload)
    assert jobs.poll(second, DEVICE)["state"] == "done"


def test_released_download_tails_are_bounded_under_polling(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "RELEASED_GRACE_S", 0.3)
    size = 64 * 1024

    def offer(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "pack"
        path.write_bytes(b"x" * size)
        return {"size": job.serve(path)}

    seen: list[str] = []
    stop = threading.Event()

    def status() -> tuple[int, int]:
        with jobs._cond:
            live = [
                job
                for job in jobs._jobs.values()
                if job._download is not None and job._download_released
            ]
            tails = sum(len(job._download_tail[2]) if job._download_tail else 0 for job in live)
            return len(live), tails

    def poller() -> None:
        while not stop.is_set():
            for job_id in list(seen):
                with contextlib.suppress(ForgeRefusal):
                    jobs.poll(job_id, DEVICE)
            stop.wait(0.005)

    thread = threading.Thread(target=poller, daemon=True)
    thread.start()
    try:
        for _ in range(250):
            job = _start(jobs, offer)
            seen.append(job)
            assert _finish(jobs, job)["result"] == {"size": size}
            part = jobs.chunk_get(job, DEVICE, 0, jobs_mod.SYNC_CHUNK_BYTES)
            assert part["eof"] and len(base64.b64decode(part["data"])) == size
            alive, tails = status()
            assert alive <= jobs_mod.MAX_DOWNLOAD_TAILS
            assert tails <= jobs_mod.MAX_DOWNLOAD_TAIL_BYTES
        # Polling cannot keep released jobs or their retry tails past the fixed grace.
        Rig.until(lambda: status() == (0, 0), timeout=4.0)
    finally:
        stop.set()
        thread.join()


def test_held_downloads_stay_under_the_per_device_byte_cap(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eight polled downloads at the cap keep a ninth waiting, and total disk stays at the cap."""
    monkeypatch.setattr(jobs_mod, "MAX_DOWNLOADS", 8)
    monkeypatch.setattr(jobs_mod, "MAX_HELD_DOWNLOAD_BYTES", 256)

    def offer(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "pack"
        path.write_bytes(b"x" * 32)
        return {"size": job.serve(path)}

    held = [_start(jobs, offer) for _ in range(8)]
    Rig.until(lambda: sum(jobs.poll(job, DEVICE)["state"] == "done" for job in held) == 8)
    ninth = _start(jobs, offer)
    Rig.until(lambda: jobs._jobs[ninth].state == "waiting_download")

    def held_bytes() -> int:
        return sum(p.stat().st_size for p in jobs.jobs_dir.rglob("*") if p.is_file())

    for _ in range(3):
        assert all(jobs.poll(job, DEVICE)["state"] == "done" for job in held)
        assert jobs.poll(ninth, DEVICE)["state"] != "done"
    assert jobs._jobs[ninth].state == "waiting_download"
    assert held_bytes() == 8 * 32 <= jobs_mod.MAX_HELD_DOWNLOAD_BYTES
    # A waiting download holds no second pack on disk.
    assert not (jobs.jobs_dir / ninth / "pack").exists()

    assert jobs.chunk_get(held[0], DEVICE, 0, 32)["eof"] is True
    Rig.until(lambda: jobs.poll(ninth, DEVICE)["state"] == "done")
    assert held_bytes() == 8 * 32 <= jobs_mod.MAX_HELD_DOWNLOAD_BYTES


def test_download_bytes_are_capped_before_the_count(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "MAX_DOWNLOADS", 8)
    monkeypatch.setattr(jobs_mod, "MAX_HELD_DOWNLOAD_BYTES", 128)

    def offer(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "pack"
        path.write_bytes(b"x" * 32)
        return {"size": job.serve(path)}

    made = [_start(jobs, offer) for _ in range(8)]
    Rig.until(lambda: all(jobs._jobs[job].state in ("done", "waiting_download") for job in made))
    done = [job for job in made if jobs._jobs[job].state == "done"]
    waiting = [job for job in made if jobs._jobs[job].state == "waiting_download"]
    assert (len(done), len(waiting)) == (4, 4)
    assert jobs.download_bytes_used(jobs._jobs[waiting[0]]) == 128

    # Reading one frees its bytes for exactly one waiting job, never over the 128-byte cap.
    assert jobs.chunk_get(done[0], DEVICE, 0, 32)["eof"] is True

    def settled() -> bool:
        return (
            all(jobs._jobs[job].state in ("done", "waiting_download") for job in made)
            and not any(lane.running for lane in jobs._lanes.values())
            and sum(
                1
                for job in jobs._jobs.values()
                if job.state == "done" and job._download is not None and not job._download_released
            )
            == 4
        )

    Rig.until(settled)
    assert (
        sum(
            job._download_size
            for job in jobs._jobs.values()
            if job.state == "done" and job._download is not None and not job._download_released
        )
        == 128
    )
    assert sum(jobs._jobs[job].state == "waiting_download" for job in made) == 3


def test_a_download_touched_recently_is_never_dropped_while_reading(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "MAX_DOWNLOADS", 2)
    first = _serving(jobs, b"abcdef")
    second = _serving(jobs, b"ghijkl")
    assert jobs.chunk_get(first, DEVICE, 0, 1)["eof"] is False
    # More than the cap of other finished jobs does not evict a download in flight.
    for _ in range(jobs_mod.MAX_DOWNLOADS + 4):
        _finish(jobs, _start(jobs, lambda job: {}))
    assert jobs.chunk_get(first, DEVICE, 1, 10)["eof"] is True
    assert jobs.chunk_get(second, DEVICE, 0, 10)["eof"] is True


def test_small_answers_do_not_push_out_a_download(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "MAX_DOWNLOADS", 1)
    monkeypatch.setattr(jobs_mod, "MAX_ANSWERS", 3)
    job = _serving(jobs, b"pack")
    for _ in range(10):
        _finish(jobs, _start(jobs, lambda job: {}))
    assert jobs.chunk_get(job, DEVICE, 0, 10)["eof"] is True
    with jobs._cond:
        jobs._sweep()
        assert len(jobs._jobs) == 4


def test_twenty_four_downloads_from_one_device_all_finish(jobs: ForgeJobs) -> None:
    def make(job: ForgeJob) -> dict[str, Any]:
        path = job.dir / "pack"
        path.write_bytes(b"x" * 64)
        return {"size": job.serve(path)}

    pending = [_start(jobs, make) for _ in range(24)]
    while pending:
        for job in list(pending):
            if jobs.poll(job, DEVICE)["state"] == "done":
                got = jobs.chunk_get(job, DEVICE, 0, 64)
                assert got["eof"] is True and len(got["data"]) > 0
                pending.remove(job)
        time.sleep(0.005)


def test_a_handler_fault_does_not_quote_the_exception(
    jobs: ForgeJobs, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(job: ForgeJob) -> dict[str, Any]:
        raise RuntimeError("Authorization: marker-token")

    view = _finish(jobs, _start(jobs, broken))
    assert view["error"]["code"] == "forge_error"
    assert "marker-token" not in str(view) + caplog.text


def test_a_job_over_its_deadline_is_stopped(
    jobs: ForgeJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "JOB_DEADLINE_S", 0.2)
    assert _finish(jobs, _start(jobs, _hang))["error"]["code"] == "forge_error"


def test_close_ends_everything_and_refuses_new_work(tmp_path: Path) -> None:
    jobs = ForgeJobs(SimpleNamespace(root=tmp_path))
    pgid = _running_group(jobs, _start(jobs, _hang))
    jobs.close()
    Rig.until(lambda: _group_gone(pgid), timeout=1.0)
    assert not jobs.jobs_dir.exists()
    with pytest.raises(ForgeRefusal):
        _start(jobs, _hang)
