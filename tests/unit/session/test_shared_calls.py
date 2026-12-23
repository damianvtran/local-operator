"""``SharedCalls``, and the catalogue ranking that runs through it."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import catalog
from local_operator.session.shared_calls import SharedCalls


def _until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 30
    while not predicate():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.005)


class _CountingLock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.releases = 0

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.releases += 1
        self._lock.release()


def test_late_callers_share_the_next_run() -> None:
    calls: SharedCalls[int] = SharedCalls()
    lock = _CountingLock()
    calls._lock = lock  # type: ignore[assignment]
    gates = [threading.Event(), threading.Event()]
    started: list[int] = []

    def work() -> int:
        number = len(started)
        started.append(number)
        assert gates[number].wait(30)
        return number

    def ask() -> int:
        return calls.run("k", work)

    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(ask)
        _until(lambda: started == [0])
        late = [pool.submit(ask) for _ in range(5)]
        # Every caller takes the lock once to ask, and run 0 is held, so six
        # releases mean all five late callers have asked. Seeing one queued does
        # not: a straggler that asks after run 1 starts rightly gets another run.
        _until(lambda: lock.releases == 6)
        assert started == [0]
        gates[0].set()
        assert first.result(30) == 0
        gates[1].set()
        assert [f.result(30) for f in late] == [1] * 5
    assert started == [0, 1]
    assert not calls._running and not calls._queued


def test_a_failed_run_reaches_its_callers_and_not_the_next_ones() -> None:
    calls: SharedCalls[int] = SharedCalls()

    def broken() -> int:
        raise OSError("disk")

    with pytest.raises(OSError):
        calls.run("k", broken)
    assert calls.run("k", lambda: 3) == 3


def test_concurrent_catalogue_reads_rank_once_and_own_their_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def session(name: str) -> None:
        directory = tmp_path / "sessions" / name
        directory.mkdir(parents=True)
        (directory / "transcript.jsonl").write_text(
            json.dumps({"type": "message", "role": "user", "content": name}) + "\n"
        )

    session("aaaaaaaaaaaa")
    real = catalog._rank_candidates
    scanned, release = threading.Event(), threading.Event()
    runs = 0

    def held(*args: Any, **kwargs: Any) -> Any:
        nonlocal runs
        runs += 1
        result = real(*args, **kwargs)
        if not scanned.is_set():
            scanned.set()
            assert release.wait(30)
        return result

    monkeypatch.setattr(catalog, "_rank_candidates", held)
    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(catalog.load_catalog, tmp_path)
        assert scanned.wait(30)
        # Created AFTER the first ranking scanned: whoever asks now must see it.
        session("bbbbbbbbbbbb")
        late = [pool.submit(catalog.load_catalog, tmp_path) for _ in range(5)]
        _until(lambda: bool(catalog._RANKINGS._queued))
        time.sleep(0.2)  # let the stragglers join; one more run would still be correct
        release.set()
        assert {entry.id for entry in first.result(30)} == {"aaaaaaaaaaaa"}
        pages = [future.result(30) for future in late]
    assert all({e.id for e in page} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"} for page in pages)
    assert len({id(page) for page in pages}) == 5
    assert runs <= 3, f"{runs} rankings for 6 concurrent reads"
