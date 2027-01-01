"""The startup GC freeze policy (serve PAUSE fix): helper, isolation, wiring.

The helper's real effect (objects in the permanent generation, dead cycles
collected before the freeze, later objects still tracked) is proved in a
subprocess so freezing one test's heap cannot change collection behaviour for
the rest of the pytest worker. The lifespan wiring test runs the real app in a
``TestClient`` with the helper spied on, so it asserts the boot path calls it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_operator import gc_policy


@pytest.fixture(autouse=True)
def _reset_once_guard() -> Iterator[None]:
    gc_policy.reset_for_tests()
    yield
    gc_policy.reset_for_tests()


def test_collect_runs_before_freeze_and_runs_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_collect(*args: object, **kwargs: object) -> int:
        calls.append("collect")
        return 0

    def fake_freeze(*args: object, **kwargs: object) -> None:
        calls.append("freeze")

    monkeypatch.setattr(gc_policy.gc, "collect", fake_collect)
    monkeypatch.setattr(gc_policy.gc, "freeze", fake_freeze)

    assert gc_policy.freeze_startup_heap() is True
    assert calls == ["collect", "freeze"]
    # The once-guard makes a second boot path in the same process a no-op.
    assert gc_policy.freeze_startup_heap() is False
    assert calls == ["collect", "freeze"]
    # force exists for tests / explicit re-stabilisation.
    assert gc_policy.freeze_startup_heap(force=True) is True
    assert calls == ["collect", "freeze", "collect", "freeze"]


def test_a_collect_failure_does_not_freeze_or_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def failing_collect(*args: object, **kwargs: object) -> int:
        calls.append("collect")
        raise RuntimeError("boom")

    def fake_freeze(*args: object, **kwargs: object) -> None:
        calls.append("freeze")

    monkeypatch.setattr(gc_policy.gc, "collect", failing_collect)
    monkeypatch.setattr(gc_policy.gc, "freeze", fake_freeze)

    assert gc_policy.freeze_startup_heap() is False
    # No half-applied policy: the freeze must not run after a failed collect,
    # and the failed attempt must not claim the process was stabilized.
    assert calls == ["collect"]
    assert gc_policy._frozen_pid is None


def test_freeze_pins_nothing_dead_and_keeps_later_objects_collectable() -> None:
    """Real GC semantics in a child: collect-before-freeze, then new stays live."""
    script = r"""
import gc, weakref
from local_operator import gc_policy

class Marker:
    pass

class Cycle:
    def __init__(self):
        self.me = self

gc.collect()
sentinel = Marker()
assert gc.is_tracked(sentinel)
dead = Cycle()
dead_ref = weakref.ref(dead)
del dead

before = gc.get_freeze_count()
assert gc_policy.freeze_startup_heap() is True
mid = gc.get_freeze_count()
# The unreachable cycle was collected BEFORE the freeze: it is gone, not pinned.
assert dead_ref() is None
# The live sentinel is in the permanent generation now.
assert mid >= before + 1
# A second call is a no-op.
assert gc_policy.freeze_startup_heap() is False
assert gc.get_freeze_count() == mid
# Objects allocated after startup stay ordinary tracked objects.
fresh = Marker()
assert gc.is_tracked(fresh)
assert any(o is fresh for o in gc.get_objects())
# Acyclic objects are still freed by refcount even when frozen.
del sentinel
assert gc.get_freeze_count() == mid - 1
print("OK")
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "OK" in done.stdout


def test_server_lifespan_applies_the_startup_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_LIBRARIAN", "1")

    calls: list[bool] = []

    def spy(*, force: bool = False) -> bool:
        calls.append(force)
        return True

    monkeypatch.setattr(gc_policy, "freeze_startup_heap", spy)

    from local_operator.library import indexer
    from local_operator.server.app import app

    indexer.reset_for_tests()
    try:
        with TestClient(app):
            assert calls == [False]
    finally:
        indexer.reset_for_tests()


def test_tune_serve_gc_raises_thresholds_installs_callback_and_resets_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    assert gc_policy.SERVE_GC_THRESHOLDS == (4_000, 15, 75)
    assert gc_policy.RUNTIME_GC_THRESHOLDS == (4_000, 20, 150)
    before = gc.get_threshold()
    try:
        # Verify both CPython 3.12/3.13 (700, 10, 10) and 3.14+ (2000, 10, 10)
        # defaults are raised to (4_000, 15, 75).
        for default_thresholds in ((700, 10, 10), (2000, 10, 10)):
            gc.set_threshold(*default_thresholds)
            assert gc_policy.tune_serve_gc() is True
            assert gc.get_threshold() == (4_000, 15, 75)
            assert gc_policy._slow_gc_callback in gc.callbacks
            # Idempotent within the same PID.
            assert gc_policy.tune_serve_gc() is False
            assert gc.callbacks.count(gc_policy._slow_gc_callback) == 1
            # reset_for_tests restores thresholds and removes the callback cleanly.
            gc_policy.reset_for_tests()
            assert gc.get_threshold() == default_thresholds
            assert gc_policy._slow_gc_callback not in gc.callbacks
    finally:
        gc.set_threshold(*before)


def test_tune_serve_gc_respects_disabled_gc_and_higher_thresholds() -> None:
    import gc

    before = gc.get_threshold()
    try:
        gc.set_threshold(0, 10, 10)
        assert gc_policy.tune_serve_gc() is True
        assert gc.get_threshold() == (0, 10, 10)
        gc_policy.reset_for_tests()

        # Partial higher thresholds raise only generations below SERVE_GC_THRESHOLDS.
        gc.set_threshold(3_000, 10, 100)
        assert gc_policy.tune_serve_gc() is True
        assert gc.get_threshold() == (4_000, 15, 100)
        gc_policy.reset_for_tests()

        gc.set_threshold(5_000, 20, 10)
        assert gc_policy.tune_serve_gc() is True
        assert gc.get_threshold() == (5_000, 20, 75)
        gc_policy.reset_for_tests()

        # All-higher thresholds are preserved untouched.
        gc.set_threshold(10_000, 30, 100)
        assert gc_policy.tune_serve_gc() is True
        assert gc.get_threshold() == (10_000, 30, 100)
    finally:
        gc_policy.reset_for_tests()
        gc.set_threshold(*before)


def test_slow_gc_callback_logs_warning_above_threshold(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    ticks = iter([1_000_000_000, 1_320_000_000])  # 320 ms pause
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0) is True
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 42, "uncollectable": 0})
    assert any(
        "slow GC pause" in rec.message
        and "generation=2" in rec.message
        and "320.0ms" in rec.message
        for rec in caplog.records
    )


def test_slow_gc_stop_callback_uses_cheap_counters_never_get_objects(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import logging
    import threading

    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0, histogram_ms=1_000.0) is True
    get_objects_calls = 0

    def forbidden_get_objects(*args: object, **kwargs: object) -> list[object]:
        nonlocal get_objects_calls
        get_objects_calls += 1
        raise AssertionError("gc.get_objects() ran inside the GC stop callback")

    monkeypatch.setattr(gc_policy.gc, "get_objects", forbidden_get_objects)
    requests: list[tuple[float, object, int]] = []
    monkeypatch.setattr(
        gc_policy,
        "_request_heap_histogram",
        lambda elapsed_ms, generation, tid: requests.append((elapsed_ms, generation, tid)),
    )
    real_get_count = gc.get_count
    seen_counts: list[tuple[int, int, int]] = []

    def spy_get_count() -> tuple[int, int, int]:
        counts = real_get_count()
        seen_counts.append(counts)
        return counts

    monkeypatch.setattr(gc_policy.gc, "get_count", spy_get_count)
    ticks = iter([1_000_000_000, 1_450_000_000])  # 450 ms: slow, below the 1 s histogram floor
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 7, "uncollectable": 0})
    assert get_objects_calls == 0
    assert requests == []
    assert seen_counts, "the pause line must carry gc.get_count()"
    [record] = [rec for rec in caplog.records if "slow GC pause" in rec.getMessage()]
    message = record.getMessage()
    counts = seen_counts[-1]
    assert "generation=2" in message
    assert f"tid={threading.get_ident()}" in message
    assert f"counts={counts[0]}/{counts[1]}/{counts[2]}" in message
    assert "frozen=" in message
    assert "tracked=" not in message


@pytest.mark.parametrize("env_value", [None, "", "0", "false", "no", "off", " FALSE "])
def test_heap_histogram_is_disabled_by_default_and_never_calls_get_objects(
    env_value: str | None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By default, slow GC pauses log the O(1) warning without spawning or walking."""
    import logging

    if env_value is None:
        monkeypatch.delenv(gc_policy.GC_HISTOGRAM_ENV, raising=False)
    else:
        monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, env_value)
    assert gc_policy.gc_histogram_enabled() is False
    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0, histogram_ms=1_000.0) is True
    assert gc_policy._histogram_enabled is False
    assert gc_policy._histogram_worker_thread is None

    get_objects_calls = 0

    def forbidden_get_objects(*args: object, **kwargs: object) -> list[object]:
        nonlocal get_objects_calls
        get_objects_calls += 1
        raise AssertionError("gc.get_objects() must not run when GC histogram is disabled")

    monkeypatch.setattr(gc_policy.gc, "get_objects", forbidden_get_objects)
    ticks = iter([1_000_000_000, 2_500_000_000])  # 1 500 ms Gen-2 pause
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 5, "uncollectable": 0})
    assert gc_policy.wait_for_heap_histogram(timeout=1.0) is True
    assert get_objects_calls == 0
    assert gc_policy._histogram_request is None
    assert gc_policy._histogram_worker_thread is None
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("slow GC pause:" in msg and "elapsed=1500.0ms" in msg for msg in messages)
    assert not any("slow GC heap histogram" in msg for msg in messages)


@pytest.mark.parametrize("env_value", ["1", "true", "yes", "on", " 1 "])
def test_a_multi_second_pause_spawns_the_heap_histogram_when_opted_in(
    env_value: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    import threading

    monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, env_value)
    assert gc_policy.gc_histogram_enabled() is True
    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0, histogram_ms=1_000.0) is True
    assert gc_policy._histogram_enabled is True
    assert gc_policy._histogram_worker_thread is not None
    assert gc_policy._histogram_worker_thread.is_alive()
    done = threading.Event()
    requested: list[tuple[float, object, int]] = []
    walked: list[tuple[float, object, int]] = []
    real_request = gc_policy._request_heap_histogram

    def recording_request(elapsed_ms: float, generation: object, tid: int) -> None:
        requested.append((elapsed_ms, generation, tid))
        real_request(elapsed_ms, generation, tid)

    def fake_histogram(elapsed_ms: float, generation: object, tid: int) -> None:
        # Runs on the persistent histogram worker, never inside the stop callback.
        walked.append((-elapsed_ms, generation, threading.get_ident()))
        done.set()

    main_ident = threading.get_ident()
    monkeypatch.setattr(gc_policy, "_request_heap_histogram", recording_request)
    monkeypatch.setattr(gc_policy, "_log_heap_histogram", fake_histogram)
    ticks = iter([1_000_000_000, 2_200_000_000])  # 1 200 ms: crosses the histogram floor
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 3, "uncollectable": 0})
    assert done.wait(timeout=5.0), "the histogram worker never ran the walk"
    assert requested[0][1:] == (2, main_ident)
    assert requested[0][0] == pytest.approx(1200.0, abs=10.0)
    assert walked[0][0] < 0
    assert walked[0][0] == pytest.approx(-requested[0][0])
    assert walked[0][2] != main_ident, "the histogram walk ran inline in the GC stop callback"


def test_tune_serve_gc_force_disable_stops_histogram_worker() -> None:
    assert gc_policy.tune_serve_gc(histogram_enabled=True) is True
    worker = gc_policy._histogram_worker_thread
    assert worker is not None and worker.is_alive()
    assert gc_policy.tune_serve_gc(force=True, histogram_enabled=False) is True
    assert gc_policy._histogram_enabled is False
    assert gc_policy._histogram_worker_thread is None
    assert not worker.is_alive()


def test_heap_histogram_logs_tracked_count_and_top_types(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    class Synthetic:
        pass

    monkeypatch.setattr(gc_policy.gc, "get_objects", lambda: [Synthetic(), Synthetic(), 1, "x"])
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._log_heap_histogram(1500.0, 2, 77)
    [record] = caplog.records
    message = record.getMessage()
    assert "slow GC heap histogram" in message
    assert "generation=2" in message
    assert "elapsed=1500.0ms" in message
    assert "tid=77" in message
    assert "tracked=4" in message
    assert "Synthetic=2" in message


def test_slow_gc_warnings_land_in_a_durable_log_file_off_the_callback(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    import logging.handlers
    import os
    import time

    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0) is True
    # The producer side is a queue handler: the file write/flush/rollover runs
    # on the listener thread, never in the GC stop callback.
    assert isinstance(gc_policy._file_handler, logging.handlers.QueueHandler)
    assert gc_policy._file_listener is not None and gc_policy._file_sink is not None
    log_file = gc_policy.gc_log_path()
    assert log_file.name == f"gc-pauses-{os.getpid()}.log"
    # delay=True: tuned but no slow pause recorded yet -> no file created.
    assert not log_file.exists()
    ticks = iter([1_000_000_000, 1_320_000_000])
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 1})
        gc_policy._slow_gc_callback("stop", {"generation": 1, "collected": 0, "uncollectable": 0})
    deadline = time.monotonic() + 5.0
    text = ""
    while time.monotonic() < deadline:
        if log_file.exists():
            text = log_file.read_text(encoding="utf-8")
            if "slow GC pause" in text:
                break
        time.sleep(0.01)
    assert "slow GC pause" in text
    assert "generation=1" in text
    assert "counts=" in text
    gc_policy.reset_for_tests()
    assert gc_policy._file_handler is None
    assert gc_policy._file_listener is None
    assert gc_policy._file_sink is None


class _FakeGC:
    """Stand-in for the ``gc`` module: same counter updates CPython makes."""

    def __init__(
        self,
        thresholds: tuple[int, int, int] = (4_000, 15, 75),
        counts: tuple[int, int, int] = (0, 0, 0),
        enabled: bool = True,
    ) -> None:
        self.thresholds = thresholds
        self.counts = list(counts)
        self.enabled = enabled
        self.calls: list[int] = []
        self.callbacks: list[object] = []
        self.get_count_calls = 0

    def get_threshold(self) -> tuple[int, int, int]:
        return self.thresholds  # type: ignore[return-value]

    def set_threshold(self, *thresholds: int) -> None:
        self.thresholds = thresholds  # type: ignore[assignment]

    def get_count(self) -> tuple[int, int, int]:
        self.get_count_calls += 1
        return (self.counts[0], self.counts[1], self.counts[2])

    def isenabled(self) -> bool:
        return self.enabled

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def collect(self, generation: int = 2) -> int:
        self.calls.append(generation)
        if generation == 0:
            self.counts[0] = 0
            self.counts[1] += 1
        elif generation == 1:
            self.counts[0] = 0
            self.counts[1] = 0
            self.counts[2] += 1
        else:
            self.counts = [0, 0, 0]
        return 1


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _executor():
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-idle-gc")


def test_serve_idle_gc_keeps_gen0_gen1_cadence_at_live_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    executor = _executor()
    try:
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is True
        assert fake.enabled is False
        # At the threshold (not above) nothing runs, mirroring CPython's `>`.
        fake.counts[:] = [4000, 0, 0]
        time.sleep(0.05)
        assert fake.calls == []
        # Over the Gen-0 threshold (4000): collect(0) only, count1 bumps to 1.
        fake.counts[:] = [4001, 0, 0]
        assert _wait_until(lambda: fake.calls == [0])
        assert fake.counts == [0, 1, 0]
        # Both Gen-0 (4001) and Gen-1 (16) are overdue at once: ONE collection,
        # the highest overdue generation (CPython's gc_collect_generations) -
        # never collect(0) followed by collect(1) in the same tick. count2
        # becomes 1, still far below the Gen-2 threshold (75).
        fake.counts[:] = [4001, 16, 0]
        assert _wait_until(lambda: fake.calls == [0, 1])
        time.sleep(0.05)
        assert fake.calls == [0, 1]
        # Something re-enabled automatic GC: the scheduler takes it back.
        fake.enabled = True
        assert _wait_until(lambda: fake.enabled is False)
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_defers_gen2_while_in_flight_and_after_recent_interaction(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import time

    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    gc_policy.note_interaction_started()
    executor = _executor()
    try:
        assert gc_policy.install_serve_idle_gc(
            executor, poll_s=0.005, quiet_s=0.15, defer_cap_s=60.0
        )
        with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
            fake.counts[:] = [0, 0, 76]  # count2 > 75: a full sweep is due
            assert _wait_until(
                lambda: any("gen-2 sweep deferred" in r.getMessage() for r in caplog.records)
            )
            time.sleep(0.05)
            assert 2 not in fake.calls, "gen-2 ran while an interaction was in flight"
            gc_policy.note_interaction_finished()
            time.sleep(0.05)  # inside the 150 ms quiet window
            assert 2 not in fake.calls, "gen-2 ran inside the quiet window"
            assert _wait_until(lambda: 2 in fake.calls)
            assert _wait_until(
                lambda: any("gen-2 sweep completed" in r.getMessage() for r in caplog.records)
            )
        messages = [r.getMessage() for r in caplog.records]
        assert any("gen-2 sweep scheduled" in m for m in messages)
        assert any("gen-2 sweep completed" in m and "forced=no" in m for m in messages)
        assert fake.counts == [0, 0, 0]  # the sweep reset the counters
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_defer_cap_forces_a_full_sweep(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    gc_policy.note_interaction_started()  # never finishes: only the cap can fire
    executor = _executor()
    try:
        assert gc_policy.install_serve_idle_gc(
            executor, poll_s=0.005, quiet_s=60.0, defer_cap_s=0.08
        )
        with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
            fake.counts[:] = [0, 0, 76]
            assert _wait_until(lambda: 2 in fake.calls)
        messages = [r.getMessage() for r in caplog.records]
        assert any("gen-2 sweep deferred" in m for m in messages)
        assert any("forced at defer cap" in m for m in messages)
        assert any("forced=yes" in m for m in messages)
        assert fake.calls == [2]
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_stop_restores_collector_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    executor = _executor()
    try:
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is True
        assert fake.enabled is False
        # Once per PID: a second install is a no-op, not a second scheduler.
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is False
        assert gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        assert fake.enabled is True
        assert gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        # A stopped scheduler can be installed again (tests / a re-run app).
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is True
        assert gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        assert fake.enabled is True
        # reset_for_tests also leaves the collector enabled and the gate clean.
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is True
        gc_policy.note_interaction_started()
        gc_policy.reset_for_tests()
        assert fake.enabled is True
        assert gc_policy.interaction_activity() == (0, None)
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_respects_disabled_collector_and_refusing_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    class _RefusingExecutor:
        def submit(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("executor is shut down")

    disabled = _FakeGC(enabled=False)
    monkeypatch.setattr(gc_policy, "gc", disabled)
    assert gc_policy.install_serve_idle_gc(_RefusingExecutor()) is False
    assert disabled.enabled is False  # never re-enables what was turned off

    refusing = _FakeGC(enabled=True)
    monkeypatch.setattr(gc_policy, "gc", refusing)
    assert gc_policy.install_serve_idle_gc(_RefusingExecutor()) is False
    assert refusing.enabled is True  # failed install leaves the collector as it was
    assert refusing.calls == []
    # Threshold 0 (gc.set_threshold(0)) also disables: never overridden.
    zero = _FakeGC(thresholds=(0, 15, 75))
    monkeypatch.setattr(gc_policy, "gc", zero)
    assert gc_policy.install_serve_idle_gc(_RefusingExecutor()) is False
    assert zero.enabled is True
    # Undo the monkeypatch before reset_for_tests touches real gc state.
    monkeypatch.setattr(gc_policy, "gc", gc)


def test_serve_idle_gc_clamps_a_non_positive_poll_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    executor = _executor()
    try:
        # poll_s <= 0 would busy-spin: the scheduler clamps it to the floor.
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.0) is True
        time.sleep(0.1)
        assert 0 < fake.get_count_calls < 60, fake.get_count_calls
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_stop_respects_an_interpreter_level_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeGC()
    monkeypatch.setattr(gc_policy, "gc", fake)
    executor = _executor()
    try:
        assert gc_policy.install_serve_idle_gc(executor, poll_s=0.005) is True
        assert fake.enabled is False
        # An operator's gc.set_threshold(0) after install disables the collector
        # at the interpreter level: stop must not override it with gc.enable().
        fake.thresholds = (0, 15, 75)
        assert gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        assert fake.enabled is False
        fake.thresholds = (4_000, 15, 75)
    finally:
        gc_policy.stop_serve_idle_gc(timeout=2.0)
        executor.shutdown(wait=True)


def test_serve_idle_gc_forked_child_gets_its_collector_back() -> None:
    """A forked child must not inherit gc.disable() without a scheduler.

    Linux's default multiprocessing start method forks; the child inherits the
    disabled collector but not the scheduler thread, so the at-fork hook must
    reset the bookkeeping and re-enable GC there (the parent keeps its own).
    """
    script = r"""
import gc
import os
from concurrent.futures import ThreadPoolExecutor

from local_operator import gc_policy

ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parent-gc")
assert gc_policy.install_serve_idle_gc(ex, poll_s=0.01)
assert not gc.isenabled()
gc_policy.note_interaction_started()
pid = os.fork()
if pid == 0:
    try:
        ok = gc.isenabled()
        ok = ok and gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        ok = ok and gc_policy.interaction_activity() == (0, None)
        ex2 = ThreadPoolExecutor(max_workers=1, thread_name_prefix="child-gc")
        ok = ok and gc_policy.install_serve_idle_gc(ex2, poll_s=0.01) is True
        ok = ok and gc_policy.stop_serve_idle_gc(timeout=2.0) is True
        ok = ok and gc.isenabled()
        os.write(1, b"CHILD_OK\n" if ok else b"CHILD_FAIL\n")
    except Exception as exc:
        os.write(2, ("CHILD_ERR %s: %s\n" % (type(exc).__name__, exc)).encode())
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
# The parent keeps its own disabled collector and running scheduler.
assert not gc.isenabled() and gc_policy.interaction_activity()[0] == 1
assert gc_policy.stop_serve_idle_gc(timeout=2.0) is True
assert gc.isenabled()
ex.shutdown(wait=True)
print("PARENT_OK")
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "CHILD_OK" in done.stdout, done.stdout + done.stderr
    assert "PARENT_OK" in done.stdout, done.stdout + done.stderr


def test_serve_idle_gc_real_collector_defers_gen2_out_of_an_interaction_window() -> None:
    """Real CPython collector in a child process proves the gate end to end.

    Tiny thresholds make the scheduler reach Gen-2 within a few ticks; with an
    interaction in flight the due sweep is deferred (no gen-2 callback), and
    once the interaction finishes and the quiet window elapses the scheduler
    sweeps, then stop restores the automatic collector.
    """
    script = r"""
import gc
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from local_operator import gc_policy

gc.collect()
gen2 = []
class Probe(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []
    def emit(self, record):
        self.messages.append(record.getMessage())
probe = Probe()
logging.getLogger("local_operator.gc_policy").addHandler(probe)
started = []
def gc_probe(phase, info):
    if phase == "start" and info.get("generation") == 2:
        started.append(time.monotonic())
gc.callbacks.append(gc_probe)

# Small thresholds: 10 net allocations -> gen-0, every 3rd -> gen-1, every
# gen-1 bumps count2 above its (1) threshold, so gen-2 becomes due in ms.
gc.set_threshold(10, 2, 1)
assert gc.isenabled()
gc_policy.note_interaction_started()
ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rig-gc")
try:
    assert gc_policy.install_serve_idle_gc(
        ex, poll_s=0.005, quiet_s=0.15, defer_cap_s=60.0
    )
    assert not gc.isenabled()
    deadline = time.monotonic() + 0.4
    while time.monotonic() < deadline:
        cycle = {"self": None}
        cycle["self"] = cycle
        time.sleep(0.002)
    time.sleep(0.1)
    assert not started, "gen-2 ran while an interaction was in flight"
    assert any("deferred" in m for m in probe.messages), probe.messages
    gc_policy.note_interaction_finished()
    deadline = time.monotonic() + 3.0
    while not started and time.monotonic() < deadline:
        cycle = {"self": None}
        cycle["self"] = cycle
        time.sleep(0.005)
    assert started, "gen-2 never ran after the quiet window"
    assert any("gen-2 sweep completed" in m for m in probe.messages), probe.messages
    assert gc_policy.stop_serve_idle_gc(timeout=2.0)
    assert gc.isenabled()
finally:
    gc_policy.stop_serve_idle_gc(timeout=2.0)
    ex.shutdown(wait=True)
    gc.callbacks.remove(gc_probe)
print("OK")
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "OK" in done.stdout


@pytest.mark.asyncio
async def test_interaction_timing_reports_in_flight_and_finish_to_the_gc_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from local_operator.server import interaction_timing as timing

    events: list[str] = []
    monkeypatch.setattr(gc_policy, "note_interaction_started", lambda: events.append("start"))
    monkeypatch.setattr(gc_policy, "note_interaction_finished", lambda: events.append("finish"))
    monkeypatch.setattr(timing, "_record", lambda *args, **kwargs: None)

    async def downstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = timing.InteractionTiming(downstream)
    base = "/v1/desktop/sessions"

    async def call(method: str, suffix: str, query: bytes = b"") -> None:
        route = base + "/{session_id}/" + suffix
        scope = {
            "type": "http",
            "path": route.replace("{session_id}", "abc123"),
            "route": SimpleNamespace(path=route),
            "query_string": query,
            "method": method,
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            return None

        await middleware(scope, receive, send)

    await call("POST", "messages")
    assert events == ["start", "finish"]
    events.clear()
    # A background events reconnect (no first-paint request) is not an interaction.
    await call("GET", "events", b"live=1")
    assert events == []
    # A first-paint open is one: start at request entry, finish at first paint.
    events.clear()
    await call("GET", "events", b"open_frame=1")
    assert events == ["start", "finish"]


def test_server_lifespan_installs_idle_gc_only_on_an_announced_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_AIDA", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_LIBRARIAN", "1")

    installed: list[object] = []
    monkeypatch.setattr(gc_policy, "freeze_startup_heap", lambda *, force=False: True)
    monkeypatch.setattr(
        gc_policy,
        "install_serve_idle_gc",
        lambda executor: installed.append(executor) or True,
    )

    from local_operator.library import indexer
    from local_operator.server import registry as serve_registry
    from local_operator.server.app import app
    from tests.unit.server.app_state import restored_app_state

    indexer.reset_for_tests()
    try:
        with restored_app_state(app):
            with TestClient(app):
                pass  # unannounced in-process boot (tests): stock GC kept
            assert installed == []
            serve_registry.announce_address(app, "127.0.0.1", 58474)
            with TestClient(app):
                assert len(installed) == 1
                assert hasattr(installed[0], "submit")
    finally:
        indexer.reset_for_tests()
