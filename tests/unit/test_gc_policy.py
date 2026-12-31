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
