"""Phase 9 regression tests: GC policy, frontend_state mutate/roster reuse,
WIP checkpointer non-git fast path, temporary cleanup registry hoisting,
projection frame-cap accounting, and runtime server welcome / warn latch.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from local_operator import exec_worker, gc_policy
from local_operator.harness.jobs import TRAJECTORY_SEQ_KEY
from local_operator.harness.subagent import TRAJECTORY_CAP
from local_operator.harness.types import Usage
from local_operator.harness.wip_checkpoint import WipCheckpointer, _has_git_ancestor
from local_operator.mobile import projection as proj_mod
from local_operator.mobile.types import (
    PendingRequest,
    SessionProjection,
    SubagentRow,
    TranscriptEntry,
)
from local_operator.notifications import items as inbox_items
from local_operator.projects import ProjectEdit, ProjectRegistry
from local_operator.session import cleanup
from local_operator.session import frontend_state as fs
from local_operator.session import temporary as temp
from local_operator.session.frontend_state import (
    CostKnowledge,
    FrontendSessionState,
    FrontendSpendChannels,
    FrontendStateStore,
    FrontendUsage,
    JobState,
)
from local_operator.session.runtime.server import RuntimeServer, _ClientConn


@pytest.fixture
def _reset_gc_policy() -> Iterator[None]:
    gc_policy.reset_for_tests()
    yield
    gc_policy.reset_for_tests()


@pytest.fixture
def _cleanup_shared_project_registries() -> Iterator[None]:
    def _drain() -> None:
        with inbox_items._SHARED_REGISTRIES_LOCK:
            entries = list(inbox_items._SHARED_REGISTRIES.values())
            inbox_items._SHARED_REGISTRIES.clear()
        for entry in entries:
            entry.close()

    _drain()
    yield
    _drain()


# ---------------------------------------------------------------------------
# A. GC policy, cold/standby runtime pre-freeze warming, workstream worker
# ---------------------------------------------------------------------------


def test_gc_policy_thresholds_and_runtime_override(_reset_gc_policy: None) -> None:
    assert gc_policy.SERVE_GC_THRESHOLDS == (4_000, 15, 75)
    assert gc_policy.RUNTIME_GC_THRESHOLDS == (4_000, 20, 150)

    before = gc.get_threshold()
    try:
        gc.set_threshold(2_000, 10, 10)
        assert gc_policy.tune_serve_gc() is True
        assert gc.get_threshold() == (4_000, 15, 75)

        gc_policy.reset_for_tests()
        assert gc.get_threshold() == (2_000, 10, 10)

        assert gc_policy.tune_serve_gc(thresholds=gc_policy.RUNTIME_GC_THRESHOLDS) is True
        assert gc.get_threshold() == (4_000, 20, 150)

        # Higher caller-configured thresholds are never lowered.
        gc_policy.reset_for_tests()
        gc.set_threshold(6_000, 25, 200)
        assert gc_policy.tune_serve_gc(thresholds=gc_policy.RUNTIME_GC_THRESHOLDS) is True
        assert gc.get_threshold() == (6_000, 25, 200)
    finally:
        gc_policy.reset_for_tests()
        gc.set_threshold(*before)


def test_freeze_startup_heap_forwards_optional_thresholds(
    _reset_gc_policy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, int, int] | None] = []
    monkeypatch.setattr(gc_policy.gc, "collect", lambda *a, **k: 0)
    monkeypatch.setattr(gc_policy.gc, "freeze", lambda *a, **k: None)

    def fake_tune(
        *,
        force: bool = False,
        slow_pause_ms: float = gc_policy.SLOW_GC_PAUSE_MS,
        thresholds: tuple[int, int, int] | None = None,
    ) -> bool:
        del force, slow_pause_ms
        seen.append(thresholds)
        return True

    monkeypatch.setattr(gc_policy, "tune_serve_gc", fake_tune)
    assert gc_policy.freeze_startup_heap() is True
    assert gc_policy.freeze_startup_heap(force=True, thresholds=gc_policy.RUNTIME_GC_THRESHOLDS)
    assert seen == [None, gc_policy.RUNTIME_GC_THRESHOLDS]


def test_slow_gc_callback_logs_pid_counts_frozen_only_when_slow(
    _reset_gc_policy: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, "1")
    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0, histogram_ms=1_000.0) is True

    # The stop callback must NEVER call gc.get_objects(): it ran with the GIL
    # held right after the pause and built a 2-3 M-element list inline.
    get_objects_calls = 0
    real_get_objects = gc.get_objects

    def spy_get_objects(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal get_objects_calls
        get_objects_calls += 1
        return real_get_objects(*args, **kwargs)

    monkeypatch.setattr(gc_policy.gc, "get_objects", spy_get_objects)
    fast_ticks = iter([1_000_000_000, 1_010_000_000])  # 10 ms
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(fast_ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 0})
        gc_policy._slow_gc_callback("stop", {"generation": 0, "collected": 5, "uncollectable": 0})
    assert get_objects_calls == 0
    assert caplog.records == []

    # Slow pause (>= 250 ms, < 1 s) emits pid, tid, counts and frozen counters
    # only: no heap walk, no histogram request.
    get_objects_calls = 0
    slow_ticks = iter([2_000_000_000, 2_450_000_000])  # 450 ms
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(slow_ticks))
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 12, "uncollectable": 0})
    assert get_objects_calls == 0
    assert gc_policy._histogram_worker_thread is not None
    assert gc_policy._histogram_request is None
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert f"pid={os.getpid()}" in msg
    assert f"tid={threading.get_ident()}" in msg
    assert "counts=" in msg
    assert "frozen=" in msg
    assert "tracked=" not in msg
    assert "elapsed=450.0ms" in msg


def test_slow_gc_callback_requests_histogram_without_walking_or_starting_threads(
    _reset_gc_policy: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, "1")
    assert gc_policy.tune_serve_gc(slow_pause_ms=250.0, histogram_ms=1_000.0) is True

    class _FakeWakeup:
        def __init__(self) -> None:
            self.set_calls = 0

        def set(self) -> None:
            self.set_calls += 1

    fake_wakeup = _FakeWakeup()
    get_objects_calls = 0
    real_get_objects = gc.get_objects

    def spy_get_objects(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal get_objects_calls
        get_objects_calls += 1
        return real_get_objects(*args, **kwargs)

    monkeypatch.setattr(gc_policy.gc, "get_objects", spy_get_objects)
    start_calls = 0
    real_start = threading.Thread.start

    def spy_start(self: threading.Thread, *args: Any, **kwargs: Any) -> None:
        nonlocal start_calls
        start_calls += 1
        real_start(self, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", spy_start)
    # A monkeypatch context restores the real worker wakeup before the test
    # ends, so the teardown reset can wake and join the worker thread.
    with monkeypatch.context() as mp:
        mp.setattr(gc_policy, "_histogram_wakeup", fake_wakeup)
        ticks = iter([1_000_000_000, 2_300_000_000])  # 1.3 s pause
        mp.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
        with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
            gc_policy._slow_gc_callback("start", {"generation": 2})
            gc_policy._slow_gc_callback(
                "stop", {"generation": 2, "collected": 7, "uncollectable": 0}
            )
    # The stop callback only stores a request and wakes the worker: no heap
    # walk, and no thread start (Thread.start() waited ~28 ms for the new
    # thread's first gc.get_objects() GIL slice at a 1.5 M-object heap).
    assert get_objects_calls == 0
    assert start_calls == 0
    assert fake_wakeup.set_calls == 1
    assert gc_policy._histogram_request == (1300.0, 2, threading.get_ident())
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "elapsed=1300.0ms" in msg
    assert "tracked=" not in msg


def test_histogram_walk_is_bounded_sampled_and_cooldown_throttled(
    _reset_gc_policy: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        gc_policy.tune_serve_gc(
            slow_pause_ms=250.0,
            histogram_ms=1_000.0,
            histogram_cooldown_s=300.0,
            histogram_sample_max=400,
        )
        is True
    )
    heap = [{"n": i} for i in range(1_200)]
    get_objects_calls = 0
    real_get_objects = gc.get_objects

    def spy_get_objects(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal get_objects_calls
        get_objects_calls += 1
        return real_get_objects(*args, **kwargs)

    monkeypatch.setattr(gc_policy.gc, "get_objects", spy_get_objects)
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._log_heap_histogram(1_200.0, 2, 7)
    assert get_objects_calls == 1
    line = caplog.records[-1].getMessage()
    tracked = int(line.split("tracked=")[1].split()[0])
    sampled = int(line.split("sampled=")[1].split()[0])
    assert tracked > 400
    assert 0 < sampled <= 400
    assert f"pid={os.getpid()}" in line and "tid=7" in line and "frozen=" in line
    assert "top=" in line and "dict=" in line

    # A second >= 1 s pause inside the 300 s cooldown skips the O(heap) walk.
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._log_heap_histogram(1_300.0, 2, 7)
    assert get_objects_calls == 1
    assert "slow GC heap histogram: skipped (cooldown=300s" in caplog.records[-1].getMessage()

    # Once the window elapses a walk runs again.
    monkeypatch.setattr(gc_policy, "_histogram_last_walk", time.monotonic() - 301.0)
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._log_heap_histogram(1_400.0, 2, 7)
    assert get_objects_calls == 2
    assert "tracked=" in caplog.records[-1].getMessage()
    del heap


def test_histogram_worker_walks_heap_off_callback_for_slow_pause(
    _reset_gc_policy: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gc_policy.GC_HISTOGRAM_ENV, "1")
    assert (
        gc_policy.tune_serve_gc(
            slow_pause_ms=250.0,
            histogram_ms=1_000.0,
            histogram_cooldown_s=0.0,
            histogram_sample_max=500,
        )
        is True
    )
    worker = gc_policy._histogram_worker_thread
    assert worker is not None and worker.is_alive()
    ticks = iter([5_000_000_000, 6_300_000_000])  # 1.3 s pause
    monkeypatch.setattr(gc_policy.time, "perf_counter_ns", lambda: next(ticks))
    histogram_line = ""
    with caplog.at_level(logging.WARNING, logger="local_operator.gc_policy"):
        gc_policy._slow_gc_callback("start", {"generation": 2})
        gc_policy._slow_gc_callback("stop", {"generation": 2, "collected": 3, "uncollectable": 0})
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            for record in caplog.records:
                message = record.getMessage()
                if "slow GC heap histogram: " in message and "skipped" not in message:
                    histogram_line = message
                    break
            if histogram_line:
                break
            time.sleep(0.01)
    assert histogram_line, [r.getMessage() for r in caplog.records]
    assert "elapsed=1300.0ms" in histogram_line
    assert "tracked=" in histogram_line
    assert "sampled=" in histogram_line
    assert "top=" in histogram_line
    assert gc_policy._histogram_request is None


@pytest.mark.asyncio
async def test_runtime_process_warms_before_freeze_on_cold_and_skips_warm_on_standby(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import session_factory
    from local_operator.session.runtime import process as proc_mod
    from local_operator.session.runtime import serving as serving_mod

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_MOBILE_CHILD_CWD", str(tmp_path))
    monkeypatch.delenv("LOP_MOBILE_CHILD_RESUME", raising=False)
    monkeypatch.delenv("LOP_RUNTIME_GOAL_WAKE_DUE", raising=False)
    monkeypatch.setattr(proc_mod, "_install_sighup_ignore", lambda _loop: None)

    for already_warmed in (False, True):
        events: list[tuple[str, Any]] = []
        monkeypatch.setattr(session_factory, "_SESSION_IMPORTS_WARMED", already_warmed)

        def fake_warm(*, defer_mcp_sdk: bool = False) -> None:
            events.append(("warm", defer_mcp_sdk))
            session_factory.mark_session_imports_warmed()

        def fake_freeze(
            *, force: bool = False, thresholds: tuple[int, int, int] | None = None
        ) -> bool:
            del force
            events.append(("freeze", thresholds))
            return True

        class _StopAfterSpawn(RuntimeError):
            pass

        async def fake_spawn(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            events.append(("spawn", None))
            raise _StopAfterSpawn()

        monkeypatch.setattr(session_factory, "warm_session_imports", fake_warm)
        monkeypatch.setattr(gc_policy, "freeze_startup_heap", fake_freeze)
        monkeypatch.setattr(serving_mod, "spawn_owned_session", fake_spawn)

        rc = await proc_mod.amain()
        assert rc == 2
        if already_warmed:
            assert events == [
                ("freeze", gc_policy.RUNTIME_GC_THRESHOLDS),
                ("spawn", None),
            ]
        else:
            assert events == [
                ("warm", True),  # The SDK belongs to post-publication wiring.
                ("freeze", gc_policy.RUNTIME_GC_THRESHOLDS),
                ("spawn", None),
            ]


def test_exec_worker_freezes_only_workstream_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator import exec_session, exec_startup

    monkeypatch.setattr(exec_startup, "resolve_startup", lambda _parsed: None)

    async def fake_run_session(*_args: Any, **_kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(exec_session, "run_session", fake_run_session)

    # 1. One-shot exec worker: must NOT freeze.
    freeze_calls: list[tuple[int, int, int] | None] = []
    monkeypatch.setattr(
        gc_policy,
        "freeze_startup_heap",
        lambda *, force=False, thresholds=None: freeze_calls.append(thresholds) or True,
    )
    oneshot = exec_worker.build_parser().parse_args(["--prompt", "quick"])
    assert exec_worker.run(oneshot, session_factory=lambda: cast(Any, object())) == 0
    assert freeze_calls == []

    # 2. Long-lived --workstream worker: freezes with RUNTIME_GC_THRESHOLDS BEFORE session_factory.
    order: list[str] = []

    def spy_freeze(*, force: bool = False, thresholds: tuple[int, int, int] | None = None) -> bool:
        del force
        order.append("freeze")
        freeze_calls.append(thresholds)
        return True

    def factory() -> Any:
        order.append("factory")
        return object()

    monkeypatch.setattr(gc_policy, "freeze_startup_heap", spy_freeze)
    ws = exec_worker.build_parser().parse_args(["--prompt", "long", "--workstream"])
    assert exec_worker.run(ws, session_factory=factory) == 0
    assert freeze_calls == [gc_policy.RUNTIME_GC_THRESHOLDS]
    assert order == ["freeze", "factory"]


# ---------------------------------------------------------------------------
# B. FrontendStateStore 257-row identity reuse, mutate fast paths, usage cache
# ---------------------------------------------------------------------------


def _make_usage(receipt_count: int = 6) -> Usage:
    components = [
        Usage(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            input_tokens=400 + i,
            output_tokens=80,
        )
        for i in range(receipt_count)
    ]
    return Usage(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        input_tokens=sum(c.input_tokens for c in components),
        output_tokens=sum(c.output_tokens for c in components),
        context_tokens=8_000,
        cost_components=components,
    )


class _RosterComms:
    def __init__(self, live_ids: list[str], durable_nodes: list[SimpleNamespace]) -> None:
        self._nodes: dict[str, SimpleNamespace] = {}
        self.facts: dict[str, dict[str, Any]] = {}
        for jid in live_ids:
            self._nodes[jid] = SimpleNamespace(
                job_id=jid,
                label=f"live-{jid}",
                status="running",
                parent_job_id=None,
                session_id=f"sess-{jid}",
                session_dir=f"/tmp/sessions/sess-{jid}",
                launch_message_id=f"msg-{jid}",
                launch_prompts={f"msg-{jid}": f"Run {jid}"},
                attempt_aliases=(),
                live=True,
                prompt="do work",
                agent_role="coder",
                effort="medium",
                result_text="",
                error_text="",
            )
            self.facts[jid] = {
                "streaming": False,
                "queued_steers": 0,
                "input_ready": True,
                "paused": False,
            }
        for node in durable_nodes:
            self._nodes[node.job_id] = node
            self.facts[node.job_id] = {
                "streaming": False,
                "queued_steers": 0,
                "input_ready": False,
                "paused": False,
            }
        self._durable = durable_nodes

    def node(self, job_id: str) -> SimpleNamespace | None:
        return self._nodes.get(job_id)

    def nodes(self) -> list[SimpleNamespace]:
        return list(self._nodes.values())

    def composer_facts(self, job_id: str, *, job: Any = None) -> dict[str, Any]:
        del job
        return dict(self.facts.get(job_id, {}))


def test_frontend_state_257_row_identity_reuse_and_invalidation() -> None:
    from local_operator.tools.builtin import TODO_STORE

    live_jobs = [
        SimpleNamespace(
            id=f"live-{i}",
            type="task",
            label=f"live-{i}",
            status="running",
            prompt=f"prompt-{i}",
            result_text="",
            error_text="",
            trajectory=[
                {"type": "tool_execution_end", "tool_name": "bash", "delta": f"s{k}", "_lo_seq": k}
                for k in range(1, 25 if i == 0 else 5)
            ],
            usage=_make_usage(4),
            descendant_usage=[
                Usage(provider="anthropic", model_id="claude-sonnet-4-6", input_tokens=100),
                Usage(provider="anthropic", model_id="claude-sonnet-4-6", input_tokens=200),
            ],
            projection_revision=1,
            model_label="claude-sonnet-4-6",
            context_window=200_000,
            start_time=1_000.0 + i,
            started_at=1_000.0 + i,
            settled_at=None,
            restored=False,
        )
        for i in range(17)
    ]
    durable_nodes = [
        SimpleNamespace(
            job_id=f"durable-{i}",
            label=f"durable-{i}",
            status="completed",
            parent_job_id=None,
            session_id=f"dsess-{i}",
            session_dir=f"/tmp/sessions/dsess-{i}",
            launch_message_id=f"dmsg-{i}",
            launch_prompts={f"dmsg-{i}": f"Historical {i}"},
            attempt_aliases=(),
            live=False,
            prompt=f"Durable {i}",
            agent_role="coder",
            effort="medium",
            result_text=f"done-{i}",
            error_text="",
        )
        for i in range(240)
    ]
    comms = _RosterComms([j.id for j in live_jobs], durable_nodes)
    session = SimpleNamespace(
        jobs=SimpleNamespace(list=lambda: live_jobs),
        _subagent_comms=comms,
        model=None,
    )
    store = FrontendStateStore(FrontendSessionState(session_id="parent", epoch="phase9"))
    store.refresh_jobs(session)
    assert len(store._state.jobs) == 257

    before = store._state.jobs
    # Mutate ONLY live-0 (1 trajectory append + revision bump).
    live_jobs[0].trajectory.append(
        {"type": "tool_execution_end", "tool_name": "bash", "delta": "new", "_lo_seq": 99}
    )
    live_jobs[0].projection_revision += 1

    with (
        patch.object(fs, "_with_lineage", wraps=fs._with_lineage) as with_lineage,
        patch.object(fs, "_freeze_job", wraps=fs._freeze_job) as freeze_job,
        patch.object(fs, "_jobs_equal", wraps=fs._jobs_equal) as jobs_equal,
    ):
        update = store.refresh_jobs(session)

    assert update is not None
    after = store._state.jobs
    assert len(after) == 257
    assert after[0] is not before[0]
    assert all(a is b for a, b in zip(after[1:], before[1:], strict=True))
    assert with_lineage.call_count == 1
    # Only the 1 changed live row was rebuilt (base + stamped); never all 257 rows.
    assert freeze_job.call_count <= 2
    assert jobs_equal.call_count == 0
    assert update.job_trajectory_appends == {
        "live-0": [
            {"type": "tool_execution_end", "tool_name": "bash", "delta": "new", "_lo_seq": 99}
        ]
    }
    assert update.job_trajectory_replacements == []

    # Invalidating a comms-only durable node rebuilds ONLY that row.
    before2 = store._state.jobs
    durable_nodes[5].result_text = "amended"
    with patch.object(fs, "_with_lineage", wraps=fs._with_lineage) as with_lineage2:
        update2 = store.refresh_jobs(session)
    assert update2 is not None
    assert with_lineage2.call_count == 1
    by_id = {job.id: job for job in store._state.jobs}
    assert by_id["durable-5"].result_text == "amended"
    assert sum(1 for a, b in zip(store._state.jobs, before2) if a is not b) == 1

    # Invalidating a live child's composer_facts or TODO_STORE rebuilds ONLY that row.
    before3 = store._state.jobs
    comms.facts["live-2"]["paused"] = True
    TODO_STORE["sess-live-2"] = [{"name": "Plan", "items": [{"text": "step", "status": "pending"}]}]
    try:
        with patch.object(fs, "_with_lineage", wraps=fs._with_lineage) as with_lineage3:
            update3 = store.refresh_jobs(session)
        assert update3 is not None
        assert with_lineage3.call_count == 1
        by_id3 = {job.id: job for job in store._state.jobs}
        assert by_id3["live-2"].paused is True
        assert by_id3["live-2"].todos is not None
        assert by_id3["live-2"].todos[0]["name"] == "Plan"
        assert sum(1 for a, b in zip(store._state.jobs, before3) if a is not b) == 1
    finally:
        TODO_STORE.pop("sess-live-2", None)

    # Removing a comms-only node evicts it from _comms_node_rows.
    removed = durable_nodes.pop()
    comms._nodes.pop(removed.job_id)
    store.refresh_jobs(session)
    assert removed.job_id not in store._comms_node_rows._by_job


def test_capped_overlap_tail_identity_and_value_fallback() -> None:
    frozen_rows = tuple(
        fs._freeze_row({"type": "notice", "n": i, TRAJECTORY_SEQ_KEY: i + 1})
        for i in range(TRAJECTORY_CAP + 1)
    )
    old = fs._FrozenSequence(frozen_rows[:TRAJECTORY_CAP])
    rotated_same_identity = fs._FrozenSequence(frozen_rows[1:])
    tail = fs._capped_overlap_tail(old, rotated_same_identity)
    assert tail is not None
    assert len(tail) == 1 and tail[0] is frozen_rows[-1]

    # Distinct equal dicts still succeed via value-equality fallback.
    cloned_head = [
        {"type": "notice", "n": i, TRAJECTORY_SEQ_KEY: i + 1} for i in range(1, TRAJECTORY_CAP + 1)
    ]
    tail2 = fs._capped_overlap_tail(old, cloned_head)
    assert tail2 == [
        {"type": "notice", "n": TRAJECTORY_CAP, TRAJECTORY_SEQ_KEY: TRAJECTORY_CAP + 1}
    ]


def test_folded_usage_cache_weakref_lifecycle_and_copy_isolation() -> None:
    job = fs._freeze_job(
        JobState(
            id="u1",
            type="task",
            status="running",
            usage=_make_usage(6),
            descendant_usage=[
                FrontendUsage(provider="anthropic", model_id="claude-sonnet-4-6", input_tokens=150),
                FrontendUsage(provider="anthropic", model_id="claude-sonnet-4-6", input_tokens=250),
            ],
        )
    )
    assert isinstance(job.usage, fs._FrozenUsage)
    usage_id = id(job.usage)
    desc_key = tuple(id(item) for item in job.descendant_usage)

    with patch.object(fs, "_folded_components", wraps=fs._folded_components) as fold_spy:
        first = fs._job_summary(job, fold_usage=True)
        second = fs._job_summary(job, fold_usage=True)
        # First call folds usage + descendant_usage (2 calls); second hits weakref caches (0 more).
        assert fold_spy.call_count == 2
        assert first == second

    # Mutating the returned dict/list must NOT poison cached wire values.
    first["usage"]["cost_components"][0]["input_tokens"] = 999_999
    first["descendant_usage"][0]["input_tokens"] = 888_888
    third = fs._job_summary(job, fold_usage=True)
    assert third["usage"]["cost_components"][0]["input_tokens"] != 999_999
    assert third["descendant_usage"][0]["input_tokens"] == 400
    assert usage_id in fs._FOLDED_USAGE_CACHE
    assert desc_key in fs._FOLDED_DESCENDANT_CACHE

    # Dropping all strong references (including the spy's recorded call_args)
    # evicts both weakref caches automatically.
    fold_spy.reset_mock()
    del job, first, second, third, fold_spy
    gc.collect()
    assert usage_id not in fs._FOLDED_USAGE_CACHE
    assert desc_key not in fs._FOLDED_DESCENDANT_CACHE


def test_mutate_skips_json_value_on_unchanged_fields_and_refresh_jobs_omits_unchanged_spend() -> (
    None
):
    channels = FrontendSpendChannels(
        version=1,
        tracked=True,
        total_micro=125_000,
        knowledge=CostKnowledge.EXACT,
        by_basis={"billed": 125_000},
    )
    store = FrontendStateStore(
        FrontendSessionState(
            session_id="spend-test",
            epoch="e1",
            subagent_cost=0.125,
            subagent_cost_knowledge=CostKnowledge.EXACT,
            child_costs={"j1": 0.125},
            spend_channels=channels,
            wakes=[],
        )
    )
    # Passing equal copies of scalar, Enum, flat scalar dict, empty list, and
    # FrontendSpendChannels must not invoke _json_value().
    with patch.object(fs, "_json_value", wraps=fs._json_value) as json_val:
        res = store.mutate(
            subagent_cost=float("0.125"),
            subagent_cost_knowledge=CostKnowledge.EXACT,
            child_costs={"j1": 0.125},
            spend_channels=channels.model_copy(deep=True),
            wakes=[],
        )
    assert res is None
    assert json_val.call_count == 0

    # refresh_jobs() omits unchanged child_costs and spend_channels from mutate().
    session = SimpleNamespace(jobs=SimpleNamespace(list=lambda: []), _subagent_comms=None)
    recorded_kwargs: list[dict[str, Any]] = []
    real_mutate = store.mutate

    def spy_mutate(**kwargs: Any) -> Any:
        recorded_kwargs.append(dict(kwargs))
        return real_mutate(**kwargs)

    with (
        patch.object(store, "_channels_change", return_value={"spend_channels": channels}),
        patch.object(store, "mutate", side_effect=spy_mutate),
    ):
        store.refresh_jobs(session)

    assert len(recorded_kwargs) == 1
    assert "child_costs" not in recorded_kwargs[0]
    assert "spend_channels" not in recorded_kwargs[0]

    # When spend_channels moves, refresh_jobs() includes it immediately.
    moved_channels = channels.model_copy(update={"total_micro": 250_000})
    recorded_kwargs.clear()
    with (
        patch.object(store, "_channels_change", return_value={"spend_channels": moved_channels}),
        patch.object(store, "mutate", side_effect=spy_mutate),
    ):
        store.refresh_jobs(session)
    assert recorded_kwargs[0]["spend_channels"] == moved_channels
    assert store._state.spend_channels is not None
    assert store._state.spend_channels.total_micro == 250_000


# ---------------------------------------------------------------------------
# C. WIP checkpointer non-git fast path, cleanup hoisting, projection & server
# ---------------------------------------------------------------------------


def test_wip_checkpoint_non_git_zero_subprocesses_and_git_init_recovery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    workspace = tmp_path / "plain-workspace"
    workspace.mkdir()
    child_dir = tmp_path / "child"
    child_dir.mkdir()
    assert _has_git_ancestor(workspace) is False

    cp = WipCheckpointer(workspace, child_dir, "job-nongit", "coder", interval_s=0.0)
    with (
        patch("local_operator.harness.wip_checkpoint.subprocess.run") as run_spy,
        caplog.at_level(logging.DEBUG, logger="local_operator.harness.wip_checkpoint"),
    ):
        first = cp.snapshot(force=True)
        assert first.get("skipped") == "not a git repository"
        assert cp.path.exists()
        first_stat = cp.path.stat()

        for _ in range(10):
            again = cp.snapshot(force=True)
            assert again is first

        assert run_spy.call_count == 0
        assert cp.path.stat().st_ino == first_stat.st_ino
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        debug_msgs = [
            r
            for r in caplog.records
            if r.levelno == logging.DEBUG and "not a git repository" in r.getMessage()
        ]
        assert len(debug_msgs) == 1

    # Subagent runs `git init` later -> automatic recovery without recreating checkpointer.
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }
    subprocess.run(["git", "-C", str(workspace), "init"], env=env, check=True, capture_output=True)
    (workspace / "hello.txt").write_text("created after init\n", encoding="utf-8")
    assert _has_git_ancestor(workspace) is True

    recovered = cp.snapshot(force=True)
    assert recovered.get("commit")
    assert "skipped" not in recovered
    assert cp._not_a_git_repo is False
    assert cp.root is not None


def test_wip_checkpoint_broken_dotgit_rc128_latches_without_warning_spam(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    broken = tmp_path / "broken-git"
    broken.mkdir()
    (broken / ".git").write_text("gitdir: /nonexistent/path\n", encoding="utf-8")
    child_dir = tmp_path / "child"
    child_dir.mkdir()

    cp = WipCheckpointer(broken, child_dir, "job-rc128", "coder", interval_s=0.0)
    real_run = subprocess.run
    spawn_count = 0

    def counting_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawn_count
        spawn_count += 1
        return real_run(*args, **kwargs)

    with (
        patch("local_operator.harness.wip_checkpoint.subprocess.run", side_effect=counting_run),
        caplog.at_level(logging.DEBUG, logger="local_operator.harness.wip_checkpoint"),
    ):
        res1 = cp.snapshot(force=True)
        assert res1.get("skipped")
        assert cp._not_a_git_repo is True
        first_spawns = spawn_count
        assert first_spawns == 1
        for _ in range(5):
            assert cp.snapshot(force=True) is res1
        assert spawn_count == first_spawns
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_wip_checkpoint_restored_non_git_skip_receipt_spawns_zero_git(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    workspace = tmp_path / "restored-plain"
    workspace.mkdir()
    child_dir = tmp_path / "child-restored"
    child_dir.mkdir()

    # Initial checkpointer writes a non-git skipped receipt (persisting root=cwd).
    first_cp = WipCheckpointer(workspace, child_dir, "job-restored-nongit", "coder", interval_s=0.0)
    assert first_cp.snapshot(force=True).get("skipped") == "not a git repository"
    assert first_cp.path.exists()

    # Restoring a new WipCheckpointer loads ``root = Path(saved["root"])`` (non-None),
    # yet must keep ``_git_root_verified=False`` and spawn zero git subprocesses on snapshot().
    restored = WipCheckpointer(workspace, child_dir, "job-restored-nongit", "coder", interval_s=0.0)
    assert restored.root == workspace
    assert restored._git_root_verified is False

    with (
        patch("local_operator.harness.wip_checkpoint.subprocess.run") as run_spy,
        caplog.at_level(logging.DEBUG, logger="local_operator.harness.wip_checkpoint"),
    ):
        for _ in range(5):
            res = restored.snapshot(force=True)
            assert res.get("skipped") == "not a git repository"
        assert run_spy.call_count == 0
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_cleanup_temporary_pass_hoists_single_project_registry_lookup(
    tmp_path: Path, _cleanup_shared_project_registries: None
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    cleanup.mark_store(sessions_dir)

    now = 1_000_000_000.0
    idle_s = 60 * 60.0
    session_ids = [f"{i:012x}" for i in range(1, 11)]
    linked_id = session_ids[0]

    for sid in session_ids:
        sdir = sessions_dir / sid
        sdir.mkdir()
        tp = sdir / "transcript.jsonl"
        tp.write_text('{"type":"message"}\n', encoding="utf-8")
        os.utime(tp, (now - idle_s, now - idle_s))
        assert temp.write_mark(tmp_path, sid, True, by="cli", now=now - idle_s).ok

    # Create a project linked to linked_id AFTER marking (simulating a pre-existing link
    # on disk), so cleanup must hold linked_id and expire the other 9.
    reg = ProjectRegistry(tmp_path)
    proj = reg.create_project(ProjectEdit(name="alpha"))
    row_path = tmp_path / "projects" / f"{proj.id}.json"
    raw = json.loads(row_path.read_text(encoding="utf-8"))
    raw["sessions"] = [linked_id]
    row_path.write_text(json.dumps(raw), encoding="utf-8")

    # Warm the shared registry once, then verify run_temporary_pass does 1 lookup
    # across all 10 marked sessions and constructs 0 new ProjectRegistry instances.
    shared = inbox_items.shared_project_registry(tmp_path)
    with (
        patch.object(shared, "registry_for_read", wraps=shared.registry_for_read) as read_spy,
        patch.object(ProjectRegistry, "__init__", wraps=ProjectRegistry.__init__) as init_spy,
    ):
        policy = cleanup.CleanupPolicy(
            enabled=False, delegated_enabled=False, temporary_idle_minutes=30
        )
        result = cleanup.run_temporary_pass(tmp_path, policy, actor="test", now=now)

    assert read_spy.call_count == 1
    assert init_spy.call_count == 0
    assert result.held == {linked_id: "linked"}
    assert set(result.expired) == set(session_ids[1:])

    # Standalone _temporary_extra_hold backward compatibility (without project_registry arg).
    hold = cleanup._temporary_extra_hold(
        sessions_dir / linked_id,
        tmp_path,
        now,
        activity=now - idle_s,
        attention={},
        attention_failed=False,
        pinned=frozenset(),
    )
    assert hold == "linked"

    # temporary._linked_to_project reuses the shared registry (0 new ProjectRegistry)
    # and observes freshly linked sessions immediately.
    fresh_id = "f" * 12
    (sessions_dir / fresh_id).mkdir()
    assert temp._linked_to_project(tmp_path, fresh_id) is False
    reg.link_session(proj.id, fresh_id)
    with patch.object(ProjectRegistry, "__init__", wraps=ProjectRegistry.__init__) as temp_init_spy:
        assert temp._linked_to_project(tmp_path, fresh_id) is True
    assert temp_init_spy.call_count == 0


def test_projection_cap_measures_frame_once_and_subtree_bytes_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Under-cap frame (large enough to bypass _frame_skips_measurement):
    #    1x _frame_bytes, 0x _subtree_bytes.
    under_cap = SessionProjection(session_id="s-under", pid=1, kind="tui")
    for i in range(40):
        under_cap.subagents.append(
            SubagentRow(job_id=f"j-{i}", label=f"child-{i}", prompt="p" * 200, status="running")
        )
    frame_calls = 0
    subtree_keys: list[Any] = []
    real_frame_bytes = proj_mod._frame_bytes
    real_subtree_bytes = proj_mod._subtree_bytes

    def spy_frame_bytes(data: dict[str, Any]) -> int:
        nonlocal frame_calls
        frame_calls += 1
        return real_frame_bytes(data)

    def spy_subtree_bytes(value: Any) -> int:
        subtree_keys.append(type(value))
        return real_subtree_bytes(value)

    monkeypatch.setattr(proj_mod, "_frame_bytes", spy_frame_bytes)
    monkeypatch.setattr(proj_mod, "_subtree_bytes", spy_subtree_bytes)

    _, degraded = proj_mod.cap_projection_frame(under_cap, cap_bytes=700_000)
    assert degraded is False
    assert frame_calls == 1
    assert subtree_keys == []

    # 2. Over-cap frame that fits after Tier 1 (subagents preview trim):
    #    still 1x _frame_bytes (not 2x!), and ONLY subagents measured via _subtree_bytes
    #    (never transcript or pending!).
    tier1_only = SessionProjection(session_id="s-tier1", pid=1, kind="tui")
    for i in range(25):
        tier1_only.subagents.append(
            SubagentRow(
                job_id=f"j-{i}",
                label=f"child-{i}",
                prompt="P" * 4_000,
                result_text="R" * 4_000,
                status="running",
            )
        )
    tier1_only.pending = PendingRequest(request_id="req1", kind="ask", title="Pending", detail="d")
    tier1_only.transcript.append(TranscriptEntry(id="t0", kind="assistant", text="hello"))

    frame_calls = 0
    measured_values: list[Any] = []

    def spy_subtree_values(value: Any) -> int:
        measured_values.append(value)
        return real_subtree_bytes(value)

    monkeypatch.setattr(proj_mod, "_subtree_bytes", spy_subtree_values)
    capped, degraded2 = proj_mod.cap_projection_frame(tier1_only, cap_bytes=80_000)
    assert degraded2 is True
    assert frame_calls == 1
    # Only subagents baseline + post-Tier-1 subagents measured (2 calls, never 40+ top-level keys).
    assert len(measured_values) == 2
    assert real_frame_bytes(capped) <= 80_000


@pytest.mark.asyncio
async def test_runtime_server_watch_gated_welcome_offloop_and_frame_cap_warned_latch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = RuntimeServer.__new__(RuntimeServer)
    sent: list[dict[str, Any]] = []

    async def fake_send(_conn: Any, frame: dict[str, Any]) -> None:
        sent.append(frame)

    seed = SessionProjection(
        session_id="sess-watch",
        pid=42,
        kind="tui",
        conversation_name="Watch Test",
        model_label="claude-sonnet-4-6",
        transcript=[TranscriptEntry(id="t1", kind="assistant", text="live reply")],
        pending=PendingRequest(request_id="req-1", kind="ask", title="Approve?", detail="d"),
    )
    srv._send_to = fake_send  # type: ignore[method-assign]
    srv._record = cast(
        Any,
        SimpleNamespace(
            session_id="sess-watch",
            pid=42,
            kind="tui",
            conversation_name="Watch Test",
            cwd="/tmp",
            model_label="claude-sonnet-4-6",
            busy=False,
            pending=None,
            jobs_running=0,
            subagents_running=0,
            subagents_queued=0,
        ),
    )
    srv._projection_sink = None
    srv._handle = cast(Any, SimpleNamespace(session_projection_seed=seed))
    srv._operator_cap = None
    srv._frame_cap_warned = False
    srv._switch_revision = 0
    srv._clients = {}
    srv.phone_watchers = 0
    srv._republish_identity = lambda: None  # type: ignore[method-assign]

    payload_threads: list[int] = []

    def spy_payload() -> dict[str, Any]:
        payload_threads.append(threading.get_ident())
        return {"op": "projection", "data": seed.to_json()}

    srv._projection_payload = spy_payload  # type: ignore[method-assign]
    loop_thread = threading.get_ident()

    # 1. Watch-gated daemon (even at phone_watchers == 0) MUST still receive a
    #    full non-blank projection welcome (preserving transcript/pending/asks)
    #    built OFF the event loop via asyncio.to_thread.
    w_gated = types.SimpleNamespace()
    conn_gated = _ClientConn(writer=cast(Any, w_gated), kind="daemon", watch_gated_projections=True)
    await srv._push_to(conn_gated)
    assert len(sent) == 1
    assert sent[0]["op"] == "projection"
    assert sent[0]["data"]["session_id"] == "sess-watch"
    assert sent[0]["data"]["transcript"][0]["text"] == "live reply"
    assert sent[0]["data"]["pending"]["request_id"] == "req-1"
    assert len(payload_threads) == 1
    assert payload_threads[0] != loop_thread

    # 2. Full-TUI/desktop attach (wants_events & wants_frontend) still gets slim
    #    welcome on the loop with ZERO _projection_payload calls.
    sent.clear()
    payload_threads.clear()
    w_tui = types.SimpleNamespace()
    conn_tui = _ClientConn(
        writer=cast(Any, w_tui), kind="attach", wants_events=True, wants_frontend=True
    )
    await srv._push_to(conn_tui)
    assert len(sent) == 1
    assert sent[0]["op"] == "welcome"
    assert sent[0]["data"]["session_id"] == "sess-watch"
    assert payload_threads == []

    # 3. _frame_cap_warned stays latched across unwatched pushes (not recipients)
    #    and resets only once cap_projection_frame reports not degraded.
    payload_method = RuntimeServer._projection_payload.__get__(srv, RuntimeServer)
    srv._projection_payload = payload_method  # type: ignore[method-assign]
    monkeypatch.setattr(
        proj_mod,
        "cap_projection_frame",
        lambda _proj, **_kw: (seed.to_json(), True),
    )
    srv._clients = {id(w_gated): conn_gated}
    srv.phone_watchers = 1
    await srv._push()
    assert srv._frame_cap_warned is True

    # Unwatched push (not recipients) MUST NOT prematurely clear _frame_cap_warned.
    srv.phone_watchers = 0
    await srv._push()
    assert srv._frame_cap_warned is True

    # When frame is no longer degraded, _frame_cap_warned resets cleanly.
    monkeypatch.setattr(
        proj_mod,
        "cap_projection_frame",
        lambda _proj, **_kw: (seed.to_json(), False),
    )
    srv.phone_watchers = 1
    await srv._push()
    assert srv._frame_cap_warned is False
