"""Phase 7 regression tests: MainThread store.state stalls, delta bounding, and open-path fixes."""

from __future__ import annotations

import asyncio
import copy
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import Mock

import pytest

from local_operator.harness.types import ModelSpec, Usage
from local_operator.server import serve_qos
from local_operator.server.utils import desktop_sessions as ds
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    OpenFrameTiming,
    shutdown_snapshot_pool,
)
from local_operator.session import compression
from local_operator.session import frontend_state as fs
from local_operator.session import index_read_model
from local_operator.session.attached import AttachedSession, MoveIndeterminate
from local_operator.session.frontend_state import (
    JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS,
    JOB_LAUNCH_PROMPT_WIRE_CHARS,
    JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS,
    JOB_LAUNCH_PROMPTS_MAX,
    JOB_TEXT_FLOOR_CHARS,
    JOB_TEXT_FRAME_BUDGET_CHARS,
    FrontendSessionState,
    FrontendStateStore,
    FrontendUpdate,
    JobState,
    _delta_rows_already_bounded,
    _wire_launch_prompts,
    bound_delta_rows_in_place,
)


def _sample_jobs(count: int = 4) -> list[JobState]:
    return [
        JobState(
            id=f"job-{i}",
            type="task",
            label=f"worker-{i}",
            status="running" if i % 2 == 0 else "completed",
            prompt=f"prompt-{i}",
            result_text=f"result-{i}",
        )
        for i in range(count)
    ]


def _make_attached(
    tmp_path: Path,
    *,
    session_id: str = "s1",
    streaming: bool = True,
    cwd: str | None = None,
    jobs: list[JobState] | None = None,
    last_turn_outcome: Literal["completed", "aborted", "error", ""] = "",
    last_turn_cut_off: str = "",
    sequence: int = 7,
) -> tuple[AttachedSession, FrontendStateStore]:
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id=session_id,
        takeover_factory=ds._no_takeover,
        surface="desktop",
    )
    state = FrontendSessionState(
        session_id=session_id,
        epoch="e1",
        sequence=sequence,
        cwd=cwd or str(tmp_path),
        streaming=streaming,
        jobs=jobs if jobs is not None else _sample_jobs(),
        last_turn_outcome=last_turn_outcome,
        last_turn_cut_off=last_turn_cut_off,
    )
    remote._install_frontend(state)
    store = remote._frontend_store
    assert store is not None
    return remote, store


def _spy_clones(monkeypatch: pytest.MonkeyPatch, store: FrontendStateStore) -> dict[str, int]:
    counts = {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}
    orig_public = FrontendStateStore._public_state
    orig_freeze = store._freeze_for_install
    orig_rebuild = store._rebuild_derived

    def wrapped_public(state: FrontendSessionState) -> FrontendSessionState:
        counts["public_state"] += 1
        return orig_public(state)

    def wrapped_freeze(state: FrontendSessionState) -> FrontendSessionState:
        counts["freeze_for_install"] += 1
        return orig_freeze(state)

    def wrapped_rebuild(state: FrontendSessionState) -> None:
        counts["rebuild_derived"] += 1
        orig_rebuild(state)

    monkeypatch.setattr(FrontendStateStore, "_public_state", staticmethod(wrapped_public))
    monkeypatch.setattr(store, "_freeze_for_install", wrapped_freeze)
    monkeypatch.setattr(store, "_rebuild_derived", wrapped_rebuild)
    return counts


# ---------------------------------------------------------------------------
# 1. patch_scalars + all 6 MainThread store.state stall sites
# ---------------------------------------------------------------------------


def test_patch_scalars_updates_without_cloning_or_refreezing_and_enforces_whitelist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FrontendStateStore(
        FrontendSessionState(
            session_id="s1",
            epoch="e1",
            sequence=11,
            cwd=str(tmp_path),
            streaming=True,
            jobs=_sample_jobs(5),
        )
    )
    seen: list[FrontendUpdate] = []
    store.subscribe(seen.append)
    counts = _spy_clones(monkeypatch, store)

    before = store.state_reference()
    before_jobs = before.jobs

    # Non-whitelisted fields must be rejected before any lock/mutation.
    for forbidden in ("jobs", "usage_components", "live_events", "attention", "sequence"):
        with pytest.raises(ValueError, match="patch_scalars"):
            cast(Any, store).patch_scalars(**{forbidden: []})

    # Matching values -> no-op, 0 allocations, 0 notifications even with notify=True.
    assert store.patch_scalars(streaming=True, notify=True) is False
    assert store.state_reference() is before
    assert seen == []

    # Silent scalar patch -> preserves frozen jobs identity and sequence, 0 clones/freezes.
    assert store.patch_scalars(streaming=False, notify=False) is True
    after_silent = store.state_reference()
    assert after_silent is not before
    assert after_silent.streaming is False
    assert after_silent.sequence == 11
    assert after_silent.jobs is before_jobs
    assert seen == []

    # Notifying scalar patch -> fans out snapshot with preserved sequence, 0 clones/freezes.
    next_cwd = str(tmp_path / "moved")
    assert store.patch_scalars(cwd=next_cwd, notify=True) is True
    after_notify = store.state_reference()
    assert after_notify.cwd == next_cwd
    assert after_notify.sequence == 11
    assert after_notify.jobs is before_jobs
    assert len(seen) == 1
    assert seen[0].sequence == 11
    assert seen[0].changes["cwd"] == next_cwd

    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}


def test_drop_liveness_claim_zero_clones_and_preserves_silent_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, store = _make_attached(tmp_path, streaming=True, sequence=9)
    remote._streaming = True
    seen: list[FrontendUpdate] = []
    store.subscribe(seen.append)
    counts = _spy_clones(monkeypatch, store)
    jobs_before = store.state_reference().jobs

    remote._drop_liveness_claim()

    assert remote._streaming is False
    assert store.state_reference().streaming is False
    assert store.state_reference().sequence == 9
    assert store.state_reference().jobs is jobs_before
    assert seen == []
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}

    # Calling again when already idle stays a 0-clone no-op.
    remote._drop_liveness_claim()
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}


def test_publish_working_directory_zero_clones_both_callback_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. TUI path (callback=None): notifies store subscribers, 0 deep clones/freezes.
    remote, store = _make_attached(tmp_path, streaming=False, sequence=5)
    seen: list[FrontendUpdate] = []
    store.subscribe(seen.append)
    counts = _spy_clones(monkeypatch, store)

    new_cwd = str(tmp_path / "tui-moved")
    remote._publish_working_directory(new_cwd)

    assert store.state_reference().cwd == new_cwd
    assert store.state_reference().sequence == 5
    assert len(seen) == 1
    assert seen[0].changes["cwd"] == new_cwd
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}

    # 2. Desktop host path (callback installed): silent locally, invokes callback, 0 clones.
    seen.clear()
    cb_calls: list[str] = []
    remote.set_local_cwd_callback(cb_calls.append)
    desktop_cwd = str(tmp_path / "desktop-moved")
    remote._publish_working_directory(desktop_cwd)

    assert store.state_reference().cwd == desktop_cwd
    assert seen == []
    assert cb_calls == [desktop_cwd]
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}

    # 3. Failing desktop callback still raises MoveIndeterminate.
    def fail_cb(_cwd: str) -> None:
        raise RuntimeError("repaint failed")

    remote.set_local_cwd_callback(fail_cb)
    with pytest.raises(MoveIndeterminate):
        remote._publish_working_directory(str(tmp_path / "desktop-failed"))
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}


def test_install_frontend_epoch_check_and_settle_suspect_turn_skip_public_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, store = _make_attached(
        tmp_path,
        streaming=False,
        last_turn_outcome="error",
        last_turn_cut_off="owner died mid-turn",
    )
    counts = _spy_clones(monkeypatch, store)

    # _install_frontend checks epoch via state_reference() (0 _public_state calls).
    remote._install_frontend(
        FrontendSessionState(
            session_id="s1",
            epoch="e2",
            sequence=1,
            cwd=str(tmp_path),
            last_turn_outcome="error",
            last_turn_cut_off="owner died mid-turn",
        )
    )
    assert counts["public_state"] == 0

    # _settle_suspect_turn reads outcome and cut_off from one state_reference().
    ended: list[tuple[bool, str | None]] = []
    monkeypatch.setattr(
        remote,
        "_end_turn_locally",
        lambda *, direct, aborted, error, force: ended.append((aborted, error)),
    )
    remote._suspect_generation = 1
    remote._streaming = False
    remote._settle_suspect_turn()
    assert ended == [(False, "owner died mid-turn")]
    assert counts["public_state"] == 0


@pytest.mark.asyncio
async def test_switch_on_owner_error_recovery_uses_notify_current_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, store = _make_attached(tmp_path, streaming=False, sequence=12)
    seen: list[FrontendUpdate] = []
    store.subscribe(seen.append)
    counts = _spy_clones(monkeypatch, store)
    notices: list[Any] = []
    monkeypatch.setattr(remote, "_deliver", notices.append)

    model = ModelSpec(provider="openai", model_id="gpt-5")

    class _ConnErrorClient:
        async def set_model(self, *_a: Any, **_kw: Any) -> str:
            raise ConnectionError("lost socket")

    remote._switch_on_owner(_ConnErrorClient(), model, announce=False)  # type: ignore[arg-type]
    await asyncio.gather(*list(remote._switch_tasks))
    assert len(seen) == 1
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}

    class _RefuseClient:
        async def set_model(self, *_a: Any, **_kw: Any) -> str:
            raise ValueError("unknown model")

    remote._switch_on_owner(_RefuseClient(), model, announce=False)  # type: ignore[arg-type]
    await asyncio.gather(*list(remote._switch_tasks))
    assert len(seen) == 2
    assert len(notices) == 1
    assert counts == {"public_state": 0, "freeze_for_install": 0, "rebuild_derived": 0}

    # Test-double fallback when store lacks notify_current_snapshot.
    fallback_calls: list[Any] = []
    fake_state = SimpleNamespace(epoch="e1")
    remote._frontend_store = SimpleNamespace(  # type: ignore[assignment]
        state=fake_state,
        replace_and_notify=fallback_calls.append,
    )
    remote._switch_on_owner(_ConnErrorClient(), model, announce=False)  # type: ignore[arg-type]
    await asyncio.gather(*list(remote._switch_tasks))
    assert fallback_calls == [fake_state]


def test_roster_jobs_reads_canonical_state_without_public_state_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, store = _make_attached(tmp_path, jobs=_sample_jobs(6))
    counts = _spy_clones(monkeypatch, store)
    bridge = DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    bridge.remote = remote

    rows = bridge.roster_jobs()
    assert len(rows) == 6
    assert [row.id for row in rows] == [f"job-{i}" for i in range(6)]
    assert rows[0] is store.state_reference().jobs[0]
    assert counts["public_state"] == 0


# ---------------------------------------------------------------------------
# 2. _delta_rows_already_bounded, _wire_launch_prompts, and _frontend offload
# ---------------------------------------------------------------------------


def _run_unskipped_bound(rows: list[dict[str, Any]], *, roster_size: int) -> None:
    fs._bound_launch_prompts_across_jobs(rows)
    for summary in rows:
        fs._fold_job_usage_in_place(summary)
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // max(1, roster_size))
    for summary in rows:
        fs._bound_job_text_in_place(summary, share=text_share)
    for summary in rows:
        fs._elide_derivable_launch_id_in_place(summary)
    fs._bound_launch_ids_across_jobs(rows)
    for summary in rows:
        fs._elide_row_facts_in_place(summary)


def test_wire_launch_prompts_returns_clean_dict_by_identity_and_sanitizes_dirty() -> None:
    clean = {
        "subagent-launch:a1": "short prompt",
        "subagent-launch:a2": "x" * JOB_LAUNCH_PROMPT_WIRE_CHARS + "\u2026",
    }
    assert _wire_launch_prompts(clean) is clean

    dirty_ws = {"subagent-launch:a1": "  padded  "}
    sanitized_ws = _wire_launch_prompts(dirty_ws)
    assert sanitized_ws is not dirty_ws
    assert sanitized_ws == {"subagent-launch:a1": "padded"}

    oversized = {"subagent-launch:a1": "y" * (JOB_LAUNCH_PROMPT_WIRE_CHARS + 5)}
    assert _wire_launch_prompts(oversized) == {
        "subagent-launch:a1": "y" * JOB_LAUNCH_PROMPT_WIRE_CHARS + "\u2026"
    }

    too_many = {f"k{i}": f"p{i}" for i in range(JOB_LAUNCH_PROMPTS_MAX + 2)}
    trimmed = _wire_launch_prompts(too_many)
    assert len(trimmed) == JOB_LAUNCH_PROMPTS_MAX


def test_delta_rows_already_bounded_fast_path_and_byte_identical_oversized_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roster_size = 200
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // roster_size)
    already_bounded = [
        {
            "id": "j1",
            "type": "task",
            "prompt": "p" * text_share + "\u2026",
            "result_text": "short result",
            "error_text": "",
            "launch_message_id": "subagent-launch:prior-attempt",
            "launch_prompts": {"subagent-launch:prior-attempt": "clean prompt"},
            "usage": {"cost_components": [{"provider": "openai", "model_id": "gpt-5"}]},
            "descendant_usage": [{"provider": "openai", "model_id": "gpt-5"}],
            "requested_model_label": "openai/gpt-5",
            "cut_off_cause": "runtime-killed",
        },
        {
            "id": "j2",
            "type": "bash",
            "prompt": "echo ok",
            "result_text": "ok",
        },
    ]
    assert _delta_rows_already_bounded(already_bounded, roster_size=roster_size) is True

    # Prove bound_delta_rows_in_place takes the fast path without invoking any mutator.
    mutator_spy = Mock(side_effect=AssertionError("slow bounding path should not run"))
    monkeypatch.setattr(fs, "_bound_launch_prompts_across_jobs", mutator_spy)
    monkeypatch.setattr(fs, "_fold_job_usage_in_place", mutator_spy)
    monkeypatch.setattr(fs, "_bound_job_text_in_place", mutator_spy)
    monkeypatch.setattr(fs, "_elide_derivable_launch_id_in_place", mutator_spy)
    monkeypatch.setattr(fs, "_bound_launch_ids_across_jobs", mutator_spy)
    monkeypatch.setattr(fs, "_elide_row_facts_in_place", mutator_spy)

    before_snapshot = copy.deepcopy(already_bounded)
    bound_delta_rows_in_place(already_bounded, roster_size=roster_size)
    assert already_bounded == before_snapshot
    assert mutator_spy.call_count == 0


def test_delta_rows_with_roster_size_still_bounds_all_synthetic_oversized_cases() -> None:
    roster_size = 200
    text_share = max(JOB_TEXT_FLOOR_CHARS, JOB_TEXT_FRAME_BUDGET_CHARS // roster_size)
    r1 = Usage(provider="openai", model_id="gpt-5", input_tokens=10, output_tokens=5).model_dump(
        mode="json"
    )
    r2 = Usage(provider="openai", model_id="gpt-5", input_tokens=20, output_tokens=7).model_dump(
        mode="json"
    )

    cases: list[tuple[str, list[dict[str, Any]]]] = [
        ("oversized_prompt", [{"id": "j1", "prompt": "a" * (text_share + 1)}]),
        (
            "oversized_ellipsis_for_smaller_roster",
            [{"id": "j1", "prompt": "a" * (text_share + 1) + "\u2026"}],
        ),
        ("oversized_result_text", [{"id": "j1", "result_text": "r" * (text_share + 10)}]),
        ("oversized_error_text", [{"id": "j1", "error_text": "e" * (text_share + 10)}]),
        ("derivable_launch_id", [{"id": "j1", "launch_message_id": "subagent-launch:j1"}]),
        (
            "launch_ids_over_frame_budget",
            [
                {"id": f"j{i}", "launch_message_id": f"custom-launch-id-{i}-" + ("x" * 100)}
                for i in range((JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS // 100) + 2)
            ],
        ),
        (
            "launch_prompts_over_frame_budget",
            [
                {
                    "id": f"j{i}",
                    "launch_prompts": {
                        f"k{i}-{m}": "p" * JOB_LAUNCH_PROMPT_WIRE_CHARS for m in range(4)
                    },
                }
                for i in range((JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS // 800) + 2)
            ],
        ),
        ("dirty_launch_prompt_ws", [{"id": "j1", "launch_prompts": {"k1": "  padded  "}}]),
        ("unfolded_cost_components", [{"id": "j1", "usage": {"cost_components": [r1, r2]}}]),
        ("unfolded_descendant_usage", [{"id": "j1", "descendant_usage": [r1, r2]}]),
        ("roster_released_fact", [{"id": "j1", "roster_released": True}]),
        ("empty_cut_off_cause", [{"id": "j1", "cut_off_cause": ""}]),
        ("empty_requested_model_label", [{"id": "j1", "requested_model_label": None}]),
        ("empty_launch_prompts", [{"id": "j1", "launch_prompts": {}}]),
        ("empty_launch_message_id", [{"id": "j1", "launch_message_id": ""}]),
    ]

    for name, rows in cases:
        assert _delta_rows_already_bounded(rows, roster_size=roster_size) is False, name
        actual = copy.deepcopy(rows)
        expected = copy.deepcopy(rows)
        bound_delta_rows_in_place(actual, roster_size=roster_size)
        _run_unskipped_bound(expected, roster_size=roster_size)
        assert actual == expected, f"mismatch for {name}"
        # After bounding once, the result must hit the fast path on the next call.
        assert _delta_rows_already_bounded(actual, roster_size=roster_size) is True, name


@pytest.mark.asyncio
async def test_large_job_deltas_offloads_off_mainthread_without_wire_capture_and_preserves_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    remote, _store = _make_attached(tmp_path, jobs=_sample_jobs(2))
    bridge.remote = remote

    capture_calls = 0

    def spy_capture(*_a: Any, **_kw: Any) -> Any:
        nonlocal capture_calls
        capture_calls += 1
        raise AssertionError("_capture_wire_state must not run for job_deltas offload")

    monkeypatch.setattr(bridge, "_capture_wire_state", spy_capture)

    build_threads: list[tuple[int, int]] = []
    orig_build = bridge._build_frontend_payload

    def spy_build(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
        build_threads.append((update.sequence, threading.get_ident()))
        return orig_build(update, **kwargs)

    monkeypatch.setattr(bridge, "_build_frontend_payload", spy_build)

    emitted: list[int] = []
    monkeypatch.setattr(
        bridge, "_emit_frontend_payload", lambda payload: emitted.append(payload["sequence"])
    )

    main_tid = threading.get_ident()
    large_upserted = [
        {"id": f"j{i}", "type": "task", "status": "completed", "prompt": f"p{i}"}
        for i in range(DesktopSessionBridge._FRONTEND_OFFLOAD_JOB_THRESHOLD + 5)
    ]
    u1 = FrontendUpdate(
        epoch="e1",
        sequence=1,
        changes={},
        job_deltas={"upserted": large_upserted, "roster_size": len(large_upserted)},
    )
    u2 = FrontendUpdate(epoch="e1", sequence=2, changes={"streaming": False})
    u3 = FrontendUpdate(
        epoch="e1",
        sequence=3,
        changes={
            "usage_components": [
                {"provider": "openai", "model_id": "gpt-5", "input_tokens": i} for i in range(65)
            ]
        },
    )
    u4 = FrontendUpdate(epoch="e1", sequence=4, changes={"cwd": str(tmp_path)})

    bridge._frontend(u1)
    bridge._frontend(u2)
    bridge._frontend(u3)
    bridge._frontend(u4)

    drain = bridge._frontend_drain_task
    assert drain is not None
    await asyncio.wait_for(drain, timeout=5.0)

    assert capture_calls == 0
    assert emitted == [1, 2, 3, 4]
    threads_by_seq = dict(build_threads)
    assert threads_by_seq[1] != main_tid, "large job_deltas upserted must build off MainThread"
    assert threads_by_seq[2] == main_tid, "queued small delta stays inline on loop in FIFO order"
    assert threads_by_seq[3] != main_tid, "large usage_components (>64) must build off MainThread"
    assert threads_by_seq[4] == main_tid


def test_build_frontend_payload_bounds_identical_jobs_and_upserted_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    remote, _store = _make_attached(tmp_path, jobs=_sample_jobs(2))
    bridge.remote = remote

    bound_calls = 0
    orig_bound = ds.bound_delta_rows_in_place

    def spy_bound(rows: list[Any], *, roster_size: int) -> None:
        nonlocal bound_calls
        bound_calls += 1
        orig_bound(rows, roster_size=roster_size)

    monkeypatch.setattr(ds, "bound_delta_rows_in_place", spy_bound)

    shared_rows = [
        {
            "id": "j1",
            "type": "task",
            "prompt": "x" * 2000,
            "roster_released": True,
        }
    ]
    update = FrontendUpdate(
        epoch="e1",
        sequence=5,
        changes={"jobs": copy.deepcopy(shared_rows)},
        job_deltas={"upserted": copy.deepcopy(shared_rows), "roster_size": 1},
    )
    payload = bridge._build_frontend_payload(
        update, cold_fields={}, watched_jobs=frozenset(), wire_capture=None
    )

    assert bound_calls == 1
    assert payload["changes"]["jobs"] == payload["job_deltas"]["upserted"]
    assert "roster_released" not in payload["changes"]["jobs"][0]
    assert "roster_released" not in payload["job_deltas"]["upserted"][0]


# ---------------------------------------------------------------------------
# 3. Open-path desktop_sessions.py fixes
# ---------------------------------------------------------------------------


def test_snapshot_pool_wires_prioritize_worker_thread_initializer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_snapshot_pool(wait=True)
    promoted_threads: list[str] = []

    def spy_prioritize() -> bool:
        promoted_threads.append(threading.current_thread().name)
        return False

    monkeypatch.setattr(serve_qos, "prioritize_worker_thread", spy_prioritize)
    monkeypatch.setattr(ds, "prioritize_worker_thread", spy_prioritize)

    try:
        pool = ds._snapshot_pool()
        worker_name = pool.submit(lambda: threading.current_thread().name).result(timeout=5.0)
        assert worker_name.startswith("lop-desktop-snapshot")
        assert worker_name in promoted_threads
    finally:
        shutdown_snapshot_pool(wait=True)


def test_cold_runtime_is_busy_passes_full_scan_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = DesktopSessionBridge(tmp_path, "s1", str(tmp_path))
    seen_calls: list[tuple[Path, str, dict[str, Any]]] = []

    def fake_find(root: Path, session_id: str, **kwargs: Any) -> tuple[Any, Any]:
        seen_calls.append((root, session_id, kwargs))
        return SimpleNamespace(busy=True), 4242

    monkeypatch.setattr("local_operator.mobile.attach_client.find_runtime_record", fake_find)
    assert bridge._cold_runtime_is_busy() is True
    assert seen_calls == [(tmp_path, "s1", {"check_zombie": False, "full_scan": False})]


@pytest.mark.asyncio
async def test_condensed_history_collapses_meta_probes_off_mainthread_into_one_hop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "s-meta-offloop"
    session_dir = tmp_path / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text('{"id":"e1","type":"message","role":"user","content":"hi"}\n')

    bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
    bridge.remote = SimpleNamespace(is_cold=True)  # type: ignore[assignment]

    main_tid = threading.get_ident()
    probe_threads: dict[str, list[int]] = {
        "tail_live": [],
        "fork": [],
        "header": [],
        "observe": [],
    }
    meta_hops = 0

    orig_run_open_meta = ds.run_open_meta

    async def spy_run_open_meta(executors: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal meta_hops
        meta_hops += 1
        return await orig_run_open_meta(executors, fn, *args, **kwargs)

    monkeypatch.setattr(ds, "run_open_meta", spy_run_open_meta)
    monkeypatch.setattr(
        bridge,
        "_is_tail_live",
        lambda: (probe_threads["tail_live"].append(threading.get_ident()) or False),
    )

    def spy_fork_instant(path: Path) -> float | None:
        probe_threads["fork"].append(threading.get_ident())
        return 1234.5

    monkeypatch.setattr(ds, "fork_instant", spy_fork_instant)

    orig_header = index_read_model.header
    header_kwargs: list[dict[str, Any]] = []

    def spy_header(root: Path, sid: str, **kwargs: Any) -> Any:
        probe_threads["header"].append(threading.get_ident())
        header_kwargs.append(kwargs)
        return orig_header(root, sid, **kwargs)

    monkeypatch.setattr(index_read_model, "header", spy_header)

    orig_observe = compression.observe_transcript_source

    def spy_observe(path: Path, **kwargs: Any) -> Any:
        probe_threads["observe"].append(threading.get_ident())
        return orig_observe(path, **kwargs)

    monkeypatch.setattr(compression, "observe_transcript_source", spy_observe)

    timing = OpenFrameTiming(route_at=time.monotonic())
    page = await bridge._condensed_history(
        before_id=None,
        around_id=None,
        limit=20,
        open_frame=True,
        display_mode="by-turn",
        hide_cross_session=False,
        journal_order=False,
        order_ids=None,
        supplements=False,
        diff_bindings=False,
        inline_ui=False,
        snapshot_budget=True,
        opening_cut=None,
        open_timing=timing,
    )

    assert page["forked_at"] == 1234.5
    assert meta_hops == 1, f"expected single run_open_meta hop, got {meta_hops}"
    for stage, tids in probe_threads.items():
        assert tids, f"expected {stage} probe to run"
        assert all(tid != main_tid for tid in tids), f"{stage} ran on MainThread"
    assert timing.fork_s is not None and timing.fork_s >= 0.0
    assert timing.header_s is not None and timing.header_s >= 0.0
    # The probe asks for the prefix-tolerant header so a moved journal states
    # a stale publication witness instead of "missing".
    assert header_kwargs and all(kw.get("prefix_ok") is True for kw in header_kwargs)


@pytest.mark.asyncio
async def test_condensed_history_indexed_companion_stat_runs_off_mainthread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "s-idx-offloop"
    session_dir = tmp_path / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    companion_path = session_dir / "companion.idx"
    companion_path.write_bytes(b"stub")

    bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
    bridge.remote = SimpleNamespace(is_cold=False)  # type: ignore[assignment]
    monkeypatch.setattr(bridge, "_is_tail_live", lambda: False)

    main_tid = threading.get_ident()
    stat_tids: list[int] = []
    header_tids: list[int] = []
    real_stat = os.stat

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if Path(path) == companion_path:
            stat_tids.append(threading.get_ident())
        return real_stat(path, *args, **kwargs)

    fake_pub = SimpleNamespace(
        path=companion_path,
        signature=(1, 2, 3.0),
        token_id="tok1",
        identity="id1",
    )
    header_kwargs: list[dict[str, Any]] = []

    def spy_header(_root: Any, _sid: Any, **kwargs: Any) -> Any:
        header_tids.append(threading.get_ident())
        header_kwargs.append(kwargs)
        return SimpleNamespace(state="ready", value=fake_pub)

    monkeypatch.setattr(index_read_model, "header", spy_header)
    monkeypatch.setattr(ds.os, "stat", spy_stat)
    monkeypatch.setattr(ds, "fork_instant", lambda _p: None)

    fake_result = SimpleNamespace(
        entries=[],
        has_more=False,
        has_newer=False,
        collapsed_segments=[],
        next_before_id=None,
        condensed_state="indexed",
        needs_index_refresh=False,
        source_is_plain=True,
        source_signature=(1, 2, 3.0),
        archive_generation=None,
        order_ids=None,
        cursor_missing=False,
        inline_ui=None,
    )
    monkeypatch.setattr(ds, "_read_condensed_sized", lambda *_a, **_kw: (fake_result, 16))

    timing = OpenFrameTiming(route_at=time.monotonic())
    await bridge._condensed_history(
        before_id=None,
        around_id=None,
        limit=20,
        open_frame=True,
        display_mode="by-turn",
        hide_cross_session=False,
        journal_order=False,
        order_ids=None,
        supplements=False,
        diff_bindings=False,
        inline_ui=False,
        snapshot_budget=True,
        opening_cut=None,
        open_timing=timing,
    )

    assert header_tids and all(tid != main_tid for tid in header_tids)
    assert stat_tids and all(tid != main_tid for tid in stat_tids)
    assert timing.header_s is not None and timing.header_s >= 0.0
    assert header_kwargs and all(kw.get("prefix_ok") is True for kw in header_kwargs)


@pytest.mark.asyncio
async def test_condensed_history_preserves_monkeypatched_fork_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "s-fork-override"
    session_dir = tmp_path / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "transcript.jsonl").write_text(
        '{"id":"e1","type":"message","role":"user","content":"hi"}\n'
    )
    bridge = DesktopSessionBridge(tmp_path, session_id, str(tmp_path))
    bridge.remote = SimpleNamespace(is_cold=False)  # type: ignore[assignment]
    monkeypatch.setattr(bridge, "_is_tail_live", lambda: False)

    fork_calls = 0

    async def fake_fork_metadata() -> dict[str, float]:
        nonlocal fork_calls
        fork_calls += 1
        return {"forked_at": 9876.5}

    monkeypatch.setattr(bridge, "_fork_metadata", fake_fork_metadata)

    timing = OpenFrameTiming(route_at=time.monotonic())
    page = await bridge._condensed_history(
        before_id=None,
        around_id=None,
        limit=20,
        open_frame=True,
        display_mode="by-turn",
        hide_cross_session=False,
        journal_order=False,
        order_ids=None,
        supplements=False,
        diff_bindings=False,
        inline_ui=False,
        snapshot_budget=True,
        opening_cut=None,
        open_timing=timing,
    )
    assert fork_calls == 1
    assert page["forked_at"] == 9876.5
    assert timing.fork_s is not None and timing.fork_s >= 0.0
