"""The cold verifier child yield to a queued operator steer.

Operator report 2026-12-25 (session b78fd6119b59): Step 2.35's cold verifier
child made four model calls and then ran a 43 s read-only ``eval`` walking the
home directory. The parent turn waited on that child for ~75 s until the
operator interrupted, so the completed reply was persisted 75 s late and the
voice steer admitted at 09:50:15.9 was never reached.

These tests pin the watcher that lets the parent's steering queue supersede the
child (so ``_run_single_verifier_child`` cancels it instead of waiting out
``COLD_VERIFIER_WALL_TIMEOUT_S``).
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness import contract_verifier as cv


class _ParentWithQueue:
    def __init__(self) -> None:
        self.queued = False

    def _has_queued_operator_steer(self) -> bool:
        return self.queued


@pytest.mark.asyncio
async def test_watch_parent_steer_supersede_sets_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cv, "STEER_SUPERSEDE_POLL_S", 0.01)
    parent = _ParentWithQueue()
    superseded = asyncio.Event()
    watch = asyncio.ensure_future(cv._watch_parent_steer_supersede(parent, superseded))
    try:
        await asyncio.sleep(0.05)
        assert not superseded.is_set()
        parent.queued = True
        await asyncio.wait_for(superseded.wait(), timeout=2)
        await asyncio.wait_for(watch, timeout=2)
    finally:
        if not watch.done():
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch


def test_parent_has_queued_operator_steer_reads_defensively() -> None:
    class _NoProbe:
        pass

    class _RaisingProbe:
        def _has_queued_operator_steer(self) -> bool:
            raise RuntimeError("unreadable")

    assert cv._parent_has_queued_operator_steer(_NoProbe()) is False
    assert cv._parent_has_queued_operator_steer(_RaisingProbe()) is False
    assert cv._parent_has_queued_operator_steer(_ParentWithQueue()) is False

    parent = _ParentWithQueue()
    parent.queued = True
    assert cv._parent_has_queued_operator_steer(parent) is True


@pytest.mark.asyncio
async def test_wait_first_of_wakes_on_supersede_not_timeout() -> None:
    """The wait returns on the supersede event, not at the wall deadline."""
    settle = asyncio.Event()
    overshoot = asyncio.Event()
    superseded = asyncio.Event()
    loop = asyncio.get_running_loop()
    started = loop.time()
    task = asyncio.ensure_future(cv._wait_first_of((settle, overshoot, superseded), timeout_s=30.0))
    await asyncio.sleep(0.01)
    superseded.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert loop.time() - started < 5.0


def test_superseded_outcome_maps_to_fail_open_verdict(tmp_path: Path) -> None:
    """No verdict on supersede: the outcome assembly fails open, never FAIL."""
    from local_operator.harness.contract_verifier import (
        ContractVerificationOutcome,
        _assemble_cold_unified_outcome,
    )

    holder: dict[str, Any] = {}
    outcome: ContractVerificationOutcome = _assemble_cold_unified_outcome(
        holder=holder,
        meta={"ended_by": "superseded", "requests": 2, "cost_usd": 0.0},
        contract_dir=tmp_path,
        h1_dir=tmp_path,
        h2_dir=tmp_path,
        needs_visual_audit=False,
        initial_images_count=0,
        secrets=(),
    )
    assert outcome.h1.outcome.startswith("fail_open")
    assert outcome.h1.verdict == "PASS"
