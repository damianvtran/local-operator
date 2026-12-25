"""Regression tests: a queued operator steer supersedes post-turn gates.

Operator report 2026-12-25 (session b78fd6119b59): the assistant's final reply
completed at 09:50:01.5, Step 2.35 cold contract verification ran on the turn's
yield boundary, and a voice steer admitted at 09:50:15.9 sat behind it until the
operator interrupted at 09:51:16.5 (~75 s). The steer was already queued when
``_contract_verification_continuation`` was awaiting its cold verifier child,
and ``_guardrail_continuations`` never re-read the steering queue.

These tests pin:
1. ``Session._has_queued_operator_steer`` counts operator steering (including
   ``delivery="queue"`` rows) and excludes courtesy wakes.
2. ``_guardrail_continuations`` returns ``[]`` without running the post-turn
   gates when an operator steer is already waiting.
3. A steer queued while a gate is awaiting makes the continuation drop the
   gate's follow-up (the steer wins over a repair handoff).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.session.test_completion_verification_wiring import (
    _make_workspace_tools,
    _ScopedTreeStream,
    _usage_text_turn,
)
from tests.unit.session.test_launch_subagent import MODEL
from tests.unit.session.test_verify_completion import config_dir as _config_dir

config_dir = _config_dir


def _make_session(sess_dir: Path, cwd: Path) -> Session:
    return Session(
        model=MODEL,
        stream_fn=_ScopedTreeStream(lambda _r: _usage_text_turn("Done.")),
        tools=_make_workspace_tools(cwd),
        transcript=Transcript(sess_dir),
        cwd=str(cwd),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )


@pytest.mark.asyncio
async def test_has_queued_operator_steer_excludes_courtesy_wakes(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    ws = tmp_path / "ws_has_steer"
    ws.mkdir()
    sess = _make_session(tmp_path / "sess_has_steer", ws)
    try:
        assert sess._has_queued_operator_steer() is False

        # A courtesy wake is queued steering that is NOT operator input.
        sess._steering_queue.put_nowait(Message.user("courtesy wake"))
        sess._courtesy_wake_count = 1
        assert sess._has_queued_operator_steer() is False

        # An operator steer behind it counts.
        sess._steering_queue.put_nowait(Message.user("Okay, buy a gift card."))
        assert sess._has_queued_operator_steer() is True

        # Consuming the operator row leaves only the courtesy wake again.
        sess._steering_queue.get_nowait()
        sess._steering_queue.get_nowait()
        sess._steering_queue.put_nowait(Message.user("courtesy wake"))
        assert sess._has_queued_operator_steer() is False
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_guardrail_continuations_yield_to_queued_steer(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del config_dir
    ws = tmp_path / "ws_steer_yield"
    ws.mkdir()
    sess = _make_session(tmp_path / "sess_steer_yield", ws)
    sess.set_completion_verification("auto", strategy="deterministic")
    calls: list[str] = []

    async def _spy_contract(*_a: Any, **_kw: Any) -> list[Any]:
        calls.append("contract")
        return [Message.user("repair handoff")]

    async def _no_followup(*_a: Any, **_kw: Any) -> list[Any]:
        return []

    # Isolate Step 2.35: the earlier gates (todos, projects, integrity, visual)
    # have nothing to report for this bare session.
    for name in (
        "_owed_reply_continuation",
        "_project_continuation",
        "_artifact_integrity_continuation",
        "_visual_inspection_continuation",
    ):
        monkeypatch.setattr(sess, name, _no_followup)
    monkeypatch.setattr(sess, "_contract_verification_continuation", _spy_contract)
    try:
        # No steer queued: the gate runs as usual and its follow-up returns.
        out = await sess._guardrail_continuations()
        assert calls == ["contract"]
        assert [getattr(m, "text", "") for m in out] == ["repair handoff"]

        # An operator steer already queued: no gate runs at all.
        calls.clear()
        sess._steering_queue.put_nowait(Message.user("Buy a gift card."))
        assert await sess._guardrail_continuations() == []
        assert calls == []

        # A steer admitted while the gate is awaiting drops its handoff too.
        calls.clear()
        sess._steering_queue.get_nowait()  # consume the queued steer from above

        async def _steer_during_gate(*_a: Any, **_kw: Any) -> list[Any]:
            calls.append("contract")
            sess._steering_queue.put_nowait(Message.user("Never mind, buy a gift card."))
            return [Message.user("obsolete repair handoff")]

        monkeypatch.setattr(sess, "_contract_verification_continuation", _steer_during_gate)
        assert await sess._guardrail_continuations() == []
        assert calls == ["contract"]
    finally:
        await sess.dispose()
