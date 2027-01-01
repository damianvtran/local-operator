"""The turn-open rows commit in ONE fsync, with a capture ticket bound.

2026-12-30: ``attention_started`` (04:32:16.937) and the admitted user row
(04:32:18.054) landed 1.12 s apart on a loaded host, against an 8 ms baseline.
The batch that exists to put them in one commit was skipped because the
condition tested ``not captures`` — and EVERY attended admission binds a
provenance ticket (``_capture_file_input`` returns one even with no files), so
the fast path was dead for real prompts. These cells pin the one-fsync path and
the phase-timing line that makes the next slow admission self-attributing.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

from local_operator.harness.types import Message
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript


class _Owner:
    """A provenance owner holding one bound ticket for the message id."""

    def __init__(self, message_id: str) -> None:
        self._ticket = object()
        self._message_id = message_id

    def take(self, messages):  # noqa: ANN001 - matches OwnerProvenance.take
        return {self._message_id: [self._ticket]}


class _Stub(Session):
    """Only the attributes ``_append_injected_message`` reads (no __init__)."""

    def __init__(self, transcript: Transcript, message_id: str) -> None:
        self._transcript = transcript
        self._file_provenance_state = _Owner(message_id)


def test_turn_open_rows_share_one_commit_with_capture_bound(tmp_path: Path) -> None:
    sdir = tmp_path / "sessions" / "batch00000001"
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(sdir)
    message = Message.user("Open Slack.")
    stub = _Stub(transcript, message.id)

    async def _run() -> tuple[list[Any], int]:
        await transcript.append_message(Message.user("prime"))
        journal_ino = (sdir / "transcript.jsonl").stat().st_ino
        fsyncs = 0
        real_fsync = os.fsync

        def _counting(fd: int) -> None:
            nonlocal fsyncs
            if os.fstat(fd).st_ino == journal_ino:
                fsyncs += 1
            real_fsync(fd)

        with patch("os.fsync", side_effect=_counting):
            returned = await Session._append_injected_message(  # type: ignore[arg-type]
                stub,
                message,
                producer_command_id="cmd-1",
                leading_custom=("attention_started", {"turn": 1}),
            )
        assert returned is message
        return transcript.entries(), fsyncs

    try:
        entries, fsyncs = asyncio.run(_run())
    finally:
        transcript.close()

    tail = [entry for entry in entries if entry.payload.get("custom_type") != "session_state"][-2:]
    assert [entry.payload.get("custom_type") for entry in tail] == ["attention_started", None]
    assert tail[0].type == "custom"
    assert tail[1].type == "message"
    assert tail[1].payload["producer_command_id"] == "cmd-1"
    # ONE commit: same batch clock and a single journal fsync. Before the fix the
    # bound ticket sent this down append_custom + append_messages (two fsyncs,
    # two timestamps).
    assert tail[0].ts == tail[1].ts
    assert fsyncs == 1


def test_turn_phase_line_logs_once_with_deltas(caplog) -> None:
    stub = object.__new__(Session)
    stub._turn_phases = {"admission": 100.0}
    stub._turn_phase_mark("turn_open")
    stub._turn_phases["turn_open"] = 100.0  # pin: monotonic value irrelevant here
    stub._turn_phases["attention_started"] = 100.5
    stub._turn_phases["user_row"] = 100.6
    stub._turn_phase_mark("request")
    stub._turn_phases["request"] = 100.75

    with caplog.at_level(logging.INFO, logger="local_operator.session.session"):
        stub._log_turn_phases()
        stub._log_turn_phases()  # once per turn

    lines = [
        record.getMessage() for record in caplog.records if "turn phases:" in record.getMessage()
    ]
    assert len(lines) == 1, lines
    assert "turn_open=0ms" in lines[0]
    assert "attention_started=500ms" in lines[0]
    assert "user_row=600ms" in lines[0]
    assert "request=750ms" in lines[0]


def test_turn_phase_mark_is_a_noop_outside_an_admitted_prompt() -> None:
    stub = object.__new__(Session)
    stub._turn_phases = None
    stub._turn_phase_mark("turn_open")  # no clock: a wake, steer-only run, etc.
    stub._log_turn_phases()
    assert stub._turn_phases is None


def test_admitted_yields_so_cross_thread_prompt_ack_resolves_before_post_admission_setup(
    tmp_path: Path,
) -> None:
    """``admitted.set_result(None)`` yields before post-admission turn setup runs.

    Structural cross-thread proof (no wall-clock sleeps): ``ServingSessionHandle``
    runs on a dedicated session loop thread via ``@_on_session_loop``
    (``asyncio.run_coroutine_threadsafe`` + ``await asyncio.shield(admitted)``).
    Blocking the session loop thread inside ``_start_turn_start_verification_baseline``
    must NOT prevent the caller loop's ``await handle.prompt(...)`` from returning
    ``"prompt admitted"`` immediately — proving all three ready-queue hops flushed
    the cross-thread ACK before post-admission setup started.
    """
    import threading

    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    session_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_session_loop() -> None:
        asyncio.set_event_loop(session_loop)
        loop_ready.set()
        session_loop.run_forever()

    thread = threading.Thread(target=_run_session_loop, daemon=True)
    thread.start()
    assert loop_ready.wait(5.0)

    baseline_entered = threading.Event()
    baseline_release = threading.Event()

    async def _exercise() -> None:
        session = build_session(tmp_path / "sess", ScriptedStream([text_turn("ok")]))
        handle = ServingSessionHandle(session, session_loop, cwd=str(tmp_path))
        original_baseline = session._start_turn_start_verification_baseline

        def _blocking_baseline(initial: Any) -> None:
            # Simulates synchronous post-admission work blocking the session
            # loop thread. If ``_run_turn`` did not yield enough turns after
            # ``admitted.set_result(None)`` to flush ``asyncio.shield`` +
            # ``ServingSessionHandle.prompt`` + ``run_coroutine_threadsafe``'s
            # ``_chain_future`` callback, the caller's ``handle.prompt()`` below
            # cannot resolve until this gate releases.
            baseline_entered.set()
            baseline_release.wait(5.0)
            original_baseline(initial)

        session._start_turn_start_verification_baseline = (  # type: ignore[method-assign]
            _blocking_baseline
        )
        try:
            prompt_task = asyncio.create_task(handle.prompt("hello", command_id="cmd-yield-ack"))
            result = await asyncio.wait_for(prompt_task, timeout=5.0)
            assert result == "prompt admitted"
            # Wait until the turn reaches post-admission setup, or verify it
            # did not block prompt admission even if already parked inside it.
            assert await asyncio.to_thread(baseline_entered.wait, 5.0)
            assert (
                not baseline_release.is_set()
            ), "handle.prompt() must resolve BEFORE post-admission baseline work completes"
        finally:
            baseline_release.set()
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(handle.dispose(), session_loop)
            )
            session._transcript.close()

    try:
        asyncio.run(_exercise())
    finally:
        session_loop.call_soon_threadsafe(session_loop.stop)
        thread.join(timeout=5.0)
        session_loop.close()
