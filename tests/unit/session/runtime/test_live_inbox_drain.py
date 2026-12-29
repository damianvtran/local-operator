"""The live inbox drain delivers a queued message AT MOST ONCE.

``process._watch_live_inbox`` is what makes "queue, never refuse" honest: a
sender that got no acknowledgement from a busy owner appends the message to the
owner's ``inbox.jsonl`` (the desktop route's busy arm, ``send`` to a ``wedged``
peer), and the RUNNING owner reads it on its next loop pass.

THE PROPERTY THAT MAKES IT SAFE: the ack that timed out may have been for a
socket write the owner DID take. The same message then exists twice — once in
the owner's admission path, once in the spool — and only one user turn may come
of it. These cells drive a real ``Session`` behind the production
``ServingSessionHandle`` and count the user rows on DISK.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.inline_ui import INSTRUCTIONS
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime.inbox import (
    SOURCE_PEER,
    SOURCE_USER,
    InboxLine,
    append_inbox,
    peek_inbox,
)
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.e2e.harness import ScriptedStream, build_session, text_turn
from tests.unit.session.runtime.test_prompt_admission_race import (
    _deliver_a_job_result_and_hold_it,
    _idle,
    _landed,
)


def _user_rows(directory: Path, text: str) -> int:
    count = 0
    for raw in (directory / "transcript.jsonl").read_text().splitlines():
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if text in raw and (row.get("role") == "user" or row.get("type") == "message"):
            count += 1
    return count


def _owner_row(text: str, command_id: str, *, mode: str = "mailbox") -> InboxLine:
    return InboxLine(
        text=text, sender={}, mode=mode, wake=True, source=SOURCE_USER, command_id=command_id
    )


@pytest.mark.asyncio
async def test_a_spooled_copy_of_an_admitted_prompt_is_not_run_twice(tmp_path: Path) -> None:
    """Socket write taken AND spool row present -> exactly one user turn."""
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        # The socket copy: the owner admitted it, but the sender's ack timed out.
        assert await asyncio.wait_for(handle.prompt("hello twice", command_id="dup-1"), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        # Side calls (titling and the like) also reach the stream, so the
        # baseline is measured rather than assumed to be 1.
        calls_after_first_turn = len(stream.requests)
        # The spooled copy the sender wrote after that timeout.
        append_inbox(tmp_path / "sess", _owner_row("hello twice", "dup-1"))

        await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 10)
        await asyncio.wait_for(_idle(session, handle), 10)

        assert _landed(tmp_path / "sess", "dup-1")
        assert peek_inbox(tmp_path / "sess") == [], "the spooled copy must be consumed"
        assert _user_rows(tmp_path / "sess", "hello twice") == 1
        assert len(stream.requests) == calls_after_first_turn, "a turn ran for the duplicate"
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_the_signal_yield_never_consumes_a_row_an_in_flight_prompt_still_reserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 2 on #4355, Q3: the yield's drain must not eat a reserved row.

    The race: a socket ``prompt`` arriving during an unattended signal drain is
    inside ``_spool_for_successor`` — its inbox row is written, its reservation
    is not yet released — when the yield releases the latch and drains. The
    yield's pass used to skip the reservation guard (it was live-only), so
    ``prompt`` answered "already admitted", the row counted as delivered and was
    deleted, and the operator's prompt never ran anywhere (1 in 13 QA runs).
    Held deterministically here: the reservation is taken by hand, exactly as
    the in-flight admission holds it, and released as the spool's return does.
    """
    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    stop = asyncio.Event()
    watcher: asyncio.Future[None] | None = None
    try:
        assert handle.begin_drain("signal", "SIGTERM"), "the signal drain latched"
        # The in-flight socket prompt: reserved, and its spool row already written.
        assert handle._command_reservations.reserve("q3-1", kind="prompt")
        append_inbox(directory, _owner_row("are you there?", "q3-1"))

        assert await asyncio.wait_for(child_mod._yield_signal_drain_to_owner(handle, "SIGTERM"), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert [r.command_id for r in peek_inbox(directory)] == [
            "q3-1"
        ], "the yield consumed a row whose prompt it did not run"
        assert not _landed(directory, "q3-1"), "nothing ran it yet either"

        # The spool returns: the leaving-path admission drops its reservation
        # (``serving.prompt`` rejects it once ``_spool_for_successor`` lands).
        handle._command_reservations.reject("q3-1")
        # The live watcher (which resumes once ``end_drain`` cleared the cause)
        # is what retries the row; a short poll keeps the test fast.
        monkeypatch.setattr(child_mod, "LIVE_INBOX_POLL_S", 0.05)
        watcher = asyncio.ensure_future(child_mod._watch_live_inbox(handle, stop))

        async def _ran() -> None:
            while not _landed(directory, "q3-1"):
                await asyncio.sleep(0.02)

        await asyncio.wait_for(_ran(), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        # Let a few more ticks pass: a second delivery would show up as a second row.
        await asyncio.sleep(0.3)
        assert peek_inbox(directory) == [], "the row is consumed once it has run"
        assert _user_rows(directory, "are you there?") == 1, "ran exactly once"
    finally:
        stop.set()
        if watcher is not None:
            await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_queued_prompt_is_held_in_the_inbox_until_the_turn_ends(tmp_path: Path) -> None:
    """LIVE drain: a queued PROMPT stays durable in the inbox while a turn runs.

    The BOOT drain folds a mid-turn owner row into the running turn as a steer
    (it must not wait: the socket is not listening yet --
    ``test_the_boot_inbox_drain_still_steers_instead_of_waiting``). The live
    drain keeps the message the user sent as a prompt a prompt, and does not
    hold the inbox read lease across the turn either (review m2): the row is
    LEFT while the turn runs, then admitted by the first pass after it ends.
    """
    session, handle, stream = await _deliver_a_job_result_and_hold_it(tmp_path)
    try:
        append_inbox(tmp_path / "sess", _owner_row("queued while busy", "q-1"))
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 5) == 0
        assert session.queued_steering() == [], "a prompt was folded into the busy turn"
        assert [r.command_id for r in peek_inbox(tmp_path / "sess")] == ["q-1"]
        stream.release.set()
        await asyncio.wait_for(_idle(session, handle), 10)
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 10) == 1
        await asyncio.wait_for(_idle(session, handle), 10)
        assert _landed(tmp_path / "sess", "q-1")
        assert peek_inbox(tmp_path / "sess") == []
    finally:
        stream.release.set()
        await handle.dispose()


@pytest.mark.asyncio
async def test_queued_prompts_keep_their_order_behind_a_held_row(tmp_path: Path) -> None:
    """FIFO (UX U3): a row behind a held one never overtakes it."""
    session, handle, stream = await _deliver_a_job_result_and_hold_it(tmp_path)
    try:
        append_inbox(tmp_path / "sess", _owner_row("first queued", "fifo-1"))
        append_inbox(tmp_path / "sess", _owner_row("second queued", "fifo-2"))
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 5) == 0
        assert [r.command_id for r in peek_inbox(tmp_path / "sess")] == ["fifo-1", "fifo-2"]
        stream.release.set()
        await asyncio.wait_for(_idle(session, handle), 10)
        # A fast mock turn may finish during the pass, so one pass can admit
        # both rows. Assert their durable order, not a scheduler-specific count.
        for _ in range(2):
            await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 20)
            await asyncio.wait_for(_idle(session, handle), 10)
        assert _landed(tmp_path / "sess", "fifo-1")
        assert _landed(tmp_path / "sess", "fifo-2")
        text = (tmp_path / "sess" / "transcript.jsonl").read_text()
        assert text.index("first queued") < text.index("second queued")
    finally:
        stream.release.set()
        await handle.dispose()


@pytest.mark.asyncio
async def test_an_esc_stop_does_not_cancel_a_queued_message(tmp_path: Path) -> None:
    """UX U4: one rule -- a queued message survives a stop and runs afterwards."""
    session, handle, stream = await _deliver_a_job_result_and_hold_it(tmp_path)
    try:
        append_inbox(tmp_path / "sess", _owner_row("keep me", "esc-1"))
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 5) == 0
        session.abort("operator pressed Esc")
        stream.release.set()
        await asyncio.wait_for(_idle(session, handle), 10)
        assert [r.command_id for r in peek_inbox(tmp_path / "sess")] == ["esc-1"]
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 10) == 1
        await asyncio.wait_for(_idle(session, handle), 10)
        assert _landed(tmp_path / "sess", "esc-1")
    finally:
        stream.release.set()
        await handle.dispose()


@pytest.mark.asyncio
async def test_the_live_drain_keeps_a_queued_steers_insurance_row(tmp_path: Path) -> None:
    """Review B1: a live tick must not delete an accepted steer's only durable copy.

    ``_admit_steer`` spools the steer before acknowledging it; until the next
    tool boundary writes the transcript row, that row is all a successor has.
    On 69302ac the live tick answered it "already admitted", committed it
    away, and the successor found nothing (0 rows).
    """
    from tests.unit.session.runtime.test_steer_durability import (
        _boot_successor,
        _live_turn_with_a_queued_steer,
        _rows_produced_by,
        _stop_quietly,
    )

    _, live, parked, directory = await _live_turn_with_a_queued_steer(tmp_path, "steer-ins-1")
    try:
        assert [r.command_id for r in peek_inbox(directory)] == ["steer-ins-1"]
        await asyncio.wait_for(child_mod._drain_inbox_into(live, live=True), 10)
        backup_after_tick = [r.command_id for r in peek_inbox(directory)]
        # The runtime dies before the next tool boundary (the 2026-10-28 shape).
        _, successor, _ = await _boot_successor(tmp_path)
        try:
            rows = _rows_produced_by(directory, "steer-ins-1")
            assert len(rows) == 1, "accepted steer lost: live tick consumed its insurance"
            assert backup_after_tick == ["steer-ins-1"]
        finally:
            await _stop_quietly(successor)
    finally:
        parked.release.set()
        await _stop_quietly(live)


@pytest.mark.asyncio
@pytest.mark.parametrize("inline_ui", [False, True])
async def test_a_queued_steer_joins_the_turn_in_flight(tmp_path: Path, inline_ui: bool) -> None:
    """A row the user sent as a STEER joins the running turn, once."""
    session, handle, stream = await _deliver_a_job_result_and_hold_it(tmp_path)
    try:
        row = replace(
            _owner_row("steer me", "s-1", mode="steer"),
            sender={"input_surface": "desktop", "inline_ui": not inline_ui},
            inline_ui=inline_ui,
        )
        append_inbox(tmp_path / "sess", row)
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 5) == 1
        [steer] = session.queued_steering()
        assert steer.id == "s-1"
        assert getattr(steer, "_inline_ui_viewer_capable", False) is inline_ui
        # The same steer again (a retried sender): answered as already admitted.
        append_inbox(tmp_path / "sess", _owner_row("steer me", "s-1", mode="steer"))
        await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 5)
        assert [getattr(m, "id", None) for m in session.queued_steering()] == ["s-1"]
    finally:
        stream.release.set()
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_peer_row_with_a_known_message_id_is_not_delivered_twice(tmp_path: Path) -> None:
    """The peer half: the receiver dedupes a queued note by its ``message_id``."""
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    message_id = "peer-" + "a" * 32
    sender = {"session_id": "synthetic-sender", "pid": 1, "name": "synthetic"}
    try:
        # Seed one turn so the session has durable history (the boot drain
        # defers peer rows on a pristine session).
        await asyncio.wait_for(handle.prompt("seed", command_id="seed-1"), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        await handle.receive_peer_message(
            "note from a peer", mode="mailbox", wake=False, sender=sender, message_id=message_id
        )
        append_inbox(
            tmp_path / "sess",
            InboxLine(
                text="note from a peer",
                sender=sender,
                mode="mailbox",
                wake=False,
                source=SOURCE_PEER,
                message_id=message_id,
            ),
        )
        await asyncio.wait_for(child_mod._drain_inbox_into(handle, live=True), 10)
        raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
        assert raw.count(message_id) == 1, raw.count(message_id)
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_the_watcher_delivers_a_row_written_while_it_runs(
    tmp_path: Path, monkeypatch
) -> None:
    """End to end through ``_watch_live_inbox`` itself, not a direct drain call."""
    monkeypatch.setattr(child_mod, "LIVE_INBOX_POLL_S", 0.05)
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    stop = asyncio.Event()
    watcher = asyncio.ensure_future(child_mod._watch_live_inbox(handle, stop))
    try:
        append_inbox(tmp_path / "sess", _owner_row("late hello", "w-1"))
        for _ in range(200):
            if _landed(tmp_path / "sess", "w-1"):
                break
            await asyncio.sleep(0.05)
        assert _landed(tmp_path / "sess", "w-1")
        await asyncio.wait_for(_idle(session, handle), 10)
        assert peek_inbox(tmp_path / "sess") == []
    finally:
        stop.set()
        await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_an_unchanged_inbox_is_not_reclaimed_every_tick(tmp_path: Path, monkeypatch) -> None:
    """Review m1: rows a pass leaves are not re-claimed while the file is unchanged."""
    monkeypatch.setattr(child_mod, "LIVE_INBOX_POLL_S", 0.02)
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    passes = 0
    real = child_mod._drain_inbox_into

    async def counted(*args, **kwargs):
        nonlocal passes
        passes += 1
        return await real(*args, **kwargs)

    monkeypatch.setattr(child_mod, "_drain_inbox_into", counted)
    # A pristine session defers peer rows to its first turn: a pass delivers 0.
    append_inbox(
        tmp_path / "sess",
        InboxLine(text="deferred note", sender={"session_id": "x"}, source=SOURCE_PEER),
    )
    stop = asyncio.Event()
    watcher = asyncio.ensure_future(child_mod._watch_live_inbox(handle, stop))
    try:
        await asyncio.sleep(0.6)  # ~30 ticks
        assert passes == 1, passes
        append_inbox(
            tmp_path / "sess",
            InboxLine(text="another note", sender={"session_id": "x"}, source=SOURCE_PEER),
        )
        await asyncio.sleep(0.2)
        assert passes == 2, "a changed file must be looked at again"
    finally:
        stop.set()
        await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_queued_row_is_work_before_an_idle_retire(tmp_path: Path) -> None:
    """QA Q1: an owner about to idle-exit drains a non-empty inbox first."""
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        assert not await child_mod._queued_work_arrived(handle), "no flag: no claim"
        setattr(handle, "live_inbox_drain", True)  # installed by process.amain, not a handle API
        assert not await child_mod._queued_work_arrived(handle), "empty inbox"
        append_inbox(tmp_path / "sess", _owner_row("before you go", "q1-1"))
        assert await child_mod._queued_work_arrived(handle)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert _landed(tmp_path / "sess", "q1-1")
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_live_queued_steer_keeps_its_backup_across_later_ticks(tmp_path: Path) -> None:
    """B1's second entry: queued mode=steer creates insurance, never eats it next tick."""
    from tests.unit.session.runtime.test_steer_durability import (
        _boot_successor,
        _live_turn_with_a_queued_steer,
        _rows_produced_by,
        _stop_quietly,
    )

    _, live, parked, directory = await _live_turn_with_a_queued_steer(tmp_path, "existing-1")
    try:
        append_inbox(directory, _owner_row("queued steer", "queued-steer-1", mode="steer"))
        assert await child_mod._drain_inbox_into(live, live=True) == 1
        for _ in range(2):
            assert await child_mod._drain_inbox_into(live, live=True) == 0
        rows = peek_inbox(directory)
        assert [r.command_id for r in rows] == ["existing-1", "queued-steer-1"]
        assert all(r.mode == "mailbox" for r in rows), "both are durability backups now"
        successor_session, successor, _ = await _boot_successor(tmp_path)
        try:
            # WAIT FOR THE SUCCESSOR'S TURN, THEN COUNT. The boot drain replays
            # ``existing-1`` first, which queues it as the successor's turn; since
            # #3566 a ``wait_for_turn=False`` prompt meeting a queued or streaming
            # command is refused with ``TurnInFlight`` up front instead of being
            # queued behind it, so the drain STEERS ``queued-steer-1`` into that
            # turn (``process._run_owner_prompt``'s steer arm) rather than running
            # it as a second prompt. A steer's transcript row is written at the
            # turn's next boundary (``Session._drain_steering``), not when the
            # drain returns -- and until then the re-spooled insurance row
            # (``ServingSessionHandle._admit_steer``) is its durable copy. The
            # guarantee under test is that the backup is delivered exactly once,
            # not that it lands synchronously, so the count is taken once the
            # successor has settled.
            #
            # SETTLED MEANS ROW AND EMPTY SPOOL, polled, never one ``_idle``
            # read (PR #3582 R1/Q1). ``_idle`` can return in the gap before the
            # queued steer opens its own turn, and the boundary's
            # ``remove_owner_row`` is best-effort (a contended flock is a
            # documented miss), so the backup's real consumer may be the NEXT
            # first-turn drain, deduping it by ``has_admitted_command``. That
            # pass is run here while idle. A lost steer never reaches one row and
            # times out; a duplicate fails the exact counts below.
            async def _settled() -> None:
                while True:
                    if not (successor.is_busy() or successor_session.is_streaming):
                        if _rows_produced_by(directory, "queued-steer-1"):
                            if not peek_inbox(directory):
                                return
                            await successor_session._drain_spooled_peer_inbox()
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(_settled(), 10)
            assert len(_rows_produced_by(directory, "existing-1")) == 1
            assert len(_rows_produced_by(directory, "queued-steer-1")) == 1
            assert peek_inbox(directory) == [], "a delivered backup must be consumed"
        finally:
            await _stop_quietly(successor)
    finally:
        parked.release.set()
        await _stop_quietly(live)


async def _queued_steer_backed_up_across_ticks(tmp_path: Path):
    """The live owner after three ticks over a queued ``mode=steer`` owner row.

    The premise of the cell below, the same three ticks as the cell above: the
    tick steers the row into the turn in flight (whose ``_admit_steer`` re-spools
    it as ``mailbox`` insurance), and the next ticks must leave both backups alone.
    """
    from tests.unit.session.runtime.test_steer_durability import (
        _live_turn_with_a_queued_steer,
    )

    _, live, parked, directory = await _live_turn_with_a_queued_steer(tmp_path, "existing-1")
    append_inbox(directory, _owner_row("queued steer", "queued-steer-1", mode="steer"))
    assert await child_mod._drain_inbox_into(live, live=True) == 1
    for _ in range(2):
        assert await child_mod._drain_inbox_into(live, live=True) == 0
    rows = peek_inbox(directory)
    assert [r.command_id for r in rows] == ["existing-1", "queued-steer-1"]
    assert all(r.mode == "mailbox" for r in rows), "both are durability backups now"
    return live, parked, directory


@pytest.mark.asyncio
async def test_a_replayed_steer_keeps_its_backup_until_its_boundary(tmp_path: Path) -> None:
    """The successor's FIRST-TURN drain must not eat a replayed steer's insurance.

    The successor's boot drain steers ``queued-steer-1`` into the turn its
    ``existing-1`` replay opens, and ``_admit_steer`` spools it as insurance. The
    first-turn drain (``Session._drain_spooled_peer_inbox``) that next opens a
    turn meets that row while the steer is still only on the in-memory queue; on
    the unfixed tree it answered "already on the steering queue" AND consumed the
    row, so a successor lost before the steer's row was written took an
    acknowledged message with it: the third runtime below found 0 rows.

    The successor is parked inside ``existing-1``'s provider call, which holds
    exactly that state (steer queued, no row, insurance spooled), and the drain is
    called there directly: in production it runs at the open of the next turn,
    and whether that turn's own drain wins the inbox lease against the boot
    drain's batch is a scheduling race this cell must not depend on.
    """
    from tests.unit.session.runtime.test_steer_durability import (
        STEER_TEXT,
        _boot_successor,
        _ParkedStream,
        _rows_produced_by,
        _stop_quietly,
    )

    live, parked, directory = await _queued_steer_backed_up_across_ticks(tmp_path)
    stream = _ParkedStream([text_turn(f"parked {i}") for i in range(4)], park_on=STEER_TEXT)
    session = build_session(directory, stream)
    successor = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    successor._maybe_name_conversation = lambda text: None
    try:
        await child_mod._drain_inbox_into(successor)
        await asyncio.wait_for(stream.entered.wait(), 5)
        assert [getattr(m, "id", None) for m in session.queued_steering()] == ["queued-steer-1"]
        assert _rows_produced_by(directory, "queued-steer-1") == [], "premise: before the boundary"
        assert [r.command_id for r in peek_inbox(directory)] == ["queued-steer-1"]
        await session._drain_spooled_peer_inbox()
        assert [r.command_id for r in peek_inbox(directory)] == [
            "queued-steer-1"
        ], "the replayed steer's only durable copy was consumed by the first-turn drain"
        _, third, _ = await _boot_successor(tmp_path)
        try:
            assert len(_rows_produced_by(directory, "queued-steer-1")) == 1
        finally:
            await _stop_quietly(third)
    finally:
        stream.release.set()
        parked.release.set()
        await _stop_quietly(successor)
        await _stop_quietly(live)


@pytest.mark.asyncio
async def test_a_refused_spool_commit_does_not_fail_the_owners_turn(
    tmp_path: Path, monkeypatch
) -> None:
    """PR #3582 R2: the first-turn drain's commit refusal is contained, then retried.

    ``remove_owner_row`` rewrites under the inode flock only, so it can land
    under a read batch's snapshot and ``commit_inbox_batch`` refuses with
    ``OSError("inbox snapshot prefix changed")``. On the unfixed tree that
    escaped ``_run_turn_pipeline`` and failed the turn. The refusal is forced
    here once, at the commit the race reaches; the turn must still answer, and
    the next turn must deliver the spooled row exactly once.
    """
    from local_operator.session.runtime import inbox as inbox_mod

    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(6)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    handle._maybe_name_conversation = lambda text: None
    message_id = "peer-" + "b" * 32
    append_inbox(
        directory,
        InboxLine(
            text="note spooled while cold",
            sender={"session_id": "synthetic-sender", "pid": 1, "name": "synthetic"},
            mode="mailbox",
            wake=False,
            source=SOURCE_PEER,
            message_id=message_id,
        ),
    )
    real_commit = inbox_mod.commit_inbox_batch
    refusals: list[int] = []

    def refuse_once(batch) -> None:
        if not refusals:
            refusals.append(1)
            raise OSError("inbox snapshot prefix changed")
        real_commit(batch)

    monkeypatch.setattr(inbox_mod, "commit_inbox_batch", refuse_once)
    try:
        assert await asyncio.wait_for(handle.prompt("first", command_id="r2-1"), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert refusals == [1], "premise: the first-turn drain's commit was refused"
        assert _landed(directory, "r2-1")
        assert "reply 0" in (directory / "transcript.jsonl").read_text(), "the turn failed"
        assert await asyncio.wait_for(handle.prompt("second", command_id="r2-2"), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert (directory / "transcript.jsonl").read_text().count(message_id) == 1
        assert peek_inbox(directory) == []
    finally:
        await handle.dispose()


def test_owner_row_removal_waits_out_an_open_read_batch(tmp_path: Path) -> None:
    """#3610: a steer boundary must not rewrite the spool under an open read batch.

    ``remove_owner_row`` rewrote the file while a batch held its snapshot, so the
    batch's commit refused ("inbox snapshot prefix changed") and the successor's
    boot drain failed. With the batch open the removal is skipped and the commit
    lands; once the batch closes the same removal succeeds.
    """
    from local_operator.session.runtime.inbox import (
        claim_inbox_batch,
        commit_inbox_batch,
        leave_read_batch,
        release_inbox_batch,
        remove_owner_row,
        try_enter_read_batch,
    )

    append_inbox(tmp_path, _owner_row("first", "row-1"))
    append_inbox(tmp_path, _owner_row("second", "row-2"))
    batch = try_enter_read_batch(tmp_path)
    assert batch is not None
    claim_inbox_batch(batch)
    try:
        batch.handled.update(i for i, _ in batch.rows)
        assert remove_owner_row(tmp_path, "row-1") is False, "a batch owns the spool"
        commit_inbox_batch(batch)  # raised OSError before the fix
    finally:
        release_inbox_batch(batch)
        leave_read_batch(batch)
    assert peek_inbox(tmp_path) == []
    append_inbox(tmp_path, _owner_row("third", "row-3"))
    assert remove_owner_row(tmp_path, "row-3") is True
    assert peek_inbox(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("inline_ui", [False, True])
async def test_successor_replays_the_persisted_owner_opt_in(
    tmp_path: Path, inline_ui: bool
) -> None:
    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn("settled") for _ in range(4)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        row = replace(
            _owner_row("replay after restart", "successor-id"),
            sender={"input_surface": "tui", "inline_ui": not inline_ui},
            inline_ui=inline_ui,
        )
        assert append_inbox(directory, row)
        assert await asyncio.wait_for(child_mod._drain_inbox_into(handle), 10) == 1
        await asyncio.wait_for(_idle(session, handle), 10)
        assert _user_rows(directory, row.text) == 1
        assert peek_inbox(directory) == []
        [turn] = [request for request in stream.requests if request.purpose == "turn"]
        assert INSTRUCTIONS not in turn.system_blocks
        assert turn.inline_ui_hint == (INSTRUCTIONS if inline_ui else None)
        assert turn.messages[-1].text == row.text
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_watcher_delivers_a_spooled_row_within_the_poll_bound(tmp_path: Path) -> None:
    """The spool is the ONLY delivery path once a live admission answered
    ``queued``: its poll interval is therefore a straight additive delay on the
    turn's start (measured 2026-12-27 12:07: 2 s owner-ACK budget + up to 1.0 s
    poll before the turn could even begin). Pin the bound against the real
    constant: a row appended while the watcher sleeps must land inside one poll
    interval plus generous scheduling slack, and far below the old 1.0 s tick.
    """
    import time

    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn("settled") for _ in range(8)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    stop = asyncio.Event()
    watcher: asyncio.Task[None] | None = None
    try:
        # Warm the turn path BEFORE the timed window: the first _run_turn of a
        # fresh interpreter pays one-time lazy imports (guard.work_friction is
        # ~1.2 s), and a cold measurement would time those, not the poll.
        assert await asyncio.wait_for(handle.prompt("warm up", command_id="poll-warm"), 60)
        await asyncio.wait_for(_idle(session, handle), 30)
        watcher = asyncio.create_task(child_mod._watch_live_inbox(handle, stop))
        # Let the watcher finish its first pass and enter the poll sleep, so the
        # measurement is of the sleep interval and not of that first pass.
        await asyncio.sleep(0.05)
        started = time.monotonic()
        assert append_inbox(directory, _owner_row("wake up", "poll-bound-1"))
        deadline = started + 5.0
        while not _landed(directory, "poll-bound-1"):
            assert time.monotonic() < deadline, "the spooled row never landed"
            await asyncio.sleep(0.01)
        elapsed = time.monotonic() - started
        assert elapsed < 0.75, (
            f"spooled row took {elapsed:.2f}s to land; LIVE_INBOX_POLL_S="
            f"{child_mod.LIVE_INBOX_POLL_S} must stay well under a second"
        )
        await asyncio.wait_for(_idle(session, handle), 30)
        assert _user_rows(directory, "wake up") == 1
    finally:
        stop.set()
        if watcher is not None:
            await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_reserved_queued_row_is_repolled_every_tick_and_wakes_when_it_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """2026-12-29 14:19: a queued voice admission sat 18 s behind a reservation.

    The row a ``queued`` receipt promised is left in the file by
    ``_LeaveQueued`` while the owner's own in-flight admission still holds its
    ``command_id``. That condition clears WITHOUT the inbox changing, so the
    watcher must keep polling at ``LIVE_INBOX_POLL_S``; it used to record the
    unchanged file as idle and skip it for ``LIVE_INBOX_RECHECK_S`` (30 s),
    which is exactly the window the operator watched the HUD sit in
    ``Thinking...`` before cancelling.
    """
    monkeypatch.setattr(child_mod, "LIVE_INBOX_POLL_S", 0.02)
    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    stop = asyncio.Event()
    passes = 0
    real = child_mod._drain_inbox_into

    async def counted(*args, **kwargs):
        nonlocal passes
        passes += 1
        return await real(*args, **kwargs)

    watcher: asyncio.Task[None] | None = None
    try:
        # The owner's own admission still holds this command_id mid-flight.
        assert handle._command_reservations.reserve("q-14-19", kind="prompt")
        append_inbox(directory, _owner_row("Slack. Go to Slack.", "q-14-19"))
        caplog.set_level(logging.INFO, logger=child_mod.__name__)
        monkeypatch.setattr(child_mod, "_drain_inbox_into", counted)
        watcher = asyncio.create_task(child_mod._watch_live_inbox(handle, stop))
        # Wait (bounded) until the row has been DEFERRED several times: a fixed
        # sleep is timing-sensitive on a loaded host (one run saw 1 pass in
        # 0.4 s). Pre-fix this never reaches 3 — the unchanged-file skip parks
        # the row after the first pass for LIVE_INBOX_RECHECK_S.
        deadline = time.monotonic() + 10.0
        while passes < 3 or not any("left in place (owner_reserved)" in m for m in caplog.messages):
            assert (
                time.monotonic() < deadline
            ), f"a deferred row must be re-polled every tick, got {passes} pass(es)"
            await asyncio.sleep(0.02)
        assert [r.command_id for r in peek_inbox(directory)] == ["q-14-19"]
        # The owner's admission releases the id: the watcher must wake on its
        # next tick, not after LIVE_INBOX_RECHECK_S.
        handle._command_reservations.reject("q-14-19")
        released = time.monotonic()
        while not _landed(directory, "q-14-19"):
            assert time.monotonic() - released < 5.0, "the deferred row never woke"
            await asyncio.sleep(0.02)
        assert time.monotonic() - released < 2.0
        await asyncio.wait_for(_idle(session, handle), 10)
        assert any(
            "live inbox: queued prompt q-14-19 admitted on this runtime" in m
            for m in caplog.messages
        )
    finally:
        stop.set()
        if watcher is not None:
            await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_turn_held_row_keeps_the_unchanged_file_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Review MAJOR 2: only ``owner_reserved`` clears the unchanged-file skip.

    A prompt held behind a TURN is already woken by ``turn_ended`` voiding the
    skip, so the watcher must NOT re-claim it every tick for the life of the
    turn (claim + reader/writer locks + read + settle per tick, PR #3447 m1),
    and an ordinary queued-during-a-turn wait must not warn: it logs once at
    INFO. ``LIVE_INBOX_DEFER_WARN_S`` is shrunk far below the wait on purpose —
    the skip means the deferred branch is never re-entered to warn.
    """
    monkeypatch.setattr(child_mod, "LIVE_INBOX_POLL_S", 0.02)
    monkeypatch.setattr(child_mod, "LIVE_INBOX_DEFER_WARN_S", 0.05)
    session, handle, stream = await _deliver_a_job_result_and_hold_it(tmp_path)
    passes = 0
    real = child_mod._drain_inbox_into

    async def counted(*args, **kwargs):
        nonlocal passes
        passes += 1
        return await real(*args, **kwargs)

    stop = asyncio.Event()
    watcher: asyncio.Task[None] | None = None
    caplog.set_level(logging.INFO, logger=child_mod.__name__)
    try:
        append_inbox(tmp_path / "sess", _owner_row("queued while busy", "turn-1"))
        monkeypatch.setattr(child_mod, "_drain_inbox_into", counted)
        watcher = asyncio.create_task(child_mod._watch_live_inbox(handle, stop))
        deadline = time.monotonic() + 10.0
        while not any("left in place (turn_in_flight)" in m for m in caplog.messages):
            assert time.monotonic() < deadline, "the turn-held deferral was never logged"
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.5)  # ~25 poll ticks with the skip holding
        assert passes == 1, f"a turn-held row must stay under the skip, got {passes} pass(es)"
        own_warnings = [
            record
            for record in caplog.records
            if record.name == child_mod.__name__ and record.levelno >= logging.WARNING
        ]
        assert not own_warnings, (
            "an ordinary queued-during-a-turn wait must not warn: "
            f"{[r.getMessage() for r in own_warnings]}"
        )
        stream.release.set()
        deadline = time.monotonic() + 10.0
        while not _landed(tmp_path / "sess", "turn-1"):
            assert time.monotonic() < deadline, "the row never woke after the turn ended"
            await asyncio.sleep(0.02)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert peek_inbox(tmp_path / "sess") == []
    finally:
        stop.set()
        stream.release.set()
        if watcher is not None:
            await asyncio.wait_for(watcher, 5)
        await handle.dispose()


@pytest.mark.asyncio
async def test_drain_reports_a_deferred_row_with_its_reason(tmp_path: Path) -> None:
    """``out`` tells a deferred row (owner still holds the id) from an idle inbox."""
    directory = tmp_path / "sess"
    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(directory, stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        assert handle._command_reservations.reserve("r-1", kind="prompt")
        append_inbox(directory, _owner_row("reserved words", "r-1"))
        out: dict[str, Any] = {}
        delivered = await asyncio.wait_for(
            child_mod._drain_inbox_into(handle, live=True, out=out), 10
        )
        assert delivered == 0
        assert out.get("deferred") == 1
        assert out.get("deferred_reason") == "owner_reserved"
        assert [r.command_id for r in peek_inbox(directory)] == ["r-1"]
        # The in-flight admission releases the id without landing the row (the
        # boundary timed out and the daemon spooled it): the next pass delivers.
        handle._command_reservations.reject("r-1")
        out2: dict[str, Any] = {}
        delivered2 = await asyncio.wait_for(
            child_mod._drain_inbox_into(handle, live=True, out=out2), 10
        )
        assert delivered2 == 1
        assert not out2.get("deferred")
        await asyncio.wait_for(_idle(session, handle), 10)
        assert _landed(directory, "r-1")
        assert peek_inbox(directory) == []
        assert _user_rows(directory, "reserved words") == 1
    finally:
        await handle.dispose()
