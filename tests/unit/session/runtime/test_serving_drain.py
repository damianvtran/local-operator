"""The drain latch: leaving a build behind WITHOUT aborting what is running.

``begin_retire`` refuses while any work would be lost, and that refusal is the
defect the bound exists to bound: a session busy for hours never reaches an
idle instant, so a runtime whose install was replaced underneath it keeps
executing a tree that is gone. ``begin_drain`` (design §4 F1) drops the idle
gate and keeps every other guarantee — no new work is admitted, nothing in
flight is touched, and a message that arrives while the runtime is still
finishing is SPOOLED for the successor rather than dropped or run against the
build that is leaving.

Exercised the way ``test_cut_off_turns._LatchHost`` exercises the sibling
latch: the handle's real methods over a stub session and a stub predicate, so
the assertions land on the latch rather than on a runtime boot (the e2e stage
covers the boot).
"""

from __future__ import annotations

import asyncio
import base64
import struct
import threading
import time
import zlib
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.buildwatch import UpdateLock
from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE, AsyncJob
from local_operator.harness.types import (
    AudioContent,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from local_operator.harness.wake import WakeSchedule, WakeScheduler
from local_operator.mobile.command_reservation import CommandReservations
from local_operator.mobile.types import SessionProjection
from local_operator.session.attachments import AttachmentStore
from local_operator.session.errors import RuntimeRetiring
from local_operator.session.runtime import process as process_module
from local_operator.session.runtime.inbox import (
    INBOX_NAME,
    SOURCE_USER,
    SPOOL_RECEIPT_PROMPT,
    SPOOL_RECEIPT_WAKE,
    peek_inbox,
)
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.runtime.types import LEAVING_FOR_BUILD, SIGNAL_DRAIN_CAUSE
from local_operator.session.session import Session
from tests.e2e.harness import ScriptedStream, build_session, text_turn


class FakeSession:
    """The slice of Session these latches touch."""

    def __init__(self, directory: Path, *, busy: bool = True) -> None:
        self.transcript = SimpleNamespace(directory=directory)
        self.busy = busy
        self.notes: list[tuple[str, str]] = []
        self.deliberate = 0
        self.peer_calls: list[tuple[str, str, bool]] = []
        #: ``Session.disposal_cuts_a_turn``, which is the ONLY evidence the
        #: cut-off note is now gated on. ``False`` is the default because a
        #: stub that claimed a live turn without one would pin the note's
        #: placement rather than its gate (agent review round 1, MAJOR-1).
        self.cuts_a_turn = False

    # -- the two verdict writers -------------------------------------------
    def note_cut_off(self, cause: str, detail: str = "") -> None:
        self.notes.append((cause, detail))

    def note_deliberate_stop(self) -> None:
        self.deliberate += 1

    def disposal_cuts_a_turn(self) -> bool:
        return self.cuts_a_turn

    # -- peer delivery ------------------------------------------------------
    async def receive_peer_message(
        self,
        text: str,
        *,
        mode: str = "mailbox",
        wake: bool = False,
        sender: Any = None,
        message_id: str | None = None,
    ) -> str:
        self.peer_calls.append((text, mode, wake))
        return "delivered"


class DrainHost:
    """``ServingSessionHandle``'s drain latch over a stub session.

    ``may_refresh`` is the only thing stubbed about the predicate: a runtime
    that reports work it would lose, which is the case the whole rung exists
    for.
    """

    begin_drain = ServingSessionHandle.begin_drain
    # Bound for the same reason as the latch it undoes: the release is what makes the
    # session take work again after an abandoned handover (``process._abandon_move``),
    # and a rig that re-implemented it would pin nothing about the real latch.
    end_drain = ServingSessionHandle.end_drain
    begin_retire = ServingSessionHandle.begin_retire
    # The EXIT rung that writes what the two latches recorded, bound here for
    # the same reason they are: the note's placement is the behaviour under
    # test, and a stub that re-implemented it would pin nothing.
    _note_retirement_cut_off = ServingSessionHandle._note_retirement_cut_off
    # Bound like any other method: ``_retiring_refusal`` reads the handle's own
    # latched cause to choose its sentence, so the stub has to hand it ``self``
    # (design round 4, D10).
    _retiring_refusal = ServingSessionHandle._retiring_refusal
    _spool_for_successor = ServingSessionHandle._spool_for_successor
    _stage_refs_for_successor = ServingSessionHandle._stage_refs_for_successor
    # The undo the steer door runs when the session refuses a queued message:
    # bound so a refused steer takes its own exception rather than an
    # AttributeError from this partial double.
    _forget_spooled_owner_row = ServingSessionHandle._forget_spooled_owner_row
    _session_directory = ServingSessionHandle._session_directory
    receive_peer_message = ServingSessionHandle.receive_peer_message
    _admits_into_live_turn = ServingSessionHandle._admits_into_live_turn
    _note_deliberate_stop = ServingSessionHandle._note_deliberate_stop
    _check_loop_thread = lambda self: None  # noqa: E731 — the real one only asserts

    def __init__(self, session: FakeSession, *, busy: bool = True) -> None:
        self._session = session
        self._busy = busy
        self._retiring_cause = ""
        self._retiring_detail = ""
        self._draining = False
        self._exit_committed = False
        self._disposing = False
        # The UPDATE WINDOW's state, which the production ``__init__`` owns and the
        # admission paths read beside the drain latch above (``serving`` docstring,
        # ``types.UPDATING``). Empty here: every cell in this file is about a drain,
        # and the window's own cells live in ``test_update_window.py`` — but the
        # attributes have to exist, because ``prompt``/``steer``/``receive_peer_message``
        # are the REAL methods and a host that omits them is a host that raises.
        self._updating = ""
        self._update_failed = ""
        self._update_lock = UpdateLock()
        self._applied_update = ""
        # The real handle always creates this projection before its fold. This
        # borrowed-method host must carry that same legacy/negotiated contract,
        # not hide a missing production attribute behind a defaulting getter.
        self._projection = SessionProjection(session_id="drain-fixture", pid=0)
        self._fold = SimpleNamespace(note_peer_message=lambda *_a, **_k: None)
        # The steer door's arrival-order mutex, owned by the production
        # ``__init__`` and read by the real ``steer`` these hosts borrow.
        self._steer_admission_lock = asyncio.Lock()

    def may_refresh(self) -> str:
        return "busy" if self._busy else ""

    def _notify(self) -> None:
        pass


def _host(tmp_path: Path, *, busy: bool = True) -> tuple[DrainHost, FakeSession]:
    session = FakeSession(tmp_path / "sessions" / "s1")
    session.transcript.directory.mkdir(parents=True, exist_ok=True)
    return DrainHost(session, busy=busy), session


# -- the residency predicate's warm-window term (QA round 1, Q-1) ----------------
#
# Only these tests use the REAL ``may_refresh``. Everything else in this file
# stubs the predicate wholesale, because there the LATCH is what is under test;
# Q-1 lives inside the predicate, where the wedge was.


class PredicateHost:
    """The production ``may_refresh`` over stubbed terms."""

    may_refresh = ServingSessionHandle.may_refresh

    def __init__(self, *, busy: bool = False, wake_due_ms: int | None = None) -> None:
        self._busy = busy
        self._wake_due_ms = wake_due_ms
        # ``may_refresh`` reads the signal-drain latch; a real handle starts False.
        self._draining = False

    def is_busy(self) -> bool:
        return self._busy

    def next_wake_due_at(self) -> int | None:
        return self._wake_due_ms


def test_may_refresh_names_a_wake_inside_the_warm_window() -> None:
    """The term, through the shared home, on a handle whose accessor answers."""
    now_ms = int(time.time() * 1000)
    assert (
        PredicateHost(wake_due_ms=now_ms + 1_000).may_refresh() == "wake due within the warm window"
    )
    assert PredicateHost(wake_due_ms=now_ms + 3_600_000).may_refresh() == ""
    assert PredicateHost(busy=True, wake_due_ms=now_ms).may_refresh() == "busy", "busy wins"


def test_a_committed_drain_does_not_hold_for_a_wake_inside_the_warm_window() -> None:
    """A signalled, idle runtime leaves at its boundary; the successor owns the wake.

    #3028 node control (c): the warm-window hold made an idle runtime wait out
    the 120 s signal drain because its recurring wake was due soon.
    """
    host = PredicateHost(wake_due_ms=int(time.time() * 1000) + 1_000)
    host._draining = True
    assert host.may_refresh() == ""


def test_may_refresh_fails_open_when_the_warm_window_probe_breaks(monkeypatch) -> None:
    """Q-1: a predicate that cannot be evaluated must NEVER pin the runtime.

    The blocker QA found was this exact shape: the term was reached through a
    function-local import of ``...runtime.process``, which a runtime executing
    that module as ``__main__`` answers from DISK — so at the one moment the
    predicate mattered most (the loaded tree had been replaced) it raised
    ``ImportError``. ``process._idle_for_refresh`` reads a failing predicate as
    "not idle" by design, so the drain never saw an idle instant, never reached
    ``begin_retire``/``_clean_exit``, and the session was refused forever while
    holding the lease — no successor could boot. The helper now lives in the
    stdlib-only module both sides import, and the consult is guarded besides:
    a raising probe reads as "no wake", the same answer the helper gives its
    own broken accessor.
    """
    from local_operator.session.runtime import serving as serving_mod

    def explode(_handle: Any, **_kwargs: Any) -> bool:
        raise ImportError("cannot import name 'process' from 'local_operator.session.runtime'")

    monkeypatch.setattr(serving_mod, "_wake_within_window", explode)
    assert PredicateHost().may_refresh() == "", "a broken probe must not pin the runtime"


def test_the_warm_window_term_is_not_reached_through_the_runtime_module() -> None:
    """Q-1's pin on the construct, not just the behaviour.

    The behavioural pin is the ARMED e2e stage (``test_runtime_refresh_e2e``),
    which is the only place the loaded tree can actually be gone — the repo's
    own interpreter is an editable venv, where the probe is disarmed, which is
    why the wedge shipped. This one is cheap insurance that the exact construct
    that caused it cannot come back: an import of the runtime module from
    inside the predicate. Read off the SOURCE, because a call cannot tell the
    two homes apart while the tree is intact — both return the same bool.
    """
    import inspect

    from local_operator import buildwatch
    from local_operator.session.runtime import process, serving

    assert serving._wake_within_window is buildwatch.wake_within_window
    assert process._wake_within_window is buildwatch.wake_within_window
    source = inspect.getsource(ServingSessionHandle.may_refresh)
    assert "session.runtime.process import" not in source, "the wedge's construct is back"
    assert "runtime.process" not in inspect.getsource(buildwatch.wake_within_window).replace(
        "runtime", ""
    ), "the shared home must not reach back into the runtime"


# -- the latch ------------------------------------------------------------------


def test_begin_drain_latches_while_a_turn_is_running(tmp_path: Path) -> None:
    """The one difference from ``begin_retire``: the latch does not wait."""
    host, session = _host(tmp_path, busy=True)
    assert host.begin_retire("runtime-retired") is False, "the soft rung still refuses"
    assert host._retiring_cause == ""

    assert host.begin_drain("runtime-retired", " (0.54.33@7fe8b10 → 0.54.39@dec7933)") is True
    assert host._retiring_cause == "runtime-retired"
    assert host._draining is True
    assert host._exit_committed is False, "the exit has not been taken yet"
    # The refusal is a TYPED admission category carrying the shared sentence,
    # and that sentence deliberately does NOT name the internal cause token any
    # more — the token was the complaint (design round 1, D2). The cause is
    # still on the handle, which the assertion above pins.
    refusal = host._retiring_refusal()
    assert isinstance(refusal, RuntimeRetiring)
    assert "runtime-retired" not in str(refusal)
    assert session.notes == [], "no turn is being cut off, so no cut-off may be recorded"


def test_the_refusal_describes_the_departure_the_handle_latched(tmp_path: Path) -> None:
    """D10/MAJOR-2: one gate, two departures, and the sentence follows the cause.

    ``prompt`` refuses for the whole of ANY drain, and ``begin_drain`` latches
    from the SIGTERM arm too — so this accessor served a signalled runtime the
    build sentence, "the one it loaded is gone from disk", under a notice that
    correctly said the session had been signalled to stop. The cause the handle
    latched is the discriminator, and it survives to the exit rung because
    ``process._drain_for`` re-passes ``drain.cause`` to ``begin_retire``.

    ALL THREE ARMS ARE PINNED HERE, because a fix to one is exactly how another
    goes wrong. The signal arm gets a sentence of its own. The build arm IS named
    now, and the term that makes that safe is ``_draining`` WITHOUT a committed
    exit, which is the DRAIN and nothing else: the cause it shares with ``/move``
    is latched by ``begin_retire``, which commits its exit in the same
    synchronous step (``server._retire_for``, both of its callers), so a moved or
    rotated session cannot reach the build sentence through this accessor. That
    term is what the old comment here said was missing — "the phrase, not the
    cause, tells them apart" — and with the drain's own state in hand the raiser
    CAN say which departure it is, and has to: the refusal's TAIL is chosen off
    the same token, and only a build drain owes a successor (memo §4.2 piece 3).
    The move case is pinned below, where leaving it unnamed is still right.

    AND A THIRD ARM: the reaper's ``idle-exit`` latch — a departure with no
    successor at all, which used to inherit the build sentence with nobody having
    compared a build (round 5, MINOR-1/U14/D11).
    """
    host, _session = _host(tmp_path, busy=True)

    assert host.begin_drain(SIGNAL_DRAIN_CAUSE, "SIGTERM: drained to the turn's end") is True
    signalled = host._retiring_refusal()
    assert isinstance(signalled, RuntimeRetiring)
    assert signalled.trigger == RuntimeRetiring.SIGNAL, signalled.trigger
    assert signalled.HEAD == RuntimeRetiring.HEAD_SIGNALLED, signalled.HEAD
    assert "newer build" not in str(signalled), str(signalled)
    assert "send it again" in str(signalled), "the one act left still has to be named"
    assert signalled.TAIL == RuntimeRetiring.TAIL, signalled.TAIL
    assert SIGNAL_DRAIN_CAUSE not in str(signalled), str(signalled)

    host, _session = _host(tmp_path, busy=True)
    assert host.begin_drain("runtime-retired", " (0.54.33@7fe8b10 → 0.54.39@dec7933)") is True
    build = host._retiring_refusal()
    assert isinstance(build, RuntimeRetiring)
    assert build.trigger == RuntimeRetiring.BUILD, build.trigger
    assert build.HEAD == RuntimeRetiring.HEAD, build.HEAD
    assert build.TAIL == RuntimeRetiring.TAIL_HANDOVER, build.TAIL
    # IT ASKS FOR THE RE-SEND AND NAMES THE DESTINATION, which is the pair of
    # facts this arm can establish (UX round 1, U5). What it must NOT do is
    # claim the message is on its way: this accessor serves the arms where the
    # spool FAILED (an unwritable inbox) or was impossible (a recording), and
    # the previous wording — "a newer build is starting here to carry on" — read
    # as carriage while the user's message had been dropped (QA round 1, Q-2).
    assert "send it again" in str(build), "the next act has to be named: " + str(build)
    assert "new build is up" in str(build), str(build)
    assert "carry on" not in str(build), "this arm did not carry the message: " + str(build)
    assert "queued" not in str(build), "this arm did not queue the message: " + str(build)

    # THE FOURTH ARM: a message that IS carried. Reached where the caller cannot
    # wait for a turn this runtime will not run — a loop's ``prompt_and_wait``,
    # which correlates on an ``AgentEndEvent`` from THIS runtime and would
    # otherwise be handed a refusal that tells it to re-send a message the
    # successor already holds (``attached.prompt_and_wait``).
    carried = RuntimeRetiring(leaving=LEAVING_FOR_BUILD, queued=True)
    assert carried.trigger == RuntimeRetiring.BUILD, carried.trigger
    assert carried.TAIL == RuntimeRetiring.TAIL_QUEUED, carried.TAIL
    assert "queued" in str(carried), str(carried)
    assert "send it again" not in str(
        carried
    ), "a carried message must not be handed advice to re-send it: " + str(carried)

    # ``/move`` and the viewer-driven rotate share that cause token and latch
    # through ``begin_retire``: no build was compared and no successor is owed,
    # so the accessor must not name a build for either. This is the assertion the
    # build arm above used to carry, kept where it is still true and now actually
    # discriminating — as written it passed for the DRAIN, which is the case that
    # needed the sentence.
    host, _session = _host(tmp_path, busy=False)
    assert host.begin_retire("runtime-retired", "moved") is True
    moved = host._retiring_refusal()
    assert isinstance(moved, RuntimeRetiring)
    assert moved.trigger == "", moved.trigger
    assert moved.HEAD == RuntimeRetiring.HEAD_UNNAMED, moved.HEAD
    assert moved.TAIL == RuntimeRetiring.TAIL, moved.TAIL

    # The reaper's quiet exit: nothing compared a build, so ``busy=False`` is
    # what lets ``begin_retire`` latch at all.
    host, _session = _host(tmp_path, busy=False)
    assert host.begin_retire("idle-exit", "idle for 20s with no viewer") is True
    idle = host._retiring_refusal()
    assert isinstance(idle, RuntimeRetiring)
    assert idle.trigger == "", idle.trigger
    assert idle.HEAD == RuntimeRetiring.HEAD_UNNAMED, idle.HEAD
    assert "newer build" not in str(idle), "nothing checked a build on the idle-exit rung: " + str(
        idle
    )


@pytest.mark.parametrize(
    "token",
    ["", "retiring", "probably-fine", RuntimeRetiring.SIGNAL, RuntimeRetiring.BUILD],
)
def test_only_the_two_enumerated_triggers_cross_the_transport(token: str) -> None:
    """The decode validates the token, because the far side rebuilds SENTENCES.

    ``admission_error`` is the only entry point that turns a peer's frame into a
    local exception, and its contract is the module docstring's: an enumerated
    category and nothing else — which is why the count is an int and not a
    string. A trigger is therefore admitted only from the closed set, and
    anything else (including absent, which is what an older runtime sends) means
    "this raiser cannot name its departure" — whose sentence names no departure
    EITHER. It used to be the build sentence, and that is the round-5 finding:
    a signal-draining runtime from this branch's pre-key builds sent no token,
    so the far side told the operator about a build that did not exist while the
    notice above it said the session had been signalled to stop (MINOR-1/U14/
    D11). The phrase arm is the next cell.
    """
    from local_operator.session.errors import admission_error

    decoded = admission_error(RuntimeRetiring.code, None, token)
    assert isinstance(decoded, RuntimeRetiring)
    expected = {
        RuntimeRetiring.SIGNAL: RuntimeRetiring.HEAD_SIGNALLED,
        RuntimeRetiring.BUILD: RuntimeRetiring.HEAD,
    }.get(token, RuntimeRetiring.HEAD_UNNAMED)
    assert decoded.HEAD == expected, (token, decoded.HEAD)


def test_an_unnamed_refusal_is_resolved_from_the_phrase_the_frame_published() -> None:
    """The cross-version arm, on the shapes those runtimes actually send (round 5).

    The raiser cannot help: ``error_trigger`` is new in this branch, so every
    build older than it — a RELEASED one and this branch's own pre-key rungs —
    crosses with ``error_code`` alone. The only witness to which departure
    refused the message is the ``retiring`` frame that crossed on the SAME
    connection moments earlier, so the far side hands its own reading of that
    frame in as evidence (``types.drain_phrase_for_frame``), and the sentence is
    built from it.

    THREE POPULATIONS, one rule. A released runtime's only draining announce is
    the stale-build handover, so it keeps the build sentence; a pre-key rung of
    this branch signal-drains, so it gets the signal sentence under its own
    signal notice; and a phrase the far side cannot place resolves nothing, which
    leaves the sentence that names no departure. The frames below are the wire
    shapes measured in rounds 4 and 5, not invented ones.
    """
    from local_operator.session.errors import admission_error
    from local_operator.session.runtime.types import (
        LEAVING_FOR_BUILD,
        LEAVING_ON_SIGNAL,
        drain_phrase_for_frame,
    )

    # ``8dd605365``: the signal drain, before the phrase key existed (round 3/5).
    pre_key_signal = {"reason": "shutdown-drain", "to": "", "draining": True}
    # A RELEASED build (0.55.4-.6): its only draining announce is the handover.
    released_build = {
        "reason": "stale-build",
        "to": "0.55.6@f4a70b9",
        "draining": True,
    }
    # A frame that named nothing at all.
    names_neither = {"reason": "", "to": "", "draining": True}

    assert drain_phrase_for_frame(pre_key_signal) == LEAVING_ON_SIGNAL
    assert drain_phrase_for_frame(released_build) == LEAVING_FOR_BUILD
    assert drain_phrase_for_frame(names_neither) == ""

    def decode(frame: dict[str, Any]) -> RuntimeRetiring:
        """The far side's own decode: category + the phrase THIS frame published."""
        decoded = admission_error(RuntimeRetiring.code, None, None, drain_phrase_for_frame(frame))
        assert isinstance(decoded, RuntimeRetiring), decoded
        return decoded

    heads = [decode(frame).HEAD for frame in (pre_key_signal, released_build, names_neither)]
    assert heads == [
        RuntimeRetiring.HEAD_SIGNALLED,
        RuntimeRetiring.HEAD,
        RuntimeRetiring.HEAD_UNNAMED,
    ], heads

    # The token wins where a raiser can send one: an inference never overrides
    # the enumeration of the side that latched the drain.
    explicit = admission_error(RuntimeRetiring.code, None, RuntimeRetiring.BUILD, LEAVING_ON_SIGNAL)
    assert isinstance(explicit, RuntimeRetiring), explicit
    assert explicit.HEAD == RuntimeRetiring.HEAD, explicit.HEAD


def test_begin_retire_records_the_cause_and_brands_no_turn(tmp_path: Path) -> None:
    """The latch RECORDS; the DISPOSAL writes, and only for a turn it cuts.

    THE ORDER IS THE FIX (2026-09-17), and the round-1 correction is that the
    second half has a GATE. ``begin_retire`` refuses while anything would be
    lost, so a retirement that names a build is proof that no turn is in
    flight: arming a note at the latch could only ever brand a run this exit did
    not cut — the operator's "Stopped with an error" for an update that caught
    nothing (agent review round 1, MAJOR-1). Both halves are pinned here, and
    the gate with them: the latch leaves the session untouched, and the disposal
    delivers what the latch recorded only when it is aborting a live turn.
    """
    host, session = _host(tmp_path, busy=False)
    assert host.begin_retire("runtime-retired", " (a → b)") is True
    assert host._exit_committed is True
    assert host._retiring_detail == " (a → b)"
    assert session.notes == [], "a latch must not brand a run it is still waiting for"

    host._note_retirement_cut_off()
    assert session.notes == [], "a retirement proves no turn was in flight to cut"

    session.cuts_a_turn = True
    host._note_retirement_cut_off()
    assert session.notes == [("runtime-retired", " (a → b)")]


def test_an_idle_exit_owes_the_session_no_cut_off_at_all(tmp_path: Path) -> None:
    """The quiet rung: same latch, and the same rule as the build rung.

    The idle exit latches so its refusals and its log line are honest (nothing
    is admitted after it), but its whole precondition is that NOTHING is in
    flight, so there is no turn for a note to name. Arming one anyway is what
    the operator hit — a backend update that caught nothing published a durable
    ``error`` row for a run that had already ended, six times on this host
    (2026-09-17). The rung no longer needs a flag to say so: the disposal's own
    evidence decides, identically on every rung (agent review round 1,
    MAJOR-2).
    """
    host, session = _host(tmp_path, busy=False)
    assert host.begin_retire("idle-exit") is True
    assert host._retiring_cause == "idle-exit", "the refusal and the log still need it"
    host._note_retirement_cut_off()
    assert session.notes == []


def test_a_disposal_with_no_latch_still_names_the_shutdown(tmp_path: Path) -> None:
    """The disposal rung's own fallback, which the move must not have eaten.

    A fatal-on-arrival SIGTERM and a host that disposes in place never latch a
    retirement, and both can catch a live turn: the disposal is the only rung
    that can say so, and it says ``runtime-shutdown``.
    """
    host, session = _host(tmp_path, busy=False)
    session.cuts_a_turn = True
    host._note_retirement_cut_off()
    assert session.notes == [("runtime-shutdown", "")]


def test_a_disposing_handle_refuses_the_latch(tmp_path: Path) -> None:
    """A second exit must not race the disposal that is already running.

    Both latches, because the guard was asymmetric until 2026-09-17: a disposal
    owns the ordering from ``_disposing`` on, and the rung that takes the exit
    IN THIS STEP must not commit to a second one. Hardening rather than the fix
    for the cut-off rows (the incident's ordering has the arming well before any
    disposal), but an asymmetry with ``begin_drain`` immediately next door is an
    invitation to write the next rung through it.
    """
    host, _ = _host(tmp_path)
    host._disposing = True
    assert host.begin_drain("runtime-retired") is False
    assert host._draining is False
    assert host.begin_retire("runtime-retired") is False
    assert host._exit_committed is False


# -- admissions during the drain ------------------------------------------------


@pytest.mark.asyncio
async def test_a_peer_wake_during_the_drain_is_spooled_for_the_successor(
    tmp_path: Path,
) -> None:
    """invariant (iv): deferred, not dropped, and never run on the dying build."""
    host, session = _host(tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    receipt = await host.receive_peer_message(
        "the build is moving", mode="steer", wake=True, sender={"name": "peer"}
    )
    assert receipt.detail == SPOOL_RECEIPT_WAKE, receipt
    assert session.peer_calls == [], "a turn must not be started on a build that is leaving"

    directory = session.transcript.directory
    rows = peek_inbox(directory)
    assert len(rows) == 1
    assert rows[0].text == "the build is moving"
    assert rows[0].sender == {"name": "peer"}
    # The successor's boot drain (``process._drain_inbox_into``) reads exactly
    # this file, so the row is what the next engage delivers.
    assert (directory / INBOX_NAME).exists()


@pytest.mark.asyncio
async def test_a_committed_exit_refuses_a_wake_instead(tmp_path: Path) -> None:
    """Once the exit is being taken there is no successor window left, so the
    message keeps the vocabulary refusal the sender can act on."""
    host, session = _host(tmp_path, busy=False)
    assert host.begin_retire("runtime-retired") is True
    with pytest.raises(RuntimeError) as caught:
        await host.receive_peer_message("too late", mode="steer", wake=True)
    assert "send it again" in str(caught.value)
    assert peek_inbox(session.transcript.directory) == []


@pytest.mark.asyncio
async def test_a_quiet_note_is_still_delivered_during_the_drain(tmp_path: Path) -> None:
    """Unchanged behaviour, and deliberately so: a record-only note opens no
    turn, so refusing it would drop something the sender was told had landed."""
    host, session = _host(tmp_path)
    assert host.begin_drain("runtime-retired") is True
    reply = await host.receive_peer_message("fyi")
    assert reply.detail == "delivered"
    assert session.peer_calls == [("fyi", "mailbox", False)]
    assert peek_inbox(session.transcript.directory) == []


def test_a_user_stop_during_the_drain_is_still_the_users_own(tmp_path: Path) -> None:
    """A drain lasts as long as the work does, so a ``/stop`` landing inside it
    ends the turn by the operator's own hand — reporting it as housekeeping
    would misattribute the cancel. Only the committed EXIT suppresses it."""
    host, session = _host(tmp_path)
    assert host.begin_drain("runtime-retired") is True
    host._note_deliberate_stop()
    assert session.deliberate == 1

    host._exit_committed = True
    host._note_deliberate_stop()
    assert session.deliberate == 1, "the retirement owns the verdict from here"


# -- the wake divert (the session side of invariant iv) --------------------------


class WakeHost:
    """``Session``'s wake-handover methods over a stub transcript and a real scheduler.

    The reservation moved INTO the scheduler (``WakeScheduler.hold_pending`` /
    ``handover_pending``), so this host now carries a real one instead of a
    ``_wake_rearms`` list: the handover is strict (it keeps ownership on a failed
    append) and idempotent, and those are exactly the behaviours the cells here
    pin — a stub could not be trusted to reproduce them.
    """

    retire_wakes_to_inbox = Session.retire_wakes_to_inbox
    resume_wakes_from_inbox = Session.resume_wakes_from_inbox
    _release_held_wakes = Session._release_held_wakes
    _spool_wake_to_inbox = Session._spool_wake_to_inbox
    _spool_wake_fire = Session._spool_wake_fire
    _queue_wake_rearm = Session._queue_wake_rearm
    hand_wakes_to_successor = Session.hand_wakes_to_successor

    def __init__(self, directory: Path | None, *, live: tuple[Any, ...] = ()) -> None:
        self._transcript = SimpleNamespace(directory=directory)
        self._wake_deliver_hook: Any = None
        self.persisted: list[list[Any]] = []
        #: The REAL scheduler, so ``hold_pending`` / ``handover_pending`` /
        #: ``release_pending`` behave as they do in the product rather than as a
        #: hand-written stand-in would.
        self._wake = WakeScheduler(
            now=lambda: 1,
            deliver=lambda due: None,  # type: ignore[arg-type,return-value]
            persist=self._persist_wake_schedules,
        )
        self._wake._schedules = list(live)

    def _missed_delivery_note(self, _due: Any) -> None:
        return None

    async def _persist_wake_schedules(self, schedules: list[Any]) -> None:
        self.persisted.append(list(schedules))


def _due(text: str = "check the deploy", *, final: bool = False) -> Any:
    return SimpleNamespace(
        schedule=SimpleNamespace(id="w1", every_ms=None, message=text),
        occurrence=1,
        planned_total=None,
        final=final,
    )


def _final_due(text: str = "check the deploy") -> Any:
    """A fire that RETIRED its schedule: a real ``WakeSchedule``, so the hook can
    copy it into the one-shot the successor owes."""
    return SimpleNamespace(
        schedule=WakeSchedule(id="w1", message=text, next_due_at=1),
        occurrence=1,
        planned_total=1,
        final=True,
    )


@pytest.mark.asyncio
async def test_a_wake_fired_during_the_drain_lands_in_the_inbox(tmp_path: Path) -> None:
    host = WakeHost(tmp_path)
    host.retire_wakes_to_inbox()
    assert host._wake_deliver_hook == host._spool_wake_to_inbox

    await host._spool_wake_to_inbox(_due())
    rows = peek_inbox(tmp_path)
    assert len(rows) == 1
    assert "check the deploy" in rows[0].text
    assert rows[0].mode == "mailbox", "the same mailbox vehicle, never a new one"
    assert rows[0].wake is True, "a fired wake asked for a turn; the successor owes it one"


@pytest.mark.asyncio
async def test_a_retiring_schedule_is_re_armed_instead_of_spooled(tmp_path: Path) -> None:
    """MINOR 3, the sharp half: a fire that RETIRES its schedule leaves nothing
    able to engage the session.

    No index row survives it and no errand is raised for a schedule that has
    already fired, so a spooled note would keep the reminder and never run the
    work until a human opened the conversation. Re-armed as a one-shot due now,
    the supervisor starts a runtime for it and the successor folds it as an
    overdue occurrence.
    """
    host = WakeHost(tmp_path)
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_final_due())

    assert peek_inbox(tmp_path) == [], "the re-arm carries it; a note would double it"
    held = host._wake.held_schedules
    assert len(held) == 1
    rearmed = held[0]
    assert (rearmed.id, rearmed.message) == ("w1", "check the deploy"), "same handle, cancellable"
    assert rearmed.every_ms is None and rearmed.limit is None and rearmed.until_at is None
    assert rearmed.next_due_at > 0, "due now, so the supervisor engages on its next pass"
    # And the held handle is still in the OWNED view, which is what keeps a
    # create in this runtime from allocating it again (the replacement loss).
    assert [row.id for row in host._wake.schedules] == ["w1"]
    assert host._wake.pending_ids() == frozenset({"w1"})


@pytest.mark.asyncio
async def test_a_wake_that_cannot_be_re_armed_is_still_spooled(tmp_path: Path) -> None:
    """The outcome this path must never produce: an occurrence that exists
    neither as a schedule nor as a spooled reminder.

    The fake's schedule here cannot be copied, standing in for any re-arm
    failure (a shape the harness does not model, an OOM between the two writes);
    the hook falls back to the note, loudly.
    """
    host = WakeHost(tmp_path)
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_due(final=True))

    rows = peek_inbox(tmp_path)
    assert len(rows) == 1 and rows[0].wake is True
    assert host._wake.held_schedules == (), "nothing to hand over, and nothing claimed"


@pytest.mark.asyncio
async def test_a_wake_resume_restores_delivery_and_stops_spooling(tmp_path: Path) -> None:
    """``process._abandon_move``: the KEPT build is not being replaced, so the
    fires it kept serving must go back to being DELIVERED.

    The drain spools because the files under this runtime are about to change;
    an abandoned move keeps the build, so that premise is gone. Left installed,
    the spool hook stands for the rest of the process's life and every fire
    lands in an inbox nothing drains until a successor boots (measured
    2026-10-01/02: ~14 h of fires on one desk session, invisible everywhere).
    """
    host = WakeHost(tmp_path)
    delivered: list[Any] = []

    async def _deliver(due: Any) -> None:
        delivered.append(due)

    host._wake_deliver_hook = _deliver
    host.retire_wakes_to_inbox()
    assert host._wake_deliver_hook == host._spool_wake_to_inbox, "precondition"

    await host._spool_wake_to_inbox(_due())
    assert len(peek_inbox(tmp_path)) == 1, "the drain's own fire spools (pinned next door)"

    assert host.resume_wakes_from_inbox() is True
    assert host._wake_deliver_hook is _deliver, "the hook the drain replaced comes back"

    await host._wake_deliver_hook(_due(text="a fire after the resume"))
    assert [fire.schedule.message for fire in delivered] == ["a fire after the resume"]
    assert len(peek_inbox(tmp_path)) == 1, "a fire after the resume must NOT spool again"


def test_a_wake_resume_is_idempotent(tmp_path: Path) -> None:
    """The release can run on every tick; a second call answers False, not a raise."""
    host = WakeHost(tmp_path)

    async def _deliver(due: Any) -> None:
        return None

    host._wake_deliver_hook = _deliver
    host.retire_wakes_to_inbox()
    assert host.resume_wakes_from_inbox() is True
    assert host.resume_wakes_from_inbox() is False


def test_a_wake_resume_never_clobbers_a_hook_another_path_installed(tmp_path: Path) -> None:
    """Only the spool is undone: a hook some other path owns now is not ours."""
    host = WakeHost(tmp_path)

    async def _deliver(due: Any) -> None:
        return None

    async def _sentinel(due: Any) -> None:
        return None

    host._wake_deliver_hook = _deliver
    host.retire_wakes_to_inbox()
    host._wake_deliver_hook = _sentinel
    assert host.resume_wakes_from_inbox() is False
    assert host._wake_deliver_hook is _sentinel, "a resume must not stomp the hook in force"


class PersistHost:
    """The real ``Session._persist_wake_schedules`` over a recording transcript.

    The one piece of the session that review round 2's MINOR 1 turns on: the
    queue a fire leaves behind has to reach disk through the persist the
    scheduler runs right after that fire, not through an exit that may never
    come.
    """

    _persist_wake_schedules = Session._persist_wake_schedules
    retire_wakes_to_inbox = Session.retire_wakes_to_inbox
    _spool_wake_to_inbox = Session._spool_wake_to_inbox
    _spool_wake_fire = Session._spool_wake_fire
    _queue_wake_rearm = Session._queue_wake_rearm

    def __init__(self) -> None:
        self._wake_fired_since_persist = True  # the delivery that just happened
        self._session_id = "s1"
        self._cwd = "/tmp"
        self.appended: list[list[Any]] = []
        self.indexed: list[list[Any]] = []
        self.supervisors = 0
        self._transcript = SimpleNamespace(append_custom=self._record_append)
        #: The reservation now lives in the scheduler, so the fire that reserves
        #: it needs a REAL one to hold the row — the persist these cells pin is
        #: handed the scheduler's owned view, exactly as the pump hands it.
        self._wake = WakeScheduler(
            now=lambda: 1,
            deliver=lambda due: None,  # type: ignore[arg-type,return-value]
            persist=self._persist_wake_schedules,
        )

    async def _record_append(self, _kind: str, payload: dict[str, Any]) -> None:
        self.appended.append(payload["schedules"])

    def _write_wake_index_entry(self, schedules: list[Any], **_kwargs: Any) -> None:
        self.indexed.append(list(schedules))

    def _ensure_wake_supervisor(self) -> None:
        self.supervisors += 1

    def _missed_delivery_note(self, _due: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_a_final_fires_re_arm_is_durable_without_the_exit() -> None:
    """MINOR 1 (review round 2): durable at FIRE time, not at the exit.

    The queue used to be written only by ``hand_wakes_to_successor``, so from
    the fire to an exit that is deliberately unbounded the occurrence existed
    only in memory: the socket ``stop`` op, a SIGTERM, a dispose or a crash in
    that window lost it, and the pump had already persisted the retire, so
    nothing retried it. The scheduler persists immediately after the delivery
    and that persist IS this method, so the queue joins whatever list it is
    handed. The exit write stays as the retry.
    """
    host = PersistHost()
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_final_due())
    assert host._wake.held_schedules, "the fire reserved a re-arm"

    # The pump's own persist, right after that delivery: the list it hands over
    # is the scheduler's OWNED view, which already carries the held row.
    await host._persist_wake_schedules(list(host._wake.schedules))

    assert len(host.appended) == 1
    # The transcript payload is the DUMPED form — that is what becomes durable.
    written = {row["id"]: row for row in host.appended[0]}
    assert list(written) == ["w1"], "the re-arm rode the fire's persist"
    assert written["w1"]["every_ms"] is None and written["w1"]["limit"] is None, "as the one-shot"
    assert [schedule.id for schedule in host.indexed[0]] == [
        "w1"
    ], "the index too, so the supervisor can engage"
    assert host.supervisors == 1, "which is the install-on-demand hook the index write feeds"


@pytest.mark.asyncio
async def test_the_held_re_arm_supersedes_a_live_copy_of_the_same_id(tmp_path: Path) -> None:
    """One row per id on disk: the held one-shot replaces the live schedule.

    A full-list write can carry a pre-fire copy of the same id (a caller that
    prepared its list before the fire landed). Supersession is the SCHEDULER's
    job now, through ``update`` — the full-list writer every caller ends in — so
    that is the path this drives: the reservation must win, or the write would
    reset the owed occurrence back to the schedule that already fired (the
    interleaving the design calls out by name).
    """
    host = PersistHost()
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_final_due())
    live = WakeSchedule(id="w1", message="check the deploy", next_due_at=9, every_ms=3_600_000)
    other = WakeSchedule(id="w2", message="hourly", next_due_at=9, every_ms=3_600_000)

    await host._wake.update([live, other])

    written = {row["id"]: row for row in host.appended[0]}
    assert sorted(written) == ["w1", "w2"], "one row per id"
    assert written["w1"]["every_ms"] is None, "the held one-shot survived the stale copy"
    assert host._wake.pending_ids() == frozenset({"w1"}), "and stayed held"


@pytest.mark.asyncio
async def test_the_handover_writes_live_and_held_wakes_once(tmp_path: Path) -> None:
    """The successor is engaged by the INDEX, so the held one-shot has to reach
    it through the one writer of schedule state — with the same id appearing
    once. The reservation releases only AFTER that write lands."""
    live = WakeSchedule(id="w2", message="hourly", next_due_at=2, every_ms=3_600_000)
    host = WakeHost(tmp_path, live=(live,))
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_final_due())

    assert await host.hand_wakes_to_successor() == 1
    assert len(host.persisted) == 1, "one write, transcript-then-index"
    written = {schedule.id: schedule for schedule in host.persisted[0]}
    assert sorted(written) == ["w1", "w2"], "one row per id"
    assert written["w1"].every_ms is None, "and w1 is the held one-shot"
    assert host._wake.held_schedules == (), "ownership passed with the write"
    assert await host.hand_wakes_to_successor() == 0, "handed over exactly once"


@pytest.mark.asyncio
async def test_an_unspoolable_wake_is_loud_and_does_not_raise(tmp_path: Path) -> None:
    """A drain must not die on a spool write, and a lost wake must leave a trace."""
    host = WakeHost(None)
    await host._spool_wake_to_inbox(_due())


@pytest.mark.asyncio
async def test_the_spooled_row_reaches_the_next_boot_drain(tmp_path: Path) -> None:
    """The end of the chain: what the drain spools is what the successor's boot
    drain delivers, in write order."""
    from local_operator.session.runtime.inbox import (
        InboxLine,
        append_inbox,
        drain_inbox,
    )

    assert append_inbox(
        tmp_path,
        InboxLine(text="wake fired while draining", sender={}, mode="mailbox", written_at=1.0),
    )
    lines = drain_inbox(tmp_path)
    assert [line.text for line in lines] == ["wake fired while draining"]
    assert lines[0].to_json()["mode"] == "mailbox"


# -- the owner's own prompt during the drain (memo §4.2 piece 3 / §7.2) ----------
#
# The incident's user-visible half. A drain refuses new turns for as long as its
# own work takes — measured at 1 h 40 m on the operator's host, with 21 sessions
# draining at once — and for all of it the composer accepted text that the
# runtime then handed straight back ("send it again once the session is running
# again"), which is advice to redo the operation the refusal just performed.
#
# A peer's wake already had the better answer one method over (a spool the
# successor drains at boot). These cells are that answer applied to the OWNER's
# message, and they are driven through the real ``prompt`` because the decision
# — admitted, spooled, or refused — is the method's own.


def _png() -> bytes:
    """A real 1x1 PNG, because the replay checks the stored bytes' magic."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


def _attachment() -> list[ImageContent]:
    """One already-bounded attachment, which is the shape that reaches ``prompt``.

    The composer's own paste path and every in-process caller hand over
    ``ImageContent``, which ``serving._already_bounded`` passes straight through.
    """
    return [
        ImageContent(
            data=base64.b64encode(_png()).decode("ascii"),
            mime_type="image/png",
            path="/tmp/shot.png",
        )
    ]


def _unusable_image() -> list[ImageContent]:
    """A block whose bytes are no image, which the successor's replay would refuse."""
    return [ImageContent(data="AAAA", mime_type="image/png")]


def _document() -> dict[str, str]:
    """The wire's file reference, over bytes the upload already put in the store."""
    stored = AttachmentStore().put_bytes(b"%PDF-1.4\nthe report\n", "application/pdf")
    assert stored is not None
    return {"digest": stored.digest, "name": "report.pdf", "path": "/tmp/report.pdf"}


_WAV = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 28).decode("ascii")


class PromptHost(DrainHost):
    """``DrainHost`` plus the real admission path.

    Bound the way this file binds every other latch: the production method over
    stub collaborators, so the assertion lands on the ADMISSION rather than on a
    runtime boot (the e2e covers the boot).
    """

    prompt = ServingSessionHandle.prompt
    steer = ServingSessionHandle.steer
    # Refusals now release both the reservation and any frozen file ticket;
    # borrow that production path too, rather than masking it with a fake no-op.
    _refuse_admitted = ServingSessionHandle._refuse_admitted
    # The admission half the steer door now delegates to, so the borrow above
    # runs the production body rather than failing on a missing attribute.
    _admit_steer = ServingSessionHandle._admit_steer
    # The join that completes an admission even when the caller is cancelled,
    # and the deferred supervisor raise the admission runs after its lock: both
    # are part of the production ``steer`` body this host borrows.
    _await_steer_admission = ServingSessionHandle._await_steer_admission
    _raise_successor_reader = ServingSessionHandle._raise_successor_reader
    is_busy = ServingSessionHandle.is_busy
    # The admitted path's own queue drain, bound for the same reason the latch is: a
    # release that let a prompt through the refusal check but stalled in a re-implemented
    # drain would pass a weaker assertion than the one this file is making.
    _drain_prompt_queue = ServingSessionHandle._drain_prompt_queue
    # The drain's wait for a turn it did not open; this double's session has no
    # turn lock, so the real method is a no-op here — bound so the drain above
    # runs its production body rather than a trimmed copy.
    _await_turn_lock_free = ServingSessionHandle._await_turn_lock_free
    _observe_prompt_drain = ServingSessionHandle._observe_prompt_drain

    def __init__(self, session: PromptSession, *, busy: bool = True) -> None:
        super().__init__(session, busy=busy)
        self._prompt_commands: dict[str, Any] = {}
        self._command_reservations = CommandReservations(session)
        self._prompt_queue: deque[Any] = deque()
        self._prompt_drain_task: asyncio.Task[None] | None = None
        self._pending_futures: dict[str, Any] = {}
        self._background_tasks: set[Any] = set()
        self._mcp_grant_tasks: set[Any] = set()
        self._mcp_reload_tasks: set[Any] = set()
        self._goal_loop = None
        self._loop_command_id: str | None = None
        self._loop = asyncio.get_running_loop()
        self._fold = SimpleNamespace(
            note_peer_message=lambda *_a, **_k: None,
            note_user_message=lambda *_a, **_k: None,
        )
        self._projection = SimpleNamespace(queued_count=0)
        # The auto-naming hop the ADMITTED path takes (``serving.prompt``), stubbed to a
        # no-op rather than modelled: it titles the conversation from the first prompt,
        # which is nothing this file asserts about, and the cells that get past the drain
        # check are exactly the ones that need it to exist
        # (``test_a_released_drain_admits_a_prompt_instead_of_spooling_it``).
        self._maybe_name_conversation = lambda _text: None


class PromptSession(FakeSession):
    """The slice of Session ``prompt`` touches before it decides."""

    def __init__(self, directory: Path, *, busy: bool = True) -> None:
        super().__init__(directory, busy=busy)
        self.prompt_calls: list[str] = []
        self.steered: list[str] = []

    def has_admitted_command(self, command_id: str) -> bool:
        return False

    def running_subagents(self) -> int:
        return 0

    # ``documents`` is spelled out because admission probes for it: a session that
    # cannot carry a document refuses one before the drain is even consulted.
    async def prompt(
        self, text: str, images: Any = None, documents: Any = None, **kwargs: Any
    ) -> None:
        self.prompt_calls.append(text)

    def steer(self, text: str, images: Any = None, documents: Any = None, **kwargs: Any) -> None:
        self.steered.append(text)

    def subscribe(self, handler: Any) -> Any:  # noqa: ANN401
        """The turn pipeline's end-observer subscription, stubbed to a no-op.

        This double has no event bus, and the cell that reaches here
        (``test_a_released_drain_admits_a_prompt_instead_of_spooling_it``) asserts the
        ADMISSION — ``prompt_calls`` — not the turn's outcome. Returning the unsubscribe
        callable is the whole contract the pipeline reads.
        """
        return lambda: None


def _prompt_host(tmp_path: Path, *, busy: bool = True) -> tuple[PromptHost, PromptSession]:
    session = PromptSession(tmp_path / "sessions" / "s1", busy=busy)
    session.transcript.directory.mkdir(parents=True, exist_ok=True)
    return PromptHost(session, busy=busy), session


@pytest.mark.asyncio
async def test_a_prompt_during_the_drain_is_spooled_for_the_successor(tmp_path: Path) -> None:
    """NOT refused: the message is carried to the build that is taking over.

    The receipt is the part that has to be unmistakable — ``prompt``'s normal
    ACK is the DURABLE APPEND, so a caller that rendered this sentence as
    "admitted" would be claiming the user's message is in a history it has not
    reached yet. It is a different receipt precisely so a viewer can say
    "queued for the next runtime" instead of "sent" (memo §4.4).
    """
    host, session = _prompt_host(tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    receipt = await host.prompt("deploy the fix", command_id="p" * 8)

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    assert receipt != "prompt admitted"
    assert session.prompt_calls == [], "a turn was started on the build that is leaving"

    rows = peek_inbox(session.transcript.directory)
    assert len(rows) == 1
    assert rows[0].text == "deploy the fix"
    assert rows[0].source == SOURCE_USER, "the successor must not deliver this as a peer's"
    assert rows[0].command_id == "p" * 8, "the admission identity has to survive the handover"
    assert rows[0].wake is True, "a user prompt asks for a turn"


@pytest.mark.asyncio
async def test_a_released_drain_admits_a_prompt_instead_of_spooling_it(tmp_path: Path) -> None:
    """After ``end_drain`` a message is the RUNTIME'S OWN work again, not a successor's.

    THE OTHER HALF OF THE ABANDON (``process._abandon_move`` calls ``end_drain``, then
    keeps serving), and the half a released latch can quietly lose: a handle that
    stopped draining but still spooled would tell the operator their message was
    queued for a build that is not coming, while the runtime they are talking to is
    perfectly able to run it. The durable admission is therefore asserted BOTH ways —
    the turn starts here, and the inbox stays empty, so the successor cannot deliver a
    second copy of the same row.
    """
    host, session = _prompt_host(tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True
    assert host.end_drain() is True
    assert host.end_drain() is False, "the release has to be idempotent for its caller"

    await host.prompt("deploy the fix", command_id="p" * 8)
    # The admission is a QUEUE drain on the handle's own loop, so the run has to be
    # waited out rather than assumed: awaiting the handle's own task is the event this
    # cell is about, not a sleep.
    if host._prompt_drain_task is not None:
        await asyncio.wait_for(asyncio.shield(host._prompt_drain_task), timeout=5)

    assert session.prompt_calls == [
        "deploy the fix"
    ], "the released handle refused or spooled a message it should have run"
    assert (
        peek_inbox(session.transcript.directory) == []
    ), "the released handle spooled the message for a successor that is not coming"


@pytest.mark.asyncio
async def test_a_spooled_prompt_leaves_the_drain_free_to_exit(tmp_path: Path) -> None:
    """The spool must not become in-flight work, or it would hold the drain open.

    ``process._drain_for`` leaves at the first instant ``is_busy()`` is false,
    and the whole point of spooling is that the message is NOT this runtime's
    work any more — it belongs to the successor. A spool that read as a queued
    prompt would make the drain wait for a turn this runtime is never going to
    run, which is the 1 h 40 m hold rebuilt one layer down.
    """
    host, session = _prompt_host(tmp_path, busy=False)
    assert host.begin_drain("runtime-retired", "declined 3x") is True
    assert host.is_busy() is False, "premise: an idle draining runtime may leave"

    await host.prompt("deploy the fix", command_id="p" * 8)

    assert host.is_busy() is False, "the queued message holds the drain open"
    assert host._prompt_queue == deque(), "the spool queued a turn locally"


# ATTACHMENTS RIDE THE ROW AS STORE REFERENCES. These cells replace
# ``test_a_prompt_with_an_attachment_is_refused_rather_than_spooled``, which pinned
# the refusal from when a row could only hold text. The rule it protected still
# holds — never answer "queued" for a message that would arrive without its file —
# and the cells below pin both sides of it.
#
# THREE DOORS, one rule: a prompt during a drain, and a prompt or a steer inside the
# update window. (A steer during a plain drain joins the live turn instead.)
_DOORS = [("drain", "prompt"), ("updating", "prompt"), ("updating", "steer")]


def _leaving_host(tmp_path: Path, window: str) -> tuple[PromptHost, PromptSession]:
    """A host whose next message belongs to the successor, through ``window``."""
    host, session = _prompt_host(tmp_path, busy=window == "drain")
    if window == "drain":
        assert host.begin_drain("runtime-retired", "declined 3x") is True
    else:
        assert host.begin_retire("runtime-retired") is True
        host._updating = "0.59.9 → 0.59.11@ead71b673a9a"
    return host, session


async def _refused(host: PromptHost, session: PromptSession, door: str, **fields: Any) -> None:
    """The refusal, plus what makes it honest: nothing queued, nothing started."""
    with pytest.raises(RuntimeRetiring) as caught:
        await getattr(host, door)("what is wrong here?", command_id="p" * 8, **fields)
    assert RuntimeRetiring.REFUSED in str(caught.value), str(caught.value)
    assert peek_inbox(session.transcript.directory) == [], "a partial message was queued"
    assert session.prompt_calls == [] and session.steered == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("window", "door"), _DOORS)
async def test_an_image_is_queued_for_the_successor(tmp_path: Path, window: str, door: str) -> None:
    """The operator's report: a screenshot must not turn "queued" into a refusal."""
    host, session = _leaving_host(tmp_path, window)

    receipt = await getattr(host, door)(
        "what is wrong here?", images=_attachment(), command_id="p" * 8
    )

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    assert session.prompt_calls == [] and session.steered == [], "it ran on the leaving build"
    (row,) = peek_inbox(session.transcript.directory)
    assert (row.text, row.source, row.command_id) == ("what is wrong here?", SOURCE_USER, "p" * 8)
    (ref,) = row.image_refs
    assert ref["mime_type"] == "image/png" and ref["origin_path"] == "/tmp/shot.png", ref
    assert AttachmentStore().get_bytes(ref["digest"]) == (_png(), "image/png")
    assert row.file_refs == ()


@pytest.mark.asyncio
async def test_an_image_already_in_the_store_is_queued_by_its_digest(tmp_path: Path) -> None:
    """The desktop sends a digest and no bytes; there is nothing to store again."""
    stored = AttachmentStore().put_bytes(_png(), "image/png")
    assert stored is not None
    host, session = _leaving_host(tmp_path, "drain")

    receipt = await host.prompt("look", images=[{"digest": stored.digest}], command_id="p" * 8)

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    (row,) = peek_inbox(session.transcript.directory)
    assert [ref["digest"] for ref in row.image_refs] == [stored.digest]


@pytest.mark.asyncio
@pytest.mark.parametrize(("window", "door"), _DOORS)
async def test_a_document_is_queued_for_the_successor(
    tmp_path: Path, window: str, door: str
) -> None:
    host, session = _leaving_host(tmp_path, window)
    document = _document()

    receipt = await getattr(host, door)("summarise it", files=[document], command_id="p" * 8)

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    assert session.prompt_calls == [] and session.steered == [], "it ran on the leaving build"
    (row,) = peek_inbox(session.transcript.directory)
    assert row.file_refs == (document,), row.file_refs
    assert row.image_refs == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["decoded", "wire", "undecodable"])
@pytest.mark.parametrize(("window", "door"), _DOORS)
async def test_a_recording_is_refused_rather_than_queued_as_its_text(
    tmp_path: Path, window: str, door: str, shape: str
) -> None:
    """A row has no field for audio, so the words alone would be a different message."""
    audio: list[Any] = {
        "decoded": [AudioContent(data=_WAV, mime_type="audio/wav")],
        "wire": [{"data_b64": _WAV, "mime_type": "audio/wav"}],
        # Dropped by the decoder, so only what the caller SUBMITTED shows the loss.
        "undecodable": [{"data_b64": "AAAA", "mime_type": "audio/wav"}],
    }[shape]
    host, session = _leaving_host(tmp_path, window)
    await _refused(host, session, door, audio=audio)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["no image bytes", "undecodable", "store write"])
@pytest.mark.parametrize(("window", "door"), _DOORS)
async def test_an_image_the_successor_could_not_open_is_refused_and_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: str, door: str, fault: str
) -> None:
    """The replay DROPS a whole message whose image ref is bad, so none is queued.

    The retry under the same id is the other half: a refusal that kept the
    reservation would answer "already admitted" for a message nobody holds.
    """
    host, session = _leaving_host(tmp_path, window)
    images: list[Any] = _unusable_image()
    if fault == "undecodable":
        images = [{"data_b64": "AAAA", "mime_type": "image/png"}]
    with monkeypatch.context() as patch:
        if fault == "store write":
            images = _attachment()
            patch.setattr(AttachmentStore, "put", lambda *_a, **_k: None)
        await _refused(host, session, door, images=images)

    receipt = await getattr(host, door)("again", images=_attachment(), command_id="p" * 8)

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    assert [row.text for row in peek_inbox(session.transcript.directory)] == ["again"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancelled", "exit committed"])
async def test_a_message_caught_mid_staging_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """Storing the image suspends, so what happens during it must not strand the id."""
    host, session = _leaving_host(tmp_path, "drain")
    started, release = threading.Event(), threading.Event()
    put = AttachmentStore.put

    def slow_put(self: AttachmentStore, data_b64: str, mime_type: str) -> Any:
        started.set()
        assert release.wait(10)
        return put(self, data_b64, mime_type)

    monkeypatch.setattr(AttachmentStore, "put", slow_put)
    sending = asyncio.ensure_future(
        host.prompt("look", images=_attachment(), command_id="p" * 8),
    )
    try:
        assert await asyncio.to_thread(started.wait, 10)
        if ending == "cancelled":
            sending.cancel()
        else:
            host._busy = False
            assert host.begin_retire("runtime-retired") is True
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError if ending == "cancelled" else RuntimeRetiring):
        await asyncio.wait_for(sending, 10)

    assert peek_inbox(session.transcript.directory) == []
    assert host._command_reservations.reserve("p" * 8, kind="prompt"), "the id was stranded"


@pytest.mark.asyncio
async def test_staging_a_message_with_no_attachments_never_suspends(tmp_path: Path) -> None:
    """The prelude's ordering depends on it: see ``server.image_blocks_in_thread``."""
    host, _session = _leaving_host(tmp_path, "drain")
    staging = host._stage_refs_for_successor([], [])
    with pytest.raises(StopIteration) as done:
        staging.send(None)
    assert done.value.value == ((), ())


@pytest.mark.asyncio
async def test_a_queued_image_reaches_the_successors_model_exactly_once(tmp_path: Path) -> None:
    """The whole chain: spooled by a draining runtime, replayed by the next one.

    Real sessions on both sides of one directory, because the property is about the
    REQUEST the successor sends — a ref the replay cannot open looks fine in the row.
    """
    from local_operator.session.runtime.process import _drain_inbox_into
    from tests.unit.session.runtime.test_prompt_admission_race import _idle

    directory = tmp_path / "sess"
    document = _document()
    leaving = build_session(directory, ScriptedStream([]))
    old = ServingSessionHandle(leaving, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        assert old.begin_drain(LEAVING_FOR_BUILD, "0.106.5 -> 0.106.6") is True
        receipt = await old.prompt(
            "what is wrong here?",
            images=[{"data_b64": base64.b64encode(_png()).decode("ascii")}],
            files=[document],
            command_id="shot-1",
        )
        assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    finally:
        await old.dispose()

    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
    session = build_session(directory, stream)
    new = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        for _boot in range(2):
            await asyncio.wait_for(_drain_inbox_into(new), 30)
            await asyncio.wait_for(_idle(session, new), 30)
        assert peek_inbox(directory) == []
        rows = [m for m in session.history() if "what is wrong here?" in getattr(m, "text", "")]
        assert len(rows) == 1, rows
        # Every request, because text-only side calls (titling) share the stream: one
        # image across them all is also what proves one turn.
        sent = [
            block
            for request in stream.requests
            for message in request.messages
            for block in (message.content if isinstance(message.content, list) else [])
        ]
        images = [block for block in sent if isinstance(block, ImageContent)]
        assert [base64.b64decode(block.data)[:8] for block in images] == [_png()[:8]], images
        names = [block.filename for block in sent if isinstance(block, DocumentContent)]
        assert names == ["report.pdf"], sent
    finally:
        await new.dispose()


@pytest.mark.asyncio
async def test_a_committed_exit_refuses_a_prompt_instead(tmp_path: Path) -> None:
    """Once the exit is being taken there is no successor window left to write to.

    The same contract the peer wake gets one method over, and for the same
    reason: a spool written after the commit would be read by nobody, so the
    user is told the truth — this session is not taking the message — rather
    than being given a receipt for it.
    """
    host, session = _prompt_host(tmp_path, busy=False)
    assert host.begin_retire("runtime-retired") is True

    with pytest.raises(RuntimeRetiring) as caught:
        await host.prompt("too late", command_id="p" * 8)

    assert "send it again" in str(caught.value)
    assert peek_inbox(session.transcript.directory) == []


@pytest.mark.asyncio
async def test_a_build_refusal_names_the_new_build_and_asks_for_the_resend(tmp_path: Path) -> None:
    """The refusal's own half of the handover, when it is the only answer left.

    A build drain OWES a successor, so the old tail — "send it again once the
    session is running again" — sent the operator to do the one thing the
    refusal had just refused. The sentence names the new build as the place the
    message goes, and asks for the re-send, which is the one act left: this is
    the fallback path (nowhere to spool, or an exit already committed), so what
    is established is the handover and the lost message, never its carriage —
    an earlier wording promised exactly that while the spool had failed (QA
    round 1, Q-2).
    """
    host, session = _prompt_host(tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    with pytest.raises(RuntimeRetiring) as caught:
        await host.prompt(
            "with an attachment",
            images=_unusable_image(),
            command_id="p" * 8,
        )

    assert caught.value.trigger == RuntimeRetiring.BUILD
    assert "send it again once the new build is up" in str(caught.value)
    assert "carry on" not in str(caught.value), str(caught.value)
    assert "queued" not in str(caught.value), str(caught.value)
    assert not [line for line in session.notes if "queued" in line]


@pytest.mark.asyncio
async def test_an_attached_viewer_never_decides_whether_a_drain_may_exit(tmp_path: Path) -> None:
    """§4.6 pinned on the REAL predicate, as the confound UX round 1 handed over.

    UX round 1 declined to file a finding it could not pin: "if an idle viewer
    really does cause an early retirement that cuts a running tool, that is a
    second mechanism for the operator's incident". The exit path's liveness is
    ``may_refresh`` → ``is_busy``, and an attached front end is not a term in
    either direction — a viewer must not HOLD a drain open (that is the five-hour
    resident runtime ``may_refresh``'s own docstring exists to prevent) and must
    not RELEASE one either. The second half is the one that would cut in-flight
    work, so both are asserted here with a client count registered.

    ``DrainHost`` stubs ``may_refresh`` for every other cell in this file, so the
    production predicate is bound explicitly: the property under test IS the
    production one, and a stub cannot carry it.
    """
    host, session = _prompt_host(tmp_path, busy=False)
    # Bound through `Any`: this file's hosts are partial doubles of the class the
    # real predicate is declared on, which is the point — the production method
    # is what must hold, over the collaborators it actually reads.
    real: Any = ServingSessionHandle.may_refresh

    # No work, no viewer: free to act on a newer build.
    assert real(host) == "", real(host)
    # A viewer attached, still no work: STILL free. A viewer that held here is
    # the residency bug this predicate was written to end.
    setattr(host, "_registrant", SimpleNamespace(attach_clients=lambda: 1))
    assert real(host) == "", "an idle viewer must never hold a runtime resident"

    # Work in flight — a live turn, which is the tool that must not be cut —
    # decides alone, and the attached viewer changes nothing about that.
    setattr(session, "is_streaming", True)
    assert real(host) == "busy", "a live turn must keep the drain from exiting"
    setattr(host, "_registrant", SimpleNamespace(attach_clients=lambda: 0))
    assert real(host) == "busy", "the WORK decides; the viewer count may not"


@pytest.mark.asyncio
async def test_a_steer_during_the_drain_is_still_admitted(tmp_path: Path) -> None:
    """Pinned: the spool must not DEFER a steer away from the live turn.

    A steer is the correction of a turn that is ALREADY running, so it is not a
    new turn and the drain's latch has no business refusing it (measured A4 on
    ``origin/main``). This cell exists so the admission rewrite above cannot
    quietly route steering through the spool and cost the user their correction
    until the successor boots.

    IT NOW ALSO CARRIES THE SPOOL, which is the durability half rather than a
    deferral: the correction is delivered HERE, and the same row is held for a
    successor in case this runtime is replaced before its next tool boundary.
    The copy is dropped when the drain that writes the transcript row runs
    (``Session._drain_steering``), so a successor cannot deliver it twice.
    """
    host, session = _prompt_host(tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    detail = await host.steer("actually, the other way")

    assert detail == "steering queued", detail
    assert session.steered == ["actually, the other way"], "the session never saw it"
    held = peek_inbox(session.transcript.directory)
    assert [row.text for row in held] == [
        "actually, the other way"
    ], "the correction was not held for a successor"
    assert held[0].source == SOURCE_USER, held[0]
    assert held[0].wake is True, held[0]


# -- the promise a spooled row carries, and who keeps it -------------------------
#
# THE CIRCUIT, and these cells are the writer half of it. The receipt a spooling
# runtime hands back says the NEXT runtime runs the message, and this process
# cannot start one: it holds the transcript lease until it exits. Measured
# 2026-09-21: a session retired for a newer build with rows in its spool and no
# successor came for them. So the writer records the turn as owed
# (``wakes.spooled``), which is what makes the wake supervisor — the one
# always-on process whose job is "make a runtime exist" — raise one.


def _spooled_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the owed-turn store at this test's own config dir.

    ``_spool_for_successor`` reads ``paths.config_dir()``, the same seam every
    other store on this path uses, so the redirect is that one function and the
    test never touches a real store.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: config_dir)
    return config_dir


@pytest.mark.asyncio
async def test_a_spooled_peer_wake_records_the_turn_the_successor_owes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.wakes.spooled import read_spooled_turn

    host, session = _prompt_host(tmp_path)
    config_dir = _spooled_store(monkeypatch, tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    receipt = await host.receive_peer_message("run the census", wake=True)

    assert receipt.detail == SPOOL_RECEIPT_WAKE, receipt
    record = read_spooled_turn(config_dir, session.transcript.directory.name)
    assert record is not None, "the receipt promised a turn; nothing recorded it"
    assert record["rows"] == 1


@pytest.mark.asyncio
async def test_a_spooled_quiet_note_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``wake=False`` asked for a deferral, not for a runtime to be raised.

    The receipt says so ("read when it next opens"), and raising a 283 MB process
    for a note nobody is waiting on is the trade ``deliver_peer_message`` argues
    against. This cell pins that the obligation follows the SAME line as the
    receipt, so the two can never disagree about what the sender bought.

    IT MUST GO THROUGH THE SPOOLING WRITER, and the first revision of this cell
    did not (QA round 1, Q-1): ``receive_peer_message(wake=False)`` in the default
    ``mailbox`` mode delivers to the session rather than spooling, so the empty
    store it asserted was empty for the wrong reason — a raising stub in
    ``_spool_for_successor`` left it passing. ``mode="steer"`` is the reachable
    shape that DOES reach the writer with ``wake=False``, which is what makes this
    a test of the writer's condition rather than of the caller's.
    """
    from local_operator.session.runtime.inbox import peek_inbox
    from local_operator.wakes.spooled import read_spooled

    host, session = _prompt_host(tmp_path)
    config_dir = _spooled_store(monkeypatch, tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    receipt = await host.receive_peer_message("no rush", mode="steer", wake=False)

    assert receipt != SPOOL_RECEIPT_WAKE
    assert len(peek_inbox(session.transcript.directory)) == 1, "the row really was spooled"
    assert read_spooled(config_dir) == {}, "a quiet note owes no turn"


@pytest.mark.asyncio
async def test_the_owners_own_prompt_records_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's words are the strongest form of the claim: the receipt RUNS it."""
    from local_operator.wakes.spooled import read_spooled_turn

    host, session = _prompt_host(tmp_path)
    config_dir = _spooled_store(monkeypatch, tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    receipt = await host.prompt("deploy the fix", command_id="q" * 8)

    assert receipt == SPOOL_RECEIPT_PROMPT, receipt
    record = read_spooled_turn(config_dir, session.transcript.directory.name)
    assert record is not None, "the receipt says the next runtime will run it"
    assert record["rows"] == 1


@pytest.mark.asyncio
async def test_a_spooled_user_prompt_records_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's own prompt owes a turn even though it carries no ``wake``.

    ``SPOOL_RECEIPT_PROMPT`` promises the successor RUNS it, so the obligation
    cannot follow ``wake`` alone: a ``SOURCE_USER`` row is turn-asking by its own
    source, which is the second half of the writer's condition.
    """
    from local_operator.wakes.spooled import read_spooled_turn

    host, session = _prompt_host(tmp_path)
    config_dir = _spooled_store(monkeypatch, tmp_path)
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    await host.prompt("deploy the fix", command_id="r" * 8)

    record = read_spooled_turn(config_dir, session.transcript.directory.name)
    assert record is not None
    assert record["rows"] == 1


@pytest.mark.asyncio
async def test_a_spooled_turn_raises_the_process_that_can_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5-1: recording an obligation is not enough — the READER has to exist.

    The wake supervisor is normally DOWN (it exits 0 when nothing is fireable and
    the LaunchAgent leaves it down), and every pre-existing call to
    ``ensure_supervisor_installed`` is on the schedule-persist path, which a
    spooled peer message never touches. So a spooled turn had to raise the one
    process that can act on it, or the receipt still belonged to nobody on a quiet
    store. Asserted at the call site, because ``install._config_lives_in_real_home``
    refuses a sandbox store by design, so no isolated end-to-end cell can see it.
    """
    from local_operator.wakes import install
    from local_operator.wakes import spooled as spooled_store

    host, session = _prompt_host(tmp_path)
    config_dir = _spooled_store(monkeypatch, tmp_path)
    calls: list[Path] = []
    monkeypatch.setattr(install, "ensure_supervisor_installed", lambda root: calls.append(root))
    assert host.begin_drain("runtime-retired", "declined 3x") is True

    reply = await host.receive_peer_message("run the census", wake=True)
    assert reply.detail == SPOOL_RECEIPT_WAKE
    assert calls == [config_dir], "a spooled wake must raise its reader"

    calls.clear()
    await host.receive_peer_message("no rush", mode="steer", wake=False)
    assert calls == [], "a quiet note raises nobody"
    assert spooled_store.read_spooled(config_dir) != {}, "…and the wake record is still there"


# -- settled deliveries during the drain ------------------------------------------
#
# Unlike the cells above, these drive the REAL ``Session`` behind the REAL handle:
# the divert is a method ON THE SESSION, so a stub that grew one would pin the stub
# rather than the latch-to-session handover. ``tests.e2e.harness.build_session`` is
# the same real session the admission-race cells use, and the assertions land on the
# delivery path's own evidence — provider calls, durable rows, run rows.


def _settled(job_id: str) -> AsyncJob:
    return AsyncJob(
        id=job_id,
        type="task",
        status="completed",
        label=job_id,
        start_time=1.0,
        result_text=f"{job_id} done",
    )


def _job_rows(session: Session) -> list[Any]:
    return [
        entry
        for entry in session._transcript.entries()
        if entry.type == "message" and entry.payload.get("custom_type") == JOB_RESULT_MESSAGE_TYPE
    ]


def _run_rows(session: Session) -> list[Any]:
    return [
        entry
        for entry in session._transcript.entries()
        if entry.type == "custom" and entry.payload.get("custom_type") == "attention_started"
    ]


class _TurnOnlyScriptedStream(ScriptedStream):
    """Keep concurrent title errands off the turn tape and ``requests`` list.

    The handle names a conversation from human ``MessageStartEvent`` rows
    (steers and drained prompts included) via ``complete_once``, which runs an
    isolated ``purpose=\"naming\"`` call on the same ``_stream_fn`` concurrently
    with the turn. Assertions in these cells count TURNS (``stream.requests``,
    ``text in request.messages``); letting title calls consume the turn tape
    shifts every turn's scripted reply, and counting them in ``requests``
    matches the opener quoted inside the title prompt. Title calls answer from
    their own ``<title>`` tape and are recorded in ``naming_requests`` instead.
    """

    def __init__(self, turns: list[Any]) -> None:
        super().__init__(turns)
        self.naming_requests: list[Any] = []
        self._title_stream = ScriptedStream(
            [
                [
                    StreamTextDelta(delta="<title>Held delivery update</title>"),
                    StreamEndEvent(stop_reason="stop"),
                ]
                for _ in range(64)
            ]
        )

    def __call__(self, request: Any, signal: Any = None) -> AsyncIterator[StreamEvent]:
        if getattr(request, "purpose", None) == "naming":
            self.naming_requests.append(request)
            return self._title_stream(request, signal)
        return super().__call__(request, signal)


def _delivery_host(
    tmp_path: Path, turns: int = 4
) -> tuple[ServingSessionHandle, Session, ScriptedStream]:
    stream = _TurnOnlyScriptedStream([text_turn(f"reply {i}") for i in range(turns)])
    session = build_session(tmp_path / "sess", stream)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    return handle, session, stream


@pytest.mark.asyncio
async def test_the_drain_latch_diverts_a_settled_childs_result(tmp_path: Path) -> None:
    """invariant (i) is about EVERY arrival, not only the admissions.

    The latch refuses ``prompt`` and ``receive_peer_message``, and that pair is
    what the invariant's statement names — but a settled child's result is
    harness-initiated and entered ``Session._deliver_job_results`` directly, so
    it opened a turn the exit could only abort (session a81ceec0982b). Diverted,
    the batch is durable and costs nothing.
    """
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired", "declined 3x") is True
    assert session._leaving_deliveries is True, "the latch has to reach the session"

    await session._deliver_job_results(
        [("j1", "one", _settled("j1")), ("j2", "two", _settled("j2"))]
    )

    assert stream.requests == [], "a leaving runtime must buy no provider call"
    assert [row.payload["details"]["job_id"] for row in _job_rows(session)] == ["j1", "j2"]
    assert _run_rows(session) == [], "no run may open after the commit"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_retire_latch_diverts_a_settled_childs_result(tmp_path: Path) -> None:
    """The other latch, same door: ``begin_retire`` commits the exit IN THIS STEP.

    The idle exit and the viewer's rotate both come through here, and both leave
    the same window between the latch and the disposal — which is where the
    incident's delivery turn opened.
    """
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_retire("runtime-retired") is True
    assert session._leaving_deliveries is True

    await session._deliver_job_results([("j1", "one", _settled("j1"))])

    assert stream.requests == []
    assert [row.payload["details"]["job_id"] for row in _job_rows(session)] == ["j1"]
    assert _run_rows(session) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_an_abandoned_drain_gives_deliveries_back(tmp_path: Path) -> None:
    """``process._abandon_move``: a kept runtime is SERVING again, so it must deliver again.

    The divert is the one latch state ``end_drain`` has to undo, because the
    alternative is a runtime that holds every child's report for the rest of its
    life — silent under-delivery, the bug the deferral path exists to fix.
    """
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    assert session._leaving_deliveries is True, "precondition: the drain armed the divert"
    assert handle.end_drain() is True
    assert session._leaving_deliveries is False, "an abandoned move restores the deliveries"

    await session._deliver_job_results([("j1", "one", _settled("j1"))])
    deadline = asyncio.get_running_loop().time() + 10.0
    while not stream.requests:
        assert asyncio.get_running_loop().time() < deadline, "the delivery turn never ran"
        await asyncio.sleep(0.01)

    assert len(stream.requests) == 1, "exactly one batched turn, as before the latch"
    await session.dispose()


@pytest.mark.asyncio
async def test_an_abandoned_drain_gives_wake_delivery_back(tmp_path: Path) -> None:
    """The wake half of the abandon, at the same seam the job half next door uses.

    ``process._abandon_move`` keeps the build this runtime loaded, so the drain's
    premise — files about to be replaced — is gone and the runtime must fire its
    own wakes again. Left armed, the spool hook stands for the rest of the
    process's life: every fire spools into an inbox nobody drains until a
    successor boots (measured 2026-10-01/02: ~14 h of fires on one desk session,
    invisible on every surface — the alarm was fresh and the supervisor saw a
    live runtime).
    """
    handle, session, stream = _delivery_host(tmp_path)
    before = session._wake_deliver_hook
    assert before != session._spool_wake_to_inbox, "precondition: not already spooling"
    assert handle.begin_drain("runtime-retired") is True
    assert (
        session._wake_deliver_hook == session._spool_wake_to_inbox
    ), "precondition: the drain armed the spool"
    assert handle.end_drain() is True
    assert session._wake_deliver_hook == before, "an abandoned move restores wake delivery"
    assert session._wake_deliver_hook != session._spool_wake_to_inbox
    await session.dispose()


async def _until(condition: Any, *, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


def _wake_rows(session: Session) -> list[Any]:
    return [
        row
        for row in session.transcript.entries()
        if row.payload.get("custom_type") == "wake_prompt"
    ]


@pytest.mark.asyncio
async def test_an_abandoned_drain_fires_the_one_shot_it_was_holding(tmp_path: Path) -> None:
    """The fire the drain swallowed, not only the ones after it.

    A one-shot due while an idle session is held open by background work is held
    in the scheduler for a successor. Abandoning the handover restored the hook
    but left that hold, so the wake waited for as long as the process lived while
    every later wake fired (session d6251175335b, 2026-12-22: 12 h). Driven through
    the real drain, timer and scheduler, because the defect was between them.
    """
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    due = int(time.time() * 1000)
    await session._wake.update([WakeSchedule(id="w1", message="check the pilot", next_due_at=due)])
    await _until(lambda: session._wake.pending_ids() == {"w1"})
    assert stream.requests == [], "precondition: a leaving runtime opened no turn"

    assert handle.end_drain() is True

    await _until(lambda: len(stream.requests) == 1 and not session._wake.schedules)
    assert "check the pilot" in str(_wake_rows(session)[0].payload)

    # Exactly once, and the next one-shot is an ordinary wake again.
    await session._wake.update([WakeSchedule(id="w2", message="next check", next_due_at=due)])
    await _until(lambda: len(stream.requests) == 2 and not session._wake.schedules)
    assert len(_wake_rows(session)) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_a_hold_registered_after_the_abandon_is_released_too(tmp_path: Path) -> None:
    """A turn-end spool awaits its writes, so it can hold a wake after the release ran."""
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    assert handle.end_drain() is True
    await asyncio.sleep(0)  # the abandon's own release has run and found nothing

    assert session._queue_wake_rearm(_final_due("late hold")) is True

    await _until(lambda: len(stream.requests) == 1 and not session._wake.schedules)
    assert "late hold" in str(_wake_rows(session)[0].payload)
    await session.dispose()


@pytest.mark.asyncio
async def test_a_drain_still_in_force_keeps_its_hold(tmp_path: Path) -> None:
    """Negative control: only an ABANDONED departure gives the wake back."""
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    await session._wake.update([WakeSchedule(id="w1", message="owed", next_due_at=1)])
    await _until(lambda: session._wake.pending_ids() == {"w1"})
    await asyncio.sleep(0.1)
    assert session._wake.pending_ids() == {"w1"}
    assert stream.requests == []
    assert await session.hand_wakes_to_successor() == 1
    await session.dispose()


# -- what a departure held in memory, when it does not happen ---------------------


def _monitor_update(text: str) -> CustomMessage:
    return CustomMessage(
        custom_type="monitor_prompt",
        attribution="user",
        details={"monitor_id": "m1", "name": "ci", "text": text},
    )


async def _until_held(handle: ServingSessionHandle, session: Session, text: str) -> None:
    """The delivered row is durable and the hold that wrote it has finished."""

    def delivered() -> bool:
        # A wake's schedule entry carries the same words before it fires.
        rows = [
            row
            for row in session.transcript.entries()
            if row.payload.get("custom_type") != "wake_schedules"
        ]
        return text in str(rows)

    await _until(lambda: delivered() and not handle.is_busy())


def _requests_naming(stream: ScriptedStream, text: str) -> int:
    return sum(text in str(request.messages) for request in stream.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [True, False], ids=["past-the-last-boundary", "idle"])
async def test_an_abandoned_move_runs_the_monitor_update_it_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    """A monitor update is not a wake or a peer row, so nothing took it off the queue."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    session._send_monitor_message(_monitor_update("build is red"), busy=busy)
    if busy:
        await session._flush_parked_deliveries()  # the turn it missed has ended
    await _until_held(handle, session, "build is red")
    assert stream.requests == [], "precondition: a leaving runtime opened no turn"

    assert handle.end_drain() is True
    await process_module._keep_loaded_build(handle, object(), "new", 0, publish_failure=False)

    await _until(lambda: len(stream.requests) == 1 and not handle.is_busy())
    assert _requests_naming(stream, "build is red") == 1
    await process_module._drain_inbox_into(handle)
    await asyncio.sleep(0.05)
    assert len(stream.requests) == 1, "exactly once"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_completed_move_hands_the_monitor_update_to_the_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    handle, session, _stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    session._send_monitor_message(_monitor_update("build is red"), busy=True)
    await session.dispose()

    successor, resumed, stream = _delivery_host(tmp_path)
    await process_module._drain_inbox_into(successor)
    await _until(lambda: len(stream.requests) == 1 and not successor.is_busy())
    assert _requests_naming(stream, "build is red") == 1
    await resumed.dispose()


@pytest.mark.asyncio
async def test_a_steer_parked_by_an_abandoned_move_gets_its_turn(tmp_path: Path) -> None:
    """Its inbox copy is left alone while it is queued, so the queue has to be run."""
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    session._steering_queue.put_nowait(Message.user("use the other branch"))
    await session._flush_parked_deliveries()
    assert handle.end_drain() is True
    await _until(lambda: len(stream.requests) == 1 and not handle.is_busy())
    assert _requests_naming(stream, "use the other branch") == 1
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival", ["wake", "monitor", "job"])
async def test_a_cancelled_idle_exit_runs_what_arrived_meanwhile(
    tmp_path: Path, arrival: str
) -> None:
    """``begin_retire`` then ``end_retire``: the row was durable and nobody read it."""
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_retire("moved") is True
    if arrival == "wake":
        await session._wake.update([WakeSchedule(id="w1", message="held news", next_due_at=1)])
    elif arrival == "monitor":
        session._send_monitor_message(_monitor_update("held news"), busy=False)
    else:
        await session._on_job_completed("held news", "held news", _settled("held news"))
    await _until_held(handle, session, "held news")
    assert stream.requests == [], "precondition: a leaving runtime opened no turn"

    assert handle.end_retire() is True
    assert handle.is_busy(), "an idle exit must not land before the turn opens"
    await _until(lambda: len(stream.requests) == 1 and not handle.is_busy())
    assert _requests_naming(stream, "held news") == 1
    await session.prompt("anything else?")
    assert len(stream.requests) == 2, "the held row bought one turn"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_cancelled_exit_looks_again_for_a_bridge_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its follow-up refuses while leaving, and only a turn's end used to retry it."""
    handle, session, _stream = _delivery_host(tmp_path)
    leaving_when_asked: list[bool] = []
    monkeypatch.setattr(
        session,
        "_pending_body_followup_row",
        lambda **_: leaving_when_asked.append(session._leaving_deliveries),
    )
    assert handle.begin_retire("moved") is True
    assert handle.end_retire() is True
    assert leaving_when_asked == [False]
    await session.dispose()


@pytest.mark.asyncio
async def test_a_stop_after_the_hold_is_honoured(tmp_path: Path) -> None:
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_retire("moved") is True
    session._send_monitor_message(_monitor_update("held news"), busy=False)
    await _until_held(handle, session, "held news")
    session._abort_epoch += 1
    assert handle.end_retire() is True
    await _until(lambda: not handle.is_busy())
    assert stream.requests == []
    await session.dispose()


async def _arrive(session: Session, arrival: str) -> None:
    if arrival == "monitor":
        session._send_monitor_message(_monitor_update("held news"), busy=False)
    elif arrival == "answer":
        await session.deliver_ask_messages(
            [
                CustomMessage(
                    custom_type="ask_response",
                    attribution="user",
                    details={"ask_id": "a1", "status": "answered", "text": "held news"},
                )
            ]
        )
    else:
        await session._on_job_completed("held news", "held news", _settled("held news"))


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["no-move", "abandoned", "completed"])
@pytest.mark.parametrize(("arrival", "turns"), [("monitor", 1), ("answer", 1), ("job", 0)])
async def test_a_stopped_turn_does_not_silence_what_arrives_during_a_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arrival: str, turns: int, outcome: str
) -> None:
    """The stop flags outlive the turn they stopped, until the next one opens.

    New work gets its turn anyway, with or without a move. Only the echo of the
    stopped work (a job result) does not.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    handle, session, stream = _delivery_host(tmp_path)
    await handle.abort()
    assert session._deliberate_stop_noted and session._abort_requested, "precondition"

    if outcome != "no-move":
        assert handle.begin_drain("runtime-retired") is True
    await _arrive(session, arrival)
    await _until_held(handle, session, "held news")
    if outcome == "abandoned":
        assert stream.requests == [], "precondition: a leaving runtime opened no turn"
        assert handle.end_drain() is True
        await process_module._keep_loaded_build(handle, object(), "new", 0, publish_failure=False)
    elif outcome == "completed":
        await session.dispose()
        handle, session, stream = _delivery_host(tmp_path)
        await process_module._drain_inbox_into(handle)
    await _until(lambda: len(stream.requests) >= turns and not handle.is_busy())
    await process_module._drain_inbox_into(handle)
    await asyncio.sleep(0.05)
    assert len(stream.requests) == turns
    assert _requests_naming(stream, "held news") == turns
    await session.dispose()


@pytest.mark.asyncio
async def test_a_session_stopped_during_a_move_is_not_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping the SESSION is not stopping a turn: nothing new is handed on."""
    from local_operator.wakes.spooled import spool_owes_turn

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    handle, session, stream = _delivery_host(tmp_path)
    handle.on_stop_requested = lambda: None  # the process's exit, driven below
    assert handle.begin_drain("runtime-retired") is True
    handle.request_stop()
    await _arrive(session, "monitor")
    await _until_held(handle, session, "held news")
    await session.dispose()
    assert stream.requests == []
    assert spool_owes_turn(session.transcript.directory) is False


@pytest.mark.asyncio
async def test_a_failed_handoff_write_still_owes_the_turn_if_the_session_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.runtime import inbox

    def refuse(*_args: Any, **_kwargs: Any) -> bool:
        raise OSError("disk full")

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_drain("runtime-retired") is True
    with monkeypatch.context() as broken:
        broken.setattr(inbox, "append_for_successor", refuse)
        await _arrive(session, "monitor")
        await _until_held(handle, session, "held news")
    assert peek_inbox(session.transcript.directory) == []
    assert handle.end_drain() is True
    await process_module._keep_loaded_build(handle, object(), "new", 0, publish_failure=False)
    await _until(lambda: len(stream.requests) == 1 and not handle.is_busy())
    assert _requests_naming(stream, "held news") == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_leaving_again_before_the_turn_opens_still_owes_it(tmp_path: Path) -> None:
    handle, session, stream = _delivery_host(tmp_path)
    assert handle.begin_retire("moved") is True
    session._send_monitor_message(_monitor_update("held news"), busy=False)
    await _until_held(handle, session, "held news")
    assert handle.end_retire() is True
    session.retire_job_deliveries_to_transcript()  # the next departure, same loop step
    await _until(lambda: not handle.is_busy())
    assert stream.requests == []
    session.resume_job_deliveries_to_turns()
    await _until(lambda: len(stream.requests) == 1 and not handle.is_busy())
    await session.dispose()


# -- the cancel purge (the wake-spool flood, part 2) -----------------------------


class CancelHost:
    """``Session``'s cancel-purge methods over a stub transcript and a real queue.

    The purge is reached in the product through ``WakeScheduler.update``'s
    ``on_removed`` hook, so the test wires the REAL scheduler to the REAL session
    methods rather than calling the handler directly: the hook site is half of what
    is being pinned (every removal path — the tool's cancel, the desktop route, the
    ask-deadline retire, the patience sweep — goes through ``update``).
    """

    retire_wakes_to_inbox = Session.retire_wakes_to_inbox
    _spool_wake_to_inbox = Session._spool_wake_to_inbox
    _spool_wake_fire = Session._spool_wake_fire
    _queue_wake_rearm = Session._queue_wake_rearm
    _purge_removed_wakes = Session._purge_removed_wakes
    _drop_queued_wake_deliveries = Session._drop_queued_wake_deliveries

    def __init__(self, directory: Path) -> None:
        self._transcript = SimpleNamespace(directory=directory)
        self._wake_deliver_hook: Any = None
        self._steering_queue: asyncio.Queue[Any] = asyncio.Queue()
        self._courtesy_wake_count = 0
        self._wake: Any = None

    def _missed_delivery_note(self, _due: Any) -> None:
        return None

    async def _persist_wake_schedules(self, schedules: list[Any]) -> None:
        return None

    def refresh_frontend_state(self) -> None:
        return None


def _queued_wake(wake_id: str) -> Any:
    from local_operator.harness.types import CustomMessage
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    return CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={"wake_id": wake_id, "text": "standup"},
    )


@pytest.mark.asyncio
async def test_a_wake_spooled_while_draining_carries_its_schedule_id(tmp_path: Path) -> None:
    """The id is what lets the successor tell one schedule's fires apart without
    parsing their text, and what the cancel purge matches on."""
    host = CancelHost(tmp_path)
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_due())

    rows = peek_inbox(tmp_path)
    assert len(rows) == 1
    assert rows[0].wake_id == "w1"
    assert rows[0].wake_fires == 1, "one fire is one fire, not a coalesced row"


@pytest.mark.asyncio
async def test_cancelling_a_schedule_purges_its_spool_and_queued_delivery(
    tmp_path: Path,
) -> None:
    """The reported straggler: a cancel that stops the schedule but not its tail.

    A draining runtime had spooled three rows for ``w1``, and a courtesy delivery
    for the same wake was already riding the steering queue. Cancelling must take
    BOTH out — and must leave the unrelated queued item alone, which is what makes
    this a purge rather than a queue flush.
    """
    from local_operator.harness.types import CustomMessage
    from local_operator.harness.wake import WakeScheduler

    host = CancelHost(tmp_path)
    host.retire_wakes_to_inbox()
    for _ in range(3):
        await host._spool_wake_to_inbox(_due())
    assert len(peek_inbox(tmp_path)) == 3, "precondition: the drain left its tail behind"

    host._steering_queue.put_nowait(_queued_wake("w1"))
    host._courtesy_wake_count += 1
    host._steering_queue.put_nowait(
        CustomMessage(custom_type="peer_message", attribution="user", details={"text": "hi"})
    )

    scheduler = WakeScheduler(
        now=lambda: 0,
        deliver=lambda due: None,  # type: ignore[arg-type,return-value]
        persist=host._persist_wake_schedules,
        on_removed=host._purge_removed_wakes,
    )
    host._wake = scheduler
    await scheduler.update([WakeSchedule(id="w1", message="standup", next_due_at=1)])
    await scheduler.update([])

    assert peek_inbox(tmp_path) == [], "the cancelled schedule's rows must not deliver"
    assert host._steering_queue.qsize() == 1, "only the wake delivery went"
    assert host._steering_queue.get_nowait().custom_type == "peer_message"
    assert host._courtesy_wake_count == 0, (
        "the courtesy count is what _has_urgent_steering subtracts; leaving it "
        "inflated after a drop would cost a real steer its interrupt"
    )
    scheduler.dispose()


@pytest.mark.asyncio
async def test_an_update_that_removes_nothing_purges_nothing(tmp_path: Path) -> None:
    """Removal is by ID: re-writing a row in place is not a cancellation.

    ``patience``'s ``armed_after`` flush rewrites the same rows through this same
    ``update``; the hook firing there would purge the spool of a live schedule.
    """
    from local_operator.harness.wake import WakeScheduler

    host = CancelHost(tmp_path)
    host.retire_wakes_to_inbox()
    await host._spool_wake_to_inbox(_due())

    scheduler = WakeScheduler(
        now=lambda: 0,
        deliver=lambda due: None,  # type: ignore[arg-type,return-value]
        persist=host._persist_wake_schedules,
        on_removed=host._purge_removed_wakes,
    )
    host._wake = scheduler
    row = WakeSchedule(id="w1", message="standup", next_due_at=1)
    await scheduler.update([row])
    await scheduler.update([row.model_copy(update={"message": "standup (edited)"})])

    assert len(peek_inbox(tmp_path)) == 1, "an edit is not a cancel"
    scheduler.dispose()


# -- a busy turn keeps taking peer messages and wakes while a move is pending ----
#
# The node2 incident, 2026-11-17 10:31–11:15Z: after ``lop update`` installed
# 0.106.6, a 0.106.5 runtime stayed busy in one turn for ~40 min with its move
# pending, and every LOCAL send (``now=True`` steers too) and every one of its own
# wakes was answered ``SPOOL_RECEIPT_WAKE`` and appended to ``inbox.jsonl`` — 3
# peer rows and 6 wakes — reaching nobody until the runtime rolled at idle. These
# cells drive the REAL handle over a REAL session whose turn is in flight.

_PEER = {"name": "peer", "pid": 4242}


def _busy_retiring(tmp_path: Path, window: str) -> tuple[ServingSessionHandle, Session]:
    """A real handle over a real session that is mid-turn with a move pending."""
    session = build_session(tmp_path / "sess", ScriptedStream([text_turn("reply")]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    # The turn in flight. Forced rather than driven: the admission decision reads
    # this flag synchronously, and a scripted turn would race the assertions.
    session._is_streaming = True
    if window == "drain":
        assert handle.begin_drain(LEAVING_FOR_BUILD, "0.106.5 -> 0.106.6") is True
    else:
        # A busy checkpointed move opens the update window without the idle gate.
        handle._updating = "0.106.5 -> 0.106.6"
    return handle, session


def _wake_due(text: str = "check the deploy") -> Any:
    from local_operator.harness.wake_types import DueWake

    return DueWake(
        schedule=WakeSchedule(id="w-own", message=text, next_due_at=1, every_ms=60_000),
        occurrence=1,
    )


def _queued_custom_types(session: Session) -> list[str]:
    # `queued_steering()` is the public, typed FIFO snapshot (the recall seam);
    # `asyncio.Queue._queue` is a private CPython detail pyright cannot see.
    return [str(getattr(item, "custom_type", "")) for item in session.queued_steering()]


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["drain", "update"])
async def test_a_busy_turn_with_a_move_pending_still_takes_sends_and_its_own_wakes(
    tmp_path: Path, window: str
) -> None:
    handle, session = _busy_retiring(tmp_path, window)
    try:
        mailbox = await handle.receive_peer_message(
            "rebased, take a look", mode="mailbox", wake=True, sender=_PEER
        )
        steer = await handle.receive_peer_message(
            "stop, wrong branch", mode="steer", wake=True, sender=_PEER
        )
        if window == "drain":
            # The drain is what installs the wake divert; the update window does not.
            assert session._wake_deliver_hook == session._spool_wake_to_inbox
        await session._wake_deliver_hook(_wake_due())

        for receipt in (mailbox, steer):
            assert receipt.detail != SPOOL_RECEIPT_WAKE, receipt
            assert receipt.fields["delivery"]["committed"] is True
        assert steer.detail == "delivered mid-turn (steered)"
        assert peek_inbox(session.transcript.directory) == [], "nothing held for a successor"
        # The busy mailbox arm records the row durably at once; the steer and the
        # wake ride the live turn's next tool boundary.
        assert any(
            entry.payload.get("custom_type") == "peer_message"
            for entry in session._transcript.entries()
        )
        assert _queued_custom_types(session) == ["peer_message", "wake_prompt"]
    finally:
        session._is_streaming = False


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", ["idle", "exit-committed", "disposing"])
async def test_once_admission_has_stopped_the_same_send_spools(
    tmp_path: Path, stopped: str
) -> None:
    """The control: the windows' spool is still the answer when no live turn can
    take the message."""
    handle, session = _busy_retiring(tmp_path, "drain")
    if stopped == "idle":
        session._is_streaming = False
    elif stopped == "exit-committed":
        handle._exit_committed = True
    else:
        handle._disposing = True
    if stopped == "exit-committed":
        # A committed exit has no successor window left: the pre-existing typed
        # refusal, never the live turn.
        with pytest.raises(RuntimeRetiring):
            await handle.receive_peer_message(
                "rebased, take a look", mode="steer", wake=True, sender=_PEER
            )
        assert peek_inbox(session.transcript.directory) == []
    else:
        receipt = await handle.receive_peer_message(
            "rebased, take a look", mode="steer", wake=True, sender=_PEER
        )
        assert receipt.detail == SPOOL_RECEIPT_WAKE, receipt
        assert [row.text for row in peek_inbox(session.transcript.directory)] == [
            "rebased, take a look"
        ]
    assert _queued_custom_types(session) == []
    session._is_streaming = False


@pytest.mark.asyncio
async def test_an_idle_fire_on_a_draining_runtime_still_spools(tmp_path: Path) -> None:
    handle, session = _busy_retiring(tmp_path, "drain")
    session._is_streaming = False
    await session._wake_deliver_hook(_wake_due())
    rows = peek_inbox(session.transcript.directory)
    assert len(rows) == 1 and rows[0].wake is True and rows[0].wake_id == "w-own"
    assert _queued_custom_types(session) == []


@pytest.mark.asyncio
async def test_a_turn_that_ends_with_deliveries_parked_hands_them_to_the_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tail the live-turn admission opens: a steer and a wake parked past the
    turn's last boundary must reach the successor, not die with the exit — and
    the successor's boot drain delivers the peer row once, by its message id."""
    from local_operator.session.runtime.process import _drain_inbox_into
    from local_operator.wakes.spooled import read_spooled_turn

    config_dir = _spooled_store(monkeypatch, tmp_path)
    handle, session = _busy_retiring(tmp_path, "drain")
    from local_operator.harness.types import Message

    # The operator engaged this session: the successor's boot drain delivers
    # peer rows only to a conversation with a durable user row (a pristine one
    # defers them to its first turn, ``engagement.durable_conversation_path``).
    await session._transcript.append_message(Message.user("ship it"))
    steer = await handle.receive_peer_message(
        "stop, wrong branch", mode="steer", wake=True, sender=_PEER
    )
    await session._wake_deliver_hook(_wake_due())
    assert _queued_custom_types(session) == ["peer_message", "wake_prompt"]

    # The turn ends without reaching another boundary.
    session._is_streaming = False
    await session._flush_parked_deliveries()

    assert _queued_custom_types(session) == []
    rows = peek_inbox(session.transcript.directory)
    assert [(row.wake, bool(row.wake_id)) for row in rows] == [(True, False), (True, True)]
    peer_row = rows[0]
    assert peer_row.text == "stop, wrong branch"
    assert peer_row.message_id == steer.fields["delivery"]["message_id"]
    assert peer_row.sender.get("name") == "peer"
    # R1-1: the rows OWE a turn, so the supervisor starts a successor for a
    # headless session that would otherwise just exit at idle and leave them.
    assert read_spooled_turn(config_dir, session.transcript.directory.name) is not None

    # (b) The successor's boot drain hands both rows to its first turn, the peer
    # row carrying its id so a second copy is answered as a duplicate.
    received: list[tuple[str, bool, str | None]] = []

    successor_transcript = SimpleNamespace(directory=session.transcript.directory)

    class _Successor:
        _session = SimpleNamespace(transcript=successor_transcript)

        async def receive_peer_message(
            self, text, *, mode, wake, sender=None, message_id=None, custom_type=None
        ):
            received.append((text, wake, message_id))
            return "ok"

    assert await _drain_inbox_into(_Successor()) >= 1
    assert ("stop, wrong branch", True, peer_row.message_id) in received
    assert any("check the deploy" in text and wake for text, wake, _ in received)
    assert peek_inbox(session.transcript.directory) == []


# -- review round 1: the tail keeps the spool's guarantees ----------------------


def _one_shot_due(text: str = "remind me to ship") -> Any:
    from local_operator.harness.wake_types import DueWake

    return DueWake(
        schedule=WakeSchedule(id="w-once", message=text, next_due_at=1),
        occurrence=1,
        final=True,
    )


@pytest.mark.asyncio
async def test_a_peer_message_parked_at_turn_end_owes_the_successor_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1, peer half alone: a live-admitted steer the turn never reached is
    spooled WITH the owed-turn record the admission-time spool makes."""
    from local_operator.wakes.spooled import read_spooled_turn

    config_dir = _spooled_store(monkeypatch, tmp_path)
    handle, session = _busy_retiring(tmp_path, "drain")
    steer = await handle.receive_peer_message("stop", mode="steer", wake=True, sender=_PEER)
    assert steer.detail == "delivered mid-turn (steered)"

    session._is_streaming = False
    await session._flush_parked_deliveries()

    assert [row.text for row in peek_inbox(session.transcript.directory)] == ["stop"]
    assert read_spooled_turn(config_dir, session.transcript.directory.name) is not None


@pytest.mark.asyncio
async def test_a_one_shot_wake_parked_at_turn_end_is_re_armed_not_spooled_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1, wake half: a one-shot handed to the live turn retired its schedule.
    Parked past the last boundary it must be re-armed (the id stays the user's,
    the exit's handover writes it), exactly as an idle fire is — not become a
    text-only row nothing re-arms; a recurring wake still spools, owed."""
    from local_operator.wakes.spooled import read_spooled_turn

    config_dir = _spooled_store(monkeypatch, tmp_path)
    _handle, session = _busy_retiring(tmp_path, "drain")
    await session._wake_deliver_hook(_one_shot_due())
    await session._wake_deliver_hook(_wake_due())
    assert _queued_custom_types(session) == ["wake_prompt", "wake_prompt"]

    session._is_streaming = False
    await session._flush_parked_deliveries()

    assert [s.id for s in session._wake.held_schedules] == ["w-once"], "re-armed"
    rows = peek_inbox(session.transcript.directory)
    assert [row.wake_id for row in rows] == ["w-own"], "the one-shot is not ALSO text"
    assert read_spooled_turn(config_dir, session.transcript.directory.name) is not None
    assert session._live_final_wakes == {}


@pytest.mark.asyncio
async def test_a_signal_drain_that_disposes_a_busy_turn_spools_what_it_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-2: the signal drain may dispose a turn that is still running, and
    disposal empties the steering queue while the turn-end spool skips a
    disposed session. What the live turn admitted ("delivered mid-turn") must
    reach the inbox with an owed record, not vanish."""
    from local_operator.wakes.spooled import read_spooled_turn

    config_dir = _spooled_store(monkeypatch, tmp_path)
    session = build_session(tmp_path / "sess", ScriptedStream([text_turn("reply")]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    session._is_streaming = True
    assert handle.begin_drain(SIGNAL_DRAIN_CAUSE, "SIGTERM") is True

    steer = await handle.receive_peer_message("stop", mode="steer", wake=True, sender=_PEER)
    assert steer.detail == "delivered mid-turn (steered)"
    await session._wake_deliver_hook(_one_shot_due())
    assert _queued_custom_types(session) == ["peer_message", "wake_prompt"]

    await session.dispose()

    rows = peek_inbox(session.transcript.directory)
    assert (rows[0].text, rows[0].wake) == ("stop", True)
    assert [row.wake_id for row in rows] == ["", "w-once"], "the one-shot spools as owed text"
    assert session._wake.held_schedules == (), "no hold a disposal could leave unwritten"
    assert read_spooled_turn(config_dir, session.transcript.directory.name) is not None


@pytest.mark.asyncio
async def test_a_wake_whose_turn_ends_mid_delivery_spools_instead_of_going_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-3: the live arm samples ``busy`` and ``_deliver_wake`` awaits before
    re-sampling it. A turn that ends in that gap must hand the fire back to the
    draining spool, not to the idle arm a leaving runtime holds transcript-only."""
    _spooled_store(monkeypatch, tmp_path)
    _handle, session = _busy_retiring(tmp_path, "drain")

    async def _turn_ends() -> None:
        session._is_streaming = False

    monkeypatch.setattr(session, "_mark_code_requests_dirty", _turn_ends)
    spawned: list[Any] = []
    monkeypatch.setattr(session, "_spawn_background", lambda coro: spawned.append(coro))

    await session._wake_deliver_hook(_wake_due())

    for coro in spawned:
        coro.close()
    assert spawned == [], "no idle turn opened on a leaving runtime"
    assert [row.wake_id for row in peek_inbox(session.transcript.directory)] == ["w-own"]
