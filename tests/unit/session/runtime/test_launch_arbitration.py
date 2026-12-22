"""Arbitration proofs for ``engage_runtime``: at most one runtime, ever.

Two runtimes on one transcript is a FORKED TRAJECTORY — both append, neither
sees the other's rows, and the conversation silently splits. That is the
failure this module's tests exist to make impossible, and the ones that matter
are concurrency proofs rather than API checks: the race is real, it is between
processes, and a check-then-spawn passes every single-threaded test while
losing it.

The spawn itself is stubbed here (a real one costs ~1.2 s of session
construction and a provider) and replaced with a recorder that reproduces the
part of the contract arbitration depends on: a candidate takes the transcript
lease, and only the winner publishes a record. What is NOT stubbed is the
decision — the lease, the record scan, and the loop that reads them are the
production ones.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import local_operator.session.runtime.launch as launch_module
from local_operator import procstate
from local_operator.session.runtime.launch import (
    _CONSTRUCTING_POLL_S,
    _CONSTRUCTING_WINDOW_S,
    _MAX_SPAWNS,
    _POLL_CAP_S,
    _POLL_FACTOR,
    _POLL_INITIAL_S,
    PeerMessageErrand,
    PromptErrand,
    RuntimeStartupError,
    WakeErrand,
    WarmErrand,
    _poll_delay,
    engage_runtime,
)
from local_operator.session.runtime.types import LEAVING_FOR_BUILD, SessionRecord
from local_operator.session_lease import SessionLeaseHeldError, acquire_session_lease

SESSION_ID = "sessionaaa01"


def _draining_record() -> SessionRecord:
    """A live record carrying the drain's own phrase, as the runtime publishes it.

    ``server.note_leaving`` writes ``leaving`` in the same call that announces the
    ``retiring`` frame, so this is a read of published state rather than a fixture
    invention; only the process is missing, which is why the two cells that need
    a real one go through ``FakeRuntimeFleet.publish_draining_predecessor``.
    """
    return SessionRecord(
        pid=os.getpid(),
        kind="daemon",
        session_id=SESSION_ID,
        conversation_name="fake",
        cwd="/tmp/fake",
        model_label="test/model",
        control_port=1,
        control_key="k" * 16,
        leaving=LEAVING_FOR_BUILD,
    )


def _healthy_record() -> SessionRecord:
    """The same record with the drain's phrase absent — the control.

    Without this pair the leaving check could pass by answering everything with
    the leaving detail, which would be the same lie in the other direction: a
    runtime that is not going anywhere would stop being reported ready.
    """
    return dataclasses.replace(_draining_record(), leaving="")


#: Distinguishes "no ``cwd=`` was passed" from "``cwd=None`` was passed"; the
#: spawn contract under test is the ABSENCE of the kwarg, not a null value.
_MISSING = object()


class FakeRuntimeFleet:
    """Stands in for the spawned runtime processes of one machine.

    Each "spawn" contends for the real transcript lease exactly as
    ``process.py`` does through ``spawn_owned_session``. The winner publishes a
    real ``SessionRecord``; losers raise ``SessionLeaseHeldError`` and record
    themselves as exits, which is what ``process.py`` turns into ``return 0``.
    """

    def __init__(self, config_dir: Path, *, construction_delay_s: float = 0.0) -> None:
        self.config_dir = config_dir
        self.construction_delay_s = construction_delay_s
        # ``engage_runtime`` spawns from a worker thread (the spawn blocks, and
        # it must not sit on the caller's loop — #401), so a fake standing in
        # for a process is called OFF the loop too and has to hop back.
        self.loop: asyncio.AbstractEventLoop | None = None
        self.spawns = 0
        self.winners = 0
        self.losers = 0
        self.deferred: list[bool] = []
        #: The engage CLAIM each spawn asked for (``launch._spawn_runtime``'s
        #: ``warm``), kept beside the materialisation flag rather than derived
        #: from it: the two are the same value at every call site TODAY, and
        #: which one a spawn is keyed on is the difference between a window
        #: bought by an engage and one bought by a deferral (review round 1, M4).
        self.warm: list[bool] = []
        #: Set when a candidate wins, so the welcome frame can name the
        #: session the attach client is arbitrating against.
        self.session_id = ""
        self._lease: Any = None
        self._server: asyncio.Server | None = None
        self.delivered: list[dict[str, Any]] = []

    # -- the spawn contract -------------------------------------------------

    def spawn(
        self,
        session_id: str,
        cwd: str,
        *,
        defer_materialise: bool,
        warm: bool = False,
        initial_model=None,
        model_selection_override=False,
    ) -> None:
        self.spawns += 1
        self.deferred.append(defer_materialise)
        self.warm.append(warm)
        directory = self.config_dir / "sessions" / session_id
        directory.mkdir(parents=True, exist_ok=True)
        try:
            lease = acquire_session_lease(directory)
        except SessionLeaseHeldError:
            # The designed outcome for every contender but one. process.py
            # logs this and exits 0 — losing a race is not an error.
            self.losers += 1
            return
        self._lease = lease
        self.session_id = session_id
        self.winners += 1
        # Construction takes real time in production, and the window between
        # taking the lease and publishing a record is exactly the STARTING
        # state the arbitration loop must wait through rather than spawn into.
        loop = self.loop
        assert loop is not None, "fleet.loop must be bound before a spawn"
        asyncio.run_coroutine_threadsafe(self._publish_after_construction(session_id), loop)

    async def _publish_after_construction(self, session_id: str) -> None:
        if self.construction_delay_s:
            await asyncio.sleep(self.construction_delay_s)
        await self._serve(session_id)

    async def _serve(self, session_id: str, *, leaving: str = "") -> None:
        """Publish a record backed by a socket that acks like a runtime."""
        from local_operator.session.runtime import registry

        server = await asyncio.start_server(self._handle, host="127.0.0.1", port=0)
        self._server = server
        port = server.sockets[0].getsockname()[1]
        record = SessionRecord(
            pid=os.getpid(),
            kind="daemon",
            session_id=session_id,
            conversation_name="fake",
            cwd=str(self.config_dir),
            model_label="test/model",
            control_port=port,
            control_key="k" * 16,
            leaving=leaving,
        )
        registry.publish(record, self.config_dir)
        # The lease marker the record scan consults for liveness.
        marker = self.config_dir / "sessions" / session_id / ".session.pid"
        marker.write_text(str(os.getpid()), encoding="utf-8")

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        auth = await reader.readline()
        if not auth:
            return
        # Both dial classes expect an unsolicited welcome first, and an attach
        # client VALIDATES it (identity arbitration), so it must be a real
        # projection naming this session rather than an empty object.
        writer.write(
            json.dumps(
                {
                    "op": "welcome",
                    "data": {
                        "session_id": self.session_id,
                        "pid": os.getpid(),
                        "cwd": str(self.config_dir),
                    },
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        while True:
            line = await reader.readline()
            if not line:
                return
            frame = json.loads(line.decode())
            self.delivered.append(frame)
            writer.write(
                json.dumps(
                    {
                        "op": "ack",
                        "req": frame.get("req"),
                        "detail": "delivered",
                        "duplicate": False,
                    }
                ).encode()
                + b"\n"
            )
            await writer.drain()

    # -- a predecessor that has latched a drain ------------------------------

    async def publish_draining_predecessor(self, session_id: str) -> None:
        """Publish the INCIDENT'S OWN STATE: live, leased, and leaving.

        A genuine record with the drain's phrase on it, a genuine lease held by
        an alive pid, and no work in flight — the shape 21 sessions on the
        operator's host were left in by one install, where a record read `live`,
        the heartbeat was fresh, and every admission was refused (memo §2.3).
        The record and the lease are the production ones because they are what
        the engage's arbitration reads; only the process is a fake.

        Its own transcript claim is deliberately NOT released here: exactly one
        writer may hold it, and the successor's engage must wait for the
        dispose below rather than take it early.
        """
        directory = self.config_dir / "sessions" / session_id
        directory.mkdir(parents=True, exist_ok=True)
        self._lease = acquire_session_lease(directory)
        self.session_id = session_id
        await self._serve(session_id, leaving=LEAVING_FOR_BUILD)

    def dispose_predecessor(self) -> None:
        """The draining runtime's own exit: withdraw the record, free the claim.

        This is ``process._clean_exit``'s ordering, which is the whole reason a
        successor's spawn is allowed to wait in the first place: the record goes
        first (``_clear_boot_record``), then the lease (``session_factory``
        registers its release as a dispose hook).
        """
        from local_operator.session.runtime import registry

        registry.unpublish(os.getpid(), self.config_dir)
        if self._server is not None:
            self._server.close()
            self._server = None
        if self._lease is not None:
            self._lease.release()
            self._lease = None

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
        if self._lease is not None:
            self._lease.release()


@pytest.fixture
def fleet(tmp_path: Path, monkeypatch):  # noqa: ANN201
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    instance = FakeRuntimeFleet(tmp_path)

    def _spawn(
        session_id: str,
        cwd: str,
        *,
        defer_materialise: bool,
        config_dir: Path | None = None,
        warm: bool = False,
        initial_model=None,
        model_selection_override=False,
    ) -> None:
        instance.spawn(session_id, cwd, defer_materialise=defer_materialise, warm=warm)

    monkeypatch.setattr("local_operator.session.runtime.launch._spawn_runtime", _spawn)
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.asyncio
async def test_ten_concurrent_engages_start_exactly_one_runtime(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """The headline proof: N contenders, one runtime, N deliveries.

    Ten callers engage the same cold session simultaneously. Several may spawn
    a candidate — that is allowed and is what makes the design robust — but the
    lease admits exactly ONE, every loser exits, and all ten messages land on
    that one runtime.
    """
    fleet.loop = asyncio.get_running_loop()
    outcomes = await asyncio.gather(
        *(
            engage_runtime(
                SESSION_ID,
                str(tmp_path),
                PeerMessageErrand(text=f"note {index}", sender={"pid": index}),
                config_dir=tmp_path,
            )
            for index in range(10)
        )
    )

    assert fleet.winners == 1, "the lease admitted more than one runtime"
    assert fleet.losers == fleet.spawns - 1
    assert len({outcome.session_id for outcome in outcomes}) == 1
    peer_frames = [f for f in fleet.delivered if f.get("op") == "peer_message"]
    assert len(peer_frames) == 10, "every engagement must reach the one runtime"
    assert {f["text"] for f in peer_frames} == {f"note {i}" for i in range(10)}


@pytest.mark.asyncio
async def test_engaging_a_running_session_spawns_nothing(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """The common case must cost no process at all."""
    fleet.loop = asyncio.get_running_loop()
    await engage_runtime(SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path)
    assert fleet.spawns == 1
    spawns_after_start = fleet.spawns

    for _ in range(5):
        outcome = await engage_runtime(
            SESSION_ID,
            str(tmp_path),
            PeerMessageErrand(text="hello", sender={}),
            config_dir=tmp_path,
        )
        assert outcome.spawned is False
    assert fleet.spawns == spawns_after_start, "a live runtime was engaged with a new spawn"


@pytest.mark.asyncio
async def test_engaging_during_construction_waits_instead_of_spawning(
    tmp_path: Path, monkeypatch
) -> None:
    """STARTING is a state, and engaging into it must not spawn a doomed twin.

    A contender that has taken the lease but not yet published its record is
    mid-construction — ~1.2 s in production. Callers arriving in that window
    see the lease, wait, and attach to the record when it appears. Without that
    branch each of them spawns a candidate that can only lose.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    instance = FakeRuntimeFleet(tmp_path, construction_delay_s=2.0)
    instance.loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: instance.spawn(
            session_id, cwd, defer_materialise=defer_materialise
        ),
    )
    try:
        first = asyncio.ensure_future(
            engage_runtime(SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path)
        )
        # Let the first caller take the lease and enter construction.
        while instance.winners == 0:
            await asyncio.sleep(0.01)

        # Everyone arriving now sees a lease with no record: the STARTING case.
        others = await asyncio.gather(
            *(
                engage_runtime(
                    SESSION_ID,
                    str(tmp_path),
                    PeerMessageErrand(text=f"late {i}", sender={}),
                    config_dir=tmp_path,
                )
                for i in range(5)
            )
        )
        await first

        assert instance.winners == 1
        assert instance.losers == 0, "a doomed candidate was spawned into the STARTING window"
        assert len(others) == 5
    finally:
        instance.close()


@pytest.mark.asyncio
async def test_on_constructing_fires_once_while_a_runtime_boots(
    tmp_path: Path, monkeypatch
) -> None:
    """The phone wake's "waking" signal: once, before the outcome, never on a warm engage.

    The relay answers a cold phone prompt at this moment instead of holding the
    request for the whole boot, so it must fire while construction is in flight
    (not after), exactly once however long the boot polls, and not at all when
    a runtime is already serving. A raising observer must not fail the engage.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    instance = FakeRuntimeFleet(tmp_path, construction_delay_s=0.5)
    instance.loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: instance.spawn(
            session_id, cwd, defer_materialise=defer_materialise
        ),
    )
    fired: list[bool] = []

    def observe() -> None:
        # Recorded as "was the runtime still unpublished when we were told?"
        fired.append(instance.winners == 1 and not instance.delivered)
        raise ValueError("a buggy observer")

    try:
        outcome = await engage_runtime(
            SESSION_ID,
            str(tmp_path),
            PeerMessageErrand(text="cold", sender={}),
            config_dir=tmp_path,
            on_constructing=observe,
        )
        assert outcome.spawned is True
        assert fired == [True], "the boot signal must fire once, during construction"

        warm: list[int] = []
        await engage_runtime(
            SESSION_ID,
            str(tmp_path),
            PeerMessageErrand(text="warm", sender={}),
            config_dir=tmp_path,
            on_constructing=lambda: warm.append(1),
        )
        assert warm == [], "a serving runtime is not booting"
    finally:
        instance.close()


@pytest.mark.asyncio
async def test_a_claim_held_by_a_zombie_is_recovered_not_waited_on(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """A corpse is not a constructor: engage must spawn, and the spawn must win.

    The loop reads "a lease with no record" as someone mid-construction and
    waits for their record rather than spawning a doomed twin. That reading was
    wrong for a claim whose owner had exited without being reaped — the pid is
    still in the process table, so signal 0 called it a live constructor — and
    the cost was the whole deadline (30 s) followed by a failure naming nobody,
    which is the phone's first message to such a session never starting a
    runtime. With the owner proven dead the loop spawns, and that candidate's
    real ``acquire_session_lease`` takes the claim over.

    Recovery is on the FIRST pass, and that is the point of deferring only on the
    dense grid rather than on elapsed time: a holder nobody can prove live yet is
    proven dead immediately, so this pays neither the old 30 s wait nor a
    window-sized stall. The 15 s cap is only a hang guard.
    """
    from tests.unreaped import unreaped_child

    session_dir = tmp_path / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    fleet.loop = asyncio.get_running_loop()
    with unreaped_child() as zombie_pid:
        (session_dir / ".execution-lease").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "session_id": SESSION_ID,
                    "generation": "d" * 32,
                    "pid": zombie_pid,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        (session_dir / ".session.pid").write_text(str(zombie_pid), encoding="utf-8")

        # Shorter than the loop's own 30 s deadline: if the corpse is read as a
        # constructor, this raises TimeoutError rather than passing late.
        await asyncio.wait_for(
            engage_runtime(SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path),
            timeout=15,
        )

    assert fleet.winners == 1, "the zombie's claim was never taken over"
    assert fleet.losers == 0, "the corpse was read as a live contender"
    assert fleet.deferred == [True]


def _count_every_corpse_probe(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count calls to the expensive proof from EVERY module that has bound it.

    Patching one caller is not enough, and that is a finding rather than a
    nicety: the loop asks the same question twice per pass — once through
    ``find_runtime_record``'s owner lookup and once through ``_lease_holder`` —
    so a counter wired to one of them reports a fork-free grid while the other
    forks (QA round 2, Q1). The carriers are discovered by identity from
    ``sys.modules`` after the two modules are imported explicitly, so the
    instrument names what it counts, and a third binding site would be counted
    the day it is written. Residual, and deliberately visible: a module that
    binds the probe for the FIRST time after this call would not be counted,
    which is why the expected carriers are asserted below.

    **TWO ENTRY POINTS NOW, and both are counted.** The proof used to be
    ``is_zombie`` alone; a claim that records its writer's birth token is proved
    through ``process_sample`` instead, because the same platform probe answers
    the corpse question and the identity question from one sample (2026-09-21).
    Counting only ``is_zombie`` would report a fork-free grid while the identity
    proof forked on every pass — the exact failure this helper's origin note
    describes, one probe over. A pass that spends either is spending the proof.

    Counts INVOCATIONS, not forks: on Linux the sample answers from ``/proc``
    without forking, but the expensive question is asked either way, and that is
    the thing a dense grid must not do.
    """
    from local_operator import procstate
    from local_operator import resume as resume_module  # binds the probe too
    from local_operator import session_lease as lease_module  # and so does this

    real = procstate.is_zombie
    real_sample = procstate.process_sample
    calls: list[int] = []

    def counting(pid: int) -> bool:
        calls.append(pid)
        return real(pid)

    def counting_sample(pid: int):
        calls.append(pid)
        return real_sample(pid)

    holders = []
    samplers = []
    for module in list(sys.modules.values()):
        try:
            if getattr(module, "is_zombie", None) is real:
                holders.append(module)
            if getattr(module, "process_sample", None) is real_sample:
                samplers.append(module)
        except Exception:  # noqa: BLE001 — a module with a raising __getattr__
            continue
    names = {module.__name__ for module in holders}
    assert {
        lease_module.__name__,
        resume_module.__name__,
    } <= names, f"not every carrier is imported, so this counter is partial: {sorted(names)}"
    sample_names = {module.__name__ for module in samplers}
    assert {
        lease_module.__name__,
        resume_module.__name__,
    } <= sample_names, f"the identity probe has an uncounted carrier: {sorted(sample_names)}"
    for module in holders:
        monkeypatch.setattr(module, "is_zombie", counting)
    for module in samplers:
        monkeypatch.setattr(module, "process_sample", counting_sample)
    return calls


@pytest.mark.asyncio
async def test_the_dense_starting_window_pays_no_corpse_probe(tmp_path: Path, monkeypatch) -> None:
    """The proofs are DEFERRED so the densest cadence stays fork-free (MAJOR-1).

    A claim that is held while no record exists is read as a construction in
    flight, and the loop then polls every 10 ms against a published budget of
    23-30 µs per iteration (``_poll_delay``). Proving that a holder is a corpse —
    rather than a pid signal 0 merely accepts — costs a `ps` fork measured at
    2.4-4.6 ms across runs on this class of host: 24-46% of the dense period,
    paid straight out of the dead time the dense grid exists to remove. So the
    grid asks only the cheap question, and this pins it: a live holder that never
    publishes may cost ONE pass's worth of proof (the pass that first observes
    the holder, before any grid is in force) and nothing thereafter, however long
    the loop stays inside that grid.

    The deferral is a LATENCY trade and never a safety one — only the spawned
    child's ``acquire_session_lease`` may take a claim, and it always demands the
    proof — so the tests around this one show both other ends: a corpse's claim
    IS taken over, and the proof IS spent once the grid goes coarse.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    session_dir = tmp_path / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    # A LIVE holder that never publishes: the loop's STARTING branch. The
    # deadline is shorter than the window on purpose, so every pass under test is
    # a dense one.
    holder = acquire_session_lease(session_dir)
    # The counter goes in AFTER the holder is acquired, because the WRITE path
    # spends one identity probe of its own: a claim records the birth token of the
    # pid it names (2026-09-21), sampled once per process and memoised. That is a
    # per-process cost, not a per-pass one, and counting it here would measure the
    # setup rather than the grid.
    probes = _count_every_corpse_probe(monkeypatch)
    try:
        with pytest.raises(TimeoutError):
            await engage_runtime(
                SESSION_ID,
                str(tmp_path),
                WarmErrand(),
                config_dir=tmp_path,
                deadline_s=1.0,
            )
    finally:
        holder.release()

    # TWO probes is exactly one pass's worth: the first pass is not yet a DENSE
    # one (nothing was believed to be constructing until it observed the holder),
    # and it spends the proof on both of its probes. Every pass after it is dense
    # and spends none — a grid that forked per pass would have made ~200 calls in
    # this second, which is the number QA round 2 measured before this fix.
    assert len(probes) <= 2, f"a dense pass spent the corpse proof: {probes[:5]}"
    assert _CONSTRUCTING_WINDOW_S > 1.0, "this test's deadline must sit inside the window"


@pytest.mark.asyncio
async def test_the_corpse_proof_is_spent_once_the_grid_goes_coarse(
    tmp_path: Path, monkeypatch
) -> None:
    """The other half of the trade: the deferral is keyed to the CADENCE.

    If it were keyed to elapsed time instead, the loop would keep asking the
    cheap question while it waits for a construction that never comes — and a
    corpse's claim would then be waited on rather than proven dead, which is the
    wedge this branch exists to remove. So the proof must appear as soon as the
    grid is the coarse one, and at the COARSE rate: a handful of probes across
    0.6 s, not the ~60 passes a 10 ms grid would make.
    """
    probes = _count_every_corpse_probe(monkeypatch)

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    session_dir = tmp_path / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    holder = acquire_session_lease(session_dir)
    try:
        with pytest.raises(TimeoutError):
            await engage_runtime(
                SESSION_ID,
                str(tmp_path),
                WarmErrand(),
                config_dir=tmp_path,
                deadline_s=_CONSTRUCTING_WINDOW_S + 0.6,
            )
    finally:
        holder.release()

    assert probes, "the proof was never spent: a corpse would be waited on, not recovered"
    # Two probes per pass on the coarse grid (discovery + lease), ~5 passes in
    # 0.6 s; a dense grid would be ~60 passes.
    assert len(probes) <= 25, f"{len(probes)} probes in a 0.6 s coarse tail is still a dense fork"


@pytest.mark.asyncio
async def test_a_claim_naming_an_unrelated_live_pid_spawns_instead_of_waiting(
    tmp_path: Path, monkeypatch
) -> None:
    """THE OPERATOR'S SYMPTOM, END TO END (session bfbc971ef537, 2026-09-21).

    The session could not be reopened by ANY interface, and the loop spent its
    whole ``DEFAULT_DEADLINE_S`` (30 s) spawning nothing: the transcript's claim
    named a pid that a dead runtime had left behind, and the kernel had handed
    that number to an unrelated live process. ``_lease_holder`` answered with
    that stranger, so engage took its "a contender holds the transcript but has
    not published yet" branch and waited for a record that could never appear.

    The property asserted here is the one the user cares about: with the claim
    naming a live stranger, the engage SPAWNS — it does not sit out the deadline
    and it does not raise. Staged as in ``test_lease_process_identity``: the
    token in the claim is measured off a real process which is then reaped, and
    the pid is a real live process that is not that owner. Every pid and token
    here is real; only the coincidence is arranged.

    On the unfixed tree this test fails with the loop's ``TimeoutError`` after
    burning the deadline — which is what the operator saw as "the runtime is
    reconnecting".
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    instance = FakeRuntimeFleet(tmp_path)
    instance.loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: instance.spawn(
            session_id, cwd, defer_materialise=defer_materialise
        ),
    )

    # The dead owner, held alive for one token tick before its token is read: the
    # macOS token is whole SECONDS, so a process killed inside the second it was
    # born would stage a collision rather than a reuse.
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    stranger = None
    try:
        time.sleep(1.2)
        scheme = procstate.birth_scheme()
        token = procstate.birth_token(owner.pid)
        assert scheme is not None and token is not None
        owner.kill()
        owner.wait(timeout=10)

        stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        assert procstate.birth_token(stranger.pid) != token

        session_dir = tmp_path / "sessions" / SESSION_ID
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / ".execution-lease").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "session_id": SESSION_ID,
                    "generation": "forged",
                    "pid": stranger.pid,
                    "birth_scheme": scheme,
                    "birth_token": token,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        (session_dir / ".session.pid").write_text(str(stranger.pid), encoding="utf-8")

        outcome = await engage_runtime(
            SESSION_ID,
            str(tmp_path),
            WarmErrand(),
            config_dir=tmp_path,
            deadline_s=5.0,
        )

        assert instance.spawns == 1, "engage did not spawn at all"
        assert instance.winners == 1, "the spawned candidate never took the claim"
        assert outcome.spawned is True, "engage reported an attach to a recycled pid"
    finally:
        if stranger is not None:
            stranger.kill()
            stranger.wait(timeout=10)
        instance.close()


@pytest.mark.asyncio
async def test_warm_errand_defers_materialisation_and_others_do_not(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """A speculative engage must not commit a directory for an abandoned draft.

    The same cell pins the CALL SITE's two spawn facts, because they are passed
    separately and must both be right: a ``WarmErrand`` defers materialisation
    AND asks for the keep-alive claim, every other errand neither — the claim is
    keyed on the errand so that a caller deferring for its own reason cannot buy
    a window nobody engaged for (review round 1, M4).
    """
    fleet.loop = asyncio.get_running_loop()
    await engage_runtime(SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path)
    assert fleet.deferred == [True]
    assert fleet.warm == [True], "a warm errand did not ask for the engage claim"

    fleet.deferred.clear()
    other = FakeRuntimeFleet(tmp_path)
    other.loop = asyncio.get_running_loop()
    # A prompt-carrying engage against a DIFFERENT cold session, so it spawns.
    import local_operator.session.runtime.launch as launch_module

    original = launch_module._spawn_runtime
    launch_module._spawn_runtime = (
        lambda session_id, cwd, *, defer_materialise, **seed: other.spawn(
            session_id, cwd, defer_materialise=defer_materialise
        )
    )
    try:
        await engage_runtime(
            "sessionbbb02",
            str(tmp_path),
            PromptErrand(text="do the thing"),
            config_dir=tmp_path,
        )
        assert other.deferred == [False], "real work must materialise the session"
        assert other.warm == [False], "a prompt engage bought the warm window"
    finally:
        launch_module._spawn_runtime = original
        other.close()


@pytest.mark.asyncio
async def test_every_errand_carries_an_identity_even_when_the_caller_omits_one(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """Identity is what makes a retry safe, so it is never optional."""
    fleet.loop = asyncio.get_running_loop()
    await engage_runtime(
        SESSION_ID,
        str(tmp_path),
        PromptErrand(text="no id supplied"),
        config_dir=tmp_path,
    )
    prompts = [f for f in fleet.delivered if f.get("op") == "prompt"]
    assert len(prompts) == 1
    assert prompts[0]["command_id"], "engage must mint a command_id when the caller has none"


@pytest.mark.asyncio
async def test_a_retried_prompt_is_delivered_under_the_same_identity(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """A caller's own id survives, which is what the runtime dedupes against."""
    fleet.loop = asyncio.get_running_loop()
    errand = PromptErrand(text="idempotent", command_id="cmd-stable-1")
    await engage_runtime(SESSION_ID, str(tmp_path), errand, config_dir=tmp_path)
    await engage_runtime(SESSION_ID, str(tmp_path), errand, config_dir=tmp_path)

    prompts = [f for f in fleet.delivered if f.get("op") == "prompt"]
    assert [f["command_id"] for f in prompts] == ["cmd-stable-1", "cmd-stable-1"]


@pytest.mark.asyncio
async def test_a_peer_errand_puts_its_identity_on_the_wire(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """The ENGAGED route's carriage (agent review round 1, MAJOR).

    The errand already carried ``command_id`` -- the peer sender mints its
    message identity into it -- and this arm used to drop it before dialling.
    Three consequences are closed by the keyword below: the sender's disk probe
    could never hit (the receiver names its row with its own id, so the sender's
    id is never in the transcript), its verdict claimed "not in its transcript"
    from a probe that could not have found anything, and a re-run of this same
    errand -- ``_deliver`` is re-entered after a ``ConnectionError`` -- had no id
    for the receiver to dedupe on, which appended the message a second time.
    """
    fleet.loop = asyncio.get_running_loop()
    message_id = "peer-" + "a" * 32
    await engage_runtime(
        SESSION_ID,
        str(tmp_path),
        PeerMessageErrand(text="fyi", mode="mailbox", wake=True, command_id=message_id),
        config_dir=tmp_path,
    )
    frames = [f for f in fleet.delivered if f.get("op") == "peer_message"]
    assert len(frames) == 1
    assert frames[0]["message_id"] == message_id

    # And the re-run sends the SAME id, which is what makes the receiver's
    # dedupe the answer to the double-append risk rather than a hope.
    await engage_runtime(
        SESSION_ID,
        str(tmp_path),
        PeerMessageErrand(text="fyi", mode="mailbox", wake=True, command_id=message_id),
        config_dir=tmp_path,
    )
    replayed = [f for f in fleet.delivered if f.get("op") == "peer_message"]
    assert [f["message_id"] for f in replayed] == [message_id, message_id]


@pytest.mark.asyncio
async def test_the_carried_identity_is_the_errand_s_own(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """An errand with no identity of its own still travels WITH one.

    ``engage_runtime`` mints a ``command_id`` for any errand whose caller omitted
    one (its own test above pins that), so this arm cannot produce a frame whose
    identity is blank -- which is the property worth stating here: ``_deliver``
    passes whatever identity the errand ended up with, and the receiver always
    has a string to validate (a minted uuid fails that validation and the
    receiver names its own row, exactly as it does for a sender that predates the
    carriage).
    """
    fleet.loop = asyncio.get_running_loop()
    await engage_runtime(
        SESSION_ID,
        str(tmp_path),
        PeerMessageErrand(text="fyi", mode="mailbox", wake=True),
        config_dir=tmp_path,
    )
    frames = [f for f in fleet.delivered if f.get("op") == "peer_message"]
    assert len(frames) == 1
    assert frames[0]["message_id"], "engage mints an identity when the caller has none"


@pytest.mark.asyncio
async def test_engage_times_out_rather_than_spinning_forever(tmp_path: Path, monkeypatch) -> None:
    """A runtime that never appears must fail the caller, not hang it."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: None,  # a spawn that never starts
    )
    with pytest.raises(TimeoutError):
        await engage_runtime(
            SESSION_ID,
            str(tmp_path),
            PromptErrand(text="nobody home"),
            config_dir=tmp_path,
            deadline_s=0.5,
        )


@pytest.mark.asyncio
async def test_a_candidate_that_dies_during_construction_is_respawned(
    tmp_path: Path, monkeypatch
) -> None:
    """The inverse failure: no runtime when one is owed.

    A candidate that wins the lease and then dies mid-construction (`process.py`
    returning 2, an OOM kill, a bad credential) leaves no record and no lease
    holder. Round 1 (R1) measured the caller sitting in the `spawned=True`
    branch for the FULL 30 s deadline before failing, while a fresh candidate
    would have acquired the lease immediately.

    Distinguishing this from the STARTING case is what makes the respawn safe:
    STARTING has a live lease holder, this has none. The test asserts the
    respawn happens AND that it is bounded, since a session that can never
    construct must report its error rather than loop.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    attempts: list[str] = []

    class _DeadPopen:
        """The engage loop's death signal is ``poll() is not None`` — a live
        constructor is by definition still constructing (round 2, Q8)."""

        returncode = 2

        def poll(self) -> int:
            return self.returncode

    def dies_during_construction(
        session_id: str,
        cwd: str,
        *,
        defer_materialise: bool,
        config_dir: Path | None = None,
        warm: bool = False,
        initial_model=None,
        model_selection_override=False,
    ) -> _DeadPopen:
        """Take the lease, then vanish — publishing no record."""
        from local_operator.session_lease import acquire_session_lease

        attempts.append(session_id)
        lease = acquire_session_lease(tmp_path / "sessions" / session_id)
        lease.release()
        return _DeadPopen()

    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime", dies_during_construction
    )

    # RuntimeStartupError, not TimeoutError, and it must arrive well inside the
    # deadline. Waiting out the full deadline for a session whose every
    # candidate has already died is what made the first message in a new chat
    # look hung for 30 seconds before failing (QA Q1); a timeout here would
    # mean that behaviour had returned.
    started = time.monotonic()
    with pytest.raises(RuntimeStartupError):
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=6.0
        )
    elapsed = time.monotonic() - started
    assert elapsed < 5.0, f"engage burned {elapsed:.1f}s of a 6s deadline instead of failing fast"

    assert len(attempts) > 1, "a dead candidate was never respawned; R1 has regressed"
    assert len(attempts) <= _MAX_SPAWNS, "respawning is unbounded; a broken session crash-loops"


@pytest.mark.asyncio
async def test_a_child_that_dies_reports_its_own_reason_not_a_generic_failure(
    tmp_path: Path, monkeypatch
) -> None:
    """The child's fatal error must reach the caller, in words a user can act on.

    Both spawn streams used to go to DEVNULL, so a candidate that could never
    construct produced no traceback, no message and no exit reason anywhere the
    parent could see -- the whole reason a misconfigured session reported only
    "owner unavailable" (QA Q1).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    class _DeadPopen:
        returncode = 2

        def poll(self) -> int:
            return self.returncode

    def dies_with_a_reason(
        session_id: str,
        cwd: str,
        *,
        defer_materialise: bool,
        config_dir: Path | None = None,
        warm: bool = False,
        initial_model=None,
        model_selection_override=False,
    ) -> _DeadPopen:
        from local_operator.session_lease import acquire_session_lease

        acquire_session_lease(tmp_path / "sessions" / session_id).release()
        process = _DeadPopen()
        capture = tmp_path / f"capture-{len(list(tmp_path.glob('capture-*')))}.log"
        # Exactly the shape `process.py` now writes to stderr on a fatal
        # construction failure.
        capture.write_text(
            "Traceback (most recent call last):\n"
            '  File "x.py", line 1, in y\n'
            "local_operator.session_factory.HostingNotConfiguredError: "
            "Hosting platform is not configured.\n"
        )
        setattr(process, "lop_capture_path", capture)
        return process

    monkeypatch.setattr("local_operator.session.runtime.launch._spawn_runtime", dies_with_a_reason)

    with pytest.raises(RuntimeStartupError) as raised:
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=6.0
        )

    # The vetted, user-facing sentence -- not the raw exception text, which can
    # carry endpoint URLs and filesystem paths.
    assert "Settings > Providers" in raised.value.actionable
    assert "Traceback" not in raised.value.actionable
    assert "x.py" not in raised.value.actionable


def test_spawn_runtime_carries_a_chosen_birth_effort_to_the_child(tmp_path, monkeypatch) -> None:
    """The chosen REASONING LEVEL reaches the child's environment with the pair.

    Same reason as the argv test above: every other caller monkeypatches
    ``_spawn_runtime`` away, so the line that exports the birth selection is
    pinned by nothing while the whole suite stays green. The level must ride the
    ENVIRONMENT (the child is CONSTRUCTED on it, so its first state, its first
    provider call and the selection row it journals at admission all agree)
    rather than being applied afterwards over the model RPC, which would leave
    the child briefly on the model's seeded default.

    The inherited-value half is not decoration: a cell run from inside another
    session inherits that session's spawn flags, and a stale
    ``LOP_MOBILE_CHILD_EFFORT`` would silently level a fresh conversation from a
    sibling that finished hours ago (the failure AGENTS.md records for these
    prefixes costing two QA rounds a false result).
    """
    from local_operator.harness.types import ModelSpec
    from local_operator.session.runtime import launch as launch_module

    recorded: list[dict[str, str]] = []

    class _Popen:
        returncode = None

        def poll(self):
            return None

        def kill(self):
            return None

    def fake_popen(argv, **kwargs: Any):
        recorded.append(kwargs.get("env") or {})
        return _Popen()

    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)
    monkeypatch.setenv("LOP_MOBILE_CHILD_EFFORT", "stale-from-a-sibling")
    monkeypatch.setenv("LOP_MOBILE_CHILD_PROVIDER", "stale")

    chosen = ModelSpec(provider="deepseek", model_id="deepseek-flash", reasoning_effort="max")
    force = launch_module._spawn_runtime(
        "sess-effort1",
        str(tmp_path),
        defer_materialise=True,
        initial_model=chosen,
        model_selection_override=True,
    )
    capture = getattr(force, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    # No level chosen (the CLI's ``--model`` birth, every older caller): the key
    # must be ABSENT, not empty, or the child would be handed a blank level.
    plain = launch_module._spawn_runtime("sess-effort2", str(tmp_path), defer_materialise=True)
    capture = getattr(plain, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    # A pick that named a MODEL and no LEVEL (review round 1, R1): the pair rides,
    # the level does not — and the inherited ``stale-from-a-sibling`` above must
    # not survive it either, or a conversation born on "this model, no level"
    # silently inherits a sibling's reasoning level instead of resolving the
    # machine's configured ``model_effort``.
    pair_only = launch_module._spawn_runtime(
        "sess-effort3",
        str(tmp_path),
        defer_materialise=True,
        initial_model=ModelSpec(provider="deepseek", model_id="deepseek-flash"),
        model_selection_override=True,
    )
    capture = getattr(pair_only, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)

    assert recorded[0]["LOP_MOBILE_CHILD_PROVIDER"] == "deepseek"
    assert recorded[0]["LOP_MOBILE_CHILD_MODEL"] == "deepseek-flash"
    assert recorded[0]["LOP_MOBILE_CHILD_EFFORT"] == "max"
    assert recorded[0]["LOP_MODEL_SELECTION_OVERRIDE"] == "1"
    assert "LOP_MOBILE_CHILD_EFFORT" not in recorded[1]
    assert recorded[2]["LOP_MOBILE_CHILD_MODEL"] == "deepseek-flash"
    assert recorded[2]["LOP_MOBILE_CHILD_PROVIDER"] == "deepseek"
    assert "LOP_MOBILE_CHILD_EFFORT" not in recorded[2]
    assert "LOP_MOBILE_CHILD_PROVIDER" not in recorded[1]
    assert "LOP_MODEL_SELECTION_OVERRIDE" not in recorded[1]


def test_spawn_runtime_carries_a_chosen_birth_fast_to_the_child(tmp_path, monkeypatch) -> None:
    """The chosen SPEED DIAL reaches the child's environment with the pair.

    Same seam and same argument as the birth-effort test above, and it exists for
    the same reason: every caller monkeypatches ``_spawn_runtime`` away, so
    nothing else pins the line that exports the birth sample. The dial is a
    CONSTRUCTION input rather than a later switch (``DraftModel.fast_mode``,
    ui#1265): the owner's first frontend snapshot, its first provider call and
    the selection row it journals at admission must agree with the toggle the
    user set before the conversation existed. The CLI never picks a dial, so
    every other caller's environment has to keep the bytes it always had.

    The inherited half is the same defect class the effort test names: a cell
    spawned from inside another session inherits its flags, and a stale
    ``LOP_MOBILE_CHILD_FAST`` would arm premium pricing on a fresh conversation
    from a sibling that finished hours ago.
    """
    from local_operator.harness.types import ModelSpec
    from local_operator.session.runtime import launch as launch_module

    recorded: list[dict[str, str]] = []

    class _Popen:
        returncode = None

        def poll(self):
            return None

        def kill(self):
            return None

    def fake_popen(argv, **kwargs: Any):
        recorded.append(kwargs.get("env") or {})
        return _Popen()

    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)
    monkeypatch.setenv("LOP_MOBILE_CHILD_FAST", "1")
    monkeypatch.setenv("LOP_MOBILE_CHILD_PROVIDER", "stale")

    chosen = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        supports_fast_mode=True,
        fast_mode=True,
    )
    checked = launch_module._spawn_runtime(
        "sess-fast1",
        str(tmp_path),
        defer_materialise=True,
        initial_model=chosen,
        model_selection_override=True,
    )
    capture = getattr(checked, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    # A birth sample that named the pair and not the dial: the key must be ABSENT
    # rather than "0", so the child falls through to the standard speed every
    # pre-existing caller ships. The inherited value must be scrubbed here too.
    pair_only = launch_module._spawn_runtime(
        "sess-fast2",
        str(tmp_path),
        defer_materialise=True,
        initial_model=ModelSpec(provider="anthropic", model_id="claude-opus-5"),
        model_selection_override=True,
    )
    capture = getattr(pair_only, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    # The dial WITHOUT the pair it belongs to is not a birth sample at all (the
    # CLI's ``--model`` is the only other caller, and it has no dial); an orphan
    # key must never survive into a child.
    plain = launch_module._spawn_runtime("sess-fast3", str(tmp_path), defer_materialise=True)
    capture = getattr(plain, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)

    assert recorded[0]["LOP_MOBILE_CHILD_FAST"] == "1"
    assert recorded[0]["LOP_MOBILE_CHILD_MODEL"] == "claude-opus-5"
    assert "LOP_MOBILE_CHILD_FAST" not in recorded[1]
    assert "LOP_MOBILE_CHILD_FAST" not in recorded[2]


def test_spawn_runtime_argv_isolates_the_import_and_names_the_process(
    tmp_path, monkeypatch
) -> None:
    """The REAL argv `_spawn_runtime` builds -- the line that fixes the bug.

    WHY THIS EXISTS AND WHY IT ASSERTS ON THE PRODUCTION CALL. Every other
    reference to `_spawn_runtime` in this module monkeypatches it away, because
    arbitration is what those tests are about. The consequence was that the one
    line this PR exists for -- the isolation flag on the `/new` spawn -- was
    pinned by NOTHING: reverting it to the base argv left the whole suite green
    (measured: 368 passed), while the PR's five other spawn sites were each
    explicitly pinned. A guard that cannot go red is a decoration, which is this
    change's own thesis, so its headline fix must not be the exception (QA Q2).

    So `subprocess.Popen` is faked and `_spawn_runtime` itself is REAL. A test
    that stubs `_spawn_runtime` cannot observe this argv at all, which is
    exactly how the hole was created.

    Both properties are asserted together because they are built at one call and
    a clean merge can drop either half independently: the flag must sit at index
    1 (interpreter options are only recognised BEFORE `-m`), and argv[0] carries
    the process label whenever a branded image exists.

    THE DETACHMENT CONTRACT is asserted here as ROUTING rather than as a kwarg:
    the call site must spawn through ``spawn_disclaimed`` (patch target), the one
    helper that owns own-session detachment AND the macOS responsibility disclaim
    — the 2026-10-09 fix. What used to be ``start_new_session=True`` on this call
    is pinned on a REAL spawn in tests/unit/test_macos_disclaim.py (own session
    via ``os.getsid``, plus the disclaim attribute), so dropping the helper here
    cannot hide behind an unchanged kwarg.
    """
    from local_operator.interpreter import SAFE_PATH_FLAG
    from local_operator.session.runtime import launch as launch_module
    from local_operator.session.runtime.reclaim import runtime_processes
    from local_operator.session.runtime.types import RUNTIME_MODULE

    recorded: dict[str, Any] = {}

    class _Popen:
        returncode = None

        def poll(self):
            return None

        def kill(self):
            return None

    def fake_popen(argv, **kwargs: Any):
        recorded["argv"] = list(argv)
        recorded["executable"] = kwargs.get("executable")
        # No `cwd=` is the whole reason the flag is required: the child would
        # otherwise inherit the viewer's directory and import a checkout there.
        recorded["cwd"] = kwargs.get("cwd", _MISSING)
        # The detachment contract: see the docstring. Recorded as-is (not
        # defaulted) so its ABSENCE is a recorded fact too.
        recorded["start_new_session"] = kwargs.get("start_new_session")
        return _Popen()

    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)
    process = launch_module._spawn_runtime("sess-argv01", str(tmp_path), defer_materialise=True)
    capture = getattr(process, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)

    argv = recorded["argv"]
    assert argv[1] == SAFE_PATH_FLAG, (
        "the /new spawn lost its import-isolation flag: a session whose cwd is a "
        f"checkout of this project will run THAT checkout, not the install. argv={argv}"
    )
    assert argv.index(SAFE_PATH_FLAG) < argv.index(
        "-m"
    ), f"the flag must precede -m or the interpreter ignores it; argv={argv}"
    assert argv[2:4] == ["-m", RUNTIME_MODULE], argv
    # ...and the OPERATOR CAPABILITY HANDOFF (issue #1310) rides after the
    # module, so the interpreter contract above is untouched. Pinned here
    # because the whole mechanism rests on only the descriptor NUMBER being in
    # argv: a change that put the VALUE on the command line would make the
    # capability ps-readable and the boundary decorative, and this assertion is
    # the one that fails first.
    assert argv[4] == "--operator-fd", argv
    assert argv[5].isdigit(), argv
    assert len(argv) == 6, argv
    # AND THE OTHER HALF OF THE SAME CONTRACT (main's, kept beside the handoff's
    # because both are about this one argv): the residency sweep recognises a
    # runtime by exactly this ``-m <module>`` word in an argv (``reclaim``
    # .runtime_processes), so the census is fed THIS argv — the one the real spawn
    # just built — and must report it as a runtime. Before the constant had one home
    # the two literals could drift, and the drift is silent and one-directional: the
    # census matches nothing, every store reads as having no runtimes, and the
    # residency bound goes inert with no failing test anywhere. This is that failing
    # test, and it goes red if the spawn stops writing ``-m <RUNTIME_MODULE>`` or
    # writes it anywhere else in the argv.
    row = f"  4242      1     05:00  0:00.02 {' '.join(argv)}\n"
    assert [item.pid for item in runtime_processes(run=lambda command, timeout_s: row)] == [4242]
    elsewhere = f"  4242      1     05:00  0:00.02 {' '.join([*argv[:3], 'some.other.module'])}\n"
    assert runtime_processes(run=lambda command, timeout_s: elsewhere) == []
    # Still no `cwd=`: if one is ever added the flag stops being the thing that
    # protects the import, and this assertion should be revisited deliberately.
    assert recorded["cwd"] is _MISSING, f"spawn grew a cwd= kwarg: {recorded['cwd']!r}"
    # The call site must NOT spell platform detachment itself any more — a
    # half-detached caller is the shape the 2026-10-09 incident grew from — and
    # the helper it routes through is pinned above (the patch target). The REAL
    # spawn's own session and disclaim flags are asserted in
    # tests/unit/test_macos_disclaim.py.
    assert recorded["start_new_session"] is None, (
        "the call site still passes its own detachment; spawning belongs to "
        f"`spawn_disclaimed`; kwargs={recorded!r}"
    )

    # argv[0] is the process LABEL when a branded image exists (`executable=`
    # then carries the real image), and the bare interpreter when it does not.
    if recorded["executable"]:
        assert argv[0].startswith("Local Operator [session] id="), argv[0]
    else:
        assert argv[0] == sys.executable, argv[0]


def test_spawn_capture_is_private_and_anonymous(tmp_path, monkeypatch) -> None:
    """The child's stdio capture must not be world-readable, or name the session.

    It receives the runtime's ENTIRE stdout+stderr -- tracebacks, provider error
    bodies, config echoes -- and lives in the shared temp directory. Created
    through `Path.open("wb")` it took the process umask (measured 0o644 here),
    so any local user could read another user's provider errors; and because the
    name embedded `session_id`, a directory listing alone disclosed live session
    ids without opening anything (review round 2, MAJOR-2).
    """
    import os
    import stat

    from local_operator.session.runtime import launch as launch_module

    monkeypatch.setattr(os, "umask", lambda _mask: 0o022)
    spawned: list[Any] = []

    class _Popen:
        returncode = None

        def poll(self):
            return None

        def kill(self):
            return None

    def fake_popen(*args: Any, **kwargs: Any):
        # Record the handle the spawn opened, then hand back an inert process:
        # the file's PERMISSIONS are what is under test, not the child.
        spawned.append(kwargs["stdout"])
        return _Popen()

    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)

    session_id = "secret-session-id-abc123"
    process = launch_module._spawn_runtime(session_id, str(tmp_path), defer_materialise=True)
    capture = getattr(process, "lop_capture_path")
    try:
        mode = stat.S_IMODE(capture.stat().st_mode)
        assert not mode & stat.S_IROTH, f"world-readable: {oct(mode)}"
        assert not mode & stat.S_IRGRP, f"group-readable: {oct(mode)}"
        assert mode == 0o600, oct(mode)
        assert session_id not in capture.name, capture.name
        # The four-unlink lifecycle still needs a real path on the process.
        assert capture.exists()
    finally:
        capture.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Poll shape
#
# WHY THESE ARE SCHEDULE-SHAPE ASSERTIONS AND NOT TIME BOUNDS
# ===========================================================
# The property under test is "the parent does not sleep past a runtime that is
# already serving". The tempting way to assert that is to spawn a runtime and
# bound the wall time, and AGENTS.md ("Timing, flakes, and how to assert that
# something is fast") is emphatic that this repo has burned multiple PRs doing
# exactly that: a bound calibrated on a dev box is not a bound on CI, and the
# only honest conclusion at several sites was that no portable number exists.
#
# So these tests assert the SHAPE OF THE SCHEDULE the loop computes -- the
# actual sleep durations it requests, captured from a stubbed `asyncio.sleep`.
# That is a fact about what the code decided, not about how fast the machine
# ran it, so it cannot flake under load: the recorded values are identical on
# an idle laptop and a saturated 4-vCPU runner. It also fails deterministically
# if someone restores the old single-grid constants, which is the regression
# these guard.
# ---------------------------------------------------------------------------


class _sleep_recorder:
    """A stand-in for ``launch``'s ``asyncio`` that records what it was asked to sleep.

    WHY A PROXY OBJECT AND NOT ``setattr(launch_module.asyncio, "sleep", ...)``
    ==========================================================================
    ``launch_module.asyncio`` is not a per-module copy -- it is THE shared
    ``asyncio`` module object, so setting an attribute on it patches
    ``asyncio.sleep`` for every module in the process. Under ``-n auto`` the
    recorder then captures sleeps from whatever else is running in the same
    worker, and the assertion reports another test's timings as this one's
    (observed: 0.2 and 1.0 leaking in from ``tests/unit/tui/test_stop_command.py``,
    which failed a poll-shape test that passes in isolation).

    Rebinding the NAME on the module under test keeps the patch where the test
    can reason about it: only ``launch``'s own ``asyncio.sleep`` calls are
    recorded, and nothing outside this module is affected.
    """

    def __init__(self, slept: list[float], clock: dict[str, float] | None = None) -> None:
        self._slept = slept
        self._clock = clock

    async def sleep(self, duration: float) -> None:
        self._slept.append(duration)
        # When a virtual clock is in play, the loop's own deadline arithmetic
        # advances by exactly the sleeps it asked for -- time is DATA here,
        # never a measurement, so a 3 s window costs no real seconds.
        if self._clock is not None:
            self._clock["now"] += duration

    def __getattr__(self, name: str) -> Any:
        # Anything the module reaches for other than `sleep` is the real thing.
        return getattr(asyncio, name)


class _virtual_clock:
    """A stand-in for ``launch``'s ``time``, driven by the sleeps it requests.

    Scoped for the same reason as :class:`_sleep_recorder`: ``time`` is a shared
    module object, and a process-wide ``monotonic`` would be considerably worse
    than a process-wide ``sleep``.
    """

    def __init__(self, clock: dict[str, float]) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock["now"]

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def test_poll_delay_is_dense_while_a_construction_is_known_to_be_in_flight() -> None:
    """The unit fact: a known construction polls flat and dense, and the
    open-ended backoff is preserved rather than decayed underneath it.

    Carrying the backoff forward untouched is what makes the fallback correct:
    when the dense window expires the open-ended wait must start from the top,
    not from a value that decayed while we were watching a healthy child.
    """
    backoff = _POLL_INITIAL_S
    for elapsed in (0.0, 0.5, 1.2, _CONSTRUCTING_WINDOW_S - 0.001):
        delay, backoff = _poll_delay(backoff, elapsed)
        assert delay == _CONSTRUCTING_POLL_S
        assert backoff == _POLL_INITIAL_S, "the open-ended backoff decayed during a dense window"


def test_poll_delay_falls_back_to_the_open_ended_backoff() -> None:
    """With nothing known to be constructing, the exponential shape is intact.

    The backoff is what keeps a 30-second deadline from becoming a spin when
    the wait is genuinely open-ended (a contender's contended lease, a session
    that will never appear), so the dense regime must not have replaced it.
    """
    delay, backoff = _poll_delay(_POLL_INITIAL_S, None)
    assert delay == _POLL_INITIAL_S
    assert backoff == pytest.approx(_POLL_INITIAL_S * _POLL_FACTOR)

    # It must still climb, and still cap.
    for _ in range(40):
        delay, backoff = _poll_delay(backoff, None)
    assert delay == _POLL_CAP_S, "the open-ended backoff no longer reaches its cap"

    # A construction that outlives the dense window is no longer 'about to
    # publish', so it rejoins the open-ended shape rather than spinning.
    delay, _ = _poll_delay(_POLL_INITIAL_S, _CONSTRUCTING_WINDOW_S)
    assert delay == _POLL_INITIAL_S


@pytest.mark.asyncio
async def test_engage_polls_densely_while_its_own_candidate_constructs(
    tmp_path: Path, monkeypatch
) -> None:
    """The integration fact, and the regression guard for the ~150 ms of dead time.

    A candidate that we spawned and that is still alive is by definition still
    constructing. Under the old single grid the loop slept 50, 135, 280, 525 ms
    while waiting for it, so a child publishing at ~400 ms went unnoticed until
    525 ms. Here the whole recorded schedule must be the dense interval.

    The sleeps are RECORDED, not endured: `asyncio.sleep` is stubbed to a
    no-op, so this test asserts the schedule the loop computed without waiting
    for any of it.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    class _LiveCandidate:
        """A spawned child that is alive and has published nothing yet."""

        returncode = None

        def poll(self) -> None:
            return None

    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: _LiveCandidate(),
    )

    slept: list[float] = []

    # Scoped to a PRIVATE asyncio proxy for this module, never to the shared
    # `asyncio` module object. `launch_module.asyncio` IS the global module, so
    # `setattr(launch_module.asyncio, "sleep", ...)` patches it for the whole
    # process and this recorder then captures unrelated sleeps from any test
    # running beside it (observed: 0.2 and 1.0 leaking in from the TUI suite).
    monkeypatch.setattr(launch_module, "asyncio", _sleep_recorder(slept))

    with pytest.raises(TimeoutError):
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=0.4
        )

    assert slept, "the loop never polled"
    # No wake exceeds the dense interval. Stated as a ceiling rather than as
    # equality because the loop clamps each sleep to the time left on the
    # deadline (`min(delay, deadline - now)`), so the last few wakes of a
    # short-deadline run are legitimately SMALLER than the interval.
    assert max(slept) <= _CONSTRUCTING_POLL_S, f"not a dense grid: {sorted(set(slept))}"
    # The unclamped body of the schedule is exactly the dense interval, and
    # the old grid's signature is absent: under 0.05/x1.7 the loop would have
    # slept 50, 85, 145, 246 ms and noticed a ~400 ms child only at 525 ms.
    # Those values are precisely what this guards against.
    assert _CONSTRUCTING_POLL_S in slept, "the dense interval was never requested"
    assert not [d for d in slept if d > _CONSTRUCTING_POLL_S], "an exponential wake survived"


@pytest.mark.asyncio
async def test_engage_uses_the_coarse_grid_when_nothing_is_constructing(
    tmp_path: Path, monkeypatch
) -> None:
    """The other half: an open-ended wait must NOT be polled densely.

    Once every spawn we are allowed has been made and no candidate is alive,
    there is no prior on when (or whether) a record appears. Polling that at
    100 Hz for the rest of a 30-second deadline is the spin the backoff exists
    to prevent, so the schedule here must climb rather than stay flat.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    # A spawn that starts nothing: no candidate handle, no lease, no record --
    # so the loop can observe no construction in flight.
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: None,
    )

    slept: list[float] = []

    # Scoped to a PRIVATE asyncio proxy for this module, never to the shared
    # `asyncio` module object. `launch_module.asyncio` IS the global module, so
    # `setattr(launch_module.asyncio, "sleep", ...)` patches it for the whole
    # process and this recorder then captures unrelated sleeps from any test
    # running beside it (observed: 0.2 and 1.0 leaking in from the TUI suite).
    monkeypatch.setattr(launch_module, "asyncio", _sleep_recorder(slept))

    with pytest.raises(TimeoutError):
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=5.0
        )

    assert len(slept) > 2
    assert slept[0] == _POLL_INITIAL_S
    # Strictly increasing until the cap: the exponential shape is intact.
    assert slept[1] == pytest.approx(_POLL_INITIAL_S * _POLL_FACTOR)
    assert _CONSTRUCTING_POLL_S not in slept, "an open-ended wait was polled at the dense interval"


@pytest.mark.asyncio
async def test_a_dense_window_does_not_outlive_its_welcome(tmp_path: Path, monkeypatch) -> None:
    """A construction that never finishes must stop being polled densely.

    The dense regime is a bet on a prior ("a record is about to appear"). A
    candidate still alive and recordless after `_CONSTRUCTING_WINDOW_S` has
    falsified that bet -- it is wedged or pathologically slow, not imminent --
    and continuing at 100 Hz for the remaining ~27 s of the deadline would be
    the spin the backoff exists to prevent. The schedule must therefore leave
    the dense interval behind, on its own, with the child still alive.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    class _WedgedCandidate:
        returncode = None

        def poll(self) -> None:
            return None

    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: _WedgedCandidate(),
    )

    slept: list[float] = []
    # A virtual clock: the loop's own deadline arithmetic advances by exactly
    # the sleeps it asks for, so the dense window can expire without the test
    # waiting out three real seconds. Time is DATA here, never a measurement.
    clock = {"now": 0.0}

    # Same scoping as above, for both the sleep and the clock: `time` is a
    # shared module object too, and a process-wide `monotonic` is far worse.
    monkeypatch.setattr(launch_module, "asyncio", _sleep_recorder(slept, clock))
    monkeypatch.setattr(launch_module, "time", _virtual_clock(clock))

    with pytest.raises(TimeoutError):
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=10.0
        )

    dense = [d for d in slept if d == _CONSTRUCTING_POLL_S]
    coarse = [d for d in slept if d > _CONSTRUCTING_POLL_S]
    assert dense, "the dense regime never engaged"
    assert coarse, "the dense window never expired; a wedged child is polled forever"
    # The window is bounded by design, so the dense phase is ~_CONSTRUCTING_WINDOW_S
    # of virtual time and not one poll more.
    assert len(dense) == pytest.approx(_CONSTRUCTING_WINDOW_S / _CONSTRUCTING_POLL_S, rel=0.05)
    # ...and the fallback restarts the backoff from the top rather than from a
    # value that decayed while the child looked healthy.
    assert coarse[0] == _POLL_INITIAL_S


@pytest.mark.asyncio
async def test_a_published_record_that_refuses_the_dial_is_not_polled_densely(
    tmp_path: Path, monkeypatch
) -> None:
    """A live runtime that will not answer must stay on the SLOW path.

    The lease is held for a session's whole life -- ``session_factory``
    registers its release as a dispose hook -- so ``_lease_holder`` names a
    live pid for a fully constructed, happily serving runtime, not merely one
    that is starting. A runtime that has published a record but refuses the
    dial (wedged control socket, port exhaustion) therefore takes the loop's
    ``ConnectionError`` retry path with its lease still held.

    Reading that as "constructing" turned a slow retry into a hot spin:
    measured at 301 dial attempts inside a 3 s window against 8 under the
    open-ended grid (review round 1, MAJOR-1). The guard is the shape of the
    schedule -- no dense wake may be requested while a record exists -- which
    is a fact about what the loop decided and cannot flake under load.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    record = SessionRecord(
        pid=os.getpid(),
        kind="daemon",
        session_id=SESSION_ID,
        conversation_name="wedged",
        cwd=str(tmp_path),
        model_label="test/model",
        control_port=1,
        control_key="k" * 16,
    )
    # A record IS present and the lease IS held by a live pid: construction is
    # over and this runtime is simply unreachable. `find_runtime_record` is a
    # function-local import in the loop, so it is patched at its source module.
    monkeypatch.setattr(
        "local_operator.mobile.attach_client.find_runtime_record",
        # Mirrors the real signature, including the probe-mode keyword the loop
        # passes on every call. A double that accepts fewer arguments than the
        # function under test fails the moment the call shape changes, which is
        # the point: the loop asks two probes per pass and both carry it.
        lambda config_dir, session_id, **_probe: (record, os.getpid()),
    )
    monkeypatch.setattr(
        launch_module,
        "_lease_holder",
        # Mirrors the real signature, including the probe-mode keyword the loop
        # passes: a double that accepted fewer arguments than the function under
        # test would fail the moment the loop's call shape changed.
        lambda config_dir, session_id, **_probe: os.getpid(),
    )

    dials = 0

    async def refuses_the_dial(*args: Any, **kwargs: Any) -> tuple[str, bool]:
        nonlocal dials
        dials += 1
        raise ConnectionError("control socket refuses")

    monkeypatch.setattr(launch_module, "_deliver", refuses_the_dial)
    # Nothing may be spawned: a record exists, so the loop must only be
    # retrying the dial. A spawn here would be a separate (arbitration) bug.
    monkeypatch.setattr(
        "local_operator.session.runtime.launch._spawn_runtime",
        lambda session_id, cwd, *, defer_materialise, **seed: pytest.fail(
            "spawned despite a live record"
        ),
    )

    slept: list[float] = []
    clock = {"now": 0.0}
    monkeypatch.setattr(launch_module, "asyncio", _sleep_recorder(slept, clock))
    monkeypatch.setattr(launch_module, "time", _virtual_clock(clock))

    with pytest.raises(TimeoutError):
        await engage_runtime(
            SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=3.0
        )

    assert dials > 0, "the dial was never attempted; the repro no longer exercises the retry path"
    assert (
        _CONSTRUCTING_POLL_S not in slept
    ), f"a published record was polled at the dense interval: {sorted(set(slept))}"
    # The open-ended shape is what should be running here, from the top.
    assert slept[0] == _POLL_INITIAL_S
    assert max(slept) > _CONSTRUCTING_POLL_S, "the schedule never backed off"
    # Retries are bounded by the backoff, not by the poll floor: an order of
    # magnitude fewer than the ~300 the dense regime produced over 3 s.
    assert dials < 30, f"{dials} dial attempts in a 3 s window is a retry storm"


# -- a draining predecessor and the successor it owes (memo §4.2) ---------------
#
# The incident's shape, in two cells. A live session that has latched a build
# drain keeps publishing a record and keeps holding its transcript lease for as
# long as its work takes (measured: 1 h 40 m on the operator's host, 21 sessions
# at once). The engage is the only thing that can start the successor, and
# before this it answered "runtime ready" to that record — so the warm bind the
# TUI performs on the `retiring` frame reported success, bound the facade to the
# departing runtime, and set the flag that stops any further attempt. Nothing
# ever started a successor, and every prompt in the window was refused.


@pytest.mark.asyncio
async def test_a_draining_record_is_never_reported_as_a_completed_errand(
    tmp_path: Path,
) -> None:
    """The lie, at its source: a warm/wake errand against a leaving runtime.

    Neither errand delivers anything — reaching a live runtime IS the completed
    errand — which is exactly why a draining one must not answer for it. The
    record carries the drain's own phrase (``types.LEAVING_FOR_BUILD``), written
    by the same call that announces the `retiring` frame, so this is a read of
    state the runtime already publishes rather than a new signal.
    """
    record = _draining_record()
    for errand in (WarmErrand(), WakeErrand(schedule_id="wake1", occurrence_ms=1_700_000_000_000)):
        detail, _duplicate = await launch_module._deliver(record, SESSION_ID, errand)
        assert detail == launch_module.LEAVING_DETAIL, (
            f"{type(errand).__name__} against a draining runtime answered {detail!r}; "
            "nothing delivers that errand, so this reports a completed handover "
            "for a message no runtime will run"
        )

    # AND IT IS A DETAIL RATHER THAN A RAISE, which is the other half of the same
    # finding and the half a raise got wrong: the caller's bind must still reach
    # this record. It is LIVE and it is dialable, and the transcript it holds is
    # the one a joiner reads — measured on the production bind path, raising here
    # meant a cold viewer never dialled at all (agent review round 1, R1).
    quiet = _healthy_record()
    detail, _duplicate = await launch_module._deliver(quiet, SESSION_ID, WarmErrand())
    assert detail == "runtime ready", detail


@pytest.mark.asyncio
async def test_a_draining_record_is_reported_as_leaving_then_the_next_engage_spawns(
    fleet: FakeRuntimeFleet, tmp_path: Path
) -> None:
    """What the change actually ships, stated as the code behaves.

    The claim is NOT "a successor is engaged while its predecessor drains" — the
    arbitration cannot do that and should not: the predecessor holds the
    transcript claim for its whole life, so a candidate spawned against it would
    be doomed, and only the lease decides who runs (agent review round 1, R5).
    What ships is the pair of halves this cell asserts: the engage against a
    draining record STOPS reporting it ready and returns immediately with the
    leaving detail, and the successor is started by the next engage, the moment
    the claim is released. That is also why the incident's message survives on
    the spool rather than in a turn: the drain can outlast any engage envelope.
    """
    fleet.loop = asyncio.get_running_loop()
    await fleet.publish_draining_predecessor(SESSION_ID)

    engage = asyncio.ensure_future(
        engage_runtime(
            SESSION_ID,
            str(tmp_path),
            WarmErrand(),
            config_dir=tmp_path,
            deadline_s=20.0,
        )
    )
    # RETURNED, not waited out. The old shape sat here for the whole 20 s
    # envelope (and, in production, for the full 30 s deadline) because the
    # record existed and the errand could never complete against it — the wait
    # that became `ConnectionError("the runtime is reconnecting")` upstream
    # before the bind's dial loop was ever entered (agent review round 1, R1).
    outcome = await asyncio.wait_for(engage, timeout=5)
    assert outcome.detail == launch_module.LEAVING_DETAIL, outcome.detail
    assert outcome.spawned is False, "nothing may spawn against a live lease holder"
    assert fleet.spawns == 0, "a candidate was spawned against a live lease holder"

    # The predecessor's own ``_clean_exit`` ordering, which the fleet
    # reproduces: record withdrawn, then lease released.
    fleet.dispose_predecessor()
    outcome = await asyncio.wait_for(
        engage_runtime(
            SESSION_ID,
            str(tmp_path),
            WarmErrand(),
            config_dir=tmp_path,
            deadline_s=20.0,
        ),
        timeout=20,
    )

    assert outcome.spawned is True, "the engage never started the successor"
    assert outcome.detail == "runtime ready", outcome.detail
    assert fleet.winners == 1, "no runtime took the transcript"
    assert fleet.losers == 0, "a doomed candidate was spawned into the drain window"


def test_spawn_runtime_never_hands_the_desktop_bearer_to_a_session_runtime(
    tmp_path, monkeypatch
) -> None:
    """A session runtime must not HOLD the daemon's desktop bearer (operator ask a-772b).

    QA #3002 cell 14 read the bearer out of the runtime's own environment
    (``KERN_PROCARGS2``) as well as the bash tool child's. The runtime never reads it --
    ``server.desktop.desktop_posture`` is the one reader and it runs in the daemon -- so
    the spawn drops it, and every process the runtime starts inherits nothing to leak.
    The standby warm (adopted later with this same environment) is covered by the same
    builder; its adopt request carries this dict.
    """
    from local_operator.session.runtime import launch as launch_module

    recorded: list[dict[str, str]] = []

    class _Popen:
        returncode = None

        def poll(self):
            return None

        def kill(self):
            return None

    def fake_popen(argv, **kwargs: Any):
        recorded.append(dict(kwargs.get("env") or {}))
        return _Popen()

    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)
    monkeypatch.setattr("local_operator.session.runtime.standby.adoption_possible", lambda: False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "sentinel-desktop-bearer")
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", "null")
    spawned = launch_module._spawn_runtime("sess-bearer", str(tmp_path), defer_materialise=True)
    capture = getattr(spawned, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)

    assert recorded, "the real spawn path ran"
    assert "LOCAL_OPERATOR_DESKTOP_TOKEN" not in recorded[0]
    assert "sentinel-desktop-bearer" not in recorded[0].values()


@pytest.mark.asyncio
async def test_the_dense_window_does_not_rescan_every_record_each_pass(
    tmp_path: Path, monkeypatch
) -> None:
    """An owner marker with no record yet must not cost a full scan per pass.

    The holder below is live and never publishes: exactly the pre-publish window.
    Each full scan reads and probes every other session's record, so the grid may
    take one on entry and then at most one a second.
    """
    from local_operator.mobile import attach_client

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    session_dir = tmp_path / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    holder = acquire_session_lease(session_dir)
    (session_dir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")

    scans: list[float] = []
    lookups: list[bool] = []
    real_scan = attach_client._DEFAULT_REGISTRY_SCAN
    real_find = attach_client.find_runtime_record

    def counting_scan(config_dir):
        scans.append(time.monotonic())
        return real_scan(config_dir)

    def counting_find(config_dir, session_id, **probe):
        lookups.append(probe.get("full_scan", True))
        return real_find(config_dir, session_id, **probe)

    # BOTH names, so the direct read stays in play (it runs only for the real scan).
    monkeypatch.setattr(attach_client, "scan", counting_scan)
    monkeypatch.setattr(attach_client, "_DEFAULT_REGISTRY_SCAN", counting_scan)
    monkeypatch.setattr(attach_client, "find_runtime_record", counting_find)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await engage_runtime(
                SESSION_ID, str(tmp_path), WarmErrand(), config_dir=tmp_path, deadline_s=1.5
            )
    finally:
        holder.release()
    elapsed = time.monotonic() - started

    assert scans, "the owner marker was not seen, so this proves nothing"
    # The entry pass, then one per second of whatever this host made the wait take.
    assert len(scans) <= 2 + int(elapsed), f"{len(scans)} scans in {elapsed:.2f}s"
    assert lookups.count(False) > len(scans), "the dense passes still take the full scan"
