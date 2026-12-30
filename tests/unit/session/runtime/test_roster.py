"""The runtime roster: every live runtime on the machine, reachable or not.

This is the half of central reachability that does not depend on any one runtime
answering. Its contract is a bounded answer composed from four independent
sources, and each test here pins one of the ways that contract can be broken:

* a runtime with no discovery record must still be NAMED, with its port, so a
  client can dial it (34 of the reference host's 57 runtimes were in exactly that
  state from the operator's store's point of view);
* a dead pid must never be dialled, and must read ``gone`` rather than
  ``unreachable``;
* a runtime that is alive and not answering must not hold the response open — the
  budget turns it into ``unknown``, and ``unknown`` must never be reported as
  "nothing is there";
* an interface that is attached must be reported from EVIDENCE (a viewer lease, an
  established connection) rather than from the runtime's own opinion of itself;
* and the whole thing is a READER: it removes nothing from the store it reads.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator import procstate
from local_operator.session.runtime import reclaim, roster
from local_operator.session.runtime.reclaim import Fleet, RuntimeProcess, SocketEvidence
from local_operator.session.runtime.roster import (
    REACHABLE_GONE,
    REACHABLE_LIVE,
    REACHABLE_UNKNOWN,
    REACHABLE_UNREACHABLE,
    build_roster,
)
from local_operator.session.runtime.types import SessionRecord

MINE = os.getpid()
GONE_PID = 999_999  # above the platform's pid space, so signal-0 cannot find it


def proc(pid: int = MINE, *, age_s: float = 3600.0, cpu_s: float = 0.0) -> RuntimeProcess:
    return RuntimeProcess(
        pid=pid,
        parent_pid=1,
        age_s=age_s,
        cpu_s=cpu_s,
        command=f"/usr/bin/python3 -P -m {reclaim.RUNTIME_MODULE}",
    )


def record(pid: int, *, session_id: str = "s1", port: int | None = 5000, **extra):
    payload = {
        "pid": pid,
        "kind": "daemon",
        "session_id": session_id,
        "conversation_name": "synthetic",
        "cwd": "/tmp/synthetic",
        "model_label": "synthetic-model",
        "control_port": port or 0,
        "control_key": "k",
        "heartbeat_at": time.time(),
        "version": "0.56.11",
        "install_root": "/opt/local-operator",
    }
    payload.update(extra)
    return SessionRecord.from_json(payload)


def view(root: Path, **kwargs) -> Fleet:
    # ``available=True`` by default: a fleet read WITH the socket table that found
    # nothing attached. A caller that means "``lsof`` failed" passes
    # ``SocketEvidence()``, and the pass then refuses rather than acting
    # (``REFUSAL_SOCKETS_UNKNOWN``) — see the module docstring of ``reclaim``.
    kwargs.setdefault("sockets", SocketEvidence(available=True))
    return Fleet(
        root=root,
        records={item.pid: item for item in kwargs.pop("records", ())},
        boots={int(item["pid"]): item for item in kwargs.pop("boots", ())},
        viewers=list(kwargs.pop("viewers", ())),
        sockets=kwargs.pop("sockets"),
        own_pids=frozenset(),
    )


def build(root: Path, *, processes, fleet: Fleet, env="", connect=None, **kwargs):
    return build_roster(
        root,
        fleet=fleet,
        processes=processes,
        env_of=lambda pid: env,
        connect=connect if connect is not None else (lambda port, timeout: True),
        **kwargs,
    )


def test_a_recorded_runtime_reports_its_record_and_answers(tmp_path: Path) -> None:
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(tmp_path, records=[record(MINE)]),
    )
    assert len(rows) == 1
    row = rows[0]
    assert (row.pid, row.session_id, row.port, row.build_version) == (
        MINE,
        "s1",
        5000,
        "0.56.11",
    )
    assert row.state == "live"
    assert row.has_record is True
    assert row.reachability == REACHABLE_LIVE
    assert row.heartbeat_age_s is not None and row.heartbeat_age_s < 5.0
    assert row.install_root == "/opt/local-operator"
    # The verdict shown here is the SWEEP's own, computed by the same function: a
    # runtime with a record is never reclaimable.
    assert row.reclaimable is False
    assert row.reclaim_refusal == reclaim.REFUSAL_RECORD_PRESENT


def test_a_recordless_runtime_is_named_from_the_boot_record_and_the_socket_table(
    tmp_path: Path,
) -> None:
    # THE MEASURED GAP: this runtime was invisible to every reader in the product,
    # because each resolves a runtime through its record. A roster that cannot name
    # it is not a roster.
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(
            tmp_path,
            boots=[{"pid": MINE, "session_id": "orphan", "build_version": "0.56.9"}],
            sockets=SocketEvidence(ports={MINE: 6001}, available=True),
        ),
    )
    row = rows[0]
    assert (row.session_id, row.port, row.build_version, row.has_record) == (
        "orphan",
        6001,
        "0.56.9",
        False,
    )
    assert row.reachability == REACHABLE_LIVE
    # No discovery record means no heartbeat anywhere readable: reported as None,
    # never as "fresh".
    assert row.heartbeat_age_s is None
    assert row.config_root == str(tmp_path)
    assert row.reclaimable is True


def test_a_runtime_with_no_record_at_all_is_named_from_its_own_environment(
    tmp_path: Path,
) -> None:
    # The last resort, and the only way to name a runtime whose config root has been
    # deleted: its own environment.
    env = (
        f"/usr/bin/python3 -P -m {reclaim.RUNTIME_MODULE} "
        f"LOCAL_OPERATOR_CONFIG_DIR={tmp_path} LOP_MOBILE_CHILD_RESUME=fromenv"
    )
    rows = build(tmp_path, processes=[proc()], fleet=view(tmp_path), env=env)
    row = rows[0]
    assert (row.session_id, row.config_root, row.has_boot_record) == (
        "fromenv",
        str(tmp_path),
        False,
    )
    # No port from any source: the row is honest about it, and the reachability is
    # UNKNOWN rather than a dial that cannot work.
    assert row.port is None
    assert row.reachability == REACHABLE_UNKNOWN


def test_a_dead_pid_is_gone_and_is_never_dialled(tmp_path: Path) -> None:
    # A record whose process is gone is exactly the evidence a reader is asking for,
    # so the row stays — and no probe is spent on a pid that is not there. The
    # connect is the one operation that can block, which is why it must not be
    # reached for a corpse.
    dialled: list[int] = []

    def connect(port: int, timeout: float) -> bool:
        dialled.append(port)
        return True

    rows = build(
        tmp_path,
        processes=[],
        fleet=view(tmp_path, records=[record(GONE_PID, session_id="dead")]),
        connect=connect,
    )
    assert len(rows) == 1
    assert rows[0].reachability == REACHABLE_GONE
    assert rows[0].state == "stale"
    assert rows[0].age_s is None
    # And the reason is NAMED: there is no process to judge, which is why the
    # sweep's ladder never runs for this row.
    assert rows[0].reclaim_refusal == reclaim.REFUSAL_GONE
    assert dialled == []


def test_a_wedged_runtime_that_does_not_answer_reads_unreachable(tmp_path: Path) -> None:
    # Alive, heartbeating long ago, and not accepting: the row must say
    # "unreachable" so a client knows to look elsewhere, not "gone" (which would
    # deny it exists) and not "live" (which would be a dial that hangs).
    stale = record(MINE)
    stale.heartbeat_at = time.time() - 10_000.0
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(tmp_path, records=[stale]),
        connect=lambda port, timeout: False,
    )
    row = rows[0]
    assert row.state == "wedged"
    assert row.reachability == REACHABLE_UNREACHABLE


def test_a_wedged_runtime_does_not_spend_the_whole_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # THE FAILURE THE BOUND EXISTS FOR: one runtime that is alive and not answering.
    # A probe that never returns must land as UNKNOWN for the rows it covered, and
    # the composition must still return.
    slow_rows = [proc(pid=MINE + 1), proc(pid=MINE + 2)]
    monkeypatch.setattr(reclaim.registry, "pid_alive", lambda pid, **kwargs: True)
    stale = [record(pid) for pid in (MINE + 1, MINE + 2)]
    started = time.monotonic()

    def connect(port: int, timeout: float) -> bool:
        time.sleep(0.05)
        return True

    rows = build(
        tmp_path,
        processes=slow_rows,
        fleet=view(tmp_path, records=stale),
        budget_s=0.001,
        connect=connect,
    )
    assert time.monotonic() - started < 1.0
    assert {row.reachability for row in rows} == {REACHABLE_UNKNOWN}


def test_probe_false_reports_the_inventory_without_dialling(tmp_path: Path) -> None:
    dialled: list[int] = []
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(tmp_path, records=[record(MINE)]),
        probe=False,
        connect=lambda port, timeout: dialled.append(port) or True,
    )
    assert rows[0].port == 5000
    assert rows[0].reachability == REACHABLE_UNKNOWN
    assert dialled == []


def test_attached_is_evidence_not_a_self_report(tmp_path: Path) -> None:
    # A viewer lease names the session; an established connection to the control
    # port is a client that is not a viewer. Either is "an interface is on it".
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(
            tmp_path,
            records=[record(MINE)],
            viewers=[SimpleNamespace(pid=1234, current_session="s1")],
            sockets=SocketEvidence(ports={MINE: 5000}, attached=frozenset(), available=True),
        ),
    )
    assert rows[0].attached is True
    assert rows[0].observers == 1

    other = build(
        tmp_path,
        processes=[proc()],
        fleet=view(
            tmp_path,
            records=[record(MINE)],
            sockets=SocketEvidence(ports={MINE: 5000}, attached=frozenset({5000}), available=True),
        ),
    )
    assert other[0].attached is True
    assert other[0].observers == 0


def test_a_viewer_on_another_session_does_not_attach_this_row(tmp_path: Path) -> None:
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(
            tmp_path,
            records=[record(MINE, session_id="s1")],
            viewers=[SimpleNamespace(pid=1234, current_session="someone-else")],
        ),
    )
    assert rows[0].attached is False
    assert rows[0].observers == 0


def test_the_roster_is_a_reader_and_removes_nothing(tmp_path: Path) -> None:
    # The composition runs against a store it does not own, so the one mutation it
    # could make — reaping a dead pid's record — must not happen. The record is the
    # evidence a later "why did this die" question is answered from.
    mobile = tmp_path / "run" / "mobile"
    mobile.mkdir(parents=True)
    path = mobile / f"{GONE_PID}.json"
    path.write_text(json.dumps(record(GONE_PID).to_json()))
    fleet = reclaim.read_fleet(tmp_path, sockets=SocketEvidence(available=False))
    rows = build_roster(tmp_path, fleet=fleet, processes=[], env_of=lambda pid: "", probe=False)
    assert [row.pid for row in rows] == [GONE_PID]
    assert path.exists()


def test_rows_are_ordered_by_pid_so_a_poller_can_diff_them(tmp_path: Path) -> None:
    rows = build_roster(
        tmp_path,
        fleet=view(tmp_path, records=[record(GONE_PID), record(MINE)]),
        processes=[proc()],
        env_of=lambda pid: "",
        probe=False,
    )
    assert [row.pid for row in rows] == sorted([GONE_PID, MINE])


def test_a_probe_that_raises_is_a_verdict_not_an_error(tmp_path: Path) -> None:
    # The roster is a diagnostic surface: an exception from one connect must not
    # take the response with it. It reads as "did not answer" for that row.
    def connect(port: int, timeout: float) -> bool:
        raise OSError("no route")

    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(tmp_path, records=[record(MINE)]),
        connect=connect,
    )
    assert rows[0].reachability == REACHABLE_UNKNOWN


def test_the_row_json_carries_every_required_field(tmp_path: Path) -> None:
    # Deliberately NOT parametrized over the live pid: a node id containing
    # ``os.getpid()`` differs between xdist workers, and xdist refuses a run whose
    # workers collected different tests.
    rows = build(tmp_path, processes=[proc()], fleet=view(tmp_path, records=[record(MINE)]))
    payload = rows[0].to_json()
    assert {
        "session_id",
        "pid",
        "port",
        "build_version",
        "attached",
        "observers",
        "heartbeat_age_s",
        "reachability",
    } <= set(payload)
    assert json.dumps(payload)  # JSON-safe: no dataclass or Path leaks onto the wire


# ---------------------------------------------------------------------------
# One liveness answer per row (review round 1, R1-3 / QA Q4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("publication_only", [False, True])
def test_reused_pid_is_never_dialled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publication_only: bool
) -> None:
    identity = dict(
        pid=MINE,
        birth_scheme=procstate.BIRTH_SCHEME_PROC_STARTTIME,
        birth_token="100",
    )
    extra = {}
    if publication_only:
        extra["_publisher_birth"] = identity
    else:
        session = tmp_path / "sessions" / "s1"
        session.mkdir(parents=True)
        (session / ".execution-lease").write_text(json.dumps(dict(identity, generation="test")))
    monkeypatch.setattr(procstate, "birth_scheme", lambda: procstate.BIRTH_SCHEME_PROC_STARTTIME)
    monkeypatch.setattr(
        roster,
        "process_samples",
        lambda pids: {MINE: procstate.ProcessSample(zombie=False, birth="200")},
    )
    dialled: list[int] = []
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(tmp_path, records=[record(MINE, heartbeat_at=time.time() - 1800, **extra)]),
        connect=lambda port, timeout: dialled.append(port) or True,
    )
    assert rows[0].state == "stale"
    assert rows[0].reachability == REACHABLE_GONE
    assert not dialled


@pytest.mark.parametrize(
    "hint,stores,expected_root,state",
    [
        ("", ["a"], "a", "stale"),
        ("different", ["a"], "a", "stale"),
        ("", ["b"], "b", "wedged"),
        ("a", ["a", "b"], "a", "stale"),
        ("b", ["a", "b"], "b", "wedged"),
        ("", ["a", "b"], "", None),
    ],
)
def test_roster_uses_the_selected_records_own_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hint: str,
    stores: list[str],
    expected_root: str,
    state: str | None,
) -> None:
    """Two stores can publish the same PID. Neither CWD nor scan order is identity."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(procstate, "birth_scheme", lambda: procstate.BIRTH_SCHEME_PROC_STARTTIME)
    monkeypatch.setattr(
        roster,
        "process_samples",
        lambda pids: {MINE: procstate.ProcessSample(zombie=False, birth="200")},
    )
    for name in ["", *stores]:
        session = tmp_path / name / "sessions" / "s1"
        session.mkdir(parents=True)
        (session / ".execution-lease").write_text(
            json.dumps(
                dict(
                    pid=MINE,
                    generation="g",
                    birth_scheme=procstate.BIRTH_SCHEME_PROC_STARTTIME,
                    birth_token="200" if name == "b" else "100",
                )
            )
        )
        if name:
            mobile = tmp_path / name / "run" / "mobile"
            mobile.mkdir(parents=True)
            current = record(MINE, heartbeat_at=time.time() - 1800, version=name)
            (mobile / f"{MINE}.json").write_text(json.dumps(current.to_json()))
    owners = {MINE: hint, **{GONE_PID + i: name for i, name in enumerate(stores)}}
    dialled = []
    local = tmp_path / "local"
    rows = build_roster(
        local,
        processes=[proc(pid) for pid in owners],
        fleet=view(local, sockets=SocketEvidence(available=True, ports={MINE: 5000})),
        env_of=lambda pid: (
            f"LOCAL_OPERATOR_CONFIG_DIR={tmp_path / owners[pid]}" if owners[pid] else ""
        ),
        connect=lambda port, timeout: dialled.append(port) or True,
    )
    row = next(r for r in rows if r.pid == MINE)
    assert row.record_root == (str(tmp_path / expected_root) if expected_root else "")
    assert row.state == state
    assert row.build_version == expected_root
    assert dialled == ([5000] if state == "wedged" else [])


def test_a_zombie_is_never_dialled_and_never_reported_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured row: ``reachability=live`` beside ``state=stale``, on a zombie.

    The registry's derived zombie policy spends its probe only where the heartbeat
    has already gone quiet, so a corpse whose beat is still inside the timeout read
    ``live`` in BOTH fields — while a bare signal-0 in this module called the same
    pid alive and dialled its port, which by then belonged to whoever had taken the
    pid. The answer here is one liveness answer per row: ``classify`` with the
    BATCHED zombie answer handed to it, and ``reachability`` derived from the same
    verdict rather than from a second rule.
    """
    dialled: list[int] = []

    def connect(port: int, timeout: float) -> bool:
        dialled.append(port)
        return True

    # A FRESH heartbeat, deliberately: this is the harder of the two zombie rows,
    # and the one the derived policy was leaving as ``live``.
    monkeypatch.setattr(
        roster,
        "process_samples",
        lambda pids: {MINE: procstate.ProcessSample(zombie=True, birth=None)},
    )
    rows = build(
        tmp_path,
        processes=[proc()],
        fleet=view(
            tmp_path,
            records=[record(MINE)],
            sockets=SocketEvidence(ports={MINE: 5000}, available=True),
        ),
        connect=connect,
    )
    row = rows[0]
    assert row.state == "stale"
    assert row.reachability == REACHABLE_GONE
    assert dialled == []


def test_a_running_runtime_the_census_cannot_match_is_not_reported_gone(
    tmp_path: Path,
) -> None:
    """The other half of R1-3: ``reclaim_refusal=gone`` about a process that IS there.

    The census matches only ``-m <the spawn contract>``, so a live, listening runtime
    whose argv the census does not recognise — or EVERY row, when the census ``ps``
    times out at ``CENSUS_TIMEOUT_S`` — has no ladder verdict at all. That is not
    "the pid is not running", and the roster now says which of the two it is.
    """
    rows = build(
        tmp_path,
        processes=[],
        fleet=view(
            tmp_path,
            records=[record(MINE)],
            sockets=SocketEvidence(ports={MINE: 5000}, available=True),
        ),
    )
    row = rows[0]
    assert row.reachability == REACHABLE_LIVE  # it answered the dial
    assert row.reclaimable is False
    assert row.reclaim_refusal == reclaim.REFUSAL_NO_CENSUS
    assert row.state == "live"


def test_a_dead_pid_with_no_census_row_still_reads_gone(tmp_path: Path) -> None:
    # The two tokens must stay distinguishable in BOTH directions: a pid that is not
    # there is ``gone``, and the new token is not a synonym for it.
    rows = build(
        tmp_path,
        processes=[],
        fleet=view(tmp_path, records=[record(GONE_PID)], sockets=SocketEvidence(available=True)),
        connect=lambda port, timeout: pytest.fail("dialled a corpse"),
    )
    assert rows[0].reachability == REACHABLE_GONE
    assert rows[0].reclaim_refusal == reclaim.REFUSAL_GONE


class _ProbeBudget:
    """Synthetic startup/submission/wait costs; never create threads or dial a port."""

    def __init__(
        self, startup_ms: int = 0, submit_ms: int = 0, answers: tuple[bool | None, ...] = ()
    ):
        self.ms = 0
        self.startup_ms = startup_ms
        self.submit_ms = submit_ms
        self.answers = answers
        self.submitted: list[float] = []
        self.waits: list[float] = []
        self.shutdowns: list[tuple[bool, bool]] = []

    def now(self):
        return self.ms / 1000

    def executor(self, *, max_workers):
        assert 0 < max_workers <= 8
        self.ms += self.startup_ms
        return self

    def submit(self, connect, port, timeout):
        index = len(self.submitted)
        self.submitted.append(self.now())
        self.ms += self.submit_ms
        answer = self.answers[index] if index < len(self.answers) else None

        def result(*, timeout):
            self.waits.append(timeout)
            if answer is None:
                self.ms += round(timeout * 1000)
                raise TimeoutError("synthetic deadline")
            self.ms += 10
            return answer

        return SimpleNamespace(result=result)

    def shutdown(self, *, wait, cancel_futures):
        self.shutdowns.append((wait, cancel_futures))
        assert not wait and cancel_futures, "caller must not join its probe queue"

    def run(self, monkeypatch, *, budget_s=0.1, count=64):
        monkeypatch.setattr(roster, "ThreadPoolExecutor", self.executor)
        return roster._probe_ports(
            {pid: 9000 + pid for pid in range(count)},
            budget_s=budget_s,
            workers=8,
            connect=lambda *_args: pytest.fail("fake executor must not dial"),
            now=self.now,
        )


def test_the_probe_budget_is_a_deadline_and_not_a_hope(monkeypatch):
    """Startup AND submission consume the same budget, not merely future waits.

    Main CI observed 0.696/0.754 s against an arbitrary <0.6 s assertion. An
    injected clock discriminates the actual old bug without scheduling bets:
    eager admission queued64 probes,61 at/after this total0.1 s deadline.
    """
    clock = _ProbeBudget(startup_ms=40, submit_ms=20)
    answered = clock.run(monkeypatch)
    assert clock.submitted == [0.04, 0.06, 0.08]
    assert clock.now() == 0.1
    assert clock.waits == []
    assert clock.shutdowns == [(False, True)]
    assert answered == {}, "unmeasured/unscheduled rows must stay unknown"


@pytest.mark.parametrize("budget_s,startup_ms", [(0.0, 0), (0.1, 200)])
def test_an_exhausted_probe_budget_admits_no_jobs(monkeypatch, budget_s, startup_ms):
    clock = _ProbeBudget(startup_ms=startup_ms)
    assert clock.run(monkeypatch, budget_s=budget_s) == {}
    assert clock.submitted == clock.waits == []
    assert clock.shutdowns == [(False, True)]


def test_probe_results_use_only_remaining_budget_and_keep_partial_verdicts(monkeypatch):
    clock = _ProbeBudget(startup_ms=20, answers=(True, False, None, None))
    assert clock.run(monkeypatch, count=4) == {0: True, 1: False}
    assert clock.waits == pytest.approx([0.08, 0.07, 0.06])
    assert clock.now() == 0.1
    assert clock.shutdowns == [(False, True)]


@pytest.mark.parametrize("worker_start_ms", [99, 100, 200])
@pytest.mark.parametrize("phase", ["submit", "result"])
def test_a_submitted_probe_must_start_before_its_deadline(monkeypatch, worker_start_ms, phase):
    class DelayedWorker(_ProbeBudget):
        def submit(self, connect, port, timeout):
            self.submitted.append(self.now())

            def dispatch():
                self.ms = worker_start_ms
                return connect(port, timeout)

            # Dispatch after admission, either before the caller can cancel or
            # after it has entered a wait and can collect the no-verdict result.
            answer = dispatch() if phase == "submit" else None

            def result(*, timeout):
                return dispatch() if phase == "result" else answer

            return SimpleNamespace(result=result)

    clock = DelayedWorker()
    dialled: list[tuple[int, float]] = []

    def connect(port, timeout):
        dialled.append((port, timeout))
        return False

    monkeypatch.setattr(roster, "ThreadPoolExecutor", clock.executor)
    answers = roster._probe_ports({1: 9001}, budget_s=0.1, connect=connect, now=clock.now)

    assert clock.submitted == [0.0]
    assert clock.shutdowns == [(False, True)]
    if worker_start_ms < 100:
        assert dialled == [(9001, roster.PROBE_TIMEOUT_S)]
        assert answers == {1: False}, "a failed dial is a verdict"
    else:
        assert dialled == [], "a worker dispatched at/after the deadline must not dial"
        assert answers == {}, "a skipped dial is not a failed dial"
