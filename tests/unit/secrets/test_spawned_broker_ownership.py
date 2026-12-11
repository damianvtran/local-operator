"""A process may stop only the broker IT started, and only while it is alone.

WHY THIS FILE EXISTS. The broker is detached on purpose -- it must outlive the
session that lazily started it -- so nothing ever stopped one. That is right
for an operator's store and wrong for an evaluation episode's SCRATCH store:
every episode that resolved a secret left one ``secrets.brokerd`` behind
(measured on v0.107.2: one orphan per OSWorld episode, each holding its socket
until the 30-minute idle timer). ``client.stop_spawned_broker`` is the narrow
primitive the episode host uses to take that lifetime back, and these tests
pin the half that matters more than the stop itself: every way it must REFUSE.

The broker here is a FAKE (a pid, a liveness flag and a status dict behind the
client's own seams), so both branches are provable without a daemon: the stop
is observed as the exact ``os.kill(pid, SIGTERM)`` the client issued.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from local_operator.secrets import client
from tests.unit.secrets.conftest import owned_broker_children

FAKE_BROKER_PID = 424242

# The autouse ``refuse_real_secret_broker_spawn`` guard replaces
# ``ensure_broker`` wholesale, and ``ensure_broker`` recording its spawn is the
# subject here. Ownership tests use fakes; startup race tests use isolated
# subprocess groups and reap the exact children they started.
pytestmark = pytest.mark.allow_secret_broker


class FakeBroker:
    """The broker as the client's seams see it: spawnable, pingable, killable."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, running: bool = False) -> None:
        self.running = running
        self.pid = FAKE_BROKER_PID
        self.sessions: list[int] = []
        self.spawns = 0
        self.kills: list[tuple[int, int]] = []
        #: Whether SIGTERM actually ends it (False models a wedged daemon).
        self.dies_on_term = True
        monkeypatch.setattr(client, "_spawn_broker", self._spawn)
        monkeypatch.setattr(client, "is_running", lambda base=None: self.running)
        monkeypatch.setattr(client, "broker_status", self._status)
        monkeypatch.setattr(client.os, "kill", self._kill)
        # The registry is process-global by design; a test must start empty.
        monkeypatch.setattr(client, "_SPAWNED_BROKERS", {})

    def _spawn(self, base: Path | None) -> Mock:
        del base
        self.spawns += 1
        self.running = True
        return Mock(pid=self.pid, poll=Mock(return_value=None))

    def _status(self, base: Path | None = None) -> dict[str, Any] | None:
        del base
        if not self.running:
            return None
        return {"ok": True, "pid": self.pid, "locked": False, "sessions": list(self.sessions)}

    def _kill(self, pid: int, signum: int) -> None:
        self.kills.append((pid, signum))
        if self.dies_on_term:
            self.running = False


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    return config


def test_a_broker_this_process_started_is_stopped_by_its_exact_pid(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(monkeypatch)
    assert client.ensure_broker(base) is True
    assert broker.spawns == 1
    [spawned] = client.spawned_brokers().values()
    assert spawned.pid == FAKE_BROKER_PID

    assert client.stop_spawned_broker(base) == "stopped"
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]
    # Forgotten once settled: a second call can never signal a recycled pid.
    assert client.spawned_brokers() == {}
    assert client.stop_spawned_broker(base) == "not-spawned-here"
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]


def test_a_broker_merely_attached_to_is_never_touched(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The operator's own broker: already listening, so nothing was spawned."""

    broker = FakeBroker(monkeypatch, running=True)
    assert client.ensure_broker(base) is True
    assert broker.spawns == 0
    assert client.spawned_brokers() == {}

    assert client.stop_spawned_broker(base) == "not-spawned-here"
    assert broker.kills == []
    assert broker.running is True


def test_a_replacement_broker_on_the_same_socket_is_never_touched(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ours exited and someone else's now holds the socket: not ours to stop."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    broker.pid = FAKE_BROKER_PID + 1

    assert client.stop_spawned_broker(base) == "replaced"
    assert broker.kills == []
    assert client.spawned_brokers() == {}


def test_a_broker_other_sessions_registered_with_is_left_running(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started here, then adopted: a session that is not us depends on it."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    broker.sessions = [os.getpid(), 99991]

    assert client.stop_spawned_broker(base) == "in-use"
    assert broker.kills == []
    assert broker.running is True


def test_our_own_registered_session_does_not_keep_it_alive(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    broker.sessions = [os.getpid()]

    assert client.stop_spawned_broker(base) == "stopped"
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]


def test_a_broker_that_already_exited_is_reported_gone_without_a_signal(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    broker.running = False  # idle timer, crash, or the operator stopped it

    assert client.stop_spawned_broker(base) == "already-gone"
    assert broker.kills == []


def test_a_forked_child_does_not_inherit_the_spawn(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry is copied by ``fork``; ownership must not be."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    monkeypatch.setattr(client.os, "getpid", lambda: 31337)

    assert client.spawned_brokers() == {}
    assert client.stop_spawned_broker(base) == "not-spawned-here"
    assert broker.kills == []


def test_a_passphrase_tier_broker_is_never_stopped(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its memory is the only copy of the operator's unlock; nothing recreates it."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    monkeypatch.setattr("local_operator.secrets.keys.key_mode", lambda base=None: "passphrase")

    assert client.stop_spawned_broker(base) == "holds-unlock"
    assert broker.kills == []


def test_a_wedged_broker_is_reported_not_claimed_stopped(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(monkeypatch)
    broker.dies_on_term = False
    client.ensure_broker(base)

    assert client.stop_spawned_broker(base, timeout=0.2) == "timeout"
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]


def test_a_slow_first_spawn_that_wins_the_socket_is_still_owned(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #4236 QA Q1, on real daemons: ``ensure#1 -> False [83910]``,
    ``ensure#2 -> False [83911]``, socket then held by 83910, outcome
    ``replaced`` -- the FIRST spawn left listening with ppid 1.

    A daemon slower to listen than ``ensure_broker`` waits makes the next call
    spawn again, and the record kept only the latest pid. The first one then
    bound the socket, so the owner compared the live pid with a daemon that had
    already exited and disowned the one it leaked.
    """

    broker = FakeBroker(monkeypatch)
    spawned = iter((FAKE_BROKER_PID, FAKE_BROKER_PID + 1))

    def slow_spawn(base: Path | None) -> Mock:
        del base
        broker.spawns += 1
        return Mock(pid=next(spawned), poll=Mock(return_value=None))

    monkeypatch.setattr(client, "_spawn_broker", slow_spawn)
    assert client.ensure_broker(base, timeout=0.01) is False
    assert client.ensure_broker(base, timeout=0.01) is False
    assert broker.spawns == 2
    [entry] = client.spawned_brokers().values()
    assert entry.pids == (FAKE_BROKER_PID, FAKE_BROKER_PID + 1)
    assert entry.pid == FAKE_BROKER_PID + 1

    # The FIRST daemon binds; the second exits on the bind.
    broker.running = True
    broker.pid = FAKE_BROKER_PID

    stop = client.settle_spawned_broker(base)
    assert stop == ("stopped", FAKE_BROKER_PID)
    # Exactly the pid the socket's holder reported -- never the remembered latest.
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]
    assert client.spawned_brokers() == {}


def test_a_pid_this_process_never_spawned_is_still_a_replacement(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Widening the record to every spawn must not widen it to anyone's."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    client._record_spawn(base, FAKE_BROKER_PID + 1)
    broker.pid = FAKE_BROKER_PID + 2

    stop = client.settle_spawned_broker(base)
    # No pid is reported as "ours": the one answering is foreign.
    assert stop == ("replaced", None)
    assert broker.kills == []


@pytest.mark.parametrize("answer", ["missing", "not-a-list"])
def test_a_broker_that_cannot_say_who_registered_is_left_running(
    base: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """PR #4236 review m1. A version-skewed daemon answers ``status`` with a
    synthesised ``{"pid", "incompatible": True}`` and NO ``sessions``; reading
    that as an empty list SIGTERMed a broker without knowing who depended on
    it. Unknown is not nobody."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)
    status: dict[str, Any] = {"pid": FAKE_BROKER_PID, "incompatible": True}
    if answer == "not-a-list":
        status["sessions"] = None
    monkeypatch.setattr(client, "broker_status", lambda base=None: status)

    assert client.settle_spawned_broker(base) == ("in-use", FAKE_BROKER_PID)
    assert broker.kills == []
    assert broker.running is True
    # Still on record: a later, readable answer may let its owner stop it.
    assert len(client.spawned_brokers()) == 1


def test_a_narrowed_claim_leaves_an_outer_owners_spawn_alone(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scope that opened AFTER an earlier spawn for the same store owns only
    its own: the daemon holding the socket is this process's, not this
    caller's, so it is neither signalled nor dropped from the record."""

    broker = FakeBroker(monkeypatch)
    client.ensure_broker(base)  # the outer owner's, and the one listening
    client._record_spawn(base, FAKE_BROKER_PID + 1)  # the scope's own, lost the bind

    stop = client.settle_spawned_broker(base, owned_pids=(FAKE_BROKER_PID + 1,))
    assert stop == ("not-spawned-here", FAKE_BROKER_PID)
    assert broker.kills == []
    assert len(client.spawned_brokers()) == 1

    # The same daemon IS stopped for a caller that claims it.
    assert client.settle_spawned_broker(base, owned_pids=(FAKE_BROKER_PID,)) == (
        "stopped",
        FAKE_BROKER_PID,
    )


def test_the_episode_scope_stops_a_slow_first_spawn_through_the_real_client(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same Q1 race end to end: the episode host's scope over the REAL
    client (only the daemon is fake). Before the fix this read
    ``[(<last pid>, "replaced")]`` with no signal sent."""

    from local_operator.evaluation.runner import host_secrets

    broker = FakeBroker(monkeypatch)
    spawned = iter((FAKE_BROKER_PID, FAKE_BROKER_PID + 1))
    monkeypatch.setattr(
        client, "_spawn_broker", lambda base: Mock(pid=next(spawned), poll=Mock(return_value=None))
    )

    with host_secrets.owned_broker_scope() as scope:
        assert client.ensure_broker(base, timeout=0.01) is False
        assert client.ensure_broker(base, timeout=0.01) is False
        broker.running = True
        broker.pid = FAKE_BROKER_PID  # the first spawn bound the socket

    assert scope.outcomes == [(FAKE_BROKER_PID, "stopped")]
    assert broker.kills == [(FAKE_BROKER_PID, signal.SIGTERM)]


@pytest.mark.parametrize("competitor", [False, True])
def test_bind_refused_rechecks_socket_without_waiting(
    base: Path, monkeypatch: pytest.MonkeyPatch, competitor: bool
) -> None:
    broker = FakeBroker(monkeypatch)

    def failed_wait(*, timeout: float) -> int:
        broker.running = competitor  # another owner wins while waiting for child exit
        return client.BROKER_BIND_REFUSED_EXIT_CODE

    child = Mock(pid=broker.pid, wait=failed_wait)
    monkeypatch.setattr(client, "_spawn_broker", lambda base: child)
    started = time.monotonic()
    assert client.ensure_broker(base) is competitor
    assert time.monotonic() - started < 0.5


def test_missing_socket_does_not_abandon_a_live_starter(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(monkeypatch)
    child = Mock(pid=broker.pid, wait=Mock(side_effect=subprocess.TimeoutExpired("broker", 0.05)))
    monkeypatch.setattr(client, "_spawn_broker", lambda base: child)
    # The socket appears on the following poll interval, not on a tight
    # wall-clock schedule that could expire before this test gets the lock.
    monkeypatch.setattr(client, "is_running", Mock(side_effect=[False, False, False, True]))
    assert client.ensure_broker(base)
    child.wait.assert_called_once()


@pytest.mark.parametrize("error", [client.BrokerIncompatible, client.BrokerDenied])
def test_failed_child_does_not_swallow_a_protocol_or_policy_refusal(
    base: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    from local_operator.secrets import access

    child = Mock(pid=FAKE_BROKER_PID, wait=Mock(return_value=client.BROKER_BIND_REFUSED_EXIT_CODE))
    monkeypatch.setattr(client, "_spawn_broker", lambda base: child)
    monkeypatch.setattr(client, "_SPAWNED_BROKERS", {})
    monkeypatch.setattr(access, "key_mode", lambda base: "passphrase")
    local_decrypt = Mock()
    monkeypatch.setattr(access, "open_store", local_decrypt)
    # At the final ping the competitor either speaks an incompatible protocol,
    # or answers ping and then denies the actual retrieve. Neither is an outage.
    replies = [client.BrokerUnavailable("not listening")] * 3
    outcomes: list[Any] = [*replies]
    if error is client.BrokerDenied:
        outcomes.append({"ok": True})
    outcomes.append(error("refused"))
    monkeypatch.setattr(client, "_bounded_request", Mock(side_effect=outcomes))
    with pytest.raises(error, match="refused"):
        access.retrieve_secret("TEST_KEY", base)
    local_decrypt.assert_not_called()


@pytest.mark.skipif(
    not client.PEER_AUTHENTICATION_SUPPORTED, reason="requires broker peer authentication"
)
@pytest.mark.parametrize("overlap", [True, False], ids=["earlier-starter", "bind-denied"])
def test_ensure_broker_reaps_failed_child_and_waits_only_for_possible_starter(
    base: Path, monkeypatch: pytest.MonkeyPatch, overlap: bool
) -> None:
    monkeypatch.setattr(client, "_SPAWNED_BROKERS", {})

    with owned_broker_children() as children:

        def spawn(base: Path) -> subprocess.Popen[bytes]:
            del base
            earlier = overlap and not children
            if earlier:
                code = (
                    "import sys; sys.stdin.buffer.read(1); "
                    "from local_operator.secrets.brokerd import main; raise SystemExit(main([]))"
                )
            else:
                status = 1 if overlap else client.BROKER_BIND_REFUSED_EXIT_CODE
                code = f"raise SystemExit({status})"
            child = subprocess.Popen(
                [sys.executable, "-c", code],
                stdin=subprocess.PIPE if earlier else subprocess.DEVNULL,
                start_new_session=True,
            )
            children.append(child)
            if overlap and not earlier:
                gate = children[0].stdin
                assert gate is not None
                wait = child.wait

                def release_earlier_after_exit(timeout: float | None = None) -> int:
                    status = wait(timeout=timeout)
                    # The first starter cannot win before ensure_broker reaps
                    # the second. An elapsed sleep cannot order those events.
                    gate.close()
                    return status

                monkeypatch.setattr(child, "wait", release_earlier_after_exit)
            return child

        monkeypatch.setattr(client, "_spawn_broker", spawn)
        if overlap:
            assert not client.ensure_broker(base, timeout=0.08)
            assert children[0].poll() is None
        start = time.monotonic()
        assert client.ensure_broker(base, timeout=2.0) is overlap
        if not overlap:
            assert time.monotonic() - start < 0.5
        failed = children[-1]
        assert failed.returncode == (1 if overlap else client.BROKER_BIND_REFUSED_EXIT_CODE)
        with pytest.raises(ChildProcessError):
            os.waitpid(failed.pid, os.WNOHANG)
        if overlap:
            status = client.broker_status(base)
            assert status is not None and status["pid"] == children[0].pid

    assert not client.is_running(base)
    for child in children:
        with pytest.raises(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS Seatbelt")
def test_seatbelt_bind_refusal_does_not_stall_sdk_open(base: Path) -> None:
    # Run outside pytest's broker and session fixtures. The sandbox applies to
    # the real broker grandchildren too; no provider turn or real store is used.
    probe = """
import asyncio, os, subprocess, sys, time
from pathlib import Path
from local_operator import sdk
from local_operator.secrets import client, keys
from local_operator.session.spec import SessionRoots, SessionSpec

base = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
keys.ensure_secrets_dir(base)
keys.wrap_master_key(base, os.urandom(32), "test passphrase")
assert keys.key_mode(base) == "passphrase"
child = subprocess.run([sys.executable, "-m", "local_operator.secrets.brokerd"], timeout=5)
assert child.returncode == client.BROKER_BIND_REFUSED_EXIT_CODE, child.returncode
start = time.monotonic()
assert not client.ensure_broker(base)
print(f"bind exit={child.returncode}, ensure_broker={time.monotonic() - start:.3f}s")
async def run():
    home = Path.home()
    roots = SessionRoots(base, home / "agent", home, allow_volatile=True)
    start = time.monotonic()
    async with sdk.open_session(SessionSpec(hosting="test", model="mock"), roots=roots):
        elapsed = time.monotonic() - start
        print(f"open_session={elapsed:.3f}s")
        assert elapsed < 10
asyncio.run(run())
"""
    subprocess.run(
        [
            "/usr/bin/sandbox-exec",
            "-p",
            "(version 1)(allow default)(deny network-bind)(deny network-outbound)",
            sys.executable,
            "-c",
            probe,
        ],
        env={
            "HOME": str(base.parent),
            "LOCAL_OPERATOR_CONFIG_DIR": str(base),
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        check=True,
        timeout=30,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS Seatbelt")
@pytest.mark.parametrize("case", ["no-writable-temp", "deep-temp", "runtime-dir-denied"])
def test_long_path_refusal_under_seatbelt(base: Path, case: str) -> None:
    # Force relocation, then distinguish failure to select a writable temp root,
    # an overlong fallback, and a permission denial creating the private dir.
    unit = (base / ("x" * 110)).resolve()
    unit.mkdir()
    profile = (
        "(version 1)(allow default)(deny network*)(deny file-write*)"
        f'(allow file-write* (subpath "{unit}") (literal "/dev/null"))'
    )
    if case == "runtime-dir-denied":
        profile += '(deny file-write* (regex #"/lop-secrets-[^/]+"))'
    probe = """
import subprocess, sys, time
from local_operator.secrets import client
child = subprocess.run([sys.executable, '-m', 'local_operator.secrets.brokerd'], timeout=5)
assert child.returncode == client.BROKER_BIND_REFUSED_EXIT_CODE, child.returncode
start = time.monotonic()
assert not client.ensure_broker()
elapsed = time.monotonic() - start
print(f'long path exit={child.returncode}, ensure_broker={elapsed:.3f}s', flush=True)
assert elapsed < 0.5, elapsed
"""
    subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", profile, sys.executable, "-c", probe],
        cwd=base,
        env={
            "TMPDIR": str(base if case == "no-writable-temp" else unit),
            "HOME": str(unit),
            "LOCAL_OPERATOR_CONFIG_DIR": str(unit),
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        check=True,
        timeout=15,
    )


@pytest.mark.parametrize("denied", [True, False], ids=["socket-denied", "unrelated-io"])
def test_socket_creation_refusal_is_narrow(
    base: Path, monkeypatch: pytest.MonkeyPatch, denied: bool
) -> None:
    from local_operator.secrets import broker

    error = PermissionError() if denied else OSError("descriptor exhaustion")
    monkeypatch.setattr(broker, "PEER_AUTHENTICATION_SUPPORTED", True)
    monkeypatch.setattr(broker.socket, "socket", Mock(side_effect=error))
    if denied:
        assert broker.run_broker(base) == client.BROKER_BIND_REFUSED_EXIT_CODE
    else:
        with pytest.raises(OSError, match="descriptor exhaustion"):
            broker.run_broker(base)
