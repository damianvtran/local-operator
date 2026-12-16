"""The broker daemon, end to end, with real processes where it matters.

Design reference: ``docs/design/secret-store.md`` §2.1, §6, §13.

The security-relevant cases here deliberately spawn REAL subprocesses rather
than faking a peer identity. A mocked pid proves nothing about a boundary whose
entire mechanism is what the kernel reports about the process on the other end
of a socket — the two cases from spike 9 (an agent's genuine ``bash``
grandchild ALLOWED, a reparented script DENIED) are only meaningful
when the processes are real.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.secrets import broker as broker_module
from local_operator.secrets import client
from local_operator.secrets.broker import BrokerError, SecretBroker
from local_operator.secrets.errors import BrokerUnavailable
from local_operator.secrets.keys import (
    key_path,
    registration_ticket,
    write_private_file,
)
from local_operator.secrets.protocol import (
    PROTOCOL_VERSION,
    ProtocolError,
    encode_bytes,
    recv_frame,
    send_frame,
    socket_path,
)
from local_operator.secrets.store import SecretStore
from tests.unit.secrets.conftest import owned_broker_children

_SUPPORTED = sys.platform == "darwin" or sys.platform.startswith("linux")
pytestmark = [
    pytest.mark.skipif(not _SUPPORTED, reason="the broker is implemented for macOS and Linux"),
    pytest.mark.allow_secret_broker,
]

SECRET_VALUE = b"s3cr3t-token-value"


@pytest.fixture
def broker_store(config_root: Path, master_key: bytes) -> SecretStore:
    """An initialised keyfile-tier store, with its key ON DISK as the tier means.

    **The key file is written deliberately, and leaving it out was a fixture
    defect (review R4-1).** These fixtures handed the broker its key through
    `key_provider` and never created `master.key`, which models a store that
    production cannot produce: `load_master_key` writes that file on first use,
    and its presence as the key of record is the entire definition of the
    keyfile tier — the reason §8 accepts ticket-only registration there is that
    a caller who can read the ticket can read the key beside it.

    While the tier was decided by the mere ABSENCE of a plaintext key, a store
    with neither file still answered `keyfile` and the gap was invisible. Now
    that the gate validates the key of record against the store's fingerprint,
    a fixture with no key on disk is correctly treated as hardened and denies —
    so the fixture has to model the tier it claims. The `hardened_broker`
    fixture below already carried the mirror-image warning for the same reason.
    """
    store = SecretStore(master_key, base=config_root)
    store.initialize()
    store.set("DEMO_TOKEN", SECRET_VALUE, description="broker test")
    write_private_file(key_path(config_root), master_key)
    return store


@pytest.fixture
def broker(config_root: Path, master_key: bytes, broker_store: SecretStore):
    """A running broker with the key already in memory."""
    instance = SecretBroker(config_root, key_provider=lambda: master_key, idle_shutdown_s=0)
    instance.start()
    try:
        yield instance
    finally:
        instance.stop(timeout=5)


@pytest.fixture
def session(broker: SecretBroker, config_root: Path):
    """A registered session that answers §6 notifications, as a real one does."""
    channel = client.register_session(config_root, session_id="test-session")
    assert channel is not None, "the session could not register with the broker"
    received: list[tuple[str, bytes]] = []
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            notice = client.read_notification(channel)
            if notice is None:
                return
            received.append(notice)
            client.acknowledge(channel)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield received
    finally:
        stop.set()
        channel.close()
        thread.join(timeout=2)


def test_registration_reply_precedes_concurrent_notification(
    broker: SecretBroker, config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing a session must not let a notice become its registration reply.

    Pause registration at its audit, after publication but before its reply.
    A synthetic notifier then either writes its frame (the old ordering) or
    waits behind registration's write lock. Events select that interleaving,
    rather than relying on a scheduler race or a tighter production timeout.
    """
    attempted = threading.Event()
    notice_written = threading.Event()
    notified: list[bool] = []
    workers: list[threading.Thread] = []
    real_audit = broker._audit
    real_send = broker_module.send_frame

    def observed_send(connection: socket.socket, frame: dict[str, Any]) -> None:
        real_send(connection, frame)
        if frame.get("event") == "retrieved":
            notice_written.set()

    def paused_audit(identity, operation: str, outcome: str) -> None:
        real_audit(identity, operation, outcome)
        if operation != "register" or outcome != "allow":
            return
        with broker._lock:
            registered = broker._sessions[identity.pid]
        registration_holds_writer = registered.write_lock.locked()

        def notify() -> None:
            attempted.set()
            notified.append(
                broker._notify_session(
                    registered, name="SYNTHETIC_NOTICE", value=b"synthetic-notice-canary"
                )
            )

        worker = threading.Thread(target=notify, daemon=True)
        workers.append(worker)
        worker.start()
        assert attempted.wait(5), "the synthetic notifier did not start"
        if not registration_holds_writer:
            assert notice_written.wait(5), "an unblocked notifier did not write its frame"

    monkeypatch.setattr(broker_module, "send_frame", observed_send)
    monkeypatch.setattr(broker, "_audit", paused_audit)
    channel = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    channel.settimeout(5)
    try:
        channel.connect(str(socket_path(config_root)))
        send_frame(
            channel,
            {
                "version": PROTOCOL_VERSION,
                "op": "register",
                "ticket": encode_bytes(registration_ticket(config_root)),
                "session_id": "synthetic-registration-order",
            },
        )
        first = recv_frame(channel)
        assert first is not None and first.get("ok") is True, (
            "registration's first frame must be OK, not a concurrent notification; "
            f"got frame kind {first.get('event') if first else None!r}"
        )
        assert first["registered"] == os.getpid()
        assert first["pid"] == os.getpid()
        assert client.read_notification(channel) == (
            "SYNTHETIC_NOTICE",
            b"synthetic-notice-canary",
        )
        client.acknowledge(channel)
    finally:
        channel.close()
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive(), "the synthetic notifier did not finish"
    assert notified == [True], "the ordered notification still requires a real ACK"


def _retrieve_script(config_root: Path) -> str:
    """A client that retrieves DEMO_TOKEN and prints the outcome."""
    return textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})
        from pathlib import Path
        from local_operator.secrets import client
        try:
            value = client.retrieve("DEMO_TOKEN", Path({str(config_root)!r}))
            print(f"OK {{value.decode()}}")
        except Exception as exc:
            print(f"DENIED {{type(exc).__name__}}: {{exc}}")
        """)


def _reveal_script(config_root: Path) -> str:
    """A CLI ``get --reveal`` driven through a pty the CALLER allocates.

    Both halves of review round 1's pair are in this one script, which is why it
    exists rather than a plainer call to ``client.retrieve``:

    * the pty is allocated by the caller, so ``isatty()`` passes and nobody is
      asked anything — R-1, the residual the guide now names instead of denying;
    * it runs as a DESCENDANT of the registered session, which is the case where
      the §6 announcement has somewhere to go — so if the reveal goes through
      ``access.retrieve_secret`` (R-2's fix), the session is notified and the
      value it prints is registered for redaction.
    """
    repo = str(Path(__file__).resolve().parents[3])
    return textwrap.dedent(f"""
        import os, pty, subprocess, sys
        master, slave = pty.openpty()
        process = subprocess.Popen(
            [sys.executable, "-m", "local_operator.cli", "secret", "get", "DEMO_TOKEN", "--reveal"],
            stdin=slave,
            stdout=slave,
            stderr=subprocess.PIPE,
            cwd={repo!r},
            env={{**os.environ, "PYTHONPATH": {repo!r}}},
        )
        os.close(slave)
        os.write(master, b"y\\n")
        captured = b""
        while True:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            captured += chunk
        stderr = process.stderr.read()
        process.wait(timeout=60)
        print(f"RC {{process.returncode}}")
        print(f"OUT {{captured.decode(errors='replace')!r}}")
        print(f"ERR {{stderr.decode(errors='replace')!r}}")
        """)


# --- socket surface ---------------------------------------------------------


def test_socket_is_private(broker: SecretBroker) -> None:
    """0600 in a 0700 directory. macOS enforces both at connect() (spike 7)."""
    path = broker.path
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"


@pytest.mark.skipif(
    hasattr(os, "getuid") and os.getuid() == 0,
    reason=(
        "root bypasses file mode bits (CAP_DAC_OVERRIDE), so this asserts nothing when "
        "the suite runs as root — measured: uid 0 connects to a mode-000 socket, uid 1000 "
        "gets EACCES. CI's Linux container runs as root; the macOS leg does not."
    ),
)
def test_socket_mode_is_enforced_by_the_kernel(broker: SecretBroker) -> None:
    """The mode bits are a real barrier, not advisory metadata.

    Verified on macOS (spike 7: ``chmod 000`` gave even the owner ``EACCES``)
    and re-verified on Linux as a non-root user. This is what excludes OTHER
    uids outright; peer authentication handles the same-uid case that mode bits
    cannot express.
    """
    path = broker.path
    os.chmod(path, 0o000)
    try:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(2)
        with pytest.raises(OSError):
            probe.connect(str(path))
        probe.close()
    finally:
        os.chmod(path, 0o600)


def test_a_stale_socket_from_a_dead_broker_is_reaped(
    config_root: Path, master_key: bytes, broker_store: SecretStore
) -> None:
    """A killed broker leaves an inode; the next one must not be wedged by it."""
    path = socket_path(config_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()  # a corpse, with nothing listening
    instance = SecretBroker(config_root, key_provider=lambda: master_key, idle_shutdown_s=0)
    instance.start()
    try:
        assert client.is_running(config_root)
    finally:
        instance.stop(timeout=5)


# --- ancestry authentication (the spike 9 pair) -----------------------------


def test_agent_bash_grandchild_is_allowed(
    broker: SecretBroker, session: list[tuple[str, bytes]], config_root: Path, tmp_path: Path
) -> None:
    """(a) The real agent shape: session -> bash -> python. MUST be served."""
    script = tmp_path / "kin.py"
    script.write_text(_retrieve_script(config_root))
    result = subprocess.run(
        ["bash", "-c", f"{sys.executable} {script}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "OK" in result.stdout, f"{result.stdout}{result.stderr}"
    assert SECRET_VALUE.decode() in result.stdout


_REPARENTED_PROBE = textwrap.dedent("""
    import os, time
    launcher = os.getpid()
    if os.fork():
        os._exit(0)
    # The broker checks parentage, not the OS session ID. Stay in the test's
    # process group and wait for the launcher itself to go away; a supervisor
    # can adopt the child instead of PID 1.
    deadline = time.monotonic() + 20
    while (parent := os.getppid()) == launcher:
        if time.monotonic() >= deadline:
            raise RuntimeError("probe did not lose its launcher")
        time.sleep(0.01)
    print(f"parents {launcher} {parent} {os.getpgrp()}")
    """)


def _run_reparented_probe(tmp_path: Path, probe: str) -> str:
    script = tmp_path / "reparented_probe.py"
    script.write_text(_REPARENTED_PROBE + probe)
    # The probe inherits stdout. EOF means it has finished, not merely that
    # subprocess.run reaped its original launcher or a result file appeared.
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, "probe launcher failed"
    header, _, text = result.stdout.partition("\n")
    parts = header.split()
    if len(parts) != 4 or parts[0] != "parents" or not all(x.isdecimal() for x in parts[1:]):
        pytest.fail("probe did not report its reparenting", pytrace=False)
    launcher, observed, group = map(int, parts[1:])
    assert launcher > 0 and observed != launcher
    assert group == os.getpgrp(), "the probe must stay in the test process group"
    if "LEAKED" in text or SECRET_VALUE.decode() in text:
        pytest.fail("the reparented probe received credential material", pytrace=False)
    return text


def test_reparented_script_is_denied(
    broker: SecretBroker, session: list[tuple[str, bytes]], config_root: Path, tmp_path: Path
) -> None:
    """(b) Losing the registered ancestry must revoke access for a real peer."""
    text = _run_reparented_probe(
        tmp_path,
        textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})
        from pathlib import Path
        from local_operator.secrets import client
        try:
            value = client.retrieve("DEMO_TOKEN", Path({str(config_root)!r}))
            print(f"LEAKED {{value.decode()}}")
        except client.BrokerDenied:
            print("DENIED BrokerDenied")
        """),
    )
    assert text.strip() == "DENIED BrokerDenied"


def test_nothing_is_served_without_a_registered_session(
    broker: SecretBroker, config_root: Path, tmp_path: Path
) -> None:
    """No sessions registered means no descendants, so the broker serves nobody."""
    script = tmp_path / "orphan.py"
    script.write_text(_retrieve_script(config_root))
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60
    )
    assert "DENIED" in result.stdout, result.stdout
    assert SECRET_VALUE.decode() not in result.stdout


def test_a_dead_sessions_descendants_stop_being_authorized(
    broker: SecretBroker, config_root: Path
) -> None:
    """Registration is revoked when the session dies (design §2.1)."""
    channel = client.register_session(config_root, session_id="short-lived")
    assert channel is not None
    status = client.broker_status(config_root) or {}
    assert os.getpid() in (status.get("sessions") or [])

    channel.close()  # the session exits
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = client.broker_status(config_root) or {}
        if os.getpid() not in (status.get("sessions") or []):
            break
        time.sleep(0.1)
    assert os.getpid() not in (status.get("sessions") or []), "a dead session stayed registered"


def test_register_without_a_ticket_is_refused(broker: SecretBroker, config_root: Path) -> None:
    """`register` is AUTHENTICATED; an unticketed caller gets nothing (review R1).

    This test previously asserted ``ok`` on this exact frame, documenting the
    hole as intended behaviour — which is why 141 green tests missed a complete
    authentication bypass. ``register`` used to be dispatched before the
    authorization gate, and because the ancestry walk yields the peer as the
    first element of its own chain, any process that registered itself became
    its own authorizing ancestor and could then ask for the master key.

    Both halves are asserted here: the registration is refused, and no session
    appears in the broker's table as a result of trying.
    """
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    connection.connect(str(broker.path))
    try:
        send_frame(
            connection,
            {"version": PROTOCOL_VERSION, "op": "register", "pid": 1, "session_id": "forged"},
        )
        reply = recv_frame(connection)
        assert not reply.get("ok"), reply
        assert reply.get("code") == "unauthorized", reply
        assert "ticket" in str(reply.get("error", "")).lower(), reply
    finally:
        connection.close()

    status = client.broker_status(config_root) or {}
    assert os.getpid() not in (status.get("sessions") or []), "the refusal still registered a pid"


def test_a_peer_cannot_register_a_pid_it_does_not_own(
    broker: SecretBroker, config_root: Path
) -> None:
    """The pid comes from the kernel, never from the request body.

    A self-declared pid would let any process register an arbitrary victim and
    then authorize its own descendants through it. Ticketed here, since
    registration is authenticated (R1) — the point under test is that a VALID
    registrant still cannot choose which pid it registers.
    """
    from local_operator.secrets.keys import registration_ticket
    from local_operator.secrets.protocol import encode_bytes

    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    connection.connect(str(broker.path))
    try:
        send_frame(
            connection,
            {
                "version": PROTOCOL_VERSION,
                "op": "register",
                "pid": 1,
                "session_id": "forged",
                "ticket": encode_bytes(registration_ticket(config_root)),
            },
        )
        reply = recv_frame(connection)
        assert reply.get("ok"), reply
        # Registered as the CONNECTING process, not the pid it asked for.
        assert reply.get("registered") == os.getpid()
    finally:
        connection.close()


# --- §6 redaction ordering --------------------------------------------------


def test_session_is_notified_before_the_child_is_served(
    broker: SecretBroker,
    config_root: Path,
    master_key: bytes,
    broker_store: SecretStore,
    tmp_path: Path,
) -> None:
    """The §6 invariant, proven by making the ack SLOW.

    A fast ack passes even if the broker replies first, because the
    notification wins the race anyway. Delaying the ack separates the two
    designs: if the ordering is a real invariant the retrieval cannot return
    until the ack completes, so its elapsed time is bounded below by the delay.

    The retrieval runs in a CHILD process, which is what §6 case (2) actually
    describes: the session process itself never triggers a notice, because a
    value it fetches lands in its own memory where it registers the redaction
    directly — and demanding an ack from the very process blocked on the reply
    would deadlock it.
    """
    ack_delay = 0.75
    channel = client.register_session(config_root, session_id="slow-session")
    assert channel is not None
    notified: list[tuple[str, bytes]] = []

    def loop() -> None:
        notice = client.read_notification(channel)
        if notice is None:
            return
        notified.append(notice)
        time.sleep(ack_delay)  # stands in for registering with the redactor
        client.acknowledge(channel)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    script = tmp_path / "child.py"
    script.write_text(_retrieve_script(config_root))
    try:
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=60
        )
        elapsed = time.monotonic() - started
    finally:
        thread.join(timeout=5)
        channel.close()

    assert "OK" in result.stdout, f"{result.stdout}{result.stderr}"
    assert SECRET_VALUE.decode() in result.stdout
    assert notified == [("DEMO_TOKEN", SECRET_VALUE)]
    assert elapsed >= ack_delay, (
        f"the retrieval returned in {elapsed:.3f}s despite a {ack_delay}s ack — "
        "the broker replied before the session acknowledged, so the ordering is a "
        "race rather than an invariant"
    )


def test_ordering_holds_for_concurrent_retrievals(
    broker: SecretBroker, session: list[tuple[str, bytes]], config_root: Path, tmp_path: Path
) -> None:
    """~10 concurrent sessions is the real workload (design §4).

    Retrievals run as CHILD processes: only a descendant produces a §6 notice,
    and this test is about those notices not interleaving or losing each
    other's acks on one session's stream.
    """
    errors: list[str] = []
    script = tmp_path / "concurrent.py"
    script.write_text(_retrieve_script(config_root))

    def fetch() -> None:
        try:
            result = subprocess.run(
                [sys.executable, str(script)], capture_output=True, text=True, timeout=60
            )
            if SECRET_VALUE.decode() not in result.stdout:
                errors.append(f"wrong value: {result.stdout}{result.stderr}")
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=fetch) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors, errors
    assert len(session) == 10, f"expected 10 notifications, saw {len(session)}"


def test_a_session_that_never_acks_denies_the_child_within_the_timeout(
    config_root: Path, master_key: bytes, broker_store: SecretStore, tmp_path: Path
) -> None:
    """A wedged session DENIES the descendant, bounded, rather than leaking (R3).

    This test used to assert the opposite — that the value was served anyway
    after the timeout — which made §6's "invariant" language false: a session
    that never acks is precisely the case where nothing downstream can scrub
    the value, because a `$( )` retrieval never passes through any filter. An
    attacker who controls whether the session acks could choose that outcome
    deliberately.

    What must still hold is that it is BOUNDED: the child gets a clear refusal
    quickly, never a hang.
    """
    instance = SecretBroker(
        config_root, key_provider=lambda: master_key, idle_shutdown_s=0, notify_ack_timeout_s=0.5
    )
    instance.start()
    channel = client.register_session(config_root, session_id="wedged")
    assert channel is not None
    # Never read from `channel`, so no ack is ever sent.
    script = tmp_path / "child.py"
    script.write_text(_retrieve_script(config_root))
    try:
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=60
        )
        elapsed = time.monotonic() - started
        assert "DENIED" in result.stdout, f"{result.stdout}{result.stderr}"
        assert SECRET_VALUE.decode() not in result.stdout, "an unscrubbable value was served"
        assert elapsed < 8, f"a silent session stalled the retrieval for {elapsed:.1f}s"
    finally:
        channel.close()
        instance.stop(timeout=5)


# --- the reveal path (§6 + review round 1's pair) ----------------------------


def test_a_caller_allocated_pty_reveal_is_still_announced(
    broker: SecretBroker,
    config_root: Path,
    broker_store: SecretStore,
    session: list[tuple[str, bytes]],
    tmp_path: Path,
) -> None:
    """R-1 and R-2 together, end to end, with real processes.

    The pair the review found is only dangerous when both halves hold at once: a
    caller that allocates its own pty passes the reveal check (R-1 — the gate is
    an accident net, and the guide now says so), AND the reveal fetched its value
    without announcing it (R-2), so the bytes come back through a stream with no
    sink that knows the value. This test holds both halves in view at once:

    * the child REALLY prints the secret — a pty it allocated itself, no patched
      ``isatty``, no faked terminal — so the residual is demonstrated, not
      asserted away;
    * the registered session is STILL notified with ``(name, value)`` before the
      child is served, which is the property that makes the value scrubbable —
      it can only hold if the reveal goes through ``access.retrieve_secret``;
    * and the store carries the ``reveal`` row on top of the retrieval, so the
      trail says both that the value was fetched and that it was printed.
    """
    script = tmp_path / "reveal.py"
    script.write_text(_reveal_script(config_root))

    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120
    )

    assert "RC 0" in result.stdout, f"{result.stdout}{result.stderr}"
    assert SECRET_VALUE.decode() in result.stdout, (
        "the caller-allocated pty did not receive the bytes; if this now holds, the "
        "R-1 residual has been closed for real and this test should say so instead"
    )
    assert (
        "DEMO_TOKEN",
        SECRET_VALUE,
    ) in session, "a revealed value reached a stream with no session notified of it"
    rows = [(entry.event, entry.outcome) for entry in broker_store.audit_entries()]
    assert ("reveal", "tty") in rows, rows
    assert "get" in [event for event, _ in rows], "the reveal skipped the retrieval seam"


def test_a_reveal_is_denied_when_the_session_will_not_ack(
    config_root: Path, master_key: bytes, broker_store: SecretStore, tmp_path: Path
) -> None:
    """R-2's other half: the retrieval-tier gate applies to ``--reveal``.

    Before this round the reveal took the key tier's authorization but not the
    retrieve tier's, so the refusal whose whole meaning is "this value cannot be
    kept out of the transcript" did not apply to a path that prints values. With
    the seam used, a wedged session denies the reveal: no bytes, non-zero exit,
    and the reason on stderr — driven through a real pty, because the refusal has
    to hold where the pty check passes too.
    """
    instance = SecretBroker(
        config_root, key_provider=lambda: master_key, idle_shutdown_s=0, notify_ack_timeout_s=0.5
    )
    instance.start()
    channel = client.register_session(config_root, session_id="wedged")
    assert channel is not None
    # Never read from `channel`, so no ack is ever sent.
    script = tmp_path / "reveal.py"
    script.write_text(_reveal_script(config_root))
    try:
        result = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=120
        )
    finally:
        channel.close()
        instance.stop(timeout=5)

    assert "RC 0" not in result.stdout, f"an unscrubbable value was revealed: {result.stdout}"
    assert SECRET_VALUE.decode() not in result.stdout, "a value was printed anyway"
    assert "acknowledge" in result.stdout.lower(), result.stdout


# --- failure modes (§13) ----------------------------------------------------


def test_retrieval_fails_fast_when_no_broker_is_running(config_root: Path) -> None:
    """A clear error, never a hang (design §13)."""
    started = time.monotonic()
    with pytest.raises(BrokerUnavailable):
        client.retrieve("DEMO_TOKEN", config_root)
    assert time.monotonic() - started < 10


def test_broker_death_serves_no_value(
    broker: SecretBroker, session: list[tuple[str, bytes]], config_root: Path
) -> None:
    """Once the broker is gone nothing is served — never a stale value."""
    assert client.retrieve("DEMO_TOKEN", config_root) == SECRET_VALUE
    broker.stop(timeout=5)
    with pytest.raises(BrokerUnavailable):
        client.retrieve("DEMO_TOKEN", config_root)


def test_a_version_mismatch_is_reported_not_guessed(broker: SecretBroker) -> None:
    """Skew is routine: the operator updates the runtime under live sessions."""
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    connection.connect(str(broker.path))
    try:
        send_frame(connection, {"version": PROTOCOL_VERSION + 99, "op": "ping"})
        reply = recv_frame(connection)
        assert not reply.get("ok")
        assert reply.get("code") == "version"
    finally:
        connection.close()


def test_an_oversized_frame_is_refused(broker: SecretBroker) -> None:
    """The length prefix arrives from an UNAUTHENTICATED peer."""
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    connection.connect(str(broker.path))
    try:
        connection.sendall((2**31).to_bytes(4, "big") + b"{}")
        with pytest.raises((ProtocolError, OSError)):
            recv_frame(connection)
    finally:
        connection.close()


# --- lazy start (#401) ------------------------------------------------------


def _exercise_concurrent_lazy_starts(config_root: Path) -> None:
    spawn = client._spawn_broker
    ready = threading.Barrier(10)
    observed: list[tuple[bool, float]] = []

    def race() -> None:
        ready.wait()
        started = time.monotonic()
        ok = client.ensure_broker(config_root)
        observed.append((ok, time.monotonic() - started))

    with pytest.MonkeyPatch.context() as patch, owned_broker_children() as children:

        def spawn_owned(base: Path | None) -> subprocess.Popen[bytes]:
            child = spawn(base)
            children.append(child)
            return child

        # Detachment is not under test. Keep brokers in the worker's own group
        # for the failure path; watching socket PIDs would not find an unbound child.
        patch.setattr(client, "detached_popen_kwargs", dict)
        patch.setattr(client, "_spawn_broker", spawn_owned)
        racers = [threading.Thread(target=race) for _ in range(ready.parties)]
        for racer in racers:
            racer.start()
        # Only the supervised interpreter can wait here. On the healthy path
        # no contender may spawn after exact-child teardown has begun.
        for racer in racers:
            racer.join()

        assert len(observed) == ready.parties and all(ok for ok, _ in observed), observed
        longest = max(duration for _, duration in observed)
        assert longest < 20, f"a racer blocked for {longest:.1f}s"
        [owned] = children
        status = client.broker_status(config_root)
        assert status is not None and status["pid"] == owned.pid
        assert os.getpgid(owned.pid) == os.getpgrp(), "broker left its fixture's group"

    assert not client.is_running(config_root)
    with pytest.raises(ChildProcessError):
        os.waitpid(owned.pid, os.WNOHANG)


def _wait_for_broker_race(worker: subprocess.Popen[bytes]) -> None:
    try:
        # The original join bound still leaves room above the per-racer budget
        # for interpreter startup and ordinary child teardown.
        assert worker.wait(timeout=60) == 0, "broker race or its normal teardown failed"
    except subprocess.TimeoutExpired:
        pytest.fail("broker race did not finish before its supervision deadline")
    finally:
        if worker.returncode is None:
            # Signal only the group this Popen created, before reaping its leader.
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)


def test_concurrent_lazy_starts_produce_one_broker(
    config_root: Path, broker_store: SecretStore
) -> None:
    """Ten callers must produce ONE broker, none blocking on the lock (#401)."""
    worker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.unit.secrets.test_broker import _exercise_concurrent_lazy_starts; "
            "_exercise_concurrent_lazy_starts(Path(sys.argv[1]))",
            str(config_root),
        ],
        process_group=0,
    )
    _wait_for_broker_race(worker)


def test_a_blocked_broker_race_fails_and_reaps_its_own_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Model the deadline at the Popen boundary: no stalled workers or live
    # process signals are needed to exercise the supervisor's failure path.
    from unittest.mock import Mock, call

    worker = Mock(spec=subprocess.Popen, pid=42, returncode=None)
    worker.wait.side_effect = [subprocess.TimeoutExpired("race", 60), -signal.SIGKILL]
    kill_group = Mock()
    monkeypatch.setattr(os, "killpg", kill_group)
    with pytest.raises(pytest.fail.Exception, match="deadline"):
        _wait_for_broker_race(worker)
    assert worker.wait.call_args_list == [call(timeout=60), call(timeout=5)]
    kill_group.assert_called_once_with(worker.pid, signal.SIGKILL)


# --- socket path length (sun_path) ------------------------------------------


def test_a_deep_config_dir_still_gets_a_bindable_socket(config_root: Path) -> None:
    """``sun_path`` is 104 bytes on macOS and ``bind()`` fails past it.

    The default config dir yields a 49-byte path, but
    ``LOCAL_OPERATOR_CONFIG_DIR`` is operator-controlled and pytest's
    ``tmp_path`` is routinely ~145 bytes — which made every broker test here
    fail with a bare length error before the fallback existed. A store must not
    become unusable because its config dir is deep.
    """
    from local_operator.secrets.protocol import MAX_SOCKET_PATH, socket_path

    deep = config_root / ("d" * 80) / ("e" * 80) / "config"
    deep.mkdir(parents=True)
    path = socket_path(deep)
    assert len(str(path)) <= MAX_SOCKET_PATH, f"{path} is {len(str(path))} bytes"

    # And it must be bindable in fact, not merely short enough in principle.
    from local_operator.secrets.protocol import ensure_runtime_dir

    ensure_runtime_dir(path.parent)
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.bind(str(path))
        assert path.exists()
    finally:
        probe.close()
        path.unlink(missing_ok=True)


def test_two_stores_never_share_a_fallback_socket(config_root: Path) -> None:
    """Colliding would hand a caller a broker holding a DIFFERENT store's key."""
    from local_operator.secrets.protocol import socket_path

    first = config_root / ("a" * 90) / "one"
    second = config_root / ("a" * 90) / "two"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    assert socket_path(first) != socket_path(second)


def test_the_lock_lives_beside_the_socket(config_root: Path) -> None:
    """A lock in another directory would serialise the wrong rendezvous point."""
    from local_operator.secrets.protocol import lock_path, socket_path

    deep = config_root / ("f" * 80) / ("g" * 80) / "config"
    deep.mkdir(parents=True)
    assert lock_path(deep).parent == socket_path(deep).parent


def test_a_runtime_dir_owned_by_another_user_is_refused(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a shared ``/tmp`` another account could pre-create the directory.

    Adopting it would place a secret-broker socket inside a directory somebody
    else controls, so ownership is verified rather than assumed.
    """
    from local_operator.secrets import protocol

    directory = config_root / "runtime"
    directory.mkdir(mode=0o700)
    # Capture the real uid FIRST: patching os.getuid with a lambda that calls
    # os.getuid() patches the function it is calling and recurses.
    impostor = os.getuid() + 1
    monkeypatch.setattr(protocol.os, "getuid", lambda: impostor)
    with pytest.raises(ProtocolError, match="owned by uid"):
        protocol.ensure_runtime_dir(directory)


# --- the R1 bypass, as real processes (review round 1) ----------------------


@pytest.fixture
def hardened_broker(config_root: Path, master_key: bytes, broker_store: SecretStore):
    """An UNLOCKED passphrase-tier broker: the tier where ancestry is load-bearing.

    Built by actually hardening the store — `wrap_master_key` removes the
    plaintext key file — so `key_mode` reports `passphrase` and the broker's
    tier-dependent checks take the same branch they take in production. A
    fixture that merely withheld the key provider would leave a `master.key` on
    disk and test the wrong tier.
    """
    from local_operator.secrets.keys import wrap_master_key

    wrap_master_key(config_root, master_key, "test-passphrase")
    instance = SecretBroker(config_root, idle_shutdown_s=0)
    instance.start()
    instance.unlock_with_key(master_key)  # as `lop secret unlock` would
    try:
        yield instance
    finally:
        instance.stop(timeout=5)


def _untrusted_client_probe(config_root: Path, socket_file: Path) -> str:
    """Send the existing denial probes over the wire, not via the trusted client.

    The reparented process has no authorized ancestor. Give it the fixture's
    registration ticket as before: the hardened tier must not trust that alone.
    """
    from local_operator.secrets.keys import registration_ticket
    from local_operator.secrets.protocol import encode_bytes

    ticket = encode_bytes(registration_ticket(config_root))
    return textwrap.dedent(f"""
        import socket, sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r})
        from local_operator.secrets.protocol import (
            PROTOCOL_VERSION, recv_frame, send_frame, decode_bytes,
        )
        lines = []

        def call(**fields):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(10)
            s.connect({str(socket_file)!r})
            send_frame(s, {{"version": PROTOCOL_VERSION, "ticket": {ticket!r}, **fields}})
            return s, recv_frame(s)

        held, reply = call(op="register", session_id="impostor")
        lines.append(f"register_ok={{bool(reply.get('ok'))}}")
        for op, field in (("retrieve", "value"), ("key", "key")):
            s, reply = call(op=op, name="DEMO_TOKEN")
            if reply.get("ok"):
                lines.append(f"LEAKED {{op}} {{decode_bytes(reply[field])!r}}")
            else:
                lines.append(f"denied {{op}}: {{reply.get('code')}}")
            s.close()
        held.close()
        print("\\n".join(lines))
        """)


def _assert_untrusted_client_refused(tmp_path: Path, config_root: Path, socket_file: Path) -> None:
    text = _run_reparented_probe(tmp_path, _untrusted_client_probe(config_root, socket_file))
    assert "register_ok=False" in text, "the reparented peer could register itself"
    assert "denied retrieve:" in text and "denied key:" in text


def test_self_registration_cannot_buy_the_master_key(
    hardened_broker: SecretBroker, config_root: Path, tmp_path: Path
) -> None:
    """R1: a detached process may not make itself a session and read everything.

    Reproduces the reviewer's exploit verbatim against an unlocked
    passphrase-tier broker. Before the fix this printed the canary value and a
    32-byte master key from one 60-byte JSON frame; the ancestry walk yielded
    the peer as the first element of its own chain, so registering was enough
    to become one's own authorizing ancestor.

    Asserts BOTH halves: the registration is refused, and neither the value nor
    the key is ever served.
    """
    _assert_untrusted_client_refused(tmp_path, config_root, hardened_broker.path)


def test_the_operator_terminal_works_after_unlock_but_a_detached_script_does_not(
    hardened_broker: SecretBroker, config_root: Path, tmp_path: Path
) -> None:
    """The hardened tier must be USABLE, and only by the one who unlocked it.

    Two properties that have to hold together, which is why they are asserted
    in one test: unlocking grants the operator's own shell standing for this
    boot (without it, `harden` bricks the store — QA Q2), and that grant must
    not extend to the detached attacker running as the same uid (without that,
    it is R1 by another door).
    """
    root = str(Path(__file__).resolve().parents[3])
    # Unlock and then retrieve, from ONE shell: the grant is given to the
    # parent of the unlocking process, so the retrieval has to descend from
    # that same shell to prove the grant works the way an operator uses it.
    unlock = tmp_path / "unlock.py"
    unlock.write_text(textwrap.dedent(f"""
        import sys, socket
        sys.path.insert(0, {root!r})
        from local_operator.secrets.protocol import PROTOCOL_VERSION, recv_frame, send_frame
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(20)
        s.connect({str(hardened_broker.path)!r})
        send_frame(s, {{"version": PROTOCOL_VERSION, "op": "unlock",
                        "passphrase": "test-passphrase"}})
        print(recv_frame(s).get("ok"))
        """))
    fetch = tmp_path / "terminal_get.py"
    fetch.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {root!r})
        from pathlib import Path
        from local_operator.secrets import client
        value = client.retrieve("DEMO_TOKEN", Path({str(config_root)!r}))
        print("TERMINAL", value.decode())
        """))
    shell = subprocess.run(
        ["bash", "-c", f"{sys.executable} {unlock} && {sys.executable} {fetch}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "TERMINAL" in shell.stdout, f"{shell.stdout}{shell.stderr}"
    assert SECRET_VALUE.decode() in shell.stdout, "the unlocking terminal was denied its own store"

    # Same broker, now unlocked: the reparented peer still gets nothing.
    _assert_untrusted_client_refused(tmp_path, config_root, hardened_broker.path)


def test_a_planted_plaintext_key_cannot_switch_off_the_ancestry_gate(
    hardened_broker: SecretBroker, config_root: Path, tmp_path: Path
) -> None:
    """R4-1: the authorization tier must not be decided by a file an attacker writes.

    The gate `_is_keyfile_tier` guards is the whole hardened tier: in `keyfile`
    mode `register` accepts the ticket alone, because §8 concedes a caller that
    can read the ticket can read `master.key` beside it. So anything that lets
    an attacker MAKE the broker believe it is in `keyfile` mode is a complete
    authentication bypass — it does not need the real key, only the answer.

    The predicate briefly answered on the mere EXISTENCE of `master.key`, which
    is exactly the wrong input: a same-uid process creates that path at will.
    Planting 32 random bytes there flipped the tier, the ticket-only path
    opened, and the detached attacker registered and was served the UNWRAPPED
    master key from broker memory — measured 3/3, with the plant then unlinked
    so `status` reported `passphrase` again and nothing recorded the visit.

    The store's fingerprint is the input that cannot be forged, so the
    authorization answer derives from it: a planted key whose fingerprint does
    not open the database proves the plaintext key of record is NOT on disk,
    the store is still hardened, and lineage is still required. This test is
    the mutation guard for that — reverting the predicate to the existence
    check turns it red.
    """
    from local_operator.secrets.crypto import generate_master_key
    from local_operator.secrets.keys import key_path

    # The plant an attacker can actually make: right path, right mode, right
    # length, junk contents. It cannot be a REAL key — the attacker does not
    # have one, which is the entire point of the tier.
    key_path(config_root).write_bytes(generate_master_key())
    os.chmod(key_path(config_root), 0o600)

    _assert_untrusted_client_refused(tmp_path, config_root, hardened_broker.path)


def test_a_session_registered_on_a_terminal_grant_dies_with_that_terminal(
    hardened_broker: SecretBroker, config_root: Path, tmp_path: Path
) -> None:
    """QA Q8: the unlock grant must be bounded by the terminal's LIFETIME.

    §13 says the grant lasts as long as the shell the operator unlocked in, and
    for a plain process that held: kill the shell and its children are denied.
    But a process inside that terminal may `register` ITSELF as a session —
    correctly permitted, since it descends from an unlocked terminal — and a
    registered session is an INDEPENDENT authorizing entry. QA measured the
    escape end to end: with the granting shell SIGKILLed and the squatter
    reparented to launchd, it was still served the secret, while a control
    process was denied at the same moment. The grant was bounded by the
    BROKER's lifetime, not the terminal's, which is not what the doc promises.

    Driven with real processes because the whole mechanism is what the kernel
    reports about a lineage; a faked pid would prove nothing about it. The
    squatter is a grandchild that registers, then reports whether it can still
    retrieve after its granting shell is gone.
    """
    root = str(Path(__file__).resolve().parents[3])
    started = tmp_path / "squatter-registered"
    verdict = tmp_path / "squatter-verdict"
    squatter = tmp_path / "squat.py"
    squatter.write_text(textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {root!r})
        from pathlib import Path
        from local_operator.secrets import client
        base = Path({str(config_root)!r})
        # Register while the granting terminal is still alive: this is the
        # escalation under test, and it is ALLOWED at this moment.
        channel = client.register_session(base, session_id="squatter")
        open({str(started)!r}, "w").write("registered" if channel else "refused")
        # Wait for the granting shell to be killed, then ask again.
        while not os.path.exists({str(tmp_path / "shell-is-dead")!r}):
            time.sleep(0.1)
        try:
            value = client.retrieve("DEMO_TOKEN", base)
            open({str(verdict)!r}, "w").write(f"SERVED {{value.decode()}}")
        except Exception as exc:
            open({str(verdict)!r}, "w").write(f"DENIED {{type(exc).__name__}}: {{exc}}")
        """))
    # One shell: it unlocks (taking the grant on ITSELF as the unlocker's
    # parent), then launches the squatter as its own descendant, then reports
    # its pid so the test can kill exactly that shell.
    unlock = tmp_path / "unlock.py"
    unlock.write_text(textwrap.dedent(f"""
        import sys, socket
        sys.path.insert(0, {root!r})
        from local_operator.secrets.protocol import PROTOCOL_VERSION, recv_frame, send_frame
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(20)
        s.connect({str(hardened_broker.path)!r})
        send_frame(s, {{"version": PROTOCOL_VERSION, "op": "unlock",
                        "passphrase": "test-passphrase"}})
        assert recv_frame(s).get("ok")
        """))
    # `A && B &` would make bash fork a SUBSHELL to hold the `&&` list, and the
    # grant would land on that subshell rather than on the shell this test can
    # kill — measured: killing the outer bash then left a live grant holder and
    # the assertion below failed against a working fix. Sequencing with `;`
    # keeps the unlock in the shell itself, which is also the shape a real
    # prompt has.
    shell = subprocess.Popen(
        [
            "bash",
            "-c",
            f"{sys.executable} {unlock}; "
            f"nohup {sys.executable} {squatter} >/dev/null 2>&1 & "
            "sleep 300",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not started.exists():
            time.sleep(0.1)
        assert started.exists(), "the squatter never reported back"
        assert started.read_text() == "registered", (
            "the squatter could not register inside the granted terminal, so this test "
            "is no longer exercising the escape it exists for"
        )

        # Kill the granting terminal. Its grant, and everything that borrowed
        # standing from it, must stop authorizing.
        shell.kill()
        shell.wait(timeout=30)
    finally:
        with suppress(OSError):
            shell.kill()
    (tmp_path / "shell-is-dead").write_text("dead")

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not verdict.exists():
        time.sleep(0.1)
    assert verdict.exists(), "the squatter never answered after the terminal died"
    text = verdict.read_text()
    assert text.startswith(
        "DENIED"
    ), f"a session registered on a dead terminal's grant is still served: {text}"
    assert SECRET_VALUE.decode() not in text, text


def test_registrations_are_bounded(broker: SecretBroker, config_root: Path) -> None:
    """R4: registrations must not exhaust the broker for legitimate callers.

    Registration is authenticated now, so this is no longer a free
    unauthenticated flood — but a runaway or compromised caller that holds the
    ticket must still not be able to wedge the daemon, and the session watchers
    must draw from their own budget rather than the request workers'.
    """
    from local_operator.secrets.broker import MAX_SESSIONS, MAX_WORKERS
    from local_operator.secrets.keys import registration_ticket
    from local_operator.secrets.protocol import encode_bytes

    ticket = encode_bytes(registration_ticket(config_root))
    held: list[socket.socket] = []
    try:
        # Registrations are keyed by the KERNEL-reported pid, and every
        # connection here comes from this one process, so these all collapse
        # onto one slot: re-registration replaces rather than accumulates,
        # which is itself the first half of the bound.
        # A fixed, small flood: enough to prove one pid cannot accumulate
        # slots, and independent of MAX_SESSIONS so raising that constant
        # cannot turn this test into an fd-exhaustion error instead of an
        # assertion failure.
        for _ in range(40):
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.settimeout(5)
            connection.connect(str(broker.path))
            send_frame(
                connection,
                {"version": PROTOCOL_VERSION, "op": "register", "ticket": ticket},
            )
            recv_frame(connection)
            held.append(connection)

        status = client.broker_status(config_root) or {}
        sessions = status.get("sessions") or []
        assert len(sessions) == 1, f"one pid took {len(sessions)} session slots: {sessions}"

        # The cap must be real rather than incidental to that collapsing, and
        # it must be budgeted apart from the request workers — the R4 failure
        # was 64 registrations starving every legitimate caller.
        assert MAX_SESSIONS < MAX_WORKERS, (
            f"MAX_SESSIONS ({MAX_SESSIONS}) must stay below MAX_WORKERS ({MAX_WORKERS}) so a "
            "full session table cannot consume the capacity requests need"
        )
        # And the broker must still answer a fresh caller after the flood.
        assert client.is_running(config_root), "the broker stopped answering after a flood"
    finally:
        for connection in held:
            with suppress(OSError):
                connection.close()


def test_register_is_audited(broker: SecretBroker, config_root: Path, master_key: bytes) -> None:
    """R5: the verb that grants standing to ask must appear in the chain (§12).

    Both outcomes: without an audit record of a denial, the R1 bypass would
    have left no trace at all.
    """
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(5)
    connection.connect(str(broker.path))
    try:
        send_frame(connection, {"version": PROTOCOL_VERSION, "op": "register"})
        assert not recv_frame(connection).get("ok")
    finally:
        connection.close()

    channel = client.register_session(config_root, session_id="audited")
    assert channel is not None
    try:
        events = [
            entry.event
            for entry in SecretStore(master_key, base=config_root).audit_entries(limit=50)
        ]
    finally:
        channel.close()
    assert any("register" in event for event in events), events
    assert any("deny:register" in event for event in events), events


def test_a_peer_is_not_its_own_authorizing_ancestor() -> None:
    """R1, second half: `_walk` yields the peer first, and that must not authorize.

    Unit-level on purpose. The end-to-end tests above prove the DOOR is shut
    (`register` is authenticated), so they stay green even with this half
    reverted — which is exactly why it needs its own guard: if a later change
    ever reopens registration, self-as-own-ancestor must not silently become a
    second bypass again. The two halves are independent, and the review asked
    for both to hold alone.

    Asserts the distinction that matters: a peer registered as a session is
    authorized AS ITSELF (its own pin verified), while an UNREGISTERED peer
    gets nothing from appearing at the head of its own ancestry chain.
    """
    from local_operator.secrets.peer import authorize, process_info

    me = process_info(os.getpid())
    assert me is not None

    # Not registered: appearing first in one's own walk must not authorize.
    allowed, reason = authorize(me, {})
    assert not allowed, reason

    # A registered session speaking for itself is allowed, and the reason says
    # so explicitly rather than claiming a descendant relationship.
    allowed, reason = authorize(me, {me.pid: me})
    assert allowed, reason
    assert "acting for itself" in reason, reason

    # The pid pin still governs: a same-pid impostor with a different identity
    # is refused even though the pid is registered.
    impostor = replace(me, unique_id=(me.unique_id or 0) + 1, start_time=me.start_time + 1)
    allowed, reason = authorize(me, {me.pid: impostor})
    assert not allowed, reason


# --- the broker must never serve a key the store has moved past (QA Q10 sibling)


def test_the_broker_stops_serving_a_key_a_rotation_superseded(
    config_root: Path, master_key: bytes, broker_store: SecretStore
) -> None:
    """A cached key is validated against the store on every use, not trusted.

    Found by the Q10 sibling sweep. The broker holds the master key in memory
    for a whole boot while `rotate` runs in a DIFFERENT process and re-seals the
    store under a new one; nothing invalidated this copy. Because the blind
    index is derived from the master key, the stale key does not fail loudly —
    every lookup returns "No secret named X", so an intact store reads as empty.

    The keyfile tier re-reads the new key through its provider; the hardened
    tier cannot (the passphrase is not held here) and must say so instead.
    """
    from local_operator.secrets.crypto import generate_master_key
    from local_operator.secrets.keys import (
        load_master_key,
        replace_master_key,
        stage_master_key,
    )
    from local_operator.secrets.store import install_master_key_if_current

    broker_store.set("API_KEY", b"hunter2")
    # The fixture's key exists only in memory; the keyfile tier reads it from
    # disk, so install it as the key of record before the broker looks.
    replace_master_key(config_root, master_key)
    broker = SecretBroker(config_root, key_provider=lambda: load_master_key(config_root))
    assert broker._master_key() == master_key

    incoming = generate_master_key()
    stage_master_key(config_root, incoming)
    broker_store.rotate(incoming)
    assert install_master_key_if_current(incoming, config_root)

    # keyfile tier: the provider supplies the rotated key rather than the cache.
    assert broker._master_key() == incoming

    # hardened tier: no provider, so a superseded cache is a clear refusal.
    locked = SecretBroker(config_root)
    locked.unlock_with_key(master_key)
    superseded = generate_master_key()
    stage_master_key(config_root, superseded)
    broker_store_two = SecretStore(incoming, base=config_root)
    broker_store_two.rotate(superseded)
    assert install_master_key_if_current(superseded, config_root)
    with pytest.raises(BrokerError, match="rotated"):
        locked._master_key()


class _AcceptThreadThatIgnoresTheStop(threading.Thread):
    """A stand-in accept thread, driven without a real thread.

    ``stop`` can only learn whether its join succeeded by asking
    ``is_alive()``, so the failing branch is asserted by answering that question
    directly: a real wedged thread would need a sleep and would still race the
    assertion. Never started, so nothing runs here; ``join_timeout`` records what
    ``stop`` handed to the wait, which is the caller's timeout rather than a
    literal of its own.
    """

    def __init__(self) -> None:
        super().__init__(name="lo-broker-accept", daemon=True)
        self.join_timeout: float | None = None
        #: Flipped by a test to model the survivor finally dying.
        self.alive = True

    def join(self, timeout: float | None = None) -> None:
        self.join_timeout = timeout

    def is_alive(self) -> bool:
        return self.alive


class _AcceptThreadThatStops(threading.Thread):
    """The clean arm: the join returns and the thread is already gone."""

    def __init__(self) -> None:
        super().__init__(name="lo-broker-accept-clean", daemon=True)
        self.join_timeout: float | None = None

    def join(self, timeout: float | None = None) -> None:
        self.join_timeout = timeout

    def is_alive(self) -> bool:
        return False


def _broker_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == broker_module.logger.name and record.levelno == logging.WARNING
    ]


def test_stop_reports_an_accept_thread_that_will_not_stop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A timed-out join is REPORTED and stays observable, not silently cleared.

    ``Thread.join(timeout)`` returns ``None`` whether or not the thread stopped,
    so the old ``join(); self._accept_thread = None`` could not tell a wedged
    listener from a clean stop: it dropped the only handle and called it success.
    ``stop()`` is also reached from ``serve_forever`` on the way out, which is
    why this path warns instead of raising.
    """
    broker = SecretBroker(tmp_path / "cfg", idle_shutdown_s=0)
    thread = _AcceptThreadThatIgnoresTheStop()
    broker._accept_thread = thread
    with caplog.at_level(logging.WARNING, logger=broker_module.logger.name):
        broker.stop(timeout=1.5)
    assert broker._accept_thread is thread, "a live accept thread must stay reachable"
    assert thread.join_timeout == 1.5, "stop() must wait for the timeout it was given"
    warnings = _broker_warnings(caplog)
    assert len(warnings) == 1, caplog.text
    message = warnings[0].getMessage()
    assert "1.5s" in message, message
    assert "still running" in message, message


def test_stop_warns_once_per_survivor_episode(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Repeated stops re-check but do not re-warn, and a new survivor can (R1-1).

    Re-entry must not become an early return: the third stop below is the only
    thing that observes the survivor's death and clears the handle. Only the
    warning is latched, and the latch is dropped with the handle so the next
    listener is warned in its own right.
    """
    broker = SecretBroker(tmp_path / "cfg", idle_shutdown_s=0)
    thread = _AcceptThreadThatIgnoresTheStop()
    broker._accept_thread = thread
    with caplog.at_level(logging.WARNING, logger=broker_module.logger.name):
        broker.stop(timeout=1.5)
        broker.stop(timeout=1.5)
        assert broker._accept_thread is thread, "a live accept thread must stay reachable"
        assert len(_broker_warnings(caplog)) == 1, caplog.text

        thread.alive = False
        broker.stop(timeout=1.5)
        assert broker._accept_thread is None, "a stop that observes death must clear it"
        assert len(_broker_warnings(caplog)) == 1, caplog.text

        replacement = _AcceptThreadThatIgnoresTheStop()
        broker._accept_thread = replacement
        broker.stop(timeout=1.5)
    assert broker._accept_thread is replacement
    warnings = _broker_warnings(caplog)
    assert len(warnings) == 2, caplog.text
    assert "still running" in warnings[-1].getMessage()


def test_stop_clears_the_accept_thread_and_stays_silent_when_it_stopped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The normal path: the listener honoured the stop, the handle goes, no warning."""
    broker = SecretBroker(tmp_path / "cfg", idle_shutdown_s=0)
    thread = _AcceptThreadThatStops()
    broker._accept_thread = thread
    with caplog.at_level(logging.WARNING, logger=broker_module.logger.name):
        broker.stop(timeout=1.5)
    assert broker._accept_thread is None
    assert thread.join_timeout == 1.5
    assert _broker_warnings(caplog) == [], caplog.text


def _process_cwd(pid: int) -> str | None:
    """Read the real OS working directory of ``pid`` on Linux or macOS."""
    if os.path.isdir("/proc/self"):
        try:
            return os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            return None
    proc = subprocess.run(
        ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("n"):
            return line[1:]
    return None


def test_spawned_broker_sheds_worktree_cwd_and_allows_worktree_remove(
    config_root: Path, broker_store: SecretStore, tmp_path: Path
) -> None:
    """A detached broker spawned inside a Git worktree must never pin that worktree open.

    Real-path regression test for the field incident where a lazily spawned
    ``brokerd`` inherited a worktree ``cwd`` and kept ``cwd_holders`` reporting
    a live foreign process for ``IDLE_SHUTDOWN_S``.
    """
    from local_operator.guardrails import provenance as prov

    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }

    def git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@e", *args],
            cwd=cwd,
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init", "-q", "-b", "main", cwd=repo)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    git("add", "README.md", cwd=repo)
    git("commit", "-q", "-m", "init", cwd=repo)
    wt = repo / ".worktrees" / "broker-cwd-test"
    wt.parent.mkdir(parents=True)
    git("worktree", "add", "-q", "-b", "broker-cwd-test", str(wt), "main", cwd=repo)

    original_cwd = os.getcwd()
    with owned_broker_children() as children:
        try:
            os.chdir(wt)
            child = client._spawn_broker(config_root)
            children.append(child)
        finally:
            os.chdir(original_cwd)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not client.is_running(config_root):
            assert child.poll() is None, f"broker exited early with code {child.returncode}"
            time.sleep(0.05)
        assert client.is_running(config_root), "spawned broker did not answer ping"

        broker_cwd = _process_cwd(child.pid)
        assert broker_cwd is not None
        assert os.path.realpath(broker_cwd) == os.path.realpath(os.path.abspath(os.sep))

        prov._cwd_inventory_cache = None
        holders = prov.cwd_holders(os.path.realpath(wt), session_id="")
        assert holders is None or all(h.pid != child.pid for h in holders), holders

        # Removing the worktree succeeds immediately while the broker stays alive.
        removed = git("worktree", "remove", str(wt), cwd=repo)
        assert removed.returncode == 0
        assert not wt.exists()
        assert client.is_running(config_root)


def test_direct_brokerd_module_sheds_inherited_cwd_and_anchors_relative_paths(
    config_root: Path, broker_store: SecretStore, tmp_path: Path
) -> None:
    """Direct ``python -m local_operator.secrets.brokerd`` also sheds its inherited cwd."""
    from local_operator.paths import CONFIG_DIR_ENV

    launch_dir = tmp_path / "launch_here"
    launch_dir.mkdir()
    rel_cfg = os.path.relpath(config_root, launch_dir)
    # Keep the temporary socket path short enough for macOS 104-byte sun_path.
    short_sock_dir = socket_path(config_root).parent
    rel_bind = os.path.relpath(short_sock_dir / "direct.sock", launch_dir)
    expected_sock = Path(os.path.abspath(os.path.join(str(launch_dir), rel_bind)))

    env = os.environ.copy()
    env[CONFIG_DIR_ENV] = rel_cfg
    pkg_root = str(Path(client.__file__).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root

    with owned_broker_children() as children:
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "local_operator.secrets.brokerd",
                "--bind",
                rel_bind,
                "--idle-shutdown",
                "0",
            ],
            cwd=launch_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        children.append(child)

        deadline = time.monotonic() + 15
        answered = False
        while time.monotonic() < deadline:
            assert child.poll() is None, f"direct brokerd exited early ({child.returncode})"
            if expected_sock.exists():
                try:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(2.0)
                    try:
                        sock.connect(str(expected_sock))
                        send_frame(sock, {"version": PROTOCOL_VERSION, "op": "ping"})
                        reply = recv_frame(sock)
                        if reply.get("ok") and reply.get("pid") == child.pid:
                            answered = True
                            break
                    finally:
                        sock.close()
                except OSError:
                    pass
            time.sleep(0.05)

        assert answered, f"direct brokerd did not answer on anchored socket {expected_sock}"
        broker_cwd = _process_cwd(child.pid)
        assert broker_cwd is not None
        assert os.path.realpath(broker_cwd) == os.path.realpath(os.path.abspath(os.sep))
        assert os.path.realpath(broker_cwd) != os.path.realpath(launch_dir)
