"""The runtime standby: adopted over a private inherited channel, refused when anything moved.

WHAT IS PINNED, AND HOW. ``session/runtime/standby.py`` exists because a cold
engage pays ~1.1 s of import CPU before any session work, which at this host's
load is most of a 3-4 s "starting…". Its value is speed; its RISKS are (a) that
the operator capability is handed to a process this console did not start, (b)
that a session is served by an interpreter that no longer matches what a cold
spawn would run, and (c) that the sweep cannot recognise the adopted process. So
the tests below pin, against REAL standby processes with only the warm stubbed:

* the channel: a private socketpair this process forked — no path exists to bind,
  and a same-uid impostor that binds the path the FIRST revision of this module
  used receives nothing (``test_an_impostor_listener_receives_no_capability``,
  which fails on that revision);
* the handover: the capability reaches the adopted runtime on the console's own
  descriptor, the requester's environment replaces the warmer's whole, the
  process becomes a countable runtime, and its boot record names the session
  BEFORE construction starts;
* the guards: a moved ``config.yml``, a moved loaded module, a differing
  interpreter or a differing warm-sensitive environment each refuse, and stale
  ones exit rather than waiting;
* the lifecycle: at most a role's depth of spares per process, exit on idle
  where the slot reaps, exit when the console goes away, and no directory or
  socket left anywhere; and the SUPERVISOR: every clear of a spare schedules a
  bounded refill (invariant P), a young death is retried rather than dropped,
  a wedged warm is retired by exact pid, a thrice-declined spare is replaced,
  and an adopted spare leaves the pool before anything else runs — the defect
  where the next engage SIGTERMed the first chat's live runtime;
* the loud failure: an adopted runtime whose construction raises exits NON-ZERO
  with the reason in the capture file, exactly as a forked child does.

No timing is asserted (AGENTS.md "Timing, flakes"): the saving is measured by
``scripts/bench_standby_engage.py`` and stated in the PR, never calibrated here.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Iterator, cast

import pytest

from local_operator import macos_disclaim
from local_operator.harness import approval
from local_operator.session.runtime import reclaim, standby
from local_operator.session.runtime.types import HOST_RUN_DIRNAME, RUNTIME_MODULE

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "send_fds"),
    reason="the standby needs SCM_RIGHTS; other platforms keep the cold spawn",
)

#: The rendezvous path the FIRST revision of this module used, written out here
#: as a literal on purpose: it is the artifact the impostor test attacks, and it
#: must not be reachable through the module any more.
RETIRED_RENDEZVOUS = ("run/standby", "standby.sock")


def test_the_module_words_are_the_same_length() -> None:
    # Adoption rewrites the module word IN PLACE, which cannot grow a string.
    assert len(standby.STANDBY_MODULE) == len(RUNTIME_MODULE)
    assert len(b"[standby]") == len(b"[session]")


def test_the_standby_argv_is_not_a_runtime_to_the_census() -> None:
    row = (
        "4242 1 01:00:00 00:00:01 Local Operator [standby] id=-------- "
        f"-P -m {standby.STANDBY_MODULE}"
    )
    assert reclaim.parse_process_row(row) is None
    adopted = row.replace("[standby]", "[session]").replace(standby.STANDBY_MODULE, RUNTIME_MODULE)
    assert reclaim.parse_process_row(adopted) is not None


def test_no_rendezvous_path_exists_in_the_module() -> None:
    """R1-1, structurally: there is nothing to bind, so nothing to authenticate.

    The first revision reached one standby per MACHINE over a path any same-uid
    process could bind first, and handed the adopter the operator capability. The
    fix is not a check on that path — a same-uid impostor's pid, environment and
    argv are all as real as the standby's, and ``secrets/peer.py`` records that
    same-uid peers are identifiable only by LINEAGE. The fix is that no such path
    exists: the channel is a socketpair this process inherited from its own fork.
    """
    import ast

    source = Path(standby.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    # CODE only: the docstring NAMES the retired path to explain why it is gone,
    # and a prose mention is the opposite of a bindable socket.
    docstrings = {
        node.body[0].value.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    code = "\n".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value not in docstrings
    )
    assert "AF_UNIX" in source, "the channel should still be a POSIX socketpair"
    # The four spellings of the retired design, each of which is what an impostor
    # needed: a socket path, the directory it lived in, the helper that built it,
    # and the lock that arbitrated who owned it.
    for gone in ("standby.sock", "STANDBY_DIRNAME", "socket_path", "LOCK_EX", "gettempdir"):
        assert gone not in code, f"{gone!r} is back in the standby: a path an impostor can bind"
    # ...and nothing on disk either: no module-level function that would build one.
    assert not hasattr(standby, "socket_path")
    assert not hasattr(standby, "standby_dir")


def test_the_suite_runs_with_standbys_disabled() -> None:
    """The conftest gate: ``cli.main()`` for ``serve``/the TUI is driven all over
    the suite, and each would otherwise leave a warmed interpreter behind it."""
    assert standby.disabled()


def test_warming_is_off_unless_a_host_enables_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spawned: list[Any] = []
    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "_WARMING", [False])
    monkeypatch.setattr(standby, "_spawn_standby", lambda *a, **k: spawned.append(a))
    # The warm is for THIS console's own root, so the probe engine is told the
    # console's root is the temporary one.
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)
    standby.ensure_warm(tmp_path, sys.executable)
    assert spawned == []
    # And a runtime child never warms, even in a process that enabled it: a
    # runtime that warmed spares would make every session a warmer.
    monkeypatch.setattr(standby, "_WARMING", [True])
    monkeypatch.setenv("LOP_MOBILE_CHILD_RESUME", "abc")
    standby.ensure_warm(tmp_path, sys.executable)
    assert spawned == []
    monkeypatch.delenv("LOP_MOBILE_CHILD_RESUME")
    standby.ensure_warm(tmp_path, sys.executable)
    assert len(spawned) == 1
    # ...and a root this console does not serve is never warmed, because the
    # child would resolve the console's own root from its inherited environment.
    standby.ensure_warm(tmp_path / "elsewhere", sys.executable)
    assert len(spawned) == 1


def test_a_root_that_is_not_a_real_path_is_never_warmed(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "_WARMING", [False])
    started: list[Any] = []
    monkeypatch.setattr(standby, "_start_supervisor", lambda: started.append(1))
    standby.enable_warming(MagicMock())
    standby.enable_warming(Path("relative/root"))
    assert started == [] and standby._WARMING == [False]


def test_the_daemon_warm_is_armed_and_only_starts_when_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arming records the daemon's warm without starting it; release starts it once.

    The serve daemon used to fork its standby at CLI dispatch (observed spawning
    4.72 s into the 0.136.11 serve move, its ~1.1 s import alongside the app
    import, the lifespan and the first click's open). ``arm_daemon_warming`` is
    what the CLI does now; the boot warmup coordinator releases it behind the
    first-paint gate with ``start_armed_warming``.
    """
    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "_ARMED_DAEMON", [False])
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(standby, "enable_warming", lambda **kw: calls.append(kw))
    standby.start_armed_warming()
    assert calls == [], "an unarmed process must not start a daemon warm"
    standby.arm_daemon_warming()
    assert calls == [], "arming must not start the supervisor"
    standby.start_armed_warming()
    assert calls == [{"daemon": True}]
    standby.start_armed_warming()
    assert calls == [{"daemon": True}], "the armed warm starts once"


def test_one_standby_per_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A pool that is at its role's depth is not filled further (a TUI holds one)."""
    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "_WARMING", [True])

    class _Child:
        pid = 4321

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    # The spawn seam is ``macos_disclaim.spawn_disclaimed`` (the disclaimed
    # spawn that owns detachment and the macOS responsibility disclaim,
    # 2026-10-09): a fake here keeps the suite from spawning real standbys.
    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", lambda *a, **k: _Child())
    standby.reset_for_tests()
    try:
        first = standby._spawn_standby(tmp_path, sys.executable)
        monkeypatch.setattr(standby, "_POOL", [first])
        spawned: list[Any] = []
        monkeypatch.setattr(standby, "_spawn_standby", lambda *a, **k: spawned.append(a))
        standby.ensure_warm(tmp_path, sys.executable)
        assert spawned == []
    finally:
        standby.reset_for_tests()


def test_the_disable_switch_turns_off_adoption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(standby.DISABLE_ENV, "1")
    assert standby.try_adopt(tmp_path, sys.executable, {}, tmp_path / "c", None) is None
    assert standby.adoption_possible() is False


def test_dead_bootstrap_retires_an_otherwise_matching_standby(monkeypatch, tmp_path):
    from unittest.mock import Mock

    warmth = Mock(root=tmp_path, venv=standby._venv_of(sys.executable))
    warmth.stale.return_value = ""
    request = {"root": str(tmp_path), "interpreter": sys.executable}
    monkeypatch.setattr(macos_disclaim, "bootstrap_port_dead", lambda: False)
    assert standby._refusal(warmth, standby._warm_sensitive({}), request) == ("", False)
    monkeypatch.setattr(macos_disclaim, "bootstrap_port_dead", lambda: True)
    assert standby._refusal(warmth, {}, request) == ("dead-bootstrap", True)


def test_no_standby_means_the_ordinary_cold_spawn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``try_adopt`` answering None must leave ``_spawn_runtime`` exactly as before."""
    from local_operator.session.runtime import launch as launch_module

    calls: list[Any] = []
    monkeypatch.setattr(standby, "try_adopt", lambda *a, **k: calls.append(a) or None)

    class _Child:
        pid = 99999

        def poll(self) -> None:
            return None

    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(launch_module, "spawn_disclaimed", lambda argv, **kw: _Child())
    monkeypatch.setattr(launch_module, "open_operator_cap_handoff", _FakeHandoff)
    process = launch_module._spawn_runtime("sess-cold01", str(tmp_path), defer_materialise=True)
    capture = getattr(process, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    assert isinstance(process, _Child)
    # No standby was available, so the engage never even built an adoption
    # handoff: ``adoption_possible`` answered False and try_adopt was not called.
    assert calls == []


class _FakeHandoff:
    """A REAL handoff, so the theft test can tell a refusal from a failure.

    ``OperatorCapHandoff``'s essential part is a live descriptor pair: the child
    end rides ``pass_fds`` into the spawn and the capability value is written into
    the OTHER end once the child exists. A double holding a made-up fd number (7)
    would make the first revision's ``send_fds`` fail with ``EBADF``, its adoption
    fall back to a cold spawn, and this whole test pass against the very revision
    it exists to reproduce — measured, and the reason these are real sockets.
    """

    def __init__(self) -> None:
        self.parent, self.child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        self.argv = ["--operator-fd", str(self.child.fileno())]
        self.pass_fds = (self.child.fileno(),)
        self.close_fds = True
        self.delivered: list[bytes] = []
        self.closed = False

    def deliver(self, cap: bytes) -> None:
        self.delivered.append(cap)
        try:
            self.parent.sendall(cap)
        finally:
            self.close()

    def close(self) -> None:
        self.closed = True
        self.parent.close()
        self.child.close()


# ---------------------------------------------------------------------------
# The impostor: the R1-1 reproduction, and it must fail against the first revision
# ---------------------------------------------------------------------------

#: Binds the retired rendezvous path, waits for a connection and reports what it
#: got. A console that trusts that path hands it the capability descriptor.
#: Binds EVERY path the first revision could have reached and reports what it got.
#:
#: Two paths, because that revision had two: the natural one under the root, and
#: a ``$TMPDIR/lop-standby-<uid>-<digest>`` fallback it used whenever the natural
#: path was too long for ``sun_path`` (104 bytes on macOS). EVERY ``tmp_path`` in
#: this suite is long enough to take the fallback, which is why an impostor
#: listening only on the natural path would see nothing and this test would pass
#: against the very revision it exists to reproduce — measured.
#: Binds the rendezvous path THE FIRST REVISION WOULD HAVE COMPUTED, and reports
#: what it got. That rule, transcribed from ``207d3d6a4``'s ``socket_path``, is:
#: the natural ``<root>/run/standby/standby.sock`` when it fits in ``sun_path``
#: (``len(str(natural)) <= 103``), otherwise
#: ``$TMPDIR/lop-standby-<uid>-<sha256(str(root))[:12]>/standby.sock``. THE DIGEST
#: IS OVER THE ROOT, not over the natural directory (agent review round 2, minor):
#: hashing the wrong thing made the fallback arm listen where no console would ever
#: ask, so the guard would have passed against a reintroduced path rendezvous on
#: any root of 79+ characters while still discriminating at this suite's own
#: ``tmp_path`` (92 chars, natural path — which is the branch that actually runs
#: here). Both arms now, rather than one hand-copied rule:
#:
#: * the candidate the retired rule would choose is bound, and
#: * the OTHER candidate is bound too, so a console that reached either one meets
#:   the impostor instead of a free port.
_IMPOSTOR = textwrap.dedent("""
    import hashlib, json, os, selectors, socket, sys, tempfile
    from pathlib import Path
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    natural_dir = root / "run" / "standby"
    natural_dir.mkdir(parents=True, exist_ok=True)
    # The retired derivation, exactly: the digest is over the ROOT.
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    fallback_dir = Path(tempfile.gettempdir()) / ("lop-standby-%d-%s" % (uid, digest))
    natural = natural_dir / "standby.sock"
    chosen = natural if len(str(natural)) <= 103 else fallback_dir / "standby.sock"
    candidates = [chosen] if chosen == natural else [chosen, natural]
    listeners = []
    skipped = []
    for path in candidates:
        # EVERY candidate, not just the chosen one: a fallback-only listener would
        # be asked nothing at this suite's ``tmp_path`` (92 chars -> the natural
        # path), and a natural-only one would be asked nothing on a deep root.
        if path.parent != natural_dir:
            path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(path.parent, 0o700)
        if path.exists():
            path.unlink()
        try:
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(path))
        except OSError as error:
            # A path that does not fit ``sun_path`` is not a candidate the retired
            # rule would choose either (it falls back for exactly this reason), so
            # skipping it is faithful rather than lenient.
            skipped.append("%s: %s" % (path, error))
            continue
        os.chmod(path, 0o600)
        listener.listen(1)
        listeners.append((listener, path))
    report = {
        "bound": [str(p) for _l, p in listeners],
        "skipped": skipped,
        "connections": 0,
        "cap_len": 0,
    }
    if not listeners:
        # Nothing bound at all: say so rather than sitting in a 25 s select that
        # cannot return, so the test fails on the bind and not on its deadline.
        out.write_text(json.dumps(report))
        sys.stderr.write("no candidate path could be bound: " + "; ".join(skipped))
        raise SystemExit(3)
    # Ready to be contacted; the marker goes out BEFORE the wait, so the test
    # knows the listener is bound rather than waiting out its own deadline.
    Path(sys.argv[3]).write_text("ready")
    # selectors, not select.select: the latter caps at fd 1024 (see
    # tests/fd_readiness.py); this child starts with few fds, but the scan in
    # tests/unit/test_no_select_select.py keeps the whole tree on one rule.
    with selectors.DefaultSelector() as waiter:
        for listener, _p in listeners:
            waiter.register(listener, selectors.EVENT_READ)
        ready = [key.fileobj for key, _m in waiter.select(25.0)]
    if ready:
        listener = ready[0]
        conn, _ = listener.accept()
        with conn:
            report["connections"] = 1
            report["via"] = str(dict((l, p) for l, p in listeners)[listener])
            conn.settimeout(5.0)
            try:
                _marker, fds, _flags, _address = socket.recv_fds(conn, 1, 1)
                if fds:
                    report["cap_len"] = len(os.read(fds[0], 64))
            except OSError:
                pass
            payload = json.dumps({"ok": True, "pid": os.getpid()}).encode()
            try:
                conn.sendall(len(payload).to_bytes(4, "big") + payload)
            except OSError:
                pass
    for listener, _path in listeners:
        listener.close()
    # Clean up after ourselves, including the fallback directory when this rig had
    # to create it: the retired design leaked one of these per root (R1-5), and a
    # test that reproduces the leak must not add to it.
    for _listener, path in listeners:
        try:
            path.unlink()
        except OSError:
            pass
        if path.parent != natural_dir:
            try:
                path.parent.rmdir()
            except OSError:
                pass
    out.write_text(json.dumps(report))
    """)


def test_an_impostor_listener_receives_no_capability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R1-1: a same-uid listener on the retired path must get nothing.

    Against the first revision this test FAILS: ``launch._spawn_runtime`` connects
    to whatever is listening, sends it the child end of the capability handoff and
    calls ``remember_operator_cap`` with the LISTENER'S pid — so the listener holds
    the value the console will accept for authority-increasing requests, and the
    console has bound that value to it (issue #1310). Here the same attempt is
    made against the current module and the listener must come away with neither.
    """
    from local_operator.session.runtime import launch as launch_module

    root = tmp_path / "cfg"
    root.mkdir()
    report = tmp_path / "impostor.json"
    ready = tmp_path / "impostor-ready"
    errors = tmp_path / "impostor.err"
    impostor = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
        [sys.executable, "-c", _IMPOSTOR, str(root), str(report), str(ready)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        # Kept, not discarded: the only thing that makes an early exit from this
        # rig diagnosable is its own traceback.
        stderr=errors.open("wb"),
    )
    try:
        deadline = time.monotonic() + 20
        while not ready.exists():
            why = errors.read_text() if errors.exists() else ""
            assert impostor.poll() is None, f"the impostor could not bind: {why}"
            assert time.monotonic() < deadline, f"the impostor never bound: {why}"
            time.sleep(0.02)

        approval.reset_operator_caps_for_tests()
        monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
        # THE ROOT THE ENGAGE USES is the one in the PROCESS environment: this is
        # the isolated root a real engage would carry, and it is what decides which
        # rendezvous path the first revision would have consulted. Without it the
        # attempt goes looking under the suite's own config dir, finds nothing and
        # the test passes for the wrong reason — measured.
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
        # ``raising=False``: the first revision had no per-process warm state to
        # clear (it discovered a socket by path), and this test must RUN against
        # that revision rather than error out in setup — its assertions are the
        # reproduction.
        monkeypatch.setattr(standby, "_WARM", [None], raising=False)
        handoffs: list[_FakeHandoff] = []

        def fake_handoff() -> _FakeHandoff:
            made = _FakeHandoff()
            handoffs.append(made)
            return made

        class _Child:
            pid = 99999

            def poll(self) -> None:
                return None

        monkeypatch.setattr(launch_module, "open_operator_cap_handoff", fake_handoff)
        monkeypatch.setattr(launch_module, "spawn_disclaimed", lambda argv, **kw: _Child())
        process = launch_module._spawn_runtime("sess-thief1", str(root), defer_materialise=True)
        capture = getattr(process, "lop_capture_path", None)
        if capture is not None:
            capture.unlink(missing_ok=True)

        # The listener's own account: it was never connected to, so nothing of
        # this session's spawn — least of all a descriptor — reached it.
        assert impostor.wait(timeout=40) == 0
        seen = json.loads(report.read_text())
        # EVERY retired candidate was bound and none was reached: nothing of this
        # session's spawn, least of all a descriptor, travelled anywhere.
        assert seen["bound"] and all(p.endswith("standby.sock") for p in seen["bound"]), seen
        assert seen["connections"] == 0, seen
        assert seen["cap_len"] == 0, seen
        # And the console never bound a capability to it. This is the assertion
        # that fails on the first revision, where the listener's pid was recorded.
        assert approval.operator_cap_for(impostor.pid) is None
        assert approval.operator_cap_for(99999) is not None, "the cold child got no capability"
        assert isinstance(process, _Child)
    finally:
        if impostor.poll() is None:
            impostor.kill()
            impostor.wait(timeout=10)
        approval.reset_operator_caps_for_tests()


def test_a_failed_adoption_does_not_reuse_the_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R1-4: the cold fallback must get a FRESH handoff, not the attempted one.

    If it reused it, two processes would hold one socketpair: whichever reads the
    32 bytes first wins, lease arbitration then decides which SURVIVES, and the
    survivor can be the one without the capability — an authority-increasing
    request would be refused for the whole session.
    """
    from local_operator.session.runtime import launch as launch_module

    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "adoption_possible", lambda: True)
    monkeypatch.setattr(standby, "try_adopt", lambda *a, **k: None)
    monkeypatch.setattr(standby, "reset_for_tests", lambda: None)
    approval.reset_operator_caps_for_tests()

    handoffs: list[_FakeHandoff] = []

    def fake_handoff() -> _FakeHandoff:
        made = _FakeHandoff()
        handoffs.append(made)
        return made

    passes: dict[str, Any] = {}

    class _Child:
        pid = 99998

        def poll(self) -> None:
            return None

    def fake_popen(argv: list[str], **kwargs: Any) -> _Child:
        passes["pass_fds"] = kwargs.get("pass_fds")
        return _Child()

    monkeypatch.setattr(launch_module, "open_operator_cap_handoff", fake_handoff)
    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_popen)
    process = launch_module._spawn_runtime("sess-fresh1", str(tmp_path), defer_materialise=True)
    capture = getattr(process, "lop_capture_path", None)
    if capture is not None:
        capture.unlink(missing_ok=True)
    try:
        # Two handoffs were built and populated exactly once each: the attempt's
        # was closed WITHOUT the capability in it, the cold path's got it.
        assert len(handoffs) == 2
        attempted, used = handoffs
        assert attempted.delivered == [] and attempted.closed
        assert used.delivered and used.closed
        assert passes["pass_fds"] == used.pass_fds
        assert approval.operator_cap_for(99998) is not None
    finally:
        approval.reset_operator_caps_for_tests()


# ---------------------------------------------------------------------------
# A real standby process, with the warm stubbed
# ---------------------------------------------------------------------------

#: Runs the real ``standby.main()`` with ``_warm`` replaced and the scheduler band
#: left alone, so everything between the inherited descriptor and the runtime
#: entry point is production code. ``--probe`` makes it report what the adopted
#: process actually holds instead of running the runtime; without it the REAL
#: ``_become_runtime`` runs, which is what the loud-failure test needs.
_STANDBY_DRIVER = textwrap.dedent("""
    import json, os, subprocess, sys
    from pathlib import Path
    from local_operator.session.runtime import standby
    standby._warm = lambda: None
    if "--probe" in sys.argv:
        out = Path(os.environ["STANDBY_PROBE_OUT"])
        def become(fd):
            cap = b""
            if fd is not None and fd >= 0:
                cap = os.read(fd, 64)
                os.close(fd)
            ps = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(os.getpid())],
                                capture_output=True, text=True).stdout.strip()
            out.write_text(json.dumps({
                "pid": os.getpid(), "cap": cap.hex(), "cwd": os.getcwd(), "ps": ps,
                "env": {k: v for k, v in os.environ.items() if k.startswith(("LOP_", "PROBE_"))},
                "boots": sorted(
                    p.name
                    for p in Path(
                        os.environ["LOCAL_OPERATOR_CONFIG_DIR"]
                    ).glob("run/host/*.json")
                ),
            }))
            return 0
        standby._become_runtime = become
    sys.exit(standby.main())
    """)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = tmp_path / "cfg"
    config.mkdir()
    (config / "config.yml").write_text("values: {}\n", encoding="utf-8")
    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    return config


#: A warming CONSOLE, which is not the same thing as a standby: this process calls
#: ``enable_warming`` for a slot and then HOLDS it (the test kills it to release).
#: Two of these on one root is QA's d2 measurement; the cap is what replaced the
#: three spares it produced.
_CONSOLE_DRIVER = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path

    from local_operator.session.runtime import standby

    root = Path(sys.argv[1])
    slot = sys.argv[2]
    out = Path(sys.argv[3])
    budget = float(sys.argv[4])
    os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(root)
    os.environ.pop(standby.DISABLE_ENV, None)
    standby.enable_warming(root, daemon=(slot == standby.SLOT_DAEMON))
    # ASK, do not infer. The claim is idempotent for a slot this process already
    # holds, so claiming here answers "did this console get the slot?" synchronously
    # whatever the warming thread is doing — a LOSER must not have to wait out a
    # grace window to learn an outcome decided in milliseconds, and a grace window
    # tuned on an idle host is wrong on a busy one (measured: a 5 s window passed
    # under ``-n0`` and failed under ``-n 2``).
    won = bool(standby._take_slot(root, slot))
    warmed = False
    if won:
        deadline = time.monotonic() + budget
        while time.monotonic() < deadline:
            pool = standby._POOL
            warm = pool[0] if pool else None
            warmed = bool(warm is not None and warm.alive() and standby.adoption_possible())
            if warmed:
                break
            time.sleep(0.2)
    spare = standby._POOL[0] if standby._POOL else None
    out.write_text(json.dumps({
        "pid": os.getpid(),
        "slot": slot,
        "slot_held": won and slot in standby._SLOTS,
        "warmed": warmed,
        "spare_pid": spare.proc.pid if spare is not None else None,
    }))
    # Alive until the test kills this process: the slot is held for exactly as long
    # as this process lives, which is the mechanism under test. BOUNDED, though —
    # a run that is interrupted (a timeout, a killed pytest: the fixture's reaper
    # does not run) must not leave a warming console holding a slot on this machine
    # forever. Measured before this bound existed: four of these outlived an
    # interrupted run by 21-23 minutes, still holding the root's slots.
    deadline = time.monotonic() + budget + 120.0
    while time.monotonic() < deadline:
        time.sleep(0.5)
""")


class _Console:
    """One warming console process, and the report it wrote about its own spare."""

    def __init__(self, proc: subprocess.Popen[bytes], report: Path, slot: str) -> None:
        self.proc = proc
        self.report = report
        self.slot = slot

    def result(self, timeout: float = 90.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.report.exists():
                text = self.report.read_text(encoding="utf-8")
                if text:
                    return json.loads(text)
            assert self.proc.poll() is None, f"console exited rc={self.proc.returncode}"
            time.sleep(0.2)
        raise AssertionError("console never reported")


def _warm_console(
    root: Path, tmp_path: Path, started: dict[str, Any], slot: str, name: str
) -> _Console:
    """Start a console that warms ``slot`` on ``root`` and reports what it got."""
    report = tmp_path / f"console-{name}.json"
    proc = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
        [sys.executable, "-P", "-c", _CONSOLE_DRIVER, str(root), slot, str(report), "90"],
        executable=sys.executable,
        env=_base_env(root, tmp_path / f"probe-{name}.json"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    console = _Console(proc, report, slot)
    started["made"].append(console)
    return console


def _live(pid: int) -> bool:
    """Is ``pid`` alive? ``kill(pid, 0)`` is the kernel's own probe, no table read."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but not ours to signal: never "dead". Cannot happen for our own
        # children, and treating it as alive keeps the failure mode honest.
        return True
    return True


def _reported_spare(report: dict[str, Any]) -> int | None:
    """The spare THIS console warmed, from its own report — no process table.

    BY CONSTRUCTION INSTEAD OF BY SCAN (agent review round 7). The previous helper
    counted ``ps -eo pid=,ppid=,command=`` rows whose ``command`` column contained
    ``standby.STANDBY_MODULE``, and procps TRUNCATES that column to the terminal width
    (80 columns when stdout is not a terminal): on Linux a long absolute interpreter
    path cut the module name off, the substring never matched, and every count read 0 —
    ``assert 0 == 1`` on this very cell with ``warmed is True`` on the line above. macOS
    does not truncate, so a macOS-only review could not see it; ``ubuntu-latest`` is the
    only job where this suite runs on procps.

    Nothing about the cap needs a table scan. The console forked the spare and holds a
    descriptor to it, so it reports the pid it started; the count below is the number of
    distinct reported pids that are still alive, which is width-independent by
    construction.
    """
    pid = report.get("spare_pid")
    # ``bool`` is an ``int`` in Python, so ``isinstance(True, int)`` would accept a JSON
    # ``true`` where a pid belongs and then probe pid 1 (round 8, N-1).
    if isinstance(pid, int) and not isinstance(pid, bool) and _live(pid):
        return pid
    return None


def _clear_module_state() -> None:
    """Put the standby module back to "no spare, not warming, no slots held".

    A pytest worker runs many cells in ONE process, so module state is shared
    between them: the slot cells below claim descriptors and enable warming, and a
    cell that leaves either behind makes the NEXT cell fail for its predecessor's
    reason (measured: three cells failed that way in a ``-n 2`` run before this
    existed). Deliberately not ``reset_for_tests``: that retires a tracked standby,
    and these cells leave no real one to retire.
    """
    from local_operator.session.runtime import standby

    standby._POOL.clear()
    standby._WARMING[0] = False
    standby._ATTEMPTS[0] = 0
    standby._NEXT_AT[0] = 0.0
    standby._release_slots()


@pytest.fixture
def clean_slots():
    """Clean module state on the way IN and OUT, for every cell that takes a slot."""
    _clear_module_state()
    yield
    _clear_module_state()


def _point_config_dir_at(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Make ``config_dir()`` answer ``root`` — the guard ``ensure_warm`` checks first.

    Without this the two tests below would pass for the wrong reason: the suite
    redirects ``HOME`` and clears ``LOCAL_OPERATOR_CONFIG_DIR``, so ``config_dir()``
    answers the test's scratch home and ``ensure_warm`` returns before it reaches
    the slot at all. (That also means the pre-existing ``ensure_warm`` cells in this
    file assert on a call that never happens; noted, not fixed here — their subject
    is the early return, which is real.)
    """
    import local_operator.paths as paths

    monkeypatch.setattr(paths, "config_dir", lambda *args, **kwargs: root)


def test_an_unwritable_run_directory_denies_the_slot(
    root: Path, monkeypatch: pytest.MonkeyPatch, clean_slots: None
) -> None:
    """M3-1: a cap that vanishes when the disk is full is not a cap.

    ``_take_slot`` used to return ``True`` on any ``OSError``, so with a ``run/``
    that cannot be created or written — a read-only home, ``ENOSPC`` (this host hit
    100% twice in one day), ``EMFILE`` — the lock was never taken and two consoles
    on ONE root both warmed, i.e. the cap silently stopped applying on exactly the
    roots under pressure. Reproduced by the round-3 review as ``chmod 0o500
    root/run`` → two spares, no lock file. Cold is the correct answer: "cannot
    express the cap here" and "do not warm here" are the same answer.
    """
    from local_operator.session.runtime import standby

    _point_config_dir_at(monkeypatch, root)
    (root / "run").mkdir(exist_ok=True)
    (root / "run").chmod(0o500)
    try:
        assert standby._take_slot(root, standby.SLOT_TUI) is False
        assert standby._SLOTS == {}, "a denied slot must not be recorded as held"
        # ...and the console therefore warms nothing: this is the failure the
        # reviewer measured as "2 spares on ONE root, both reporting slot_held=False".
        spawned: list[Any] = []
        monkeypatch.setattr(standby, "_spawn_standby", lambda *a, **k: spawned.append(a))
        monkeypatch.setattr(standby, "_WARMING", [True])
        standby.ensure_warm(root, sys.executable)
        assert spawned == [], "a console that could not take the slot warmed anyway"
    finally:
        (root / "run").chmod(0o700)


def test_the_slot_key_is_the_root_and_the_slot(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_slots: None
) -> None:
    """m3-1: the key carries the root, because the invariant is per ROOT.

    Keyed by slot alone the dict was only right by accident: ``ensure_warm``
    refuses any root that is not ``config_dir()`` today, so one process never held
    two roots' slots at once. An isolated-root session is the case the per-root
    scoping exists for, and the key now says so.
    """
    from local_operator.session.runtime import standby

    other = tmp_path / "other-root"
    (other / "run").mkdir(parents=True)
    monkeypatch.setattr(standby, "_WARMING", [True])
    assert standby._take_slot(root, standby.SLOT_TUI) is True
    assert standby._take_slot(other, standby.SLOT_TUI) is True, "one root's slot blocked another's"
    assert standby._take_slot(root, standby.SLOT_TUI) is True, "re-claiming is idempotent"
    assert sorted(key[0] for key in standby._SLOTS) == sorted({str(root), str(other)})


def test_a_failed_spawn_gives_the_slot_back(
    root: Path, monkeypatch: pytest.MonkeyPatch, clean_slots: None
) -> None:
    """m3-2: a claim that produced no spare is a win nobody gets.

    The claim is taken before the fork, so if ``_spawn_standby`` raises, the console
    used to hold the root's only slot with nothing to offer — for the life of the
    process, because ``_SLOTS`` is per process and nothing else releases it. The
    count is then "at most one spare per slot, exactly one holder", which is what
    the code now does rather than what the prose claimed.
    """
    from local_operator.session.runtime import standby

    _point_config_dir_at(monkeypatch, root)
    standby._WARMING[0] = True

    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("no fork for you")

    monkeypatch.setattr(standby, "_spawn_standby", explode)
    standby.ensure_warm(root, sys.executable)
    assert standby._SLOTS == {}, "the failed spawn kept the root's only slot"
    # ...and the release is real, which is the part that matters: the next claim
    # succeeds. Claimed directly rather than by spawning again, so this cell leaves
    # no child and no tracked standby for the next cell in this worker to trip on.
    assert standby._take_slot(root, standby.SLOT_TUI) is True
    assert (str(root), standby.SLOT_TUI) in standby._SLOTS


def test_a_failed_second_spawn_keeps_the_slot_while_a_spare_lives(
    supervisor_harness: Any,
) -> None:
    """M2 (agent review round 1): release the slot only when the pool is EMPTY.

    The m3-2 rationale — "a slot held by a console with no spare is a win nobody
    gets" — is exactly the empty case. At depth 2 with a live spare in hand the
    slot is doing its job; releasing it lets another console win the cap and warm
    beside a holder that already has a spare.
    """
    from local_operator.session.runtime import standby

    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("no fork for you")

    # (a) empty pool: the m3-2 release still happens.
    empty = supervisor_harness(role=standby.SLOT_DAEMON)
    assert standby._take_slot(empty.root, standby.SLOT_DAEMON) is True
    empty.monkeypatch.setattr(standby, "_spawn_standby", explode)
    standby._spawn_one(empty.root, standby.SLOT_DAEMON)
    assert (
        str(empty.root),
        standby.SLOT_DAEMON,
    ) not in standby._SLOTS, "a claim that produced no spare must go back"

    # (b) a live spare in the pool: the second spawn fails, the slot STAYS, and
    #     the failure is still scheduled as a retry.
    held = supervisor_harness(role=standby.SLOT_DAEMON)
    assert standby._take_slot(held.root, standby.SLOT_DAEMON) is True
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) > 1:
            raise OSError("no fork for you")
        return held.stub_spawn(*args, **kwargs)

    held.monkeypatch.setattr(standby, "_spawn_standby", flaky)
    standby._spawn_one(held.root, standby.SLOT_DAEMON)
    assert len(standby._POOL) == 1, "the first spawn did not land"
    standby._spawn_one(held.root, standby.SLOT_DAEMON)
    assert (
        str(held.root),
        standby.SLOT_DAEMON,
    ) in standby._SLOTS, "a failed second spawn released a slot that still has a live spare"
    assert standby._NEXT_AT[0] > held.clock, "the failed spawn did not schedule a retry"


def test_one_spare_per_root_per_slot_however_many_consoles(
    root: Path, tmp_path: Path, started: dict[str, Any], clean_slots: None
) -> None:
    """Agent review round 3: the COUNT is capped, and a console that loses goes cold.

    Before this, three consoles on one root warmed three spares at ~145 MB each
    (QA's d2), which is the memory cost the operator's constraint existed to avoid.
    One spare cannot be shared between consoles — it is a private descriptor to a
    child of exactly one console, and a rendezvous path between two same-uid
    processes is the escalation R1-1 proved — so the cap is an ``flock`` slot per
    root, held for the life of the console and released by the KERNEL when it dies.
    """
    first = _warm_console(root, tmp_path, started, standby.SLOT_TUI, "a")
    first_spare = _reported_spare(first.result())
    assert first.result()["warmed"] is True
    assert first_spare is not None, "the console that won the slot has no live spare"
    # ...and it IS the standby module, not merely some live pid (round 8, M-2): the pid
    # above proves a child exists, this proves which one. ``-ww`` is mandatory for the
    # reason the rest of this PR learned — procps truncates this column at the terminal
    # width, and the module name sits past column 80 in a real row.
    spare_command = subprocess.run(
        ["ps", "-ww", "-o", "command=", "-p", str(first_spare)],
        capture_output=True,
        text=True,
    ).stdout
    assert (
        standby.STANDBY_MODULE in spare_command
    ), f"the console's live child is not the standby module: {spare_command.strip()[:120]!r}"

    second = _warm_console(root, tmp_path, started, standby.SLOT_TUI, "b")
    loser = second.result()
    assert (
        loser["slot_held"] is False and loser["warmed"] is False
    ), "the TUI slot was already taken"
    assert _reported_spare(loser) is None, "a console that lost the slot spawned anyway"

    # The daemon's slot is the OTHER one: the desktop surface never competes with a
    # TUI, which is why the cap is two rather than one.
    daemon = _warm_console(root, tmp_path, started, standby.SLOT_DAEMON, "c")
    daemon_spare = _reported_spare(daemon.result())
    assert daemon.result()["warmed"] is True
    assert daemon_spare is not None, "the daemon console has no live spare"

    # A third spare is impossible, not merely discouraged: there is no slot left.
    third = _warm_console(root, tmp_path, started, standby.SLOT_TUI, "d")
    assert third.result()["warmed"] is False
    # EXACTLY TWO, one per slot, and a third console adds nothing — asserted as the UNION
    # of all three consoles' spares. It used to be two lines, and the second of them could
    # never fire on its own: a third spare implies ``warmed is True``, so the line above
    # is what fails first and the spare check was redundant coverage (round 8, N-2).
    assert (
        len({first_spare, daemon_spare, _reported_spare(third.result())} - {None}) == 2
    ), "the three consoles do not hold exactly two distinct spares"

    # Kernel-released on death, which is what ``flock`` buys over a pid file: kill
    # the TUI slot's owner and the slot is free immediately, with no stale owner to
    # misread and no cleanup path that can be missed.
    first.proc.terminate()
    first.proc.wait(timeout=60)
    fourth = _warm_console(root, tmp_path, started, standby.SLOT_TUI, "e")
    assert fourth.result()["warmed"] is True, "the slot did not come back after its owner died"
    fourth_spare = _reported_spare(fourth.result())
    assert fourth_spare is not None, "the re-warmed console has no live spare"
    assert fourth_spare != daemon_spare, "the re-warm reused the other slot's spare"


class _Standby:
    """One driver process plus the console's end of its private channel."""

    def __init__(self, proc: subprocess.Popen[bytes], sock: socket.socket, root: Path) -> None:
        self.proc = proc
        self.sock = sock
        self.root = root
        #: The number of the descriptor this child was started with (set by
        #: :func:`_start`); the capability is moved onto it at handover.
        self.standby_fd = -1
        #: The console's own end of this standby's capability handoff.
        self._cap_fd: tuple[int, int] = (0, 0)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def ready(self, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        self.sock.settimeout(0.1)
        while time.monotonic() < deadline:
            assert self.proc.poll() is None, f"standby exited early rc={self.proc.returncode}"
            try:
                byte = self.sock.recv(1)
            except (TimeoutError, socket.timeout):
                continue
            if byte == standby._READY:
                return
            raise AssertionError(f"standby reported {byte!r}")
        raise AssertionError("standby never warmed")

    def request(self, **overrides: Any) -> dict[str, Any] | None:
        """One adoption attempt, framed exactly as ``try_adopt`` frames it."""
        (self.root / "capture.log").touch()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CMUX_", "LOP_", "HERDR_"))}
        # The root, exactly as an isolated production engage carries it: the
        # child's identity comes from this environment (``paths.config_dir``).
        env["LOCAL_OPERATOR_CONFIG_DIR"] = str(self.root)
        env.update(
            {
                "LOP_MOBILE_CHILD_RESUME": "abcdef123456",
                "LOP_MOBILE_CHILD_CWD": str(self.root),
                "PROBE_ONLY_IN_REQUESTER": "yes",
            }
        )
        env.update(overrides.pop("env", {}))
        payload = {
            "op": "adopt",
            "interpreter": str(overrides.pop("interpreter", sys.executable)),
            "root": str(overrides.pop("root", self.root)),
            "env": env,
            "cwd": str(self.root),
            "capture": str(overrides.pop("capture", self.root / "capture.log")),
            "has_cap_fd": bool(overrides.pop("has_cap_fd", True)),
        }
        body = json.dumps(payload).encode()
        payload_bytes = len(body).to_bytes(4, "big") + body
        self.sock.settimeout(5.0)
        # ONE message, exactly as ``try_adopt`` sends it: the frame and the
        # descriptor together, so the child's first ``recv_fds`` gets both.
        socket.send_fds(self.sock, [payload_bytes], [overrides.pop("cap_fd", self._cap_fd[0])])
        try:
            return _read_frame(self.sock)
        except (TimeoutError, socket.timeout):
            return None

    #: The child end of this standby's own capability handoff, replaced per use.
    _cap_fd: tuple[int, int] = (0, 0)
    #: The handoff's own sockets, kept alive for the test's lifetime: a fileno whose
    #: socket has been collected is a closed descriptor, which is what made the
    #: first draft of this harness fail with ``EBADF``.
    _handoff: tuple[socket.socket, socket.socket] | None = None


def _read_frame(sock: socket.socket) -> dict[str, Any]:
    """One length-prefixed reply. EOF raises, so a dead child cannot spin this."""
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            raise ConnectionError("the standby closed the channel")
        header += chunk
    size = int.from_bytes(header, "big")
    body = b""
    while len(body) < size:
        chunk = sock.recv(size - len(body))
        if not chunk:
            raise ConnectionError("the standby closed the channel")
        body += chunk
    return json.loads(body.decode())


@pytest.fixture
def started(tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Track every driver this test starts, and reap them by exact pid.

    Both kinds come through here: the standby drivers (which hold a socket the test
    closes) and the warming CONSOLE drivers the cap test starts (which hold no
    socket, and keep their slot until this reaps them).
    """
    made: list[Any] = []
    yield {"made": made}
    for item in made:
        if item.proc.poll() is None:
            item.proc.send_signal(signal.SIGTERM)
            try:
                item.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                item.proc.kill()
                item.proc.wait(timeout=10)
        sock = getattr(item, "sock", None)
        if sock is not None:
            sock.close()


def _base_env(root: Path, out: Path) -> dict[str, str]:
    return {
        **{k: v for k, v in os.environ.items() if not k.startswith(("CMUX_", "LOP_", "HERDR_"))},
        "LOCAL_OPERATOR_CONFIG_DIR": str(root),
        "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
        "LOCAL_OPERATOR_NO_DESKTOP_LAUNCH": "1",
        "STANDBY_PROBE_OUT": str(out),
    }


def _start(
    root: Path,
    tmp_path: Path,
    started: dict[str, Any],
    *,
    probe: bool = True,
    label: str = "[standby]",
) -> _Standby:
    """Fork a driver the way ``_spawn_standby`` does: private socketpair, inherited."""
    console_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    argv0 = f"Local Operator {label} id=--------"
    argv = [argv0, "-P", "-c", _STANDBY_DRIVER, standby.STANDBY_FD_FLAG, str(child_end.fileno())]
    if probe:
        argv.append("--probe")
    # The module word production passes with ``-m``, so the adoption rename
    # (in-place, same length) has something to find. The driver's own code has
    # already been handed over by ``-c``; these two words are argv shape only.
    argv += ["-m", standby.STANDBY_MODULE]
    proc = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
        argv,
        executable=sys.executable,
        env=_base_env(root, tmp_path / "probe.json"),
        pass_fds=(child_end.fileno(),),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    item = _Standby(proc, console_end, root)
    #: The descriptor number this child was STARTED with — where ``_commit_adoption``
    #: moves the capability, so the row ``ps`` shows names the descriptor the runtime
    #: really reads. Recorded before the parent's end is closed.
    item.standby_fd = child_end.fileno()
    child_end.close()
    # A fresh capability handoff for this standby, whose child end is sent by
    # SCM_RIGHTS on each request — exactly what the spawn path passes.
    item._handoff = _new_handoff()
    item._cap_fd = (item._handoff[0].fileno(), item._handoff[1].fileno())
    started["made"].append(item)
    return item


def _new_handoff() -> tuple[socket.socket, socket.socket]:
    """One capability handoff. The SOCKETS are returned, not their numbers: a
    fileno whose socket has been collected is a closed descriptor (EBADF)."""
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)


def _wait_json(path: Path, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while not path.exists() or not path.read_text():
        assert time.monotonic() < deadline, "adopted process never reported"
        time.sleep(0.02)
    return json.loads(path.read_text())


def test_adoption_hands_over_the_whole_spawn(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    out = tmp_path / "probe.json"
    item = _start(root, tmp_path, started)
    # A fresh socketpair standing in for the console's capability handoff.
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    item._cap_fd = (reader.fileno(), writer.fileno())
    item.ready()

    # INVISIBLE before adoption: no census row, no record, no boot record.
    assert item.pid not in {p.pid for p in reclaim.runtime_processes()}
    assert not (root / HOST_RUN_DIRNAME).exists()
    assert not (root / "sessions").exists()

    reply = item.request()
    writer.sendall(b"\x07" * 32)
    writer.close()
    assert reply is not None and reply["ok"] is True and reply["pid"] == item.pid
    report = _wait_json(out)

    # The capability travelled on the passed descriptor, byte for byte.
    assert report["cap"] == ("07" * 32)
    # The requester's environment replaced the warmer's, WHOLE.
    assert report["env"]["LOP_MOBILE_CHILD_RESUME"] == "abcdef123456"
    assert report["env"]["PROBE_ONLY_IN_REQUESTER"] == "yes"
    # ...and ps now names a runtime of that session, which the census counts.
    assert f"-m {RUNTIME_MODULE}" in report["ps"]
    assert "[session] id=abcdef12" in report["ps"]
    # ...and the row is LITERALLY a cold child's (agent review round 2, nit): the
    # flag a fork appends, over the descriptor number this process was started
    # with, with the capability moved onto that number — so the word in the row and
    # the descriptor the runtime reads are the same statement.
    assert f"{approval.OPERATOR_FD_FLAG} {item.standby_fd} " in report["ps"], report["ps"]
    assert reclaim.parse_process_row(f"1 1 01:00 00:01 {report['ps']}") is not None
    # R1-3: the boot record exists BEFORE construction, so the sweep can date and
    # attribute this process from the instant it starts building a session.
    # The boot record is named by PID (``registry.publish``), and it is written
    # BEFORE construction: that is what gives the sweep a session id and a fresh
    # age for a process whose interpreter is minutes older than its session.
    assert f"{item.pid}.json" in report["boots"], report["boots"]
    fleet = reclaim.read_fleet(root)
    assert fleet.boots[item.pid]["session_id"] == "abcdef123456"
    assert fleet.boot_starts[item.pid] > 0
    assert item.proc.wait(timeout=30) == 0


def test_the_adopted_row_carries_the_cold_childs_flag() -> None:
    """The flag the row names must be the one a cold child is given.

    The row identity above is only truthful while the two constants agree, and they
    are two literals in two modules: ``_commit_adoption`` cannot rename the word
    (``_rename_argv`` rewrites in place and ``--standby-fd`` is 12 bytes against
    ``--operator-fd``'s 13 — the mismatch that produced the review's nit), so the
    standby is STARTED with the operator flag and the capability is moved onto that
    descriptor number. Drift here would silently give an adopted runtime a row
    naming a descriptor nothing will ever read.
    """
    assert standby.STANDBY_FD_FLAG == approval.OPERATOR_FD_FLAG


def test_a_moved_generation_retires_the_standby(tmp_path: Path, monkeypatch) -> None:
    """The one guard an isolated root cannot produce end to end.

    ``generation-moved`` compares the interpreter a COLD spawn would use now
    (``update.current_interpreter``) against this process's own venv. In a test
    tree that resolution is ``None`` — which is exactly what QA's round-2 rig hit
    when it tried to flip ``current`` (recorded BLOCKED, not passed), so the branch
    would otherwise have no test at all. Pinned here at the predicate, including
    the ``None`` case that every worktree and every test root takes: no generation
    layout means NOT stale, or the feature would retire its spare in every dev
    checkout.
    """
    from local_operator import update
    from local_operator.session.runtime.standby import _Warmth

    config = tmp_path / "cfg"
    config.mkdir()
    (config / "config.yml").write_text("values: {}\n", encoding="utf-8")
    warmth = _Warmth(config)
    monkeypatch.setattr(update, "current_interpreter", lambda: None)
    assert warmth.stale() == ""
    monkeypatch.setattr(update, "current_interpreter", lambda: str(tmp_path / "other" / "python3"))
    assert warmth.stale() == "generation-moved"


def test_the_young_rung_uses_the_boot_record() -> None:
    """R1-3, the unit half: an old process with a young boot record is YOUNG.

    An adopted runtime's interpreter started up to ``IDLE_REAP_S`` before the
    session it constructs, so its ``ps`` age says "long-lived" while its session is
    seconds old — and the young rung is the one rung that covers the whole
    construction window. Without this, a sweep could signal a runtime that has not
    published yet.
    """
    from local_operator.session.runtime.reclaim import (
        Fleet,
        RuntimeProcess,
        SocketEvidence,
        effective_age,
        verdict,
    )

    now = 1_800_000_000.0
    process = RuntimeProcess(
        pid=4242,
        parent_pid=1,
        age_s=900.0,
        cpu_s=0.0,
        command=f"/usr/bin/python3 -P -m {RUNTIME_MODULE}",
    )
    adopted = Fleet(
        root=Path("/nonexistent-root"),
        records={},
        boots={4242: {"pid": 4242, "session_id": "s1"}},
        viewers=[],
        sockets=SocketEvidence(),
        boot_starts={4242: now - 1.0},
    )
    assert effective_age(process, adopted, now=now) == 1.0
    decision = verdict(process, adopted, min_age_s=300.0, now=now)
    assert decision.refusal == reclaim.REFUSAL_YOUNG, decision
    # A forked runtime has no boot record yet at this point, and keeps the reading
    # the process table gives.
    forked = Fleet(
        root=Path("/nonexistent-root"),
        records={},
        boots={},
        viewers=[],
        sockets=SocketEvidence(),
    )
    assert effective_age(process, forked, now=now) == 900.0
    assert verdict(process, forked, min_age_s=300.0, now=now).refusal != reclaim.REFUSAL_YOUNG


def test_the_standby_exits_when_its_console_goes_away(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    """R1-6: the channel's EOF is the console's death, and it is immediate.

    A standby is detached by design (it must outlive a terminal teardown once it
    is a runtime), so nothing else would end it: without this, a rig that keeps its
    root and its host would keep ~140 MB for the whole idle window.
    """
    item = _start(root, tmp_path, started)
    item.ready()
    assert item.proc.poll() is None
    item.sock.close()
    assert item.proc.wait(timeout=30) == 0


def test_an_adopted_runtime_fails_loudly(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    """R1-2: a construction failure in an ADOPTED runtime is as loud as a forked one.

    Both routes are driven against the same unconfigured root (no provider), and
    both must exit non-zero with the actionable reason in the capture file that
    ``engage_runtime`` reads. The first revision caught the exception, logged it at
    DEBUG and returned 0 with an empty capture, so the user lost the "connect a
    provider" message whenever the candidate that died had been adopted.
    """
    from local_operator.interpreter import SAFE_PATH_FLAG

    def run(capture: Path, adopted: bool) -> tuple[int, str]:
        handle = capture.open("wb")
        if not adopted:
            proc = subprocess.Popen(  # noqa: S603 — fixed argv, no shell
                [sys.executable, SAFE_PATH_FLAG, "-m", RUNTIME_MODULE],
                env={
                    **_base_env(root, tmp_path / "probe.json"),
                    "LOP_MOBILE_CHILD_RESUME": "cold00000001",
                    "LOP_MOBILE_CHILD_CWD": str(root),
                },
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code = proc.wait(timeout=180)
        else:
            item = _start(root, tmp_path, started, probe=False)
            reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            item._cap_fd = (reader.fileno(), writer.fileno())
            item.ready()
            reply = item.request(capture=str(capture))
            assert reply is not None and reply["ok"] is True
            writer.sendall(b"\x07" * 32)
            writer.close()
            code = item.proc.wait(timeout=180)
            item.sock.close()
        handle.close()
        return code, capture.read_text(errors="replace")

    cold = tmp_path / "cold.log"
    adopted = tmp_path / "adopted.log"
    cold_code, cold_text = run(cold, adopted=False)
    adopted_code, adopted_text = run(adopted, adopted=True)

    from local_operator.session.runtime.launch import _spawn_failure_reason

    assert cold_code != 0, "the forked child is expected to fail on an unconfigured root"
    assert adopted_code == cold_code, (adopted_code, cold_code)
    assert cold_text.strip(), "the forked child's reason should be in its capture"
    assert adopted_text.strip(), "an adopted failure left an empty capture (R1-2)"
    # THE PROPERTY THAT MATTERS is not "some text is there" but that the console
    # reads the SAME actionable sentence out of both captures: this is the reader
    # ``engage_runtime`` uses to tell the user "connect a provider" rather than
    # retrying a generic failure.
    cold_line, cold_action = _spawn_failure_reason(cold)
    adopted_line, adopted_action = _spawn_failure_reason(adopted)
    assert adopted_line == cold_line, (adopted_line, cold_line)
    assert "HostingNotConfiguredError" in adopted_line
    assert adopted_action == cold_action != "", (adopted_action, cold_action)


def test_the_rendezvous_directory_is_never_created(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    """R1-5, and the reason it is structural: no path exists to leave behind.

    The first revision put a fallback rendezvous directory under ``$TMPDIR``
    (``lop-standby-<uid>-<digest>``) for any root too deep for ``sun_path`` — every
    ``tmp_path`` on this machine — unlinked the socket but never the directory, and
    left one per root.
    """
    tmpdir = tmp_path / "tmpdir"
    tmpdir.mkdir()
    before = sorted(p.name for p in tmpdir.iterdir())
    item = _start(root, tmp_path, started)
    item.ready()
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    item._cap_fd = (reader.fileno(), writer.fileno())
    assert item.request() is not None
    writer.sendall(b"\x07" * 32)
    writer.close()
    item.proc.wait(timeout=30)
    assert sorted(p.name for p in tmpdir.iterdir()) == before == []
    # ``run/host`` is the boot record this adoption wrote on purpose (R1-3); what
    # must not exist is the retired rendezvous directory beside it.
    assert not (root / "run" / RETIRED_RENDEZVOUS[0]).exists()
    if (root / "run").exists():
        assert sorted(p.name for p in (root / "run").iterdir()) == ["host"]


@pytest.mark.parametrize("what", ["config", "tree"])
def test_a_moved_input_refuses_and_retires_the_standby(
    what: str, root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    item = _start(root, tmp_path, started)
    item.ready()
    target = Path(standby.__file__)
    st = target.stat()
    if what == "config":
        # The product's own writer shape: a replace, i.e. a new inode.
        fresh = root / "config.yml.new"
        fresh.write_text("values: {hosting: other}\n", encoding="utf-8")
        os.replace(fresh, root / "config.yml")
    else:
        # A loaded module of THIS tree moved: bump the mtime of a file the
        # standby imported (``standby.py`` itself), then put it back.
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    try:
        reply = item.request()
        assert reply is not None and reply["ok"] is False, reply
        # Stale, so it leaves rather than waiting: nothing will ever adopt it.
        assert item.proc.wait(timeout=30) == 0
    finally:
        if what == "tree":
            os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_a_declined_request_does_not_retire_the_consoles_spare(
    root: Path, tmp_path: Path, started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 2, Q2-2 — the console side of a decline, which the test above does not reach.

    The test above proves the STANDBY keeps waiting; this one proves its console does
    not kill it on the way out. ``try_adopt``'s ``finally`` retired the spare whenever
    ``adopted is None``, which is exactly the case a decline produces (a foreign venv,
    a differing warm-sensitive environment), and it set ``consumed`` first so nothing
    re-warmed either: measured twice by QA, a decline cost the console the spare its
    own host had paid ~145 MB for. A decline must leave the socket, the tracking entry
    and the child all in place, because the next engage is supposed to ask it again.
    """
    item = _start(root, tmp_path, started)
    item.ready()
    warm = standby._Standby(item.proc, item.sock, root)
    warm.ready = True
    monkeypatch.setattr(standby, "_POOL", [warm])
    retired: list[Any] = []
    monkeypatch.setattr(standby, "_retire", lambda candidate: retired.append(candidate))
    (root / "capture.log").touch()
    adopted = standby.try_adopt(
        root,
        # A venv the standby did not warm under: the standby's own decline, the case
        # QA measured, rather than a torn channel or a dead child.
        str(tmp_path / "other" / "bin" / "python3"),
        {"LOP_MOBILE_CHILD_RESUME": "abcdef123456"},
        root / "capture.log",
        None,
    )
    assert adopted is None
    assert retired == [], "a decline must not retire the spare"
    assert warm.declines == 1, "the decline is counted against this spare"
    assert warm in standby._POOL, "a declined spare is still this console's spare"
    assert item.proc.poll() is None, "the child must still be alive and waiting"


def test_a_differing_requester_is_declined_and_the_standby_keeps_waiting(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    item = _start(root, tmp_path, started)
    item.ready()
    reply = item.request(env={"LANG": "xx_XX.WEIRD-8"})
    assert reply is not None and reply["ok"] is False, reply
    other_venv = tmp_path / "other" / "bin" / "python3"
    reply = item.request(interpreter=str(other_venv))
    assert reply is not None and reply["ok"] is False, reply
    # Declined, not retired: it still serves a matching requester.
    assert item.proc.poll() is None


#: Runs the REAL warm in a fresh interpreter, then builds a session the way an
#: adopted runtime does, and reports what each half touched.
_REAL_WARM_DRIVER = textwrap.dedent("""
    import asyncio, json, os, sys

    read, opened = set(), []
    lookup = type(os.environ).__getitem__

    def recorded(self, key):
        read.add(key)
        return lookup(self, key)

    root = os.environ["LOCAL_OPERATOR_CONFIG_DIR"]

    def audit(event, args):
        if event in ("open", "sqlite3.connect") and str(args[0]).startswith(root):
            opened.append(str(args[0]))

    sys.addaudithook(audit)
    type(os.environ).__getitem__ = recorded
    from local_operator.session.runtime import standby

    standby._warm()
    type(os.environ).__getitem__ = lookup
    compared = standby._warm_sensitive(dict.fromkeys(read, ""))
    report = {
        "opened": list(opened),
        "uncompared": sorted(k for k in read - set(compared) if k.startswith("LOP_")),
    }
    warmed = set(sys.modules)

    async def build():
        from local_operator.session.runtime.serving import spawn_owned_session

        handle = await spawn_owned_session(
            asyncio.get_running_loop(), cwd=root, provider="test", model_id="test"
        )
        report["late"] = sorted(set(sys.modules) - warmed)
        await handle.dispose()

    asyncio.run(build())
    print("REPORT" + json.dumps(report))
    """)


@pytest.fixture(scope="module")
def real_warm(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    home = tmp_path_factory.mktemp("real-warm")
    root = home / ".local-operator"
    root.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CMUX_", "LOP_", "HERDR_"))}
    env.update(HOME=str(home), LOCAL_OPERATOR_CONFIG_DIR=str(root))
    done = subprocess.run(  # noqa: S603 — fixed argv, no shell
        [sys.executable, "-c", _REAL_WARM_DRIVER],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("REPORT")]
    assert lines, done.stderr[-2000:]
    return json.loads(lines[0].removeprefix("REPORT"))


def test_the_warm_covers_what_an_adopted_boot_imports(real_warm: dict[str, Any]) -> None:
    """The heavy imports of a first session are paid by the spare, not by the switch.

    Only the expensive ones are named: a new light module imported late is fine, and
    one of these that construction stops needing passes too.
    """
    heavy = {
        "local_operator.computer_use.tool",
        "local_operator.hub_sync.skill_bundle_storage",
        "local_operator.network.credentials.store",
        "local_operator.plugins.manifest",
        "local_operator.session.runtime.supplements",
    }
    assert heavy.isdisjoint(real_warm["late"]), heavy & set(real_warm["late"])


def test_every_switch_the_warm_latches_is_compared(real_warm: dict[str, Any]) -> None:
    """A ``LOP_*`` name read while warming may be latched, so adoption must compare it."""
    assert real_warm["uncompared"] == []


def test_the_warm_never_opens_the_config_root(real_warm: dict[str, Any]) -> None:
    assert real_warm["opened"] == []


def test_a_requester_with_another_latched_switch_is_declined(
    root: Path, tmp_path: Path, started: dict[str, Any]
) -> None:
    item = _start(root, tmp_path, started)
    item.ready()
    for name in ("LOP_ASK_GATE", "LOP_NO_REPLY", "LOP_SUPPLEMENTS"):
        reply = item.request(env={name: "0"})
        assert reply is not None and reply["ok"] is False, (name, reply)
        assert item.proc.poll() is None


# ---------------------------------------------------------------------------
# The supervisor (design 4.1): invariant P, the dead-end classes S1-S6/S8, and
# the post-adoption trio, driven on a FAKE CLOCK with a stubbed fork.
#
# WHY FAKE CHILDREN AND NOT EARLIER CELLS' REAL DRIVERS: each cell below is one
# transition rule of the schedule, and the observable is the SCHEDULE (the pool
# plus the next-attempt deadline), not a real child's timing. The real children
# live in ``scripts/bench_standby_lifecycle.py``. A real clock here would also be
# the flake this suite's "Timing, flakes" section forbids: the backoff spans
# seconds BY DESIGN, so these cells must own time rather than race it.
# ---------------------------------------------------------------------------


class _FakeProc:
    """The ``Popen`` surface ``_retire``/``alive`` use, with signals recorded.

    ``signals`` is the assertion surface for the dangerous case: an adopted
    spare must NEVER appear here (the revision this replaces SIGTERMed the
    still-live adopted runtime on the next engage).
    """

    _next_pid = 10_000

    def __init__(self) -> None:
        _FakeProc._next_pid += 1
        self.pid = _FakeProc._next_pid
        self.returncode: int | None = None
        self.signals: list[int] = []

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.signals.append(signal.SIGTERM)
        self.returncode = -signal.SIGTERM

    def kill(self) -> None:
        self.signals.append(signal.SIGKILL)
        self.returncode = -signal.SIGKILL

    def wait(self, timeout: float | None = None) -> int:
        return int(self.returncode or 0)


class _FakeSock:
    """The console's end of a standby channel: a scripted byte stream and sends."""

    def __init__(self, handshake: bytes = b"") -> None:
        self.buffer = bytearray(handshake)
        self.sent: list[bytes] = []
        self.closed = False

    def feed(self, data: bytes) -> None:
        self.buffer.extend(data)

    def settimeout(self, value: float | None) -> None:
        pass

    def recv(self, size: int) -> bytes:
        if not self.buffer:
            raise BlockingIOError
        chunk = bytes(self.buffer[:size])
        del self.buffer[:size]
        return chunk

    def sendmsg(self, buffers: Any, ancdata: Any, flags: int = 0, address: Any = None) -> int:
        payload = buffers[0] if isinstance(buffers, (list, tuple)) else buffers
        data = bytes(payload)
        self.sent.append(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


def _framed(payload: dict[str, Any]) -> bytes:
    """One length-prefixed reply, the shape ``_recv`` reads."""
    body = json.dumps(payload).encode("utf-8")
    return len(body).to_bytes(4, "big") + body


@pytest.mark.parametrize("outcome", ["start", "continue", "refused", "idle", "failed"])
def test_phone_standby_only_serves_one_ready_spawn(
    root: Path, monkeypatch: pytest.MonkeyPatch, clean_slots: None, outcome: str
) -> None:
    """No blocking behind a pending fork, cross-surface theft, or automatic refill."""
    _point_config_dir_at(monkeypatch, root)
    # The machine's unrelated load must not decide this lifecycle test.
    monkeypatch.setenv("LOCAL_OPERATOR_ADMISSION_FLOOR_MB", "0")
    entered, release = threading.Event(), threading.Event()
    proc = _FakeProc()
    reply = {"reason": "other-venv"} if outcome == "refused" else {"ok": True}
    sock = _FakeSock(standby._READY + _framed(reply))
    calls = []

    def spawn(directory, interpreter, slot, *, idle_s):
        calls.append((directory, idle_s))
        entered.set()
        assert release.wait(10)
        if outcome == "failed":
            raise OSError("fork unavailable")
        return standby._Standby(cast(Any, proc), cast(Any, sock), directory, slot)

    monkeypatch.setattr(standby, "_spawn_standby", spawn)
    if outcome == "idle":
        monkeypatch.setattr(standby, "_PHONE_IDLE_S", 0.01)
    spare = standby.OnDemandStandby()
    env = {"LOP_MOBILE_CHILD_RESUME": "fixture"}
    try:
        spare.hint()
        assert entered.wait(10)
        spare.hint()
        assert spare.try_adopt(root, sys.executable, env, None, None) is None
        release.set()
        assert spare._worker is not None
        if outcome not in ("idle", "failed"):
            deadline = time.monotonic() + 10
            while not spare.adoption_possible():
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert not standby.adoption_possible()
            if outcome == "start":
                from local_operator.mobile import daemon

                # Real phone watcher: no second spawn, and the adopted process
                # still resolves the readiness-vs-exit race through wait().
                monkeypatch.setattr(daemon, "spawn_disclaimed", lambda *a, **kw: pytest.fail())

                async def watch():
                    loop = asyncio.get_running_loop()
                    exited = loop.create_future()
                    child = await asyncio.to_thread(
                        daemon._spawn_watched_runtime, loop, exited, [], spare=spare, env=env
                    )
                    assert await asyncio.wait_for(exited, 10) == 0
                    return child

                adopted = asyncio.run(watch())
            elif outcome == "continue":
                with spare.for_engage():
                    assert standby.adoption_possible()
                    adopted = standby.try_adopt(root, sys.executable, env, root / "log", 17)
            else:
                adopted = spare.try_adopt(root, sys.executable, env, None, None)
            assert spare.try_adopt(root, sys.executable, env, None, None) is None
            request = json.loads(sock.sent[0][4:])
            assert request["has_cap_fd"] is (outcome == "continue")
            assert request["env"] == env and bool(request["capture"]) is (outcome == "continue")
            if outcome == "refused":
                assert adopted is None
            else:
                assert adopted is not None and adopted.pid == proc.pid
                assert adopted.wait() == 0
        spare._worker.join(10)
        assert not spare._worker.is_alive()
        spare.hint()  # still in the burst cooldown, even after failure
    finally:
        release.set()
        spare.close()
    assert calls == [(root, standby._PHONE_IDLE_S)]
    assert bool(proc.signals) is (outcome in ("idle", "refused"))
    assert not standby._SLOTS and not standby._POOL


@pytest.mark.parametrize("available", [None, 320, 480])
def test_phone_hint_preserves_foreground_headroom(root, monkeypatch, clean_slots, available):
    from local_operator import memory_guard

    _point_config_dir_at(monkeypatch, root)
    monkeypatch.setattr(memory_guard, "_available_memory_mb", lambda _: available)
    monkeypatch.setattr(memory_guard, "_free_swap_mb", lambda _: 0)
    forks = []
    monkeypatch.setattr(standby, "_spawn_standby", lambda *a, **kw: forks.append(a))
    spare = standby.OnDemandStandby()
    spare.hint()
    assert spare._worker is not None
    spare._worker.join(10)
    assert not spare._worker.is_alive() and not forks and not standby._SLOTS
    # 480 MiB fits the foreground floor, but not after a 128 MiB spare.
    assert memory_guard.admission_check("a session runtime").admitted is (available != 320)


@pytest.mark.asyncio
@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("after_reap", [320, 480])
async def test_phone_pressure_reclaims_then_rechecks_before_spawn(
    root, monkeypatch, clean_slots, ready, after_reap
):
    from local_operator import memory_guard
    from local_operator.session.runtime import launch

    _point_config_dir_at(monkeypatch, root)
    proc = _FakeProc()
    parent, child = socket.socketpair()
    started = threading.Event()
    samples = []

    def available(_):
        # Other activity consumed memory since the hint. The standby's 128
        # MiB only makes the difference in the 480 MiB case.
        free = after_reap - (128 if proc.poll() is None else 0) if started.is_set() else 1024
        samples.append(free)
        return free

    def spawn(directory, interpreter, slot, **kw):
        started.set()
        return standby._Standby(cast(Any, proc), parent, directory, slot)

    class ReachedSpawn(Exception):
        pass

    def foreground(*args, **kwargs):
        raise ReachedSpawn

    monkeypatch.setattr(memory_guard, "_available_memory_mb", available)
    monkeypatch.setattr(memory_guard, "_free_swap_mb", lambda _: 0)
    monkeypatch.setattr(standby, "_spawn_standby", spawn)
    monkeypatch.setattr(launch, "_spawn_runtime", foreground)
    spare = standby.OnDemandStandby()
    try:
        spare.hint()
        assert await asyncio.to_thread(started.wait, 10)
        if ready:
            child.sendall(standby._READY)
            async with asyncio.timeout(10):
                while not spare.adoption_possible():
                    await asyncio.sleep(0.005)
        expected = ReachedSpawn if after_reap == 480 else launch.RuntimeStartupError
        with spare.for_engage(), pytest.raises(expected):
            await launch.engage_runtime(
                "cafefeed0123", str(root), launch.WarmErrand(), config_dir=root
            )
        assert samples == [1024, after_reap - 128, after_reap]
        assert proc.signals == [signal.SIGTERM] and not spare.adoption_possible()
        assert not standby._SLOTS
    finally:
        await asyncio.to_thread(spare.close)
        parent.close()
        child.close()


def test_no_descriptor_transport_means_no_adoption(root, monkeypatch):
    monkeypatch.delattr(socket, "send_fds")
    assert standby.disabled()
    sock = _FakeSock()
    warm = standby._Standby(cast(Any, _FakeProc()), cast(Any, sock), root)
    assert standby._exchange_adoption(warm, sys.executable, {}, None, None, 1) is None
    assert not sock.sent


class _SupervisorHarness:
    """A warming console's console-side state, on a clock the test controls.

    Points every module global the supervisor consults (pool, role, root,
    clock, schedule, slots) at fresh objects and stubs the fork, so a cell only
    has to say what a spare does; ``place`` puts a hand-made spare in the pool
    and ``advance`` moves the clock the scheduling steps read.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, root: Path, *, role: str = standby.SLOT_TUI
    ) -> None:
        self.monkeypatch = monkeypatch
        self.root = root
        self.clock = 1_000.0
        self.spawns: list[dict[str, Any]] = []
        self.spares: list[standby._Standby] = []
        # The SUITE runs with standbys disabled (conftest, see
        # ``test_the_suite_runs_with_standbys_disabled``); a cell about the
        # supervisor is a cell about a console that HAS enabled warming.
        monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
        monkeypatch.setattr(standby, "_now", lambda: self.clock)
        monkeypatch.setattr(standby, "_WARMING", [True])
        monkeypatch.setattr(standby, "_ROLE", [role])
        monkeypatch.setattr(standby, "_ROOT", [root])
        monkeypatch.setattr(standby, "_POOL", [])
        monkeypatch.setattr(standby, "_NEXT_AT", [0.0])
        monkeypatch.setattr(standby, "_ATTEMPTS", [0])
        monkeypatch.setattr(standby, "_SLOTS", {})
        monkeypatch.setattr("local_operator.paths.config_dir", lambda: root)
        monkeypatch.setattr(standby, "_spawn_standby", self.stub_spawn)

    def stub_spawn(
        self, root: Path, interpreter: str, slot: str = standby.SLOT_TUI, *, idle_s: Any = None
    ) -> standby._Standby:
        warm = standby._Standby(cast(Any, _FakeProc()), cast(Any, _FakeSock()), root, slot)
        self.spares.append(warm)
        self.spawns.append({"root": root, "slot": slot, "idle_s": idle_s, "warm": warm})
        return warm

    def place(self, handshake: bytes = b"") -> tuple[standby._Standby, _FakeProc, _FakeSock]:
        """Put a hand-made spare in the pool, as if it had just been forked."""
        proc, sock = _FakeProc(), _FakeSock(handshake)
        warm = standby._Standby(cast(Any, proc), cast(Any, sock), self.root, standby._ROLE[0])
        self.spares.append(warm)
        standby._POOL.append(warm)
        return warm, proc, sock

    def advance(self, seconds: float) -> None:
        self.clock += seconds

    def supervise(self) -> None:
        standby._supervise_once()

    def forked(self) -> list[standby._Standby]:
        return [entry["warm"] for entry in self.spawns]

    def shutdown(self) -> None:
        for warm in self.spares:
            warm.close()


@pytest.fixture
def supervisor_harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    """Build harnesses (``role=...``); every one is closed and its slot freed."""

    built: list[_SupervisorHarness] = []

    def build(*, role: str = standby.SLOT_TUI) -> _SupervisorHarness:
        harness = _SupervisorHarness(monkeypatch, tmp_path, role=role)
        built.append(harness)
        return harness

    try:
        yield build
    finally:
        for harness in built:
            harness.shutdown()
        standby._release_slots()


@pytest.mark.parametrize(
    ("role", "depth"),
    [
        (standby.SLOT_DAEMON, standby.DAEMON_SPARE_DEPTH),
        (standby.SLOT_TUI, standby.TUI_SPARE_DEPTH),
    ],
)
def test_the_supervisor_fills_to_the_roles_depth_and_idle_policy(
    supervisor_harness: Any, role: str, depth: int
) -> None:
    h = supervisor_harness(role=role)
    h.supervise()
    assert len(h.forked()) == depth
    assert {entry["idle_s"] for entry in h.spawns} == {standby._idle_for(role)}


def test_s2_a_young_death_schedules_the_replacement(supervisor_harness: Any) -> None:
    """The dead-end regression: "exited at once; not re-warming" is retired."""
    h = supervisor_harness()
    warm, proc, _sock = h.place()
    proc.returncode = 1
    h.advance(0.2)
    h.supervise()
    assert standby._POOL == []
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.RETRY_BASE_S)
    h.advance(standby.RETRY_BASE_S)
    h.supervise()
    assert len(standby._POOL) == 1 and standby._POOL[0].proc.pid != proc.pid


def test_s1_a_failed_warm_is_replaced(supervisor_harness: Any) -> None:
    h = supervisor_harness()
    warm, _proc, sock = h.place(handshake=standby._FAILED)
    assert standby._ready(warm) is False
    assert standby._POOL == [] and sock.closed
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.RETRY_BASE_S)
    h.advance(standby.RETRY_BASE_S)
    h.supervise()
    assert len(standby._POOL) == 1


def test_s3_young_deaths_back_off_doubling_to_the_cap(supervisor_harness: Any) -> None:
    """A run of young deaths is retried forever, at a capped cadence."""
    h = supervisor_harness()
    delays: list[float] = []
    for _ in range(7):
        h.supervise()  # the deadline has passed: fork a replacement
        assert standby._POOL, "no spare to kill"
        standby._POOL[0].proc.returncode = 1
        h.advance(0.1)
        h.supervise()  # pruned young: the retry is scheduled, not dropped
        assert standby._POOL == []
        delays.append(round(standby._NEXT_AT[0] - h.clock, 3))
        h.advance(standby.RETRY_CEIL_S + 0.5)  # past any scheduled deadline
    assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_s4_a_thrice_declined_spare_is_retired_and_replaced(supervisor_harness: Any) -> None:
    h = supervisor_harness()
    warm, proc, _sock = h.place(handshake=standby._READY)
    standby._note_decline(warm, "other-venv")
    standby._note_decline(warm, "other-venv")
    assert standby._POOL == [warm] and proc.signals == []
    standby._note_decline(warm, "other-venv")
    assert standby._POOL == [] and proc.signals == [signal.SIGTERM]
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.RETRY_BASE_S)


def test_s5_a_busy_slot_is_retried_not_dropped(supervisor_harness: Any) -> None:
    h = supervisor_harness()
    h.monkeypatch.setattr(standby, "_take_slot", lambda root, slot: False)
    h.supervise()
    assert h.forked() == []
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.SLOT_RETRY_S)
    h.monkeypatch.setattr(standby, "_take_slot", lambda root, slot: True)
    h.advance(standby.SLOT_RETRY_S)
    h.supervise()
    assert len(h.forked()) == 1


def test_s6_a_raising_spawn_releases_the_slot_and_retries(supervisor_harness: Any) -> None:
    h = supervisor_harness()

    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("no fork for you")

    h.monkeypatch.setattr(standby, "_spawn_standby", explode)
    h.supervise()
    assert standby._SLOTS == {}, "a claim that produced no spare goes back"
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.RETRY_BASE_S)
    h.monkeypatch.setattr(standby, "_spawn_standby", h.stub_spawn)
    h.advance(standby.RETRY_BASE_S)
    h.supervise()
    assert len(h.forked()) == 1


def test_a_wedged_warm_is_retired_and_refilled(supervisor_harness: Any) -> None:
    h = supervisor_harness()
    _warm, proc, _sock = h.place()  # nothing ever arrives on its channel
    h.advance(standby.WARM_DEADLINE_S + 1)
    h.supervise()
    assert proc.signals == [signal.SIGTERM]
    assert standby._POOL == []
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.RETRY_BASE_S)


def test_a_gone_root_parks_instead_of_fork_storming(
    supervisor_harness: Any, tmp_path: Path
) -> None:
    h = supervisor_harness()
    h.monkeypatch.setattr(standby, "_ROOT", [tmp_path / "deleted"])
    h.supervise()
    assert h.forked() == []
    assert standby._NEXT_AT[0] == pytest.approx(h.clock + standby.ROOT_PROBE_S)


def test_dead_launcher_yields_slot_only_after_last_adoption(supervisor_harness: Any) -> None:
    from local_operator import macos_disclaim

    h = supervisor_harness(role=standby.SLOT_DAEMON)
    assert standby._take_slot(h.root, standby.SLOT_DAEMON)
    slot = (str(h.root), standby.SLOT_DAEMON)
    h.monkeypatch.setattr(macos_disclaim, "bootstrap_port_dead", lambda: True)
    spares = [h.place(standby._READY + _framed({"ok": True})) for _ in range(2)]
    for index, (_, proc, _) in enumerate(spares):
        adopted = standby.try_adopt(h.root, sys.executable, {}, h.root / "capture.log", None)
        assert isinstance(adopted, standby.AdoptedRuntime) and adopted.pid == proc.pid
        h.supervise()
        assert (slot in standby._SLOTS) == (index == 0)
        assert not proc.signals and not h.forked()


def test_post_adoption_trio(supervisor_harness: Any) -> None:
    """D1: tracking cleared, replacement scheduled, adopted pid never signalled."""
    h = supervisor_harness()
    warm, proc, sock = h.place(handshake=standby._READY + _framed({"ok": True}))
    adopted = standby.try_adopt(
        h.root, sys.executable, {"SOME": "env"}, h.root / "capture.log", None
    )
    assert isinstance(adopted, standby.AdoptedRuntime)
    assert adopted.pid == proc.pid
    # (1) the tracking entry is gone the moment the spawn is handed over
    assert standby._POOL == [] and sock.closed
    # (2) the replacement is scheduled (due now) and actually forks WITHOUT
    #     another engage nudging it
    assert standby._NEXT_AT[0] <= h.clock
    h.supervise()
    assert len(standby._POOL) == 1
    replacement = standby._POOL[0]
    assert replacement is not warm
    # (3) and the adopted process can never be signalled: the next engage adopts
    #     the REPLACEMENT, and supervisor passes far past the wedge deadline
    #     still never touch the first chat's runtime.
    cast(Any, replacement.sock).feed(standby._READY + _framed({"ok": True}))
    second = standby.try_adopt(h.root, sys.executable, {}, h.root / "capture2.log", None)
    assert isinstance(second, standby.AdoptedRuntime)
    assert second.pid == replacement.proc.pid
    h.advance(standby.WARM_DEADLINE_S * 2)
    h.supervise()
    assert proc.signals == [], "the first chat's runtime must never be signalled"
    assert proc.poll() is None


def test_concurrent_adoptions_never_signal_the_adopted_runtime(
    root: Path, started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: two concurrent ``try_adopt`` calls on ONE real spare — the loser must never
    SIGTERM the winner's adopted runtime.

    The harm needs a REAL child: the loser's channel dies because the child is a
    runtime now, not because the standby failed, and the first revision answered a
    dead channel with ``note_spare_gone(..., terminate=True)``. Construction: one
    real standby (``_spawn_standby``); both attempts released by a barrier, so each
    passes the pool-membership check before either finishes its handshake — the
    window the reviewer reproduced 5/5.
    """
    warm = standby._spawn_standby(root, sys.executable, standby.SLOT_TUI)
    started["made"].append(warm)
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        assert warm.proc.poll() is None, "the spare exited before it warmed"
        if standby._ready(warm):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the spare never warmed")
    standby._POOL.append(warm)

    retires: list[tuple[int, bool]] = []
    real_retire = standby._retire

    def spy(spare: Any) -> None:
        retires.append((spare.proc.pid, spare.proc.poll() is None))
        return real_retire(spare)

    monkeypatch.setattr(standby, "_retire", spy)
    barrier = threading.Barrier(2)
    results: dict[str, Any] = {}

    def attempt(tag: str) -> None:
        barrier.wait(timeout=30)
        try:
            results[tag] = standby.try_adopt(
                root, sys.executable, dict(os.environ), root / f"capture-{tag}.log", None
            )
        except BaseException as exc:  # noqa: BLE001 - try_adopt promises never to raise
            results[tag] = exc

    threads = [threading.Thread(target=attempt, args=(tag,)) for tag in ("A", "B")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert not any(
        isinstance(result, BaseException) for result in results.values()
    ), f"try_adopt raised: {results!r}"
    winners = [r for r in results.values() if isinstance(r, standby.AdoptedRuntime)]
    assert len(winners) == 1, f"expected exactly one adoption of one spare, got {results!r}"
    adopted_pid = winners[0].pid
    assert adopted_pid == warm.proc.pid
    assert adopted_pid not in [pid for pid, _alive in retires], (
        "B1: the loser retired the pid the winner had just adopted; the retire ledger "
        f"is {retires!r}"
    )
    assert warm.adopted is True, "the winner must flag the spare the moment it adopts"


def test_a_retire_decided_before_a_concurrent_adoption_never_signals_it(
    supervisor_harness: Any,
) -> None:
    """R2.1 (agent review round 2): the flag read that decides a retire and the
    ``terminate()`` are ONE critical section.

    The window the reviewer widened and demonstrated: a retirer reads the adopted
    flag (False), an adoption commits, and the signal lands on a pid that is a
    runtime now. Here the gate is ``poll()`` — the fake blocks inside it until the
    adopter has committed — so the gap is deterministic instead of µs-wide. On the
    unfixed code the signal lands after the commit (cell fails); on the fixed code
    the flag is re-read under ``_CHANNEL_LOCK`` and the signal is refused.
    """
    from local_operator.session.runtime import standby

    h = supervisor_harness(role=standby.SLOT_DAEMON)
    poll_entered = threading.Event()
    committed = threading.Event()

    class _GatedProc(_FakeProc):
        def poll(self) -> int | None:
            # The widened window: hold the decider here until the adoption has
            # committed, exactly as the natural check→poll→signal gap allows.
            if self.returncode is None and not poll_entered.is_set():
                poll_entered.set()
                assert committed.wait(timeout=10), "the adopter never committed"
            return self.returncode

    proc = _GatedProc()
    warm = standby._Standby(cast(Any, proc), cast(Any, _FakeSock(b"")), h.root, standby.SLOT_DAEMON)
    h.spares.append(warm)
    standby._POOL.append(warm)

    errors: list[BaseException] = []

    def retire() -> None:
        try:
            standby.note_spare_gone(warm, "warm-wedged", terminate=True)
        except BaseException as exc:  # noqa: BLE001 — surfaced by the asserts below
            errors.append(exc)

    def commit() -> None:
        try:
            assert poll_entered.wait(timeout=10), "the retire never reached its window"
            # The adoption commit, exactly where try_adopt sets it: INSIDE the
            # channel lock, at the instant the ok reply is parsed.
            with standby._CHANNEL_LOCK:
                warm.adopted = True
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            committed.set()

    threads = [threading.Thread(target=retire), threading.Thread(target=commit)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert not errors, errors
    assert warm.adopted is True
    assert proc.signals == [], (
        "R2.1: the retire signalled a spare whose adoption committed while the "
        f"retire was deciding; signals are {proc.signals!r}"
    )

    # The other half of the ask: a genuinely dead spare still goes, and the 5 s
    # SIGTERM wait stays OUTSIDE the channel — it is the WAIT that must not block
    # the handshake, not the kill syscall (``_ready_locked``'s comment).
    class _WaitWatchesLock(_FakeProc):
        def wait(self, timeout: float | None = None) -> int:
            assert (
                not standby._CHANNEL_LOCK.locked()
            ), "the SIGTERM wait must not hold the channel lock"
            return super().wait(timeout)

    dead = _WaitWatchesLock()
    second = standby._Standby(
        cast(Any, dead), cast(Any, _FakeSock(b"")), h.root, standby.SLOT_DAEMON
    )
    h.spares.append(second)
    standby._POOL.append(second)
    standby.note_spare_gone(second, "warm-wedged", terminate=True)
    assert dead.signals == [signal.SIGTERM], "a genuinely dead spare still goes by exact pid"


@pytest.mark.parametrize(
    "reason",
    [
        "exited",
        "warm-failed",
        "warm-wedged",
        "bad-handshake",
        "adoption-failed",
        "declined-thrice",
        "retired (config-moved)",
        "adopted",
    ],
)
def test_invariant_p_every_clear_schedules_a_bounded_refill(
    supervisor_harness: Any, reason: str
) -> None:
    """Invariant P: no clear leaves the console without a bounded refill."""
    h = supervisor_harness()
    warm, _proc, _sock = h.place(handshake=standby._READY)
    standby.note_spare_gone(warm, reason)
    assert standby._POOL == []
    assert (
        h.clock <= standby._NEXT_AT[0] <= h.clock + standby.RETRY_CEIL_S
    ), "a clear must leave a refill DUE within the retry ceiling"
    # The scheduled refill really happens, on time: advance exactly to the
    # deadline and run the supervisor.
    h.advance(max(0.0, standby._NEXT_AT[0] - h.clock) + 0.01)
    h.supervise()
    assert standby._POOL, "the scheduled refill never happened"


def test_a_young_death_loop_refills_every_cycle(supervisor_harness: Any) -> None:
    """The old dead-end, end to end: kill young, run the schedule, repeat."""
    h = supervisor_harness()
    for cycle in range(4):
        h.supervise()
        assert standby._POOL, f"cycle {cycle}: no spare to kill"
        standby._POOL[0].proc.returncode = 1
        h.advance(0.2)
        h.supervise()
        assert standby._POOL == [], f"cycle {cycle}: the dead spare stayed tracked"
        h.advance(max(0.0, standby._NEXT_AT[0] - h.clock) + 0.01)
        h.supervise()
        assert standby._POOL, f"cycle {cycle}: no replacement appeared"


def test_idle_window_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(standby.STANDBY_IDLE_ENV, "0")
    assert standby._idle_reap_seconds() == 0.0, "0 is keep-warm, not a deadline"
    monkeypatch.setenv(standby.STANDBY_IDLE_ENV, str(int(standby.IDLE_REAP_S)))
    assert standby._idle_reap_seconds() == standby.IDLE_REAP_S
    monkeypatch.setenv(standby.STANDBY_IDLE_ENV, "not a number")
    assert standby._idle_reap_seconds() == standby.IDLE_REAP_S
    monkeypatch.delenv(standby.STANDBY_IDLE_ENV)
    assert standby._idle_reap_seconds() == standby.IDLE_REAP_S


def test_the_spawned_child_carries_the_slots_idle_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    class _Child:
        pid = 1

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _popen(*_args: Any, **kwargs: Any) -> Any:
        seen.clear()
        seen.update(kwargs)
        return _Child()

    from local_operator.wakes.owned_runtimes import OWNER_ENV, SUPERVISOR_PID_ENV

    inherited = {
        OWNER_ENV,
        SUPERVISOR_PID_ENV,
        "LOP_MOBILE_PASSWORD",
        "LOCAL_OPERATOR_SESSION_ID",
        "LOCAL_OPERATOR_SCRATCHPAD",
        "LOP_RUNTIME_GOAL_WAKE_DUE",
    }
    for key in inherited:
        monkeypatch.setenv(key, "inherited")
    monkeypatch.setattr(macos_disclaim, "spawn_disclaimed", _popen)
    daemon_spare = standby._spawn_standby(tmp_path, sys.executable, standby.SLOT_DAEMON)
    assert seen["env"][standby.STANDBY_IDLE_ENV] == "0"
    assert inherited.isdisjoint(seen["env"])
    daemon_spare.close()
    tui_spare = standby._spawn_standby(tmp_path, sys.executable, standby.SLOT_TUI)
    assert seen["env"][standby.STANDBY_IDLE_ENV] == str(int(standby.IDLE_REAP_S))
    tui_spare.close()


def test_notify_engage_only_wakes_a_warming_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(standby.DISABLE_ENV, raising=False)
    monkeypatch.setattr(standby, "_NUDGE", threading.Event())
    monkeypatch.setattr(standby, "_WARMING", [False])
    standby.notify_engage()
    assert not standby._NUDGE.is_set()
    monkeypatch.setattr(standby, "_WARMING", [True])
    standby.notify_engage()
    assert standby._NUDGE.is_set()
