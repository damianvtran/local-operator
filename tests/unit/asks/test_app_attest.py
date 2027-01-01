"""F2: desktop answers verified by the app's code signature, and Part C (minted-here).

Three layers, each against the real code with only the OS injected:

* the verifier's decision ladder (``AppAttestVerifier``) over a fake
  Security.framework backend, one test per refusal, plus the static cache;
* the attestation table and the AF_UNIX listener protocol, with an injected
  audit-token reader and verifier;
* the stamp matrix of the design note (N1, N13, N15, N17, N18) driven through
  the REAL ``RuntimeServer._dispatch`` arm, the REAL serving handle and the REAL
  ``AskQueue`` log (the rig of ``test_ask_answer_surface_stamp``).

The macOS-only integration test at the end binds the real listener with the
real ctypes verifier and dials it from ``/usr/bin/nc`` and Python, which must
both be refused (design row N2).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator.asks import app_attest, surfaces
from local_operator.asks.app_attest import (
    CS_DEBUGGED,
    CS_GET_TASK_ALLOW,
    CS_RUNTIME,
    CS_VALID,
    FUSE_SENTINEL,
    AppAttestVerifier,
    AttestationTable,
    AttestService,
    GuestFacts,
)
from local_operator.asks.store import mirror_request_id
from local_operator.session.runtime.server import _ConnectionAuthority
from tests.unit.session.runtime.test_ask_answer_surface_stamp import (  # noqa: F401
    _Rig,
    home,
)

_EXE = "/Applications/Local Operator.app/Contents/MacOS/Local Operator"
_GOOD_FLAGS = CS_VALID | CS_RUNTIME
_PID, _PIDVERSION = 4242, 7


def _token(pid: int = _PID, pidversion: int = _PIDVERSION) -> bytes:
    vals = [0] * 8
    vals[5], vals[7] = pid, pidversion
    return b"".join(v.to_bytes(4, "little") for v in vals)


class _Backend:
    """Injected Security.framework results; counts the expensive static check."""

    def __init__(self, facts: GuestFacts | None = None, *, start: float | None = 1000.0) -> None:
        self.facts = facts or GuestFacts(
            status=0, requirement_status=0, cs_flags=_GOOD_FLAGS, main_executable=_EXE
        )
        self.start = start
        self.static_status = 0
        self.static_calls = 0
        #: ``KERN_PROCARGS2`` launch path; ``None`` = the vnode path (not moved).
        self.launch_path: str | None = None
        #: The vnode path re-read after the walk; ``None`` = unchanged.
        self.current_main: str | None = None
        self.token_stale = False

    def guest_facts(self, token: bytes) -> GuestFacts:
        return self.facts

    def static_bundle_status(self, bundle: str) -> int:
        self.static_calls += 1
        return self.static_status

    def process_start(self, pid: int) -> float | None:
        return self.start

    def exec_path(self, pid: int) -> str:
        return self.facts.main_executable if self.launch_path is None else self.launch_path

    def live_main_executable(self, token: bytes) -> str | None:
        if self.token_stale:
            return None
        return self.facts.main_executable if self.current_main is None else self.current_main


_HARDENED_WIRE = [b"010011011"]


def _verifier(
    backend: _Backend,
    *,
    wires: list[bytes] | None = None,
    ctime: float | Callable[[Path], float] = 500.0,
) -> AppAttestVerifier:
    newest = ctime if callable(ctime) else (lambda bundle: ctime)
    return AppAttestVerifier(
        backend,
        read_fuses=lambda path: list(_HARDENED_WIRE if wires is None else wires),
        newest_ctime=newest,
    )


# -- the verifier ------------------------------------------------------------


def test_the_genuine_hardened_app_is_verified() -> None:
    verdict = _verifier(_Backend()).verify(_token())
    assert verdict == app_attest.Verdict(True, "ok", _PID)


@pytest.mark.parametrize(
    ("facts", "start", "reason"),
    [
        (None, None, "no-process"),
        (GuestFacts(status=-67068), 1000.0, "no-code:-67068"),
        # Homebrew python, nc, the TeamID-signed python seed, an old (epoch-less)
        # genuine release: all fail the designated requirement (spike, N2/N3/N6).
        (GuestFacts(status=0, requirement_status=-67050), 1000.0, "requirement:-67050"),
        (
            GuestFacts(status=0, requirement_status=0, cs_flags=CS_VALID, main_executable=_EXE),
            1000.0,
            "flags:0x1",
        ),
        (
            GuestFacts(
                status=0,
                requirement_status=0,
                cs_flags=_GOOD_FLAGS | CS_DEBUGGED,
                main_executable=_EXE,
            ),
            1000.0,
            "debuggable",
        ),
        (
            GuestFacts(
                status=0,
                requirement_status=0,
                cs_flags=_GOOD_FLAGS | CS_GET_TASK_ALLOW,
                main_executable=_EXE,
            ),
            1000.0,
            "debuggable",
        ),
        (
            GuestFacts(
                status=0,
                requirement_status=0,
                cs_flags=_GOOD_FLAGS,
                main_executable=_EXE,
                entitlements=frozenset({app_attest.FORBIDDEN_ENTITLEMENTS[0]}),
            ),
            1000.0,
            "entitlement:allow-dyld-environment-variables",
        ),
        (
            GuestFacts(
                status=0,
                requirement_status=0,
                cs_flags=_GOOD_FLAGS,
                main_executable="/usr/local/bin/x",
            ),
            1000.0,
            "bundle-layout",
        ),
    ],
)
def test_each_dynamic_disqualifier_refuses(
    facts: GuestFacts | None, start: float | None, reason: str
) -> None:
    backend = _Backend(facts, start=start)
    verdict = _verifier(backend).verify(_token())
    assert verdict.ok is False
    assert verdict.reason.startswith(reason), verdict
    # A dynamic refusal never pays for the static check.
    assert backend.static_calls == 0


def test_a_bundle_updated_around_launch_is_verified() -> None:
    """Incident regression: an auto-update that finished writing ~150 ms after
    the relaunched app started must not be refused for its whole life.

    The bundle's newest ctime sits AFTER process start (1000.5 > 1000.0) but
    the tree is stable across the static check and every later verify.
    """
    backend = _Backend(start=1000.0)
    verifier = _verifier(backend, ctime=1000.5)
    for _ in range(2):
        assert verifier.verify(_token()) == app_attest.Verdict(True, "ok", _PID)
    assert backend.static_calls == 1


def test_a_bundle_changed_after_the_first_verify_is_refused() -> None:
    """The ctime guard: a file swapped in after the cached static check."""
    backend = _Backend(start=1000.0)
    reads = iter([1000.5, 1000.5, 1001.0])  # before, after, cache-hit check
    verifier = _verifier(backend, ctime=lambda bundle: next(reads))
    assert verifier.verify(_token()) == app_attest.Verdict(True, "ok", _PID)
    assert verifier.verify(_token()) == app_attest.Verdict(False, "modified-after-launch", _PID)
    assert backend.static_calls == 1


def test_a_bundle_changed_during_the_static_check_is_refused() -> None:
    """A change between the before and after ctime reads refuses."""
    backend = _Backend(start=1000.0)
    reads = iter([1000.0, 1000.5])
    verifier = _verifier(backend, ctime=lambda bundle: next(reads))
    verdict = verifier.verify(_token())
    assert verdict == app_attest.Verdict(False, "modified-after-launch", _PID)
    assert backend.static_calls == 1


def test_a_broken_nested_seal_or_unfused_framework_is_refused() -> None:
    backend = _Backend()
    backend.static_status = -67054
    assert _verifier(backend).verify(_token()).reason == "static:-67054"
    # Today's 0.57.8 wire, read from the installed framework: RunAsNode=1.
    assert _verifier(_Backend(), wires=[b"101100011"]).verify(_token()).reason == "fuses"


def test_the_static_check_is_cached_per_process_and_snapshot() -> None:
    backend = _Backend()
    verifier = _verifier(backend)
    assert verifier.verify(_token()).ok and verifier.verify(_token()).ok
    assert backend.static_calls == 1
    # A recycled pid (new pidversion) is a different process: re-checked.
    assert verifier.verify(_token(pidversion=_PIDVERSION + 1)).ok
    assert backend.static_calls == 2


class _ConcurrentBackend(_Backend):
    """Thread-safe ``_Backend`` with call counters and an optional static-check gate.

    A slow or gated ``static_bundle_status`` stands in for the nested-bundle
    ``SecStaticCodeCheckValidity`` that stampeded on cold attach (incident a-ff11).
    Gate waits are bounded so a failing test reports instead of hanging.
    """

    def __init__(self, *, static_delay: float = 0.2) -> None:
        super().__init__()
        self.static_delay = static_delay
        self.static_gate: threading.Event | None = None
        self.static_started = threading.Event()
        self.guest_calls = 0
        self.start_calls = 0
        self.exec_calls = 0
        self.live_main_calls = 0
        self.max_static_in_flight = 0
        self._static_in_flight = 0
        self._counts_lock = threading.Lock()
        self.facts_by_pid: dict[int, GuestFacts] = {}

    def guest_facts(self, token: bytes) -> GuestFacts:
        pid, _ = app_attest.parse_token(token)
        with self._counts_lock:
            self.guest_calls += 1
        return self.facts_by_pid.get(pid, self.facts)

    def process_start(self, pid: int) -> float | None:
        with self._counts_lock:
            self.start_calls += 1
        return super().process_start(pid)

    def static_bundle_status(self, bundle: str) -> int:
        with self._counts_lock:
            self.static_calls += 1
            self._static_in_flight += 1
            self.max_static_in_flight = max(self.max_static_in_flight, self._static_in_flight)
        try:
            self.static_started.set()
            if self.static_gate is not None:
                self.static_gate.wait(timeout=5.0)
            if self.static_delay:
                time.sleep(self.static_delay)
            return self.static_status
        finally:
            with self._counts_lock:
                self._static_in_flight -= 1

    def exec_path(self, pid: int) -> str:
        with self._counts_lock:
            self.exec_calls += 1
        return super().exec_path(pid)

    def live_main_executable(self, token: bytes) -> str | None:
        with self._counts_lock:
            self.live_main_calls += 1
        return super().live_main_executable(token)


class _CtimeSource:
    """Thread-safe ``newest_ctime`` stand-in with a call counter and live value."""

    def __init__(self, value: float = 500.0) -> None:
        self.value = value
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, bundle: Path) -> float:
        with self._lock:
            self.calls += 1
            return self.value


def _verify_all(verifier: AppAttestVerifier, tokens: list[bytes]) -> list[app_attest.Verdict]:
    """Call ``verify`` for every token on simultaneous threads behind a barrier."""
    barrier = threading.Barrier(len(tokens))
    results: list[app_attest.Verdict | None] = [None] * len(tokens)

    def run(index: int, token: bytes) -> None:
        barrier.wait(timeout=5.0)
        results[index] = verifier.verify(token)

    threads = [threading.Thread(target=run, args=(i, tok)) for i, tok in enumerate(tokens)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not any(t.is_alive() for t in threads), "verify threads hung"
    assert all(r is not None for r in results)
    return [r for r in results if r is not None]


def test_concurrent_cold_verifies_coalesce_into_one_static_check() -> None:
    """Cold-cache stampede regression (incident a-ff11, session 18edd73642f3).

    On a fresh runtime the desktop's warmer (``asks.list``) and its click prover
    (``dial``) call ``verify`` concurrently against an empty ``_static_cache``.
    They must share ONE nested static check, never one per dial, while each
    caller still pays for its own per-token checks.
    """
    n = 8
    backend = _ConcurrentBackend(static_delay=0.2)
    ctime = _CtimeSource(500.0)
    verifier = _verifier(backend, ctime=ctime)

    results = _verify_all(verifier, [_token()] * n)

    assert results == [app_attest.Verdict(True, "ok", _PID)] * n
    assert backend.static_calls == 1
    assert backend.max_static_in_flight == 1
    # Per-token verification is NEVER coalesced: every caller checks its own
    # start time, guest facts/DR/flags/entitlements and step-6 vnode paths.
    assert backend.guest_calls == n
    assert backend.start_calls == n
    assert backend.exec_calls == n
    assert backend.live_main_calls == n
    # 2 walks bracket the one static check (before/after); each of the N-1
    # coalesced callers also runs the cached branch's baseline equality check.
    assert ctime.calls == n + 1


def test_warm_verifies_do_not_block_on_an_unrelated_cold_fill() -> None:
    """A cached key returns while a different key's cold static check is blocked."""
    backend = _ConcurrentBackend(static_delay=0.0)
    verifier = _verifier(backend)
    warm_pid, cold_pid = _PID, _PID + 1
    assert verifier.verify(_token(pid=warm_pid)).ok

    gate = threading.Event()
    backend.static_gate = gate
    cold_results: list[app_attest.Verdict] = []
    cold_thread = threading.Thread(
        target=lambda: cold_results.append(verifier.verify(_token(pid=cold_pid)))
    )
    cold_thread.start()
    try:
        assert backend.static_started.wait(timeout=5.0)
        warm_results: list[app_attest.Verdict] = []
        warm_thread = threading.Thread(
            target=lambda: warm_results.append(verifier.verify(_token(pid=warm_pid)))
        )
        warm_thread.start()
        warm_thread.join(timeout=2.0)
        assert not warm_thread.is_alive(), "warm caller blocked behind a cold fill"
        assert warm_results == [app_attest.Verdict(True, "ok", warm_pid)]
        assert cold_thread.is_alive()  # cold fill is still inside the gate
        # 1 pre-warm fill + 1 in-flight cold fill: the warm hit added none.
        assert backend.static_calls == 2
    finally:
        gate.set()
        cold_thread.join(timeout=5.0)
    assert not cold_thread.is_alive()
    assert cold_results == [app_attest.Verdict(True, "ok", cold_pid)]


def test_coalesced_waiters_refuse_when_ctime_changes_after_the_fill() -> None:
    """Coalesced callers run the cached ctime check, not blind trust in the winner."""
    backend = _ConcurrentBackend(static_delay=0.0)
    gate = threading.Event()
    backend.static_gate = gate
    lock = threading.Lock()
    calls = 0
    current_ctime = 500.0

    def ctime(bundle: Path) -> float:
        nonlocal calls, current_ctime
        with lock:
            calls += 1
            value = current_ctime
            # Call 1 is the winner's `before`, call 2 its `after`. Mutate the
            # tree right after `after` snapshots it: the winner's bracket holds
            # and caches baseline 500.0, while every caller that runs the cached
            # branch afterwards must see 501.0 and refuse.
            if calls == 2:
                current_ctime = 501.0
            return value

    verifier = _verifier(backend, ctime=ctime)
    n = 6
    results: list[app_attest.Verdict | None] = [None] * n

    def run(index: int) -> None:
        results[index] = verifier.verify(_token())

    winner = threading.Thread(target=run, args=(0,))
    winner.start()
    try:
        assert backend.static_started.wait(timeout=5.0)
        # _static_cache is still empty while the winner is inside static_bundle_status.
        waiters = [threading.Thread(target=run, args=(i,)) for i in range(1, n)]
        for t in waiters:
            t.start()
        gate.set()
        winner.join(timeout=10.0)
        for t in waiters:
            t.join(timeout=10.0)
        assert not winner.is_alive()
        assert not any(t.is_alive() for t in waiters)
    finally:
        gate.set()
    assert results[0] == app_attest.Verdict(True, "ok", _PID)
    assert results[1:] == [app_attest.Verdict(False, "modified-after-launch", _PID)] * (n - 1)
    assert backend.static_calls == 1


def test_concurrent_ctime_mutation_during_static_check_refuses_every_caller() -> None:
    """A tree mutating across `before`/`after` refuses every concurrent caller."""
    backend = _ConcurrentBackend(static_delay=0.02)
    lock = threading.Lock()
    current = 1000.0
    moving = True

    def moving_ctime(bundle: Path) -> float:
        nonlocal current
        with lock:
            current += 1.0
            return current

    def read_ctime(bundle: Path) -> float:
        if moving:
            return moving_ctime(bundle)
        return 2000.0

    verifier = _verifier(backend, ctime=read_ctime)
    results = _verify_all(verifier, [_token()] * 8)
    assert results == [app_attest.Verdict(False, "modified-after-launch", _PID)] * 8
    # A TOCTOU refusal is never cached as a permanent verdict: once the tree is
    # stable and passes the static check, the genuine app verifies.
    moving = False
    assert verifier.verify(_token()) == app_attest.Verdict(True, "ok", _PID)


def test_concurrent_refused_static_check_is_coalesced_and_never_ok() -> None:
    """A failed nested static check is shared by cold callers and never returns ok."""
    n = 8
    backend = _ConcurrentBackend(static_delay=0.15)
    backend.static_status = -67054
    ctime = _CtimeSource(500.0)
    verifier = _verifier(backend, ctime=ctime)

    results = _verify_all(verifier, [_token()] * n)

    assert results == [app_attest.Verdict(False, "static:-67054", _PID)] * n
    assert backend.static_calls == 1
    assert backend.guest_calls == n
    assert ctime.calls == n + 1


def test_concurrent_forged_guest_facts_refuse_while_a_cold_fill_is_blocked() -> None:
    """Forged guest_facts refuse per token and never queue on a slow static fill."""
    backend = _ConcurrentBackend(static_delay=0.0)
    gate = threading.Event()
    backend.static_gate = gate
    verifier = _verifier(backend)

    bad_dr = GuestFacts(
        status=0, requirement_status=-67050, cs_flags=_GOOD_FLAGS, main_executable=_EXE
    )
    debugged = GuestFacts(
        status=0,
        requirement_status=0,
        cs_flags=_GOOD_FLAGS | CS_DEBUGGED,
        main_executable=_EXE,
    )
    bad_ent = GuestFacts(
        status=0,
        requirement_status=0,
        cs_flags=_GOOD_FLAGS,
        main_executable=_EXE,
        entitlements=frozenset({app_attest.FORBIDDEN_ENTITLEMENTS[0]}),
    )
    forged_pids = [_PID + 10, _PID + 11, _PID + 12]
    backend.facts_by_pid = dict(zip(forged_pids, [bad_dr, debugged, bad_ent]))

    legit_results: list[app_attest.Verdict] = []
    legit = threading.Thread(target=lambda: legit_results.append(verifier.verify(_token())))
    legit.start()
    try:
        assert backend.static_started.wait(timeout=5.0)
        forged = _verify_all(verifier, [_token(pid=p) for p in forged_pids])
        assert [r.ok for r in forged] == [False, False, False]
        assert [r.reason for r in forged] == [
            "requirement:-67050",
            f"debuggable:{_GOOD_FLAGS | CS_DEBUGGED:#x}",
            "entitlement:allow-dyld-environment-variables",
        ]
        # None of the forged callers reached static_bundle_status.
        assert backend.static_calls == 1
        assert legit.is_alive()  # the legitimate cold fill is still gated
    finally:
        gate.set()
        legit.join(timeout=5.0)
    assert legit_results == [app_attest.Verdict(True, "ok", _PID)]

    # Warm cache never bypasses guest_facts either: same pid, bad facts now.
    backend.facts_by_pid[_PID] = bad_dr
    assert verifier.verify(_token()) == app_attest.Verdict(False, "requirement:-67050", _PID)
    assert backend.static_calls == 1


def test_a_raising_static_fill_releases_the_single_flight_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside the cold fill must not strand later callers."""
    backend = _ConcurrentBackend(static_delay=0.0)
    calls = 0

    def flaky_static(bundle: str) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("SecStaticCode failure")
        return 0

    monkeypatch.setattr(backend, "static_bundle_status", flaky_static)
    verifier = _verifier(backend)
    first = verifier.verify(_token())
    assert first.ok is False and first.reason == "error:RuntimeError"

    second_results: list[app_attest.Verdict] = []
    second = threading.Thread(target=lambda: second_results.append(verifier.verify(_token())))
    second.start()
    second.join(timeout=5.0)
    assert not second.is_alive(), "single-flight lock leaked across an exception"
    assert second_results == [app_attest.Verdict(True, "ok", _PID)]


def test_r1_m1_an_in_place_write_to_a_helper_after_the_first_verify_is_refused(
    tmp_path: Path,
) -> None:
    """Regression, agent review round 1 R1-M1, on the REAL ``newest_ctime``.

    The cached nested check vouched for the whole bundle while the old guard
    stat'ed four files, so a helper overwritten in place after the first verify
    stayed ``ok`` (reviewer repro: second verify ``ok``, static calls 1).
    """
    bundle = _bundle(tmp_path)
    time.sleep(0.05)
    backend = _Backend(
        GuestFacts(0, 0, _GOOD_FLAGS, frozenset(), str(bundle / "Contents/MacOS/X")),
        start=time.time(),
    )
    time.sleep(0.05)
    verifier = AppAttestVerifier(backend, read_fuses=lambda path: list(_HARDENED_WIRE))
    assert verifier.verify(_token()) == app_attest.Verdict(True, "ok", _PID)
    (bundle / _HELPER).write_bytes(b"attacker")
    second = verifier.verify(_token())
    assert second == app_attest.Verdict(False, "modified-after-launch", _PID)
    assert backend.static_calls == 1  # refused although the static verdict was cached


def test_an_unreadable_directory_in_the_bundle_is_a_refusal(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root reads 000 directories")
    bundle = _bundle(tmp_path)
    locked = bundle / "Contents/Frameworks"
    os.chmod(locked, 0)
    try:
        with pytest.raises(PermissionError):
            app_attest.newest_ctime(bundle)
    finally:
        os.chmod(locked, 0o755)


@pytest.mark.parametrize(
    ("launch", "current"),
    [
        # Root renamed after launch: the vnode now sits in the pristine P.old
        # while Chromium spawns helpers from the launch path P (the attacker's B).
        (_EXE, _EXE.replace("Local Operator.app", "Local Operator.old.app")),
        # The same, seen through the launch path against the first vnode read.
        ("/Applications/Staged.app/Contents/MacOS/Local Operator", None),
        # Renamed during the walk: the post-walk vnode re-read disagrees.
        (None, "/Applications/Moved.app/Contents/MacOS/Local Operator"),
        # A relative launch path is never compared.
        ("Local Operator.app/Contents/MacOS/Local Operator", None),
    ],
)
def test_r2_m1_a_bundle_moved_after_launch_is_refused(
    launch: str | None, current: str | None
) -> None:
    """Regression, agent review round 2 R2-M1: vnode path vs launch path."""
    backend = _Backend()
    if launch is not None and current is not None:
        backend.facts = GuestFacts(0, 0, _GOOD_FLAGS, frozenset(), current)
        backend.current_main = current
        backend.launch_path = launch
    else:
        backend.launch_path = launch
        backend.current_main = current
    verdict = _verifier(backend).verify(_token())
    assert verdict == app_attest.Verdict(False, "moved-after-launch", _PID)


def test_r2_m1_launch_path_equal_to_the_vnode_path_is_ok(tmp_path: Path) -> None:
    """Equal after ``realpath`` (a symlinked parent is the same file) is ``ok``."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    backend = _Backend(
        GuestFacts(0, 0, _GOOD_FLAGS, frozenset(), str(real / "X.app/Contents/MacOS/X"))
    )
    backend.launch_path = str(tmp_path / "link/X.app/Contents/MacOS/X")
    assert _verifier(backend).verify(_token()) == app_attest.Verdict(True, "ok", _PID)


def test_r2_m1_a_failed_sysctl_or_stale_token_is_refused() -> None:
    class _NoArgs(_Backend):
        def exec_path(self, pid: int) -> str:
            raise OSError("sysctl KERN_PROCARGS2")

    assert _verifier(_NoArgs()).verify(_token()) == app_attest.Verdict(False, "error:OSError", 0)
    stale = _Backend()
    stale.token_stale = True  # pid recycled between the lookup and the sysctl
    assert _verifier(stale).verify(_token()) == app_attest.Verdict(False, "no-process", _PID)


@pytest.mark.parametrize(
    "buf",
    [b"", b"\x01\0\0\0", b"\x01\0\0\0/no/terminator", b"\x01\0\0\0\0argv"],
)
def test_procargs2_parse_errors_raise(buf: bytes) -> None:
    with pytest.raises(ValueError):
        app_attest.parse_procargs2(buf)


@pytest.mark.skipif(sys.platform != "darwin", reason="KERN_PROCARGS2 is macOS-only")
def test_kern_procargs2_returns_this_process_executable() -> None:
    """The real sysctl path, against this test process's own launch path."""
    backend = app_attest._CtypesSecurity()
    got = backend.exec_path(os.getpid())
    assert os.path.isabs(got)
    assert os.path.realpath(got) == os.path.realpath(sys.executable)


def test_any_backend_exception_is_a_refusal() -> None:
    class _Raises(_Backend):
        def guest_facts(self, token: bytes) -> GuestFacts:
            raise OSError("boom")

    verdict = _verifier(_Raises()).verify(_token())
    assert verdict == app_attest.Verdict(False, "error:OSError", 0)
    assert _verifier(_Backend()).verify(b"short").reason == "error:ValueError"


@pytest.mark.parametrize(
    ("wires", "hardened"),
    [
        ([b"010011011"], True),
        ([b"010011"], True),  # only positions 0-5 are read; a longer wire is fine
        ([b"010011011", b"101100011"], False),  # a universal binary: every slice
        ([b"0010"], False),  # too short to carry OnlyLoadAppFromAsar
        ([b""], False),  # unknown wire version
        ([], False),  # no sentinel at all
    ],
)
def test_fuse_wire_policy(wires: list[bytes], hardened: bool) -> None:
    assert app_attest.fuses_hardened(wires) is hardened


def _mmap_fuse_wires(path: str) -> list[bytes]:
    """Reference whole-file ``mmap`` parser used to pin byte-for-byte parity."""
    wires: list[bytes] = []
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        at = mm.find(FUSE_SENTINEL)
        while at != -1:
            head = at + len(FUSE_SENTINEL)
            version, length = mm[head], mm[head + 1]
            if version != 1:
                wires.append(b"")
            else:
                wires.append(bytes(mm[head + 2 : head + 2 + length]))
            at = mm.find(FUSE_SENTINEL, head)
    return wires


def _walk_newest_ctime(bundle: Path) -> float:
    """Reference ``os.walk`` + ``os.lstat`` walker used to pin R1-M1 parity."""
    root = bundle / "Contents"
    newest = os.lstat(root).st_ctime

    def _raise(exc: OSError) -> None:
        raise exc

    for parent, dirs, files in os.walk(root, onerror=_raise, followlinks=False):
        for name in (*dirs, *files):
            ctime = os.lstat(os.path.join(parent, name)).st_ctime
            if ctime > newest:
                newest = ctime
    return newest


def test_fuse_wires_reads_every_slice(tmp_path: Path) -> None:
    blob = tmp_path / "fw"
    blob.write_bytes(
        b"x" * 10 + FUSE_SENTINEL + b"\x01\x09010011011" + b"y" * 5 + FUSE_SENTINEL + b"\x02\x03abc"
    )
    assert app_attest.fuse_wires(str(blob)) == [b"010011011", b""]


def test_fuse_wires_chunk_boundaries_and_mmap_parity(tmp_path: Path) -> None:
    """Chunked ``fuse_wires`` matches whole-file ``mmap`` across every 2 MiB seam."""
    chunk = app_attest._FUSE_CHUNK_BYTES
    slen = len(FUSE_SENTINEL)
    good = FUSE_SENTINEL + b"\x01\x09010011011"
    bad_ver = FUSE_SENTINEL + b"\x02\x03abc"
    cases: dict[str, bytes] = {
        # Sentinel starts right on the 2 MiB boundary.
        "at_boundary": b"\x00" * chunk + good + b"\x00" * 64,
        # Sentinel ends right on the 2 MiB boundary; header starts in chunk 2.
        "header_at_boundary": b"\x00" * (chunk - slen) + good + b"\x00" * 64,
        # Sentinel split across the 2 MiB seam at 1, 16, and 31 bytes before boundary.
        "sentinel_split_1": b"\x00" * (chunk - 1) + good + b"\x00" * 64,
        "sentinel_split_16": b"\x00" * (chunk - 16) + good + b"\x00" * 64,
        "sentinel_split_31": b"\x00" * (chunk - 31) + good + b"\x00" * 64,
        # Version byte in chunk 1, length byte in chunk 2.
        "header_split": b"\x00" * (chunk - slen - 1) + good + b"\x00" * 64,
        # Wire payload split across the 2 MiB seam.
        "wire_split": b"\x00" * (chunk - slen - 5) + good + b"\x00" * 64,
        # Unknown version split across the 2 MiB seam (must refuse).
        "unknown_version_split": b"\x00" * (chunk - slen - 1) + bad_ver + b"\x00" * 64,
        # Duplicate sentinels in the same chunk and across different chunks.
        "dup_same_and_cross_chunks": (
            b"\x00" * 128
            + good
            + b"\x00" * 128
            + FUSE_SENTINEL
            + b"\x01\x06010011"
            + b"\x00" * (chunk - 10)
            + good
        ),
        # Back-to-back sentinels straddling the boundary + nested sentinel inside a
        # declared wire payload spanning the boundary.
        "nested_sentinel_across_boundary": (
            b"\x00" * (chunk - slen - 4)
            + FUSE_SENTINEL
            + bytes([1, len(good)])
            + good
            + b"\x00" * 32
        ),
        # Truncated wire payload at EOF (4 of 9 bytes, and 0 of 9 bytes).
        "truncated_payload_4": b"\x00" * (chunk - 10) + FUSE_SENTINEL + b"\x01\x090100",
        "truncated_payload_0": b"\x00" * (chunk - 10) + FUSE_SENTINEL + b"\x01\x09",
        # Zero sentinels in a multi-chunk file (zero-match refusal).
        "no_sentinel": b"\x00" * (chunk + 1024),
    }
    blob = tmp_path / "fw_boundary"
    for name, payload in cases.items():
        blob.write_bytes(payload)
        got = app_attest.fuse_wires(str(blob))
        want = _mmap_fuse_wires(str(blob))
        assert got == want, f"{name}: got={got!r} want={want!r}"
        assert app_attest.fuses_hardened(got) is app_attest.fuses_hardened(want), name
    # Sanity-check refusals on truncated / unknown / empty-match payloads.
    for refusal_case in (
        "unknown_version_split",
        "truncated_payload_4",
        "truncated_payload_0",
        "no_sentinel",
    ):
        blob.write_bytes(cases[refusal_case])
        assert app_attest.fuses_hardened(app_attest.fuse_wires(str(blob))) is False, refusal_case


def test_fuse_wires_edge_cases_empty_missing_and_truncated_header(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert app_attest.fuse_wires(str(empty)) == []
    assert app_attest.fuses_hardened(app_attest.fuse_wires(str(empty))) is False

    with pytest.raises(FileNotFoundError):
        app_attest.fuse_wires(str(tmp_path / "does-not-exist"))

    with pytest.raises(ValueError):
        app_attest.fuse_wires(str(empty), _chunk_size=0)

    # A sentinel at EOF missing its 2-byte header must emit an empty wire so a
    # valid first slice cannot pass fuses_hardened (fail closed).
    good = FUSE_SENTINEL + b"\x01\x09010011011"
    for suffix in (FUSE_SENTINEL, FUSE_SENTINEL + b"\x01"):
        trunc = tmp_path / f"trunc_{len(suffix)}"
        trunc.write_bytes(good + b"z" * 8 + suffix)
        wires = app_attest.fuse_wires(str(trunc))
        assert wires == [b"010011011", b""]
        assert app_attest.fuses_hardened(wires) is False


def test_fuse_wires_parity_across_tiny_chunk_sizes(tmp_path: Path) -> None:
    """Exercise multi-chunk defers (record > chunk size) against ``mmap`` parity."""
    good = FUSE_SENTINEL + b"\x01\x09010011011"
    payload = (
        b"A" * 13
        + good
        + b"B" * 3
        + FUSE_SENTINEL
        + bytes([1, len(good)])
        + good
        + FUSE_SENTINEL
        + b"\x02\x04xxxx"
        + b"C" * 5
        + FUSE_SENTINEL
        + b"\x01\x090100"
    )
    blob = tmp_path / "tiny_chunks"
    blob.write_bytes(payload)
    want = _mmap_fuse_wires(str(blob))
    for chunk_size in (1, 7, 31, 32, 33, 64, 256):
        assert app_attest.fuse_wires(str(blob), _chunk_size=chunk_size) == want, chunk_size


def test_fuse_wires_releases_gil_for_concurrent_python_thread(tmp_path: Path) -> None:
    """A concurrent Python thread must make forward progress during ``fuse_wires``."""
    chunk = app_attest._FUSE_CHUNK_BYTES
    # 16 chunks (32 MiB) so multiple readinto syscalls release the GIL.
    blob = tmp_path / "gil_fw"
    with open(blob, "wb") as fh:
        zeros = b"\x00" * chunk
        for _ in range(16):
            fh.write(zeros)
        fh.write(FUSE_SENTINEL + b"\x01\x09010011011")

    ready = threading.Event()
    stop = threading.Event()
    ticks = 0

    def _ticker() -> None:
        nonlocal ticks
        ready.set()
        while not stop.is_set():
            ticks += 1
            time.sleep(0)

    thread = threading.Thread(target=_ticker, daemon=True)
    thread.start()
    try:
        assert ready.wait(timeout=5.0)
        before = ticks
        wires = app_attest.fuse_wires(str(blob))
        after = ticks
    finally:
        stop.set()
        thread.join(timeout=5.0)

    assert wires == [b"010011011"]
    assert after > before, "concurrent Python thread got zero GIL slices during fuse_wires"


@pytest.mark.skipif(sys.platform != "darwin", reason="installed app bundle is macOS-only")
def test_fuse_wires_and_newest_ctime_match_reference_on_installed_app() -> None:
    """Real-app parity check on ``/Applications/Local Operator.app`` when installed."""
    bundle = Path("/Applications/Local Operator.app")
    fw = bundle / _FRAMEWORK_REL
    if not fw.is_file():
        pytest.skip("installed /Applications/Local Operator.app not present")
    got_wires = app_attest.fuse_wires(str(fw))
    want_wires = _mmap_fuse_wires(str(fw))
    assert got_wires == want_wires
    assert app_attest.fuses_hardened(got_wires) is app_attest.fuses_hardened(want_wires)
    assert app_attest.newest_ctime(bundle) == _walk_newest_ctime(bundle)


_HELPER = "Contents/Frameworks/X Helper (Renderer).app/Contents/MacOS/X Helper (Renderer)"


def _bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "X.app"
    for rel in ("Contents/Info.plist", "Contents/MacOS/X", _HELPER, _FRAMEWORK_REL):
        (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
        (bundle / rel).write_bytes(b"genuine")
    return bundle


_FRAMEWORK_REL = "Contents/Frameworks/Electron Framework.framework/Versions/A/Electron Framework"


def test_newest_ctime_walks_the_whole_contents_tree(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    before = app_attest.newest_ctime(bundle)
    assert before == _walk_newest_ctime(bundle)
    time.sleep(0.02)
    # A nested file no fixed list named, written in place: the walk sees it.
    (bundle / _HELPER).write_bytes(b"attacker")
    after = app_attest.newest_ctime(bundle)
    assert after > before
    assert after == _walk_newest_ctime(bundle)
    # The bundle ROOT is excluded (TCC/LaunchServices xattrs bump it).
    settled = app_attest.newest_ctime(bundle)
    time.sleep(0.02)
    os.chmod(bundle, 0o755)
    assert app_attest.newest_ctime(bundle) == settled
    assert app_attest.bundle_of(_EXE) == Path("/Applications/Local Operator.app")
    assert app_attest.bundle_of("/Applications/X.app/Contents/Resources/python3") is None


def test_newest_ctime_matches_os_walk_with_symlinks_and_errors(tmp_path: Path) -> None:
    """``os.scandir`` traversal never follows symlinks, counts symlink ctime, and fails closed."""
    bundle = _bundle(tmp_path)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "external.bin"
    outside_file.write_bytes(b"outside")

    # Symlinks inside Contents: to an external file, to an external directory,
    # cyclic back to Contents, and broken.
    (bundle / "Contents/link_file").symlink_to(outside_file)
    (bundle / "Contents/link_dir").symlink_to(outside_dir)
    (bundle / "Contents/cycle").symlink_to(bundle / "Contents")
    (bundle / "Contents/broken").symlink_to(tmp_path / "nonexistent-target")
    baseline = app_attest.newest_ctime(bundle)
    assert baseline == _walk_newest_ctime(bundle)

    # Mutating a target outside the bundle must NOT affect newest_ctime (never followed).
    time.sleep(0.02)
    outside_file.write_bytes(b"updated outside")
    (outside_dir / "brand_new").write_bytes(b"new outside file")
    assert app_attest.newest_ctime(bundle) == baseline
    assert app_attest.newest_ctime(bundle) == _walk_newest_ctime(bundle)

    # Creating or replacing a symlink inside Contents bumps its own lstat ctime.
    time.sleep(0.02)
    (bundle / "Contents/fresh_link").symlink_to(bundle / "Contents/Info.plist")
    bumped = app_attest.newest_ctime(bundle)
    assert bumped > baseline
    assert bumped == _walk_newest_ctime(bundle)

    # Missing Contents or non-directory Contents raises OSError (fail closed).
    with pytest.raises(FileNotFoundError):
        app_attest.newest_ctime(tmp_path / "Missing.app")
    not_a_dir = tmp_path / "Bad.app"
    not_a_dir.mkdir()
    (not_a_dir / "Contents").write_bytes(b"file-not-dir")
    with pytest.raises(NotADirectoryError):
        app_attest.newest_ctime(not_a_dir)


# -- the table ---------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_table_is_single_use_content_bound_and_expires() -> None:
    clock = _Clock()
    table = AttestationTable(clock=clock)
    table.record("s", "a-1", "respond", {"q1": ["Yes"]}, [])
    # N13: different content consumes nothing.
    assert not table.consume("s", "a-1", "respond", {"q1": ["No, keep it"]}, [])
    assert not table.consume("s", "a-1", "revise", {"q1": ["Yes"]}, [])
    assert table.consume("s", "a-1", "respond", {"q1": ["Yes"]}, [])
    assert not table.consume("s", "a-1", "respond", {"q1": ["Yes"]}, [])  # single use
    table.record("s", "a-1", "respond", {"q1": ["Yes"]}, [])
    clock.now = app_attest.ATTESTATION_TTL_S + 1
    assert not table.consume("s", "a-1", "respond", {"q1": ["Yes"]}, [])


def test_image_digests_bind_question_mime_and_decoded_bytes() -> None:
    """R1-m1: the digest alone let an attested picture move to another question."""
    png = b"\x89PNG fake"
    digest = hashlib.sha256(png).hexdigest()
    wire = [
        {"question_id": "q1", "data_b64": base64.b64encode(png).decode(), "mime_type": "image/png"}
    ]
    assert app_attest.image_digests(wire) == [("q1", "image/png", digest)]
    table = AttestationTable()
    attested = app_attest.attested_images(
        [{"question_id": "q1", "mime_type": "image/png", "sha256": digest.upper()}]
    )
    assert attested is not None and attested == app_attest.image_digests(wire)
    for moved in (
        [{**wire[0], "question_id": "q2"}],
        [{**wire[0], "mime_type": "image/jpeg"}],
    ):
        table.record("s", "a", "respond", {"q1": ["x"], "q2": ["y"]}, attested)
        assert not table.consume(
            "s", "a", "respond", {"q1": ["x"], "q2": ["y"]}, app_attest.image_digests(moved)
        )
    assert table.consume(
        "s", "a", "respond", {"q1": ["x"], "q2": ["y"]}, app_attest.image_digests(wire)
    )
    assert app_attest.attested_images([{"question_id": "q1", "sha256": digest}]) is None
    assert app_attest.attested_images("x") is None


def test_a_dismissal_binds_its_reason() -> None:
    table = AttestationTable()
    table.record("s", "a", "dismiss", {}, [], "not needed")
    assert not table.consume("s", "a", "dismiss", {}, [], "injected")
    assert not table.consume("s", "a", "dismiss", {}, [])
    assert table.consume("s", "a", "dismiss", {}, [], "not needed")


def test_record_prunes_every_expired_row() -> None:
    """R1-n2: an attested-but-never-answered ask no longer keeps its row."""
    clock = _Clock()
    table = AttestationTable(clock=clock)
    table.record("s", "never-answered", "respond", {"q1": ["Yes"]}, [])
    clock.now = app_attest.ATTESTATION_TTL_S + 1
    table.record("s", "other", "respond", {"q1": ["Yes"]}, [])
    assert list(table._rows) == [("s", "other", "respond")]


# -- the listener protocol (injected token + verifier) --------------------------


class _FixedVerifier:
    def __init__(self, ok: bool) -> None:
        self.ok = ok
        self.calls = 0

    def verify(self, token: bytes) -> app_attest.Verdict:
        self.calls += 1
        return app_attest.Verdict(self.ok, "ok" if self.ok else "requirement:-67050", 1)


async def _dial(path: Path, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reader, writer = await asyncio.open_unix_connection(str(path))
    replies = [json.loads(await reader.readline())]
    if not replies[0]["ok"]:
        # A refused peer is closed right after its verdict; nothing more to send.
        writer.close()
        return replies
    for frame in frames:
        writer.write(json.dumps(frame).encode() + b"\n")
        await writer.drain()
        line = await reader.readline()
        if not line:
            break
        replies.append(json.loads(line))
    writer.close()
    return replies


@pytest.fixture
def short_root() -> Any:
    # AF_UNIX paths cap at 104 bytes and pytest's tmp_path on macOS is long.
    root = tempfile.mkdtemp(prefix="lopat", dir="/tmp" if sys.platform == "darwin" else None)
    yield Path(root)
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.asyncio
async def test_listener_records_frames_only_for_a_verified_peer(short_root: Path) -> None:
    good = AttestService("sid-1", verifier=_FixedVerifier(True), token_of=lambda s: _token())
    path = await good.start(short_root / "run")
    assert path is not None
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    frame = {
        "op": "ask_attest",
        "session_id": "sid-1",
        "ask_id": "a-1",
        "act": "respond",
        "answers": {"q1": ["Yes"]},
        "images": [],
    }
    replies = await _dial(
        path,
        [
            frame,
            {**frame, "session_id": "other"},
            {**frame, "act": "x"},
            # R1-m2: passes the shape checks, then raises TypeError inside the
            # table's normalisation; a refusal, not an escaped exception, and
            # the connection stays usable.
            {**frame, "answers": {"q1": 5}},
            {**frame, "images": [{"question_id": "q1"}]},
            {**frame, "reason": 5},
        ],
    )
    assert replies == [
        {"ok": True},
        {"ok": True},
        {"ok": False, "reason": "wrong-session"},
        {"ok": False, "reason": "bad-frame"},
        {"ok": False, "reason": "bad-frame"},
        {"ok": False, "reason": "bad-frame"},
        {"ok": False, "reason": "bad-frame"},
    ]
    assert good.table.consume("sid-1", "a-1", "respond", {"q1": ["Yes"]}, [])
    await good.close()
    assert not path.exists()

    bad = AttestService("sid-1", verifier=_FixedVerifier(False), token_of=lambda s: _token())
    path = await bad.start(short_root / "run")
    assert path is not None
    replies = await _dial(path, [frame])
    # Refused at accept and closed: the frame never reaches the table.
    assert replies == [{"ok": False, "reason": "requirement:-67050"}]
    assert not bad.table.consume("sid-1", "a-1", "respond", {"q1": ["Yes"]}, [])
    await bad.close()


@pytest.mark.asyncio
async def test_accept_log_reports_verify_ms(
    short_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The accept-time verdict log carries the end-to-end verify duration in ms."""

    class _SlowVerifier:
        def verify(self, token: bytes) -> app_attest.Verdict:
            time.sleep(0.03)
            return app_attest.Verdict(True, "ok", 1)

    service = AttestService("sid-ms", verifier=_SlowVerifier(), token_of=lambda s: _token())
    path = await service.start(short_root / "run")
    assert path is not None
    try:
        with caplog.at_level(logging.INFO, logger=app_attest.__name__):
            replies = await _dial(path, [])
    finally:
        await service.close()
    assert replies == [{"ok": True}]

    lines = [
        r.getMessage()
        for r in caplog.records
        if r.name == app_attest.__name__ and r.getMessage().startswith("attest: peer=")
    ]
    assert len(lines) == 1
    fields = lines[0].split()
    assert fields[:4] == ["attest:", "peer=1", "verdict=ok", "reason=ok"]
    assert len(fields) == 5 and fields[4].startswith("verify_ms="), lines[0]
    assert float(fields[4].partition("=")[2]) >= 15.0


@pytest.mark.asyncio
async def test_a_successors_socket_is_not_unlinked_by_the_retiring_runtime(
    short_root: Path,
) -> None:
    old = AttestService("sid-2", verifier=_FixedVerifier(True), token_of=lambda s: _token())
    new = AttestService("sid-2", verifier=_FixedVerifier(True), token_of=lambda s: _token())
    path = await old.start(short_root / "run")
    assert await new.start(short_root / "run") == path
    await old.close()
    assert path is not None and path.exists()
    await new.close()
    assert not path.exists()


@pytest.mark.asyncio
async def test_the_runtime_binds_the_contract_path(
    short_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q1: the app dials ``<config>/run/attest/<sid>.sock``.

    Driven through the REAL ``RuntimeServer._start_attest_listener`` so the
    namespace it passes to ``run_dir`` is what is pinned; UI PR #3 implements
    exactly this path, so a change here must change the app too.
    """
    from local_operator.session.runtime.server import RuntimeServer

    monkeypatch.setattr(app_attest, "supported", lambda: True)
    server = types.SimpleNamespace(
        _record=types.SimpleNamespace(session_id="sidQ1"), _config_root=short_root, _attest=None
    )
    await RuntimeServer._start_attest_listener(server)  # type: ignore[arg-type]
    try:
        assert server._attest is not None
        assert server._attest.path == short_root / "run" / "attest" / "sidQ1.sock"
        assert oct((short_root / "run" / "attest").stat().st_mode & 0o777) == "0o700"
        assert not (short_root / "run" / "mobile").exists()
    finally:
        if server._attest is not None:
            await server._attest.close()


@pytest.mark.asyncio
async def test_a_symlinked_attest_dir_binds_nothing(short_root: Path) -> None:
    """R1-n1: the leaf is ``lstat``-checked, so a planted symlink is not followed."""
    elsewhere = short_root / "elsewhere"
    elsewhere.mkdir(mode=0o755)
    (short_root / "run").mkdir()
    (short_root / "run" / "attest").symlink_to(elsewhere)
    service = AttestService("sid-l", verifier=_FixedVerifier(True))
    assert await service.start(short_root / "run" / "attest") is None
    assert oct(elsewhere.stat().st_mode & 0o777) == "0o755"  # not chmod'ed through
    assert list(elsewhere.iterdir()) == []


@pytest.mark.asyncio
async def test_a_too_long_path_binds_nothing(short_root: Path) -> None:
    service = AttestService("s" * 120, verifier=_FixedVerifier(True))
    assert await service.start(short_root / "run") is None


# -- the stamp matrix through the real dispatch ---------------------------------


_LOCAL_UNPROVEN = _ConnectionAuthority(locality="local", surface="desktop", kind="attach")
_PROVED = _ConnectionAuthority(
    locality="local", surface="desktop", kind="attach", operator_proved=True
)


def _attest_rig(rig: Any) -> AttestationTable:
    """Give the rig's server an attestation table, as ``_start_attest_listener`` does."""
    table = AttestationTable()
    rig.server._attest = types.SimpleNamespace(session_id=rig.session_id, table=table)
    return table


@pytest.mark.asyncio
async def test_n1_a_key_holder_claiming_desktop_stays_unverified(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N1")
    _attest_rig(rig)
    reply = await rig.dispatch(
        "ask_respond",
        {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}, "by": "desktop"},
        _LOCAL_UNPROVEN,
    )
    assert isinstance(reply, surfaces.StampedReceipt) and reply == "answered"
    assert reply.surface == "unverified"
    assert rig.record()["answered_by"] == {"surface": "unverified"}


@pytest.mark.asyncio
async def test_an_attested_answer_is_desktop_and_lifts_the_delete(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="OK")
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "respond", {"q1": ["Yes"]}, [])
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _LOCAL_UNPROVEN
    )
    assert reply.surface == "desktop"
    assert surfaces.consent_bearing(reply.surface) is True
    # R1-m3: the proof is persisted beside the stamp, not only logged.
    assert rig.record()["answered_by"] == {"surface": "desktop", "proof": "app-signature"}
    outcome, judge_calls = await rig.guard()
    assert outcome is not None and outcome.blocked is False and judge_calls == 0


@pytest.mark.asyncio
async def test_an_unproven_revision_drops_the_persisted_proof(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="PRF")
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "respond", {"q1": ["No"]}, [])
    await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["No"]}}, _LOCAL_UNPROVEN
    )
    await rig.dispatch(
        "ask_revise", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _LOCAL_UNPROVEN
    )
    # Weakest surface AND no signature over words nobody attested.
    assert rig.record()["answered_by"] == {"surface": "unverified"}


@pytest.mark.asyncio
async def test_a_dismiss_with_an_unattested_reason_is_unverified(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="DIS")
    # The wire admits only ``moot``/``answered_in_chat``; a tampered serve
    # swapping one for the other is exactly what binding the reason refuses.
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "dismiss", {}, [], "moot")
    reply = await rig.dispatch(
        "ask_dismiss", {"ask_id": rig.ask_id, "reason": "answered_in_chat"}, _LOCAL_UNPROVEN
    )
    assert reply.surface == "unverified"
    # The operator's attestation is intact for the reason they chose.
    assert table.consume(rig.session_id, rig.ask_id, "dismiss", {}, [], "moot")


def test_a_malformed_frame_stamps_unverified_instead_of_raising() -> None:
    """R1-m2: ``consume``'s normalisation raising must not escape the stamp."""
    from local_operator.session.runtime.server import _ask_answer_stamp

    server = types.SimpleNamespace(
        _handle=None,
        _attest=types.SimpleNamespace(session_id="s", table=AttestationTable()),
    )
    for frame in ({"answers": {"q1": 5}}, {"answers": {}, "images": 5}):
        label = _ask_answer_stamp(server, "ask_respond", frame, _LOCAL_UNPROVEN, ask_id="a")
        assert label == "unverified"


@pytest.mark.asyncio
async def test_n13_attested_content_must_match_the_frame(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N13")
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "respond", {"q1": ["No, keep it"]}, [])
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _LOCAL_UNPROVEN
    )
    assert reply.surface == "unverified"
    assert rig.record()["answered_by"] == {"surface": "unverified"}
    # The operator's attestation was not burned by the mismatching frame.
    assert table.consume(rig.session_id, rig.ask_id, "respond", {"q1": ["No, keep it"]}, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authority",
    [
        _ConnectionAuthority(
            locality="remote", surface="desktop", kind="attach", operator_proved=True
        ),
        _ConnectionAuthority(locality="local", surface="desktop", kind="daemon"),
    ],
    ids=["mesh-relay", "phone-daemon"],
)
async def test_n15_relayed_frames_are_remote_and_never_consume(
    home: Any, authority: _ConnectionAuthority  # noqa: F811
) -> None:
    rig = _Rig(*home, tag=f"N15{authority.kind}")
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "respond", {"q1": ["Yes"]}, [])
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, authority
    )
    assert reply.surface == "remote"
    assert table.consume(rig.session_id, rig.ask_id, "respond", {"q1": ["Yes"]}, [])


def _inherit(rig: Any) -> None:
    """Make the rig's ask one an EARLIER runtime minted: forget it was minted here."""
    surfaces._MINTED_HERE.discard((rig.session_id, rig.ask_id))
    assert not rig.queue.minted_here(rig.ask_id)


@pytest.mark.asyncio
async def test_n17_a_cold_starters_cap_cannot_answer_an_inherited_ask(
    home: Any,  # noqa: F811
) -> None:
    rig = _Rig(*home, tag="N17")
    assert rig.queue.minted_here(rig.ask_id)  # enqueue registered it
    _inherit(rig)
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _PROVED
    )
    assert reply.surface == "unverified"
    assert surfaces.consent_bearing(reply.surface) is False
    outcome, judge_calls = await rig.guard()
    assert outcome is not None and outcome.blocked is True


@pytest.mark.asyncio
async def test_n17_the_legacy_mirror_follows_the_minted_rule(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N17m")
    _inherit(rig)
    await rig.dispatch(
        "ask_answer", {"request_id": mirror_request_id(rig.ask_id, 0), "value": "Yes"}, _PROVED
    )
    assert rig.record()["answered_by"] == {"surface": "unverified"}


@pytest.mark.asyncio
async def test_n17_a_verified_surface_answers_an_inherited_ask(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N17v")
    _inherit(rig)
    table = _attest_rig(rig)
    table.record(rig.session_id, rig.ask_id, "respond", {"q1": ["Yes"]}, [])
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _PROVED
    )
    assert reply.surface == "desktop"


@pytest.mark.asyncio
async def test_n17_a_cap_still_vouches_for_an_ask_minted_here(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N17h")
    reply = await rig.dispatch(
        "ask_respond", {"ask_id": rig.ask_id, "answers": {"q1": ["Yes"]}}, _PROVED
    )
    assert reply.surface == "desktop"


@pytest.mark.asyncio
async def test_a_proved_answer_racing_the_queued_append_is_still_desktop(
    home: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Issue #6215 follow-up: minted-here must be true before the row is visible.

    Native Windows CI caught an ``ask_respond`` that observed the queued row in
    asks.jsonl in the window between ``store.append_event_outcome`` publishing
    it and ``enqueue`` calling ``note_minted``: the proved local desktop answer
    was stamped ``unverified`` with ``minted=False`` (fail-closed, but wrong for
    an ask this very process had just minted). Force that interleaving
    deterministically: while ``enqueue`` is still inside its append call, right
    after the real write returned (row visible), run the runtime's REAL stamp
    arm for a proved local desktop answer and record that answer through the
    real queue. At that moment minted-here must already hold.
    """
    from local_operator.asks import store as ask_store
    from local_operator.session.runtime.server import _ask_answer_stamp

    rig = _Rig(*home, tag="MINTEDRACE")
    real_append = ask_store.append_event_outcome
    stamped: list[tuple[str, str]] = []

    def append_then_answer(session_dir, event):
        outcome = real_append(session_dir, event)
        if event.get("kind") == ask_store.EVENT_QUEUED and outcome == ask_store.APPEND_OK:
            ask_id = str(event["ask_id"])
            label = _ask_answer_stamp(
                rig.server,
                "ask_respond",
                {"ask_id": ask_id, "answers": {"q1": ["Yes"]}},
                _PROVED,
                ask_id=ask_id,
            )
            stamped.append((ask_id, label))
            answered = rig.queue.respond(ask_id, {"q1": ["Yes"]}, by=label)
            assert answered.get("ok"), answered
        return outcome

    monkeypatch.setattr(ask_store, "append_event_outcome", append_then_answer)
    questions = [
        {
            "id": "q1",
            "question": "Delete the raced victim?",
            "options": [{"label": "Yes"}, {"label": "No, keep it"}],
        }
    ]
    receipt = rig.queue.enqueue(questions, "1h")
    assert receipt.get("ok"), receipt
    ask_id = str(receipt["details"]["ask_id"])
    assert stamped == [(ask_id, "desktop")], (
        "a proved desktop answer landing as soon as the queued row was visible was "
        f"stamped {stamped!r}; minted-here must be recorded before the append "
        "publishes the row"
    )
    assert rig.queue.minted_here(ask_id) is True
    folded = ask_store.fold(
        ask_store.read_events(ask_store.session_dir(rig.config, rig.session_id)),
        ask_store.now_ms(),
    )
    record = next(r for r in folded if r["ask_id"] == ask_id)
    assert record["status"] == "answered"
    assert record["answered_by"] == {"surface": "desktop"}


def test_n18_answered_in_chat_is_unchanged(home: Any) -> None:  # noqa: F811
    rig = _Rig(*home, tag="N18")
    _inherit(rig)
    out = rig.queue.withdraw(rig.ask_id, reason="answered_in_chat", answers={"q1": ["Yes"]})
    assert out.get("ok"), out
    assert rig.record()["answered_by"]["surface"] == "chat"


def test_consent_bearing_is_unknown_for_an_old_runtime() -> None:
    assert surfaces.consent_bearing(None) is None
    receipt = surfaces.StampedReceipt("answered")
    assert receipt == "answered" and receipt.surface is None


# -- macOS: the real verifier refuses nc and Python (N2) -------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Security.framework is macOS-only")
@pytest.mark.asyncio
async def test_real_verifier_refuses_nc_and_python(short_root: Path) -> None:
    service = AttestService("sid-n2")
    path = await service.start(short_root / "run")
    assert path is not None
    clients = [["/usr/bin/nc", "-U", str(path)]]
    probe = (
        f"import socket; s = socket.socket(socket.AF_UNIX); s.connect({str(path)!r}); "
        "print(s.recv(512).decode())"
    )
    for python in ("/opt/homebrew/bin/python3", sys.executable):
        if os.path.exists(python):
            clients.append([python, "-c", probe])
    try:
        for argv in clients:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), 60)
            reply = json.loads(out.decode().strip().splitlines()[0])
            assert reply["ok"] is False, (argv[0], reply)
            assert reply["reason"].startswith("requirement:"), (argv[0], reply)
    finally:
        await service.close()


def test_the_attach_client_surfaces_the_stamped_label() -> None:
    """``AttachClient.ask_respond``'s receipt carries the ack's ``surface``."""
    from local_operator.mobile.attach_client import _stamped_receipt

    receipt = _stamped_receipt({"op": "ack", "detail": "answered", "surface": "desktop"})
    assert receipt == "answered" and receipt.surface == "desktop"
    assert surfaces.consent_bearing(receipt.surface) is True
    old = _stamped_receipt({"op": "ack", "detail": "answered"})
    assert old.surface is None and surfaces.consent_bearing(old.surface) is None
