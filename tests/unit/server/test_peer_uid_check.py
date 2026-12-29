"""Same-OS-user check on loopback connections (``server/peer_check.py``).

What these pin, and why each matters:

* the per-connection decision (same user admitted, foreign refused with 403,
  unknown owner refused with retryable 503 ``peer_uid_unknown``, root only
  where the kernel can attribute it, error -> one retry -> refuse) with injected
  lookups, so every branch runs on every OS, plus the flood/burst properties
  (hint lane ahead of slow scans, slot waiting, abandoned scans stopped);
* the ``/proc/net/tcp`` parser on fixture text (v4, v6, ``::ffff:``, uid 0,
  overflow 65534, TIME_WAIT, orphaned FIN_WAIT2 / inode 0, full 4-tuple
  strictness);
* the skip modes and their ONE notice -- the operator's "zero friction"
  constraint lives there;
* the uvicorn coupling: real servers booted through the gated protocol, so an
  uvicorn upgrade that changes ``connection_made`` fails here, including the
  proof that a refused connection never reaches the app;
* the real native mechanism (macOS libproc / Linux procfs) on a real child
  connection, and a desktop-style ``/health`` plus a ``/v1/static`` preview
  through the real app and the real gate.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import http.client
import ipaddress
import json
import logging
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from local_operator.server import peer_check as pc

NATIVE = sys.platform == "darwin" or sys.platform.startswith("linux")
MY_UID = os.getuid() if hasattr(os, "getuid") else -1
LOGGER = "local_operator.server.peer_check"


def _ep(host: str, port: int) -> pc.Endpoint:
    return pc.normalize_endpoint(host, port)


class FakeLookup:
    """A ``PeerLookup`` whose answers are scripted, recording every call."""

    mechanism = "fake"

    def __init__(self, *answers: Any, admits_root: bool = False) -> None:
        self.answers = list(answers)
        self.admits_root = admits_root
        self.calls: list[tuple[pc.Endpoint, pc.Endpoint]] = []

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self.calls.append((client, server))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            answer = answer()
        assert answer is None or isinstance(answer, int)
        return answer


def _enforcing(lookup: pc.PeerLookup) -> pc.PeerGate:
    return pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), lookup)


def _check(gate: pc.PeerGate) -> pc.Decision:
    return asyncio.run(gate.check(_ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)))


# --------------------------------------------------------------------------
# Decision policy
# --------------------------------------------------------------------------


def test_same_user_is_admitted_on_one_lookup() -> None:
    lookup = FakeLookup(MY_UID)
    assert _check(_enforcing(lookup)).admit
    assert len(lookup.calls) == 1


def test_foreign_user_is_refused_with_403_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    decision = _check(_enforcing(FakeLookup(MY_UID + 1000)))
    assert not decision.admit
    assert decision.response.startswith(b"HTTP/1.1 403 ")
    assert b"connection: close" in decision.response
    assert f"owned by uid {MY_UID + 1000}" in caplog.text


def test_refusal_log_is_rate_limited_per_uid(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    gate = _enforcing(FakeLookup(MY_UID + 1000))
    for _ in range(5):
        assert not _check(gate).admit
    assert sum("refused a loopback connection" in r.message for r in caplog.records) == 1


def test_suppressed_refusals_are_counted_in_the_next_log_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    gate = _enforcing(FakeLookup(MY_UID + 1000))
    key = str(MY_UID + 1000)

    def lines() -> list[str]:
        return [r.message for r in caplog.records if "refused a loopback connection" in r.message]

    for _ in range(4):  # one logged, three suppressed inside the interval
        assert not _check(gate).admit
    assert len(lines()) == 1 and "suppressed" not in lines()[0]

    gate._last_logged[key] = time.monotonic() - pc.REFUSAL_LOG_INTERVAL_S
    assert not _check(gate).admit
    assert len(lines()) == 2
    assert "3 repeats suppressed since the last line" in lines()[1], lines()[1]

    # The counter resets once reported: a single suppressed repeat is singular.
    assert not _check(gate).admit
    gate._last_logged[key] = time.monotonic() - pc.REFUSAL_LOG_INTERVAL_S
    assert not _check(gate).admit
    assert len(lines()) == 3
    assert "1 repeat suppressed since the last line" in lines()[2], lines()[2]


def test_root_is_admitted_only_where_the_mechanism_can_see_root() -> None:
    # Linux: uid 0 is positively attributed and admitted (manager decision 1).
    assert _check(_enforcing(FakeLookup(0, admits_root=True))).admit
    # macOS: root is never visible, so a uid-0 answer must not be admitted.
    assert not _check(_enforcing(FakeLookup(0, admits_root=False))).admit


@pytest.mark.skipif(MY_UID == 0, reason="the daemon user is root here")
def test_overflow_uid_is_refused() -> None:
    assert not _check(_enforcing(FakeLookup(65534, admits_root=True))).admit


def test_not_found_is_rescanned_once_then_refused_with_retryable_503(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unknown owner: still refused, never admitted, but 503 + peer_uid_unknown
    so a fresh same-user socket whose owner row is not there yet can retry."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    lookup = FakeLookup(None)
    decision = _check(_enforcing(lookup))
    assert not decision.admit
    assert decision.response.startswith(b"HTTP/1.1 503 "), decision.response
    assert b"peer_uid_unknown" in decision.response
    assert b"not this daemon's OS user" not in decision.response
    assert len(lookup.calls) == 3
    assert f"not owned by uid {MY_UID}" in caplog.text
    assert "peer_uid_unknown" in caplog.text


def test_not_found_then_found_on_rescan_is_admitted() -> None:
    lookup = FakeLookup(None, MY_UID)
    assert _check(_enforcing(lookup)).admit


def test_a_client_that_already_closed_is_not_found_without_a_rescan_or_a_refusal_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A scan of live sockets can only say "not found" for a socket that has
    gone, which is not evidence about an OS user. Live (2026-12-28): 20 of 26
    refusal lines were the desktop's aborted fetches, each also paying full
    walks while holding scan slots."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    lookup = FakeLookup(None)
    decision = asyncio.run(
        _enforcing(lookup).check(
            _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111), peer_gone=lambda: True
        )
    )
    assert not decision.admit, "closed quietly, never admitted"
    assert decision.response == b"", "nothing to answer on a socket the client closed"
    assert len(lookup.calls) == 0, "already-closed client skips even the first full scan"
    assert "refused" not in caplog.text


def test_a_connected_client_is_still_refused_after_the_rescan() -> None:
    lookup = FakeLookup(None)
    decision = asyncio.run(
        _enforcing(lookup).check(
            _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111), peer_gone=lambda: False
        )
    )
    assert decision.response.startswith(b"HTTP/1.1 503 ")
    assert b"peer_uid_unknown" in decision.response
    assert len(lookup.calls) == 3, "the bounded 2-step rescan still happens for a live client"


def test_a_client_that_closes_during_the_rescan_pause_is_closed_quietly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    gone = False

    def lookup_fn() -> int | None:
        nonlocal gone
        # Alive for the first scan, then closes before/during the rescan.
        if len(lookup.calls) == 2:
            gone = True
        return None

    lookup = FakeLookup(lookup_fn, lookup_fn)
    decision = asyncio.run(
        _enforcing(lookup).check(
            _ep("127.0.0.1", 50000),
            _ep("127.0.0.1", 1111),
            peer_gone=lambda: gone,
        )
    )
    assert not decision.admit and decision.response == b""
    assert len(lookup.calls) == 2
    assert "refused" not in caplog.text


def test_error_is_retried_then_refused_with_503(caplog: pytest.LogCaptureFixture) -> None:
    """Fail-closed after a bounded number of attempts: a transient fault delays
    the 503 (the live 2026-12-28 starved window lasted seconds), never admits."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    lookup = FakeLookup(OSError("boom"))
    decision = _check(_enforcing(lookup))
    assert decision.response.startswith(b"HTTP/1.1 503 ")
    assert len(lookup.calls) == pc.LOOKUP_ERROR_ATTEMPTS >= 3, "bounded retries, then refuse"
    assert "lookup error after 3 attempts: OSError: boom" in caplog.text


def test_two_transient_errors_then_success_is_admitted_without_a_refusal_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two starved attempts are still admitted on the third -- and never by
    failing open: the answer is the lookup's own."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    lookup = FakeLookup(OSError("starved"), OSError("starved"), MY_UID)
    assert _check(_enforcing(lookup)).admit
    assert len(lookup.calls) == 3
    assert "refused" not in caplog.text


def test_error_then_success_on_retry_is_admitted_without_a_refusal_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    assert _check(_enforcing(FakeLookup(OSError("transient"), MY_UID))).admit
    assert "refused" not in caplog.text


def test_timeout_counts_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    lookup = FakeLookup(lambda: time.sleep(0.2) or MY_UID)
    decision = _check(_enforcing(lookup))
    assert decision.response.startswith(b"HTTP/1.1 503 ")


def test_no_free_slot_within_the_budget_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap still bounds work: a slot that never frees ends in 503, not a hang."""
    monkeypatch.setattr(pc, "MAX_PENDING_LOOKUPS", 0)
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    lookup = FakeLookup(MY_UID)
    assert _check(_enforcing(lookup)).response.startswith(b"HTTP/1.1 503 ")
    assert lookup.calls == []


class HintedFakeLookup(FakeLookup):
    """A lookup with a hint lane: ``hinted`` clients answer at once, the rest scan slowly."""

    def __init__(self, *answers: Any, hinted: set[pc.Endpoint], **kw: Any) -> None:
        super().__init__(*answers, **kw)
        self.hinted = hinted
        self.hint_calls: list[pc.Endpoint] = []

    def hinted_owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self.hint_calls.append(client)
        return MY_UID if client in self.hinted else None

    def hinted_owner_uids(self, pairs: list[tuple[pc.Endpoint, pc.Endpoint]]) -> list[int | None]:
        return [self.hinted_owner_uid(c, s) for c, s in pairs]


class SlowHintWalkLookup:
    """32 saved hint pids that each cost ``per_pid_s`` to inspect, like libproc.

    Offers the hint lane both ways so the same test runs against the old
    per-connection lane (``hinted_owner_uid``, one walk per call) and the batched
    one (``hinted_owner_uids``, one walk per pass). ``walks`` counts walks.
    """

    mechanism = "fake"
    admits_root = False

    def __init__(self, me: pc.Endpoint, per_pid_s: float = 0.001, hints: int = 32) -> None:
        self.me, self.per_pid_s, self.hints = me, per_pid_s, hints
        self.walks = 0
        self.full_scans: list[pc.Endpoint] = []

    def _walk(self) -> None:
        self.walks += 1
        # One sleep for the whole walk, not one per pid: each wake must retake
        # the GIL from the flood-busy loop thread (up to the 5 ms switch
        # interval), which would make the fake's cost the convoy, not the pids.
        time.sleep(self.per_pid_s * self.hints)

    def hinted_owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self._walk()
        return MY_UID if client == self.me else None

    def hinted_owner_uids(self, pairs: list[tuple[pc.Endpoint, pc.Endpoint]]) -> list[int | None]:
        self._walk()
        return [MY_UID if c == self.me else None for c, _ in pairs]

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self.full_scans.append(client)
        return MY_UID if client == self.me else None  # foreign: not found, at once


async def _gather_checks(gate: pc.PeerGate, ports: range) -> list[pc.Decision]:
    server = _ep("127.0.0.1", 1111)
    return await asyncio.gather(*(gate.check(_ep("127.0.0.1", p), server) for p in ports))


def test_hinted_same_user_is_admitted_while_slow_scans_saturate_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 regression: a flood of slow not-found scans must not delay a hinted owner.

    Before the hint lane, the hinted connection queued FIFO behind every
    foreign scan on the 2 workers (and hit the pending cap at ~64), so a
    modest foreign rate turned the desktop's new connections into 503s.
    """
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 5.0)
    me = _ep("127.0.0.1", 40000)
    lookup = HintedFakeLookup(lambda: time.sleep(0.3), hinted={me})
    gate = _enforcing(lookup)

    async def scenario() -> tuple[pc.Decision, float, list[pc.Decision]]:
        flood = asyncio.ensure_future(_gather_checks(gate, range(50000, 50040)))
        await asyncio.sleep(0.05)  # the flood's scans occupy both workers
        started = time.monotonic()
        decision = await gate.check(me, _ep("127.0.0.1", 1111))
        elapsed = time.monotonic() - started
        flood.cancel()
        try:
            refused = await flood
        except asyncio.CancelledError:
            refused = []
        return decision, elapsed, refused

    decision, elapsed, _ = asyncio.run(scenario())
    assert decision.admit
    # Behind 40 x 2 queued 300 ms scans the old FIFO path waited seconds.
    assert elapsed < 0.25, elapsed
    assert me not in [c for c, _ in lookup.calls]  # never needed a full scan


def test_hinted_same_user_is_admitted_fast_under_a_sustained_foreign_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6 regression: a foreign flood must not starve the hint lane itself.

    Every connection passes through the hint lane. When each foreign miss walked
    all 32 saved pids on its own (~35 ms here), ~1000 foreign connections/s
    outran the one worker, the lane's FIFO grew without bound and a hinted
    same-user connection waited out the whole timeout. Batched, a pass answers
    everything queued from one walk, so the same-user wait is ~2 walks.
    """
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 1.0)
    me = _ep("127.0.0.1", 40000)
    server = _ep("127.0.0.1", 1111)
    lookup = SlowHintWalkLookup(me)
    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), lookup)

    async def scenario() -> tuple[pc.Decision, float, int, int]:
        tasks: list[asyncio.Task[pc.Decision]] = []
        stop = asyncio.Event()

        async def flood() -> None:
            port = 20000
            while not stop.is_set():  # ~1000/s: 10 new foreign connections per 10 ms
                for _ in range(10):
                    tasks.append(asyncio.ensure_future(gate.check(_ep("127.0.0.1", port), server)))
                    port += 1
                await asyncio.sleep(0.01)

        flooder = asyncio.ensure_future(flood())
        await asyncio.sleep(0.8)  # let a backlog build, if the lane can build one
        walks_before, started = lookup.walks, time.monotonic()
        decision = await gate.check(me, server)
        elapsed = time.monotonic() - started
        waited_walks = lookup.walks - walks_before
        stop.set()
        await flooder
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return decision, elapsed, len(tasks), waited_walks

    decision, elapsed, foreign, waited_walks = asyncio.run(scenario())
    assert decision.admit
    # Old lane: ~1.0 s (the timeout), then a full scan. Batched: the running
    # pass, its own pass, and at most the next one starting before it resumes.
    # Counting walks keeps this exact on a loaded host, where the fake's 32 ms
    # sleep was measured at 150-190 ms (load average ~34).
    assert waited_walks <= 3, waited_walks
    # Wall time only separates the lanes coarsely (agent review R8): the old
    # lane waits the full timeout, so anything under it is the hint lane; the
    # walk count above is the exact check on a loaded host.
    assert elapsed < pc.LOOKUP_TIMEOUT_S, elapsed
    assert me not in lookup.full_scans  # answered by the hint lane
    # Cost scales per pass: far fewer walks than foreign connections.
    assert lookup.walks < foreign / 4, (lookup.walks, foreign)


def test_same_user_burst_wider_than_the_cap_gets_no_503() -> None:
    """R2/Q1 regression: 100 parallel fresh same-user connections are all admitted.

    The old cap refused the overflow instantly (QA: 100 -> 9 x 503); a burst now
    waits for a slot inside its attempt budget instead.
    """
    lookup = FakeLookup(lambda: time.sleep(0.002) or MY_UID)
    decisions = asyncio.run(_gather_checks(_enforcing(lookup), range(50000, 50100)))
    assert [d.admit for d in decisions] == [True] * 100


class StalledScanLookup:
    """A scan whose every step outlasts the budget: the syscall-blocked shape.

    ``should_stop`` is polled between steps, as libproc's scan does after each
    pid, but a step here takes longer than ``LOOKUP_TIMEOUT_S``, so the scan
    reports no progress while it sleeps -- which is what the budget bounds.
    """

    mechanism = "fake"
    admits_root = False
    stoppable = True

    def __init__(self, step_s: float = 0.2) -> None:
        self.step_s = step_s
        self.abandoned = 0
        self.lock = threading.Lock()

    def owner_uid(
        self,
        client: pc.Endpoint,
        server: pc.Endpoint,
        should_stop: Callable[[], bool] | None = None,
    ) -> int | None:
        for _ in range(1000):
            time.sleep(self.step_s)
            if should_stop is not None and should_stop():
                with self.lock:
                    self.abandoned += 1
                raise pc.LookupAbandoned("stop")
        return None


def test_timed_out_scans_are_stopped_and_release_their_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2: abandoned work is bounded -- a timed-out scan stops and frees its slot.

    Before, ``wait_for`` gave up on the future but the scan kept a worker for
    its full (not-found) length and its slot stayed counted until it ended.
    """
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    lookup = StalledScanLookup()
    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), lookup)

    async def scenario() -> int:
        decisions = await _gather_checks(gate, range(50000, 50010))
        assert all(d.response.startswith(b"HTTP/1.1 503 ") for d in decisions)
        for _ in range(100):  # the running scans stop within one step
            if gate._live_full_scans == 0:
                break
            await asyncio.sleep(0.01)
        return gate._live_full_scans

    assert asyncio.run(scenario()) == 0
    # Scans that were running when their callers gave up were told to stop
    # (the queued rest were cancelled before they ever ran).
    assert lookup.abandoned >= 1


# --------------------------------------------------------------------------
# A lookup that is walking is not on the clock (slow host, not a hung one)
# --------------------------------------------------------------------------


class ProgressingBatchLookup:
    """A batched walk that is slow in total but ticks between its steps.

    Like ``MacLibprocLookup.owner_uids``: one walk answers every pair in the
    pass, and it polls ``should_stop`` as it walks, so each call is a sign of
    progress.
    """

    mechanism = "fake"
    admits_root = False
    stoppable = True

    def __init__(self, walk_s: float, answer: int | None = MY_UID) -> None:
        self.walk_s, self.answer = walk_s, answer
        self.passes: list[int] = []
        self.ticks = 0
        self.abandoned = 0

    def owner_uids(
        self,
        pairs: list[tuple[pc.Endpoint, pc.Endpoint]],
        should_stop: Callable[[], bool] | None = None,
    ) -> list[int | None]:
        self.passes.append(len(pairs))
        deadline = time.monotonic() + self.walk_s
        while time.monotonic() < deadline:
            time.sleep(0.01)
            if should_stop is not None and should_stop():
                self.abandoned += 1
                raise pc.LookupAbandoned("stop")
            self.ticks += 1
        return [self.answer] * len(pairs)

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:  # pragma: no cover
        raise AssertionError("the gate must use the batched walk when it is offered")


class PortBatchLookup:
    """A batched walk whose answer is per client port (mine / another uid)."""

    mechanism = "fake"
    admits_root = False
    stoppable = True

    def __init__(self, foreign: set[int] | None = None, walk_s: float = 0.01) -> None:
        self.foreign = foreign or set()
        self.walk_s = walk_s
        self.passes: list[list[int]] = []

    def owner_uids(
        self,
        pairs: list[tuple[pc.Endpoint, pc.Endpoint]],
        should_stop: Callable[[], bool] | None = None,
    ) -> list[int | None]:
        self.passes.append([client[1] for client, _ in pairs])
        time.sleep(self.walk_s)
        if should_stop is not None and should_stop():
            raise pc.LookupAbandoned("stop")
        return [MY_UID + 1000 if client[1] in self.foreign else MY_UID for client, _ in pairs]

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:  # pragma: no cover
        raise AssertionError("the gate must use the batched walk when it is offered")


def test_a_cold_burst_after_a_restart_is_answered_by_one_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live 2026-12-28 refusal: a restarted daemon has no hint pids, so a
    ~15-connection reconnect burst paid one full walk per connection on two
    workers and the tail outlived the desktop's 2 s probe budget (503 at
    02:04:37, 2.7 s after the reload). One pass answers the whole burst."""
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.25)
    lookup = ProgressingBatchLookup(walk_s=0.05)
    started = time.monotonic()
    decisions = asyncio.run(_gather_checks(_enforcing(lookup), range(50000, 50020)))
    elapsed = time.monotonic() - started
    assert [d.admit for d in decisions] == [True] * 20
    assert lookup.passes == [20], lookup.passes  # ONE walk for all 20
    assert lookup.abandoned == 0
    # One walk per connection on two workers is 10 x 0.05 s of wall time at best.
    assert elapsed < 0.5, elapsed


def test_a_foreign_owner_in_the_same_batch_is_still_refused() -> None:
    """Batching changes the cost, not the verdict: each pair gets its own answer."""
    lookup = PortBatchLookup(foreign={50001})
    decisions = asyncio.run(_gather_checks(_enforcing(lookup), range(50000, 50003)))
    assert [d.admit for d in decisions] == [True, False, True]
    assert decisions[1].response.startswith(b"HTTP/1.1 403 ")
    assert len(lookup.passes) == 1, "every verdict came from the same walk"


class ProgressingLookup:
    """A stoppable scan that is slow in total but ticks between its steps.

    Like ``MacLibprocLookup.owner_uid``: it polls ``should_stop`` after every
    step it takes, so each call is a sign of progress. Total time is far past
    ``LOOKUP_TIMEOUT_S`` while no single step is (a step must stay well under
    the budget: a starved host stretches sleeps, so the tests give it 25x).
    """

    mechanism = "fake"
    admits_root = False
    stoppable = True

    def __init__(self, total_s: float, answer: int | None) -> None:
        self.total_s, self.answer = total_s, answer
        self.ticks = 0
        self.abandoned = 0

    def owner_uid(
        self,
        client: pc.Endpoint,
        server: pc.Endpoint,
        should_stop: Callable[[], bool] | None = None,
    ) -> int | None:
        deadline = time.monotonic() + self.total_s
        while time.monotonic() < deadline:
            time.sleep(0.01)
            if should_stop is not None and should_stop():
                self.abandoned += 1
                raise pc.LookupAbandoned("stop")
            self.ticks += 1
        return self.answer


def test_slow_but_progressing_scan_is_admitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live refusal (2026-12-27): a starved host slowed a same-user scan past
    the 1 s wall clock and the desktop got 503s; a scan that keeps walking is
    slow, not hung, and must be admitted."""
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.25)
    lookup = ProgressingLookup(total_s=0.75, answer=MY_UID)
    started = time.monotonic()
    assert _check(_enforcing(lookup)).admit
    elapsed = time.monotonic() - started
    assert elapsed > pc.LOOKUP_TIMEOUT_S * 2, elapsed
    assert lookup.ticks > 10 and lookup.abandoned == 0


def test_slow_but_progressing_scan_still_refuses_a_foreign_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.25)
    lookup = ProgressingLookup(total_s=0.75, answer=MY_UID + 1000)
    decision = _check(_enforcing(lookup))
    assert decision.response.startswith(b"HTTP/1.1 403 ")
    assert lookup.abandoned == 0


def test_scan_that_stops_progressing_is_abandoned_on_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked mechanism (no ticks) is still fail-closed, on time."""
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    lookup = StalledScanLookup(step_s=0.2)
    started = time.monotonic()
    decision = _check(_enforcing(lookup))
    elapsed = time.monotonic() - started
    assert decision.response.startswith(b"HTTP/1.1 503 ")
    # One retry, both abandoned within the budget -- not the scan's own length.
    assert elapsed < 0.5, elapsed
    give_up = time.monotonic() + 1.0
    while lookup.abandoned == 0 and time.monotonic() < give_up:
        time.sleep(0.01)
    assert lookup.abandoned >= 1


def test_a_lookup_that_never_ends_is_stopped_by_the_deadline_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Progress buys time up to ``LOOKUP_DEADLINE_S``, never an unbounded wait."""
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(pc, "LOOKUP_DEADLINE_S", 0.15)
    lookup = ProgressingLookup(total_s=30.0, answer=MY_UID)
    started = time.monotonic()
    decision = _check(_enforcing(lookup))
    elapsed = time.monotonic() - started
    assert decision.response.startswith(b"HTTP/1.1 503 ")
    assert elapsed < 2.0, elapsed  # two attempts, each capped at the ceiling
    give_up = time.monotonic() + 1.0
    while lookup.abandoned == 0 and time.monotonic() < give_up:
        time.sleep(0.01)
    assert lookup.abandoned >= 1, "the ceiling must also stop the scan"


def test_pairs_queued_for_the_next_pass_are_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 (round 1), now batched: waiting for a walk is still not "no progress".

    Connection 1 starts a pass that walks for two budgets while ticking; the
    other five arrive while it runs and wait for the NEXT pass -- longer than
    ``LOOKUP_TIMEOUT_S`` before their own walk starts. The lane IS walking, so
    that wait must not burn their budget.
    """
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.25)
    walk_s = 0.5  # two budgets: one walk must outlast the budget while ticking
    lookup = ProgressingBatchLookup(walk_s=walk_s)
    gate = _enforcing(lookup)
    server = _ep("127.0.0.1", 1111)

    async def scenario() -> tuple[list[pc.Decision], float]:
        started = time.monotonic()
        first = asyncio.ensure_future(gate.check(_ep("127.0.0.1", 50000), server))
        await asyncio.sleep(0.05)  # a pass is walking: the rest queue for the next
        rest = asyncio.ensure_future(_gather_checks(gate, range(50001, 50006)))
        decisions = list(await rest)
        decisions.insert(0, await first)
        return decisions, time.monotonic() - started

    decisions, elapsed = asyncio.run(scenario())
    assert [d.admit for d in decisions] == [True] * 6, [d.response[:24] for d in decisions]
    assert lookup.abandoned == 0
    # One pass for the first connection, ONE pass for the five that queued.
    assert lookup.passes == [1, 5], lookup.passes
    # The five necessarily waited out the whole first walk.
    assert elapsed >= walk_s, elapsed


def test_an_abandoned_scan_leaves_no_unretrieved_future_exception(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """m1 (round 1): the timeout dropped the wrapper around the job's future
    with the scan's ``LookupAbandoned`` still unread -- one asyncio "Future
    exception was never retrieved" record per attempt, 2 per refused check."""
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    caplog.set_level(logging.ERROR, logger="asyncio")
    gate = _enforcing(StalledScanLookup(step_s=0.2))

    async def scenario() -> pc.Decision:
        decision = await gate.check(_ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111))
        for _ in range(100):  # the abandoned scans raise and end first
            if gate._live_full_scans == 0:
                break
            await asyncio.sleep(0.01)
        return decision

    decision = asyncio.run(scenario())
    gc.collect()  # let the wrapper futures be finalised here, not later
    assert decision.response.startswith(b"HTTP/1.1 503 ")
    assert "never retrieved" not in caplog.text, caplog.text


class HintedProgressLookup(FakeLookup):
    """A hint lane whose one pass is slow in total but ticks as it walks."""

    hinted_progress = True

    def __init__(self, hinted: set[pc.Endpoint], total_s: float) -> None:
        super().__init__(MY_UID)
        self.hinted, self.total_s = hinted, total_s

    def hinted_owner_uids(
        self,
        pairs: list[tuple[pc.Endpoint, pc.Endpoint]],
        on_progress: Callable[[], None] | None = None,
    ) -> list[int | None]:
        deadline = time.monotonic() + self.total_s
        while time.monotonic() < deadline:
            time.sleep(0.01)
            if on_progress is not None:
                on_progress()
        return [MY_UID if c in self.hinted else None for c, _ in pairs]


class StalledHintLookup(FakeLookup):
    """A hint lane whose pass stops walking: it blocks and reports no progress.

    Held until ``release`` is set (5 s is a safety valve, not the point), so a
    check that returns while the pass is still blocked can only have stopped
    waiting on the budget -- and records which happened for the full scan.
    """

    hinted_progress = True

    def __init__(self, *answers: Any) -> None:
        super().__init__(*answers)
        self.release = threading.Event()
        self.pass_returned = False
        self.scan_saw_pass_returned = True

    def hinted_owner_uids(
        self,
        pairs: list[tuple[pc.Endpoint, pc.Endpoint]],
        on_progress: Callable[[], None] | None = None,
    ) -> list[int | None]:
        self.release.wait(5.0)
        self.pass_returned = True
        return [None] * len(pairs)

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self.scan_saw_pass_returned = self.pass_returned
        return super().owner_uid(client, server)


def test_a_result_that_arrived_is_not_turned_into_a_timeout_by_a_stall() -> None:
    """The loop itself can be starved for seconds (10.9 s in the live dump).

    When it wakes, a lookup that already answered must be read, not turned into
    a timeout because no progress was seen for longer than the budget.
    """

    async def scenario() -> Any:
        gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), FakeLookup(MY_UID))
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        fut.set_result(MY_UID)
        progress = pc._Progress()
        progress._last = time.monotonic() - 10.0  # nothing ticked for 10 s
        return await gate._await_lookup(fut, progress)

    assert asyncio.run(scenario()) == MY_UID


def test_hint_lane_that_keeps_walking_is_admitted_past_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.25)
    me, server = _ep("127.0.0.1", 40000), _ep("127.0.0.1", 1111)
    lookup = HintedProgressLookup(hinted={me}, total_s=0.75)
    started = time.monotonic()
    decision = asyncio.run(_enforcing(lookup).check(me, server))
    elapsed = time.monotonic() - started
    assert decision.admit
    assert elapsed > pc.LOOKUP_TIMEOUT_S * 2, elapsed
    assert lookup.calls == [], "answered by the hint lane, never a full scan"


def test_a_stalled_hint_lane_falls_through_to_the_full_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hint lane with no progress on the budget still falls through, as before:
    the lane may only make admission faster, never refuse or admit by itself.

    m2 (round 1): the stalled pass blocks until released, so the full scan
    deciding the connection while the pass has not returned is the proof that
    the budget -- not the pass finishing -- ended the wait.
    """
    monkeypatch.setattr(pc, "LOOKUP_TIMEOUT_S", 0.05)
    me, server = _ep("127.0.0.1", 40000), _ep("127.0.0.1", 1111)
    admitted = StalledHintLookup(MY_UID)
    try:
        assert asyncio.run(_enforcing(admitted).check(me, server)).admit
    finally:
        admitted.release.set()
    assert admitted.calls == [(me, server)], "the full scan decided it"
    assert not admitted.scan_saw_pass_returned, "the hint waiter gave up on the budget"
    foreign = StalledHintLookup(MY_UID + 1000)
    try:
        decision = asyncio.run(_enforcing(foreign).check(me, server))
    finally:
        foreign.release.set()
    assert decision.response.startswith(b"HTTP/1.1 403 ")
    assert foreign.calls == [(me, server)], "the full scan decided it"
    assert not foreign.scan_saw_pass_returned, "the hint waiter gave up on the budget"


# --------------------------------------------------------------------------
# Address normalisation and the /proc/net/tcp parser
# --------------------------------------------------------------------------


def test_ipv4_mapped_ipv6_is_normalised_to_ipv4() -> None:
    assert _ep("::ffff:127.0.0.1", 5) == (ipaddress.IPv4Address("127.0.0.1"), 5)
    assert _ep("::1", 5) == (ipaddress.IPv6Address("::1"), 5)
    assert _ep("127.0.0.1", 5) == (ipaddress.IPv4Address("127.0.0.1"), 5)


def _proc_hex(host: str, port: int) -> str:
    """Encode like the kernel does: 32-bit words in host byte order."""
    packed = ipaddress.ip_address(host).packed
    words = struct.unpack(f"={len(packed) // 4}I", packed)
    return "".join(f"{w:08X}" for w in words) + f":{port:04X}"


def _proc_row(
    local: tuple[str, int],
    remote: tuple[str, int],
    uid: int,
    state: str = "01",
    inode: int = 12345,
) -> str:
    return (
        f"   0: {_proc_hex(*local)} {_proc_hex(*remote)} {state} 00000000:00000000 "
        f"00:00000000 00000000 {uid:>5}        0 {inode} 1 0000000000000000 20 4 30 10 -1"
    )


_HEADER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt"
    "   uid  timeout inode"
)


def test_proc_parser_decodes_host_order_v4_and_v6() -> None:
    assert pc.parse_proc_net_address(_proc_hex("127.0.0.1", 1111)) == _ep("127.0.0.1", 1111)
    assert pc.parse_proc_net_address(_proc_hex("::1", 1111)) == _ep("::1", 1111)
    assert pc.parse_proc_net_address(_proc_hex("::ffff:127.0.0.1", 80)) == _ep("127.0.0.1", 80)
    # The literal the kernel prints for 127.0.0.1:1111 on little-endian hosts.
    if sys.byteorder == "little":
        assert pc.parse_proc_net_address("0100007F:0457") == _ep("127.0.0.1", 1111)


def test_proc_finder_returns_the_client_rows_uid() -> None:
    text = "\n".join(
        [
            _HEADER,
            # Our own accepted socket (local = us): must never be the match.
            _proc_row(("127.0.0.1", 1111), ("127.0.0.1", 50000), 4242),
            _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 1001),
        ]
    )
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) == 1001


def test_proc_finder_reports_progress_and_is_stoppable() -> None:
    """The Linux scan feeds the same progress budget the macOS walk does."""
    text = "\n".join(
        [_HEADER]
        + [_proc_row(("127.0.0.1", 50000 + i), ("127.0.0.1", 1111), 1001) for i in range(64)]
    )
    client, server = _ep("127.0.0.1", 50063), _ep("127.0.0.1", 1111)
    polls: list[int] = []

    def tick() -> bool:
        polls.append(1)
        return False

    assert pc.find_uid_in_proc_net(text, client, server, should_stop=tick) == 1001
    assert polls, "the table walk must report progress"
    with pytest.raises(pc.LookupAbandoned):
        pc.find_uid_in_proc_net(text, client, server, should_stop=lambda: True)


def test_proc_finder_reports_root_and_overflow_uids() -> None:
    text = "\n".join(
        [
            _HEADER,
            _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 0),
            _proc_row(("::1", 50001), ("::1", 1111), 65534),
        ]
    )
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) == 0
    assert pc.find_uid_in_proc_net(text, _ep("::1", 50001), _ep("::1", 1111)) == 65534


def test_proc_finder_matches_a_v4_mapped_row_in_tcp6() -> None:
    text = "\n".join(
        [_HEADER, _proc_row(("::ffff:127.0.0.1", 50000), ("::ffff:127.0.0.1", 1111), 1001)]
    )
    assert (
        pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("::ffff:127.0.0.1", 1111))
        == 1001
    )


def test_proc_finder_requires_the_full_four_tuple() -> None:
    """Same ports on a different loopback address are NOT the client."""
    text = "\n".join([_HEADER, _proc_row(("127.0.0.2", 50000), ("127.0.0.1", 1111), 1001)])
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) is None
    text = "\n".join([_HEADER, _proc_row(("127.0.0.1", 50000), ("127.0.0.3", 1111), 1001)])
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) is None


def test_proc_finder_ignores_time_wait_rows() -> None:
    """TIME_WAIT rows report uid 0; the root rule must never admit them."""
    text = "\n".join([_HEADER, _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 0, state="06")])
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) is None
    # As the kernel really prints it: timewait sockets carry inode 0 too.
    text = "\n".join(
        [_HEADER, _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 0, state="06", inode=0)]
    )
    assert pc.find_uid_in_proc_net(text, _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)) is None


def test_proc_finder_ignores_orphaned_fin_wait2_rows() -> None:
    """R1 regression: a closed client's FIN_WAIT2 timewait row must not read as root.

    The kernel prints timewait sockets with uid 0 and inode 0 and state = the
    timewait substate, 05 for an orphan that sent its FIN; a foreign user's
    connect-send-close would otherwise be admitted under the Linux root rule.
    """
    client, server = _ep("127.0.0.1", 50000), _ep("127.0.0.1", 1111)
    orphan = _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 0, state="05", inode=0)
    assert pc.find_uid_in_proc_net("\n".join([_HEADER, orphan]), client, server) is None
    # ...and end to end: with only that row, the Linux gate refuses (not found).
    lookup = FakeLookup(pc.find_uid_in_proc_net("\n".join([_HEADER, orphan]), client, server))
    lookup.admits_root = True
    assert not _check(_enforcing(lookup)).admit
    # A live socket on the same tuple (inode != 0) is still attributed, even
    # when it comes after the orphan row.
    live = _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 1001, state="01")
    assert pc.find_uid_in_proc_net("\n".join([_HEADER, orphan, live]), client, server) == 1001
    # A live FIN_WAIT2 socket a process still holds (not orphaned) keeps its uid.
    held = _proc_row(("127.0.0.1", 50000), ("127.0.0.1", 1111), 1001, state="05")
    assert pc.find_uid_in_proc_net("\n".join([_HEADER, held]), client, server) == 1001


def test_proc_finder_ignores_orphaned_tcp6_fin_wait2_and_time_wait_rows() -> None:
    """R7: the inode-0 rule holds for IPv6 ``tcp6`` rows too (``::1`` clients)."""
    client, server = _ep("::1", 50000), _ep("::1", 1111)
    for state in ("05", "06"):  # FIN_WAIT2, TIME_WAIT
        orphan = _proc_row(("::1", 50000), ("::1", 1111), 0, state=state, inode=0)
        assert pc.find_uid_in_proc_net("\n".join([_HEADER, orphan]), client, server) is None
        live = _proc_row(("::1", 50000), ("::1", 1111), 1001, state="01")
        assert pc.find_uid_in_proc_net("\n".join([_HEADER, orphan, live]), client, server) == 1001


def test_linux_lookup_batch_resolves_from_one_read(tmp_path: Path) -> None:
    tcp, tcp6 = tmp_path / "tcp", tmp_path / "tcp6"
    tcp.write_text(
        "\n".join([_HEADER, _proc_row(("127.0.0.1", 50001), ("127.0.0.1", 1111), 7)]) + "\n"
    )
    tcp6.write_text("\n".join([_HEADER, _proc_row(("::1", 50002), ("::1", 1111), 1001)]) + "\n")
    lookup = pc.LinuxProcNetLookup((str(tcp), str(tcp6)))
    pairs = [
        (_ep("127.0.0.1", 50001), _ep("127.0.0.1", 1111)),
        (_ep("::1", 50002), _ep("::1", 1111)),
        (_ep("127.0.0.1", 9), _ep("127.0.0.1", 1111)),
    ]
    assert lookup.owner_uids(pairs) == [7, 1001, None]
    with pytest.raises(pc.LookupAbandoned):
        lookup.owner_uids(pairs, should_stop=lambda: True)


def test_linux_lookup_rereads_its_preopened_tables(tmp_path: Path) -> None:
    tcp, tcp6 = tmp_path / "tcp", tmp_path / "tcp6"
    tcp.write_text(_HEADER + "\n")
    tcp6.write_text("\n".join([_HEADER, _proc_row(("::1", 50000), ("::1", 1111), 1001)]) + "\n")
    lookup = pc.LinuxProcNetLookup((str(tcp), str(tcp6)))
    assert lookup.owner_uid(_ep("::1", 50000), _ep("::1", 1111)) == 1001
    # A row added after open is seen: the fd is re-read from offset 0.
    tcp.write_text(
        "\n".join([_HEADER, _proc_row(("127.0.0.1", 50002), ("127.0.0.1", 1111), 7)]) + "\n"
    )
    assert lookup.owner_uid(_ep("127.0.0.1", 50002), _ep("127.0.0.1", 1111)) == 7
    assert lookup.owner_uid(_ep("127.0.0.1", 9), _ep("127.0.0.1", 1111)) is None


# --------------------------------------------------------------------------
# Skip modes and the ONE startup notice
# --------------------------------------------------------------------------


def _no_fs(_path: str) -> bool:
    return False


def _no_text(_path: str) -> str | None:
    return None


@pytest.mark.parametrize(
    ("env", "exists", "texts", "expected"),
    [
        ({}, {"/.dockerenv"}, {}, "container: /.dockerenv"),
        ({}, {"/run/.containerenv"}, {}, "container: /run/.containerenv"),
        ({"container": "podman"}, set(), {}, "container: container=podman"),
        (
            {},
            set(),
            {"/proc/1/cgroup": "0::/kubepods/besteffort/pod1"},
            "container: /proc/1/cgroup names kubepods",
        ),
        ({"WSL_DISTRO_NAME": "Ubuntu"}, set(), {}, "wsl: WSL_DISTRO_NAME is set"),
        (
            {},
            set(),
            {"/proc/sys/kernel/osrelease": "5.15.0-microsoft-standard-WSL2"},
            "wsl: kernel osrelease names microsoft",
        ),
        ({}, set(), {"/proc/1/cgroup": "0::/init.scope"}, None),
    ],
)
def test_environment_skip_detection(
    env: dict[str, str], exists: set[str], texts: dict[str, str], expected: str | None
) -> None:
    assert (
        pc.detect_environment_skip(env, exists=exists.__contains__, read_text=texts.get) == expected
    )


def _notices(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records if r.name == LOGGER and r.message.startswith("peer-uid check:")
    ]


def _resolve(env: dict[str, str], **kw: Any) -> pc.PeerGate:
    kw.setdefault("lookup_factory", lambda: FakeLookup(MY_UID))
    kw.setdefault("detect_skip", lambda _env: None)
    kw.setdefault("probe", lambda _lookup: None)
    return pc.resolve_gate(env, **kw)


def test_auto_enforces_natively_with_one_info_notice(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    gate = _resolve({})
    assert gate.enforcing and gate.status.as_dict() == {"mode": "enforcing", "mechanism": "fake"}
    (notice,) = _notices(caplog)
    assert notice.levelno == logging.INFO and "enforcing (fake)" in notice.message


def test_auto_skips_in_a_container_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    gate = _resolve({}, detect_skip=lambda _env: "container: /.dockerenv")
    assert not gate.enforcing
    assert gate.status.as_dict() == {"mode": "skipped", "reason": "container: /.dockerenv"}
    (notice,) = _notices(caplog)
    assert notice.levelno == logging.WARNING
    assert "skipped (container: /.dockerenv)" in notice.message
    assert "LOCAL_OPERATOR_PEER_UID_CHECK=on" in notice.message


def test_on_overrides_the_container_heuristic(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    gate = _resolve({pc.ENV_VAR: "on"}, detect_skip=lambda _env: "container: /.dockerenv")
    assert gate.enforcing
    assert len(_notices(caplog)) == 1


def test_off_disables_with_one_info_notice_and_never_probes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    def _boom(_lookup: object) -> str | None:
        raise AssertionError("off must not probe")

    gate = _resolve({pc.ENV_VAR: "OFF"}, probe=_boom)
    assert gate.status.mode == "disabled" and not gate.enforcing
    (notice,) = _notices(caplog)
    assert (
        notice.levelno == logging.INFO
        and "disabled by LOCAL_OPERATOR_PEER_UID_CHECK=off" in notice.message
    )


def test_unsupported_platform_skips_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    def _factory() -> pc.PeerLookup:
        return pc.default_lookup_factory("win32")

    gate = _resolve({}, lookup_factory=_factory)
    assert gate.status.as_dict() == {"mode": "skipped", "reason": "unsupported: windows"}
    assert len(_notices(caplog)) == 1


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_failed_self_probe_skips_rather_than_locking_out(
    mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    gate = _resolve({pc.ENV_VAR: mode}, probe=lambda _lookup: "self-probe: offsets drifted")
    assert gate.status.as_dict() == {"mode": "skipped", "reason": "self-probe: offsets drifted"}
    assert asyncio.run(gate.check(_ep("127.0.0.1", 1), _ep("127.0.0.1", 2))).admit
    assert len(_notices(caplog)) == 1


def test_unrecognised_value_falls_back_to_auto_inside_the_one_notice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    gate = _resolve({pc.ENV_VAR: "yes"})
    assert gate.enforcing
    (notice,) = _notices(caplog)
    assert "ignored unrecognised" in notice.message


def test_missing_getuid_resolves_to_unsupported_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows has no ``os.getuid``: the mac lookup must report "unsupported"
    through the factory (the skipped-with-one-notice path) and an unenforced
    gate must still construct, rather than either raising AttributeError."""
    monkeypatch.delattr(os, "getuid", raising=False)
    with pytest.raises(LookupError, match="unsupported"):
        pc.default_lookup_factory("darwin")
    gate = pc.PeerGate(pc.GateStatus("skipped", reason="unsupported: windows"))
    assert not gate.enforcing


def test_self_probe_rejects_a_mechanism_that_admits_everything() -> None:
    """The negative control: a lookup answering our uid for ANY tuple fails."""
    assert "unowned tuple" in (pc.self_probe(FakeLookup(MY_UID)) or "")


def test_self_probe_rejects_a_mechanism_that_cannot_see_other_processes() -> None:
    assert "resolved to uid None" in (pc.self_probe(FakeLookup(None)) or "")


# --------------------------------------------------------------------------
# The uvicorn coupling: real servers through the gated protocol
# --------------------------------------------------------------------------


class SpyApp:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        self.calls += 1
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/plain")],
            }
        )
        await send({"type": "http.response.body", "body": b"ok"})


def _gate_source(gate: pc.PeerGate) -> Callable[[], concurrent.futures.Future[pc.PeerGate]]:
    fut: concurrent.futures.Future[pc.PeerGate] = concurrent.futures.Future()
    fut.set_result(gate)
    return lambda: fut


@pytest.fixture
def serve() -> Iterator[Callable[..., int]]:
    """Boot uvicorn on 127.0.0.1:0 in a thread; returns the bound port."""
    servers: list[tuple[uvicorn.Server, threading.Thread]] = []

    def _start(app: Any, protocol: type[asyncio.Protocol], host: str = "127.0.0.1") -> int:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        config = uvicorn.Config(
            app, http=protocol, lifespan="off", log_level="warning", log_config=None
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline:
                raise TimeoutError("uvicorn did not start")
            time.sleep(0.01)
        servers.append((server, thread))
        return sock.getsockname()[1]

    yield _start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


def _get(port: int, path: str = "/", host: str = "127.0.0.1", **headers: str) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _base_protocol() -> type[asyncio.Protocol]:
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

    return AutoHTTPProtocol


def test_admitted_connection_reaches_the_app(serve: Callable[..., int]) -> None:
    app, lookup = SpyApp(), FakeLookup(MY_UID)
    port = serve(app, pc.make_gated_protocol(_base_protocol(), _gate_source(_enforcing(lookup))))
    assert _get(port) == (200, b"ok")
    assert app.calls == 1
    client, server = lookup.calls[0]
    assert server == _ep("127.0.0.1", port), "the lookup is given OUR sockname"
    assert client[0] == ipaddress.IPv4Address("127.0.0.1") and client[1] != port


def test_refused_connection_never_reaches_the_app(serve: Callable[..., int]) -> None:
    app = SpyApp()
    port = serve(
        app,
        pc.make_gated_protocol(
            _base_protocol(), _gate_source(_enforcing(FakeLookup(MY_UID + 1000)))
        ),
    )
    status, body = _get(port)
    assert status == 403 and b"not this daemon's OS user" in body
    assert app.calls == 0, "reading stayed paused: no request was parsed or dispatched"


def test_lookup_error_answers_503_and_never_reaches_the_app(serve: Callable[..., int]) -> None:
    app = SpyApp()
    port = serve(
        app,
        pc.make_gated_protocol(
            _base_protocol(), _gate_source(_enforcing(FakeLookup(OSError("x"))))
        ),
    )
    assert _get(port)[0] == 503
    assert app.calls == 0


def test_a_client_that_closed_before_the_verdict_is_closed_quietly(
    serve: Callable[..., int], caplog: pytest.LogCaptureFixture
) -> None:
    """Real path: connect and abort (the desktop's aborted fetch), then let the
    lookup answer. Nothing is logged as a refusal, nothing is rescanned, and
    the request is never read or dispatched."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    app = SpyApp()
    lookup = FakeLookup(lambda: time.sleep(0.05) or None)
    gate = _enforcing(lookup)
    port = serve(app, pc.make_gated_protocol(_base_protocol(), _gate_source(gate)))
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.close()  # FIN sent: the client is gone before its verdict
    deadline = time.monotonic() + 0.3
    while not lookup.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    deadline = time.monotonic() + 5
    while gate._live_full_scans and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(pc.NOT_FOUND_RESCAN_S * 5)  # a rescan would have happened by now
    assert app.calls == 0
    assert len(lookup.calls) <= 1, "no rescan (and 0 scans if caught early) for a closed client"
    assert "refused a loopback connection" not in caplog.text


def test_a_live_client_that_is_not_found_is_still_refused_after_the_rescan(
    serve: Callable[..., int],
) -> None:
    """The quiet close must not swallow a live client's refusal (probe = EAGAIN).

    An unattributed owner is refused with the retryable 503 `peer_uid_unknown`,
    distinct from a resolved foreign uid's hard 403."""
    app, lookup = SpyApp(), FakeLookup(None)
    port = serve(app, pc.make_gated_protocol(_base_protocol(), _gate_source(_enforcing(lookup))))
    status, body = _get(port)
    assert status == 503 and b"peer_uid_unknown" in body, (status, body)
    assert b"not this daemon's OS user" not in body
    assert app.calls == 0
    assert len(lookup.calls) == 3, "a client that is there still gets the bounded 2-step rescan"


def test_keep_alive_requests_share_one_lookup(serve: Callable[..., int]) -> None:
    app, lookup = SpyApp(), FakeLookup(MY_UID)
    port = serve(app, pc.make_gated_protocol(_base_protocol(), _gate_source(_enforcing(lookup))))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        for _ in range(3):
            conn.request("GET", "/")
            resp = conn.getresponse()
            assert (resp.status, resp.read()) == (200, b"ok")
    finally:
        conn.close()
    assert app.calls == 3 and len(lookup.calls) == 1


def test_skipped_gate_costs_no_lookup(serve: Callable[..., int]) -> None:
    app, lookup = SpyApp(), FakeLookup(MY_UID + 1000)
    gate = pc.PeerGate(pc.GateStatus("skipped", reason="container: test"), lookup)
    port = serve(app, pc.make_gated_protocol(_base_protocol(), _gate_source(gate)))
    assert _get(port) == (200, b"ok")
    assert lookup.calls == []


def test_connection_waits_for_an_unresolved_policy(serve: Callable[..., int]) -> None:
    """A connection arriving during the self-probe is held, then decided."""
    app, lookup = SpyApp(), FakeLookup(MY_UID + 1000)
    fut: concurrent.futures.Future[pc.PeerGate] = concurrent.futures.Future()
    port = serve(app, pc.make_gated_protocol(_base_protocol(), lambda: fut))
    threading.Timer(0.2, lambda: fut.set_result(_enforcing(lookup))).start()
    assert _get(port)[0] == 403
    assert app.calls == 0


def test_ipv6_loopback_connection_is_checked(serve: Callable[..., int]) -> None:
    if not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    app, lookup = SpyApp(), FakeLookup(MY_UID)
    try:
        port = serve(
            app,
            pc.make_gated_protocol(_base_protocol(), _gate_source(_enforcing(lookup))),
            host="::1",
        )
    except OSError:
        pytest.skip("::1 is not bindable here")
    assert _get(port, host="::1") == (200, b"ok")
    assert lookup.calls[0][1] == _ep("::1", port)


def test_default_class_is_the_auto_protocol_gated() -> None:
    cls = pc.gated_protocol_class()
    assert issubclass(cls, _base_protocol())
    assert cls.__name__.startswith("PeerChecked")
    # The --reload import string resolves to the very same class.
    from uvicorn.importer import import_from_string

    assert import_from_string(pc.PROTOCOL_IMPORT_STRING) is cls


# --------------------------------------------------------------------------
# The real native mechanism, no injection
# --------------------------------------------------------------------------


@pytest.fixture
def child_connection() -> Iterator[tuple[pc.Endpoint, pc.Endpoint]]:
    """A loopback connection whose client end lives in a CHILD process."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(10)
    port = srv.getsockname()[1]
    child = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            f"import socket,sys;s=socket.create_connection(('127.0.0.1',{port}));sys.stdin.read()",
        ],
        stdin=subprocess.PIPE,
    )
    conn, peer = srv.accept()
    try:
        yield _ep(*peer), _ep(*conn.getsockname()[:2])
    finally:
        conn.close()
        srv.close()
        assert child.stdin is not None
        child.stdin.close()
        child.wait(timeout=10)


@pytest.mark.skipif(not NATIVE, reason="native mechanism is macOS/Linux only (Windows is slice 2)")
def test_native_lookup_resolves_a_child_connection_to_our_uid(
    child_connection: tuple[pc.Endpoint, pc.Endpoint],
) -> None:
    lookup = pc.default_lookup_factory()
    client, server = child_connection
    assert lookup.owner_uid(client, server) == MY_UID
    # An unowned tuple (port 0 is never a client port) resolves to nobody,
    # which on macOS is exactly what a foreign user's socket looks like.
    assert lookup.owner_uid((client[0], 0), server) is None
    # Full 4-tuple: the right ports on a different loopback address must not
    # match (a foreign process on 127.0.0.2:X while ours uses 127.0.0.1:X).
    other = ipaddress.ip_address("127.0.0.2")
    assert lookup.owner_uid((other, client[1]), server) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc hint lane")
def test_macos_batch_scan_answers_every_pair_in_one_walk(
    child_connection: tuple[pc.Endpoint, pc.Endpoint],
) -> None:
    """The cold-burst primitive on the real mechanism: one walk, per-pair answers."""
    lookup = pc.MacLibprocLookup()
    client, server = child_connection
    stranger = (client[0], 0)  # port 0 is never a client port
    assert lookup.owner_uids([(stranger, server), (client, server)]) == [None, MY_UID]
    # A hit is remembered for the hint lane, so the rest of the burst is cheap.
    assert lookup.hinted_owner_uid(client, server) == MY_UID
    ticks: list[int] = []
    assert lookup.owner_uids(
        [(stranger, server)], should_stop=lambda: ticks.append(1) or False
    ) == [None]
    assert ticks, "the batch walk must tick while it walks"
    with pytest.raises(pc.LookupAbandoned):
        lookup.owner_uids([(stranger, server)], should_stop=lambda: True)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc hint lane")
def test_macos_hint_lane_answers_only_recent_owners(
    child_connection: tuple[pc.Endpoint, pc.Endpoint],
) -> None:
    """The hint lane is bounded: it knows a pid only after a full scan matched it."""
    lookup = pc.MacLibprocLookup()
    client, server = child_connection
    assert lookup.hinted_owner_uid(client, server) is None
    assert lookup.owner_uid(client, server) == MY_UID
    assert lookup.hinted_owner_uid(client, server) == MY_UID
    assert lookup.hinted_owner_uid((client[0], 0), server) is None
    # One batched walk answers each pair on its own merits, in order.
    stranger = (client[0], 0)
    assert lookup.hinted_owner_uids([(stranger, server), (client, server)]) == [None, MY_UID]
    # The walk reports progress as it goes (one tick per saved pid and per
    # descriptor), which is what keeps a starved host's budget alive.
    ticks: list[int] = []
    assert lookup.hinted_owner_uids([(stranger, server)], on_progress=lambda: ticks.append(1)) == [
        None
    ]
    assert ticks, "the hint walk must tick while it walks"
    # A caller that already gave up stops the full scan before any pid.
    with pytest.raises(pc.LookupAbandoned):
        lookup.owner_uid((client[0], 0), server, should_stop=lambda: True)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc hint store")
def test_hint_pids_survive_a_restart(
    child_connection: tuple[pc.Endpoint, pc.Endpoint], tmp_path: Path
) -> None:
    """A restarted daemon starts with what the previous one learned, so the
    first reconnect after a restart is a hint-lane hit instead of a cold walk
    of every same-uid pid (the walk that cost 150-1600 ms at load 68-82)."""
    store = tmp_path / "cache" / pc.HINTS_STORE_FILENAME
    client, server = child_connection
    first = pc.MacLibprocLookup(hints_store=store)
    assert first.owner_uid(client, server) == MY_UID
    assert store.stat().st_mode & 0o077 == 0, "the store is private to this user"

    restarted = pc.MacLibprocLookup(hints_store=store)
    assert restarted.hinted_owner_uid(client, server) == MY_UID, "learned before the restart"

    def no_walk() -> list[int]:  # pragma: no cover - a walk here is the failure
        raise AssertionError("a restarted daemon must not walk all same-uid pids for this")

    restarted._list_pids = no_walk  # type: ignore[method-assign]
    assert restarted.owner_uids([(client, server)]) == [MY_UID]
    # A pid that is in the store is still only a candidate: it admits nothing
    # for a connection it does not own.
    assert restarted.hinted_owner_uid((client[0], 0), server) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc hint store")
def test_hint_store_ignores_corrupt_foreign_or_junk_entries(tmp_path: Path) -> None:
    store = tmp_path / pc.HINTS_STORE_FILENAME
    store.write_text("{not json", encoding="utf-8")
    assert not pc.MacLibprocLookup(hints_store=store)._hints
    store.write_text(
        json.dumps({"version": 1, "uid": MY_UID + 1, "pids": [1, 2]}), encoding="utf-8"
    )
    assert not pc.MacLibprocLookup(hints_store=store)._hints, "another user's file is ignored"
    live_pid = os.getpid()
    dead_pid = 999_999_999
    store.write_text(
        json.dumps(
            {"version": 1, "uid": MY_UID, "pids": [0, -3, True, "7", dead_pid, live_pid, live_pid]}
        ),
        encoding="utf-8",
    )
    assert list(pc.MacLibprocLookup(hints_store=store)._hints) == [live_pid]


@pytest.mark.skipif(not NATIVE, reason="native mechanism is macOS/Linux only")
def test_native_self_probe_passes() -> None:
    assert pc.self_probe(pc.default_lookup_factory()) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc property")
def test_macos_cannot_inspect_another_users_process() -> None:
    """Why macOS not-found must refuse: root's launchd (pid 1) is opaque to us."""
    if MY_UID == 0:
        pytest.skip("running as root")
    lookup = pc.MacLibprocLookup()
    assert lookup._pid_owns(1, _ep("127.0.0.1", 1), _ep("127.0.0.1", 2)) is False


@pytest.mark.skipif(not NATIVE, reason="native mechanism is macOS/Linux only")
def test_real_gate_admits_a_desktop_style_request_and_a_static_preview(
    serve: Callable[..., int], tmp_path: Path, test_app_client: object
) -> None:
    """Regression: the real app behind the REAL gate still serves its clients.

    ``/health`` with the headers the desktop renderer sends, and a
    ``/v1/static/images`` preview of a file outside every served root (the
    loopback "general" posture) -- the two paths most exposed to a false
    refusal. ``test_app_client`` is requested only for the app state it
    installs (config manager on a temp dir); the requests go over real sockets.
    """
    from local_operator.server.app import app as asgi_app

    gate = pc.resolve_gate({})
    assert gate.enforcing, gate.status
    image = tmp_path / "preview.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    port = serve(asgi_app, pc.make_gated_protocol(_base_protocol(), _gate_source(gate)))
    status, body = _get(port, "/health", Accept="application/json", Origin="null")
    assert status == 200, body
    status, body = _get(port, f"/v1/static/images?path={image}")
    assert status == 200, body
    assert body.startswith(b"\x89PNG")
