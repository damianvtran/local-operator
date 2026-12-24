"""Keep-alive after the last viewer leaves (design-runtime-prewarm §5).

**The problem this covers.** A runtime was disposable the instant its last
viewer detached: ``_should_exit`` held for the 3 s drain and the process left.
So closing a conversation and re-opening it a minute later paid a COLD SPAWN
(measured on this fleet at 1.1-1.5 s of wall time and ~0.9-1.0 s of CPU) for
session state that was already in a live process's memory — and a re-open is
what a user does constantly.

**What is asserted here, in the order the mechanism runs.**

1. The policy: ``_drain_window_s`` gives the keep-alive window to a runtime that
   holds a CLAIM on it, and to no other population — a claim being a viewer that
   has LEFT (``detached_at``) or a runtime somebody ENGAGED (``engaged_at``, set
      at boot from the spawn). The engaged half is the cell this change exists for:
   a warm engage spawns a runtime for a person who has not arrived yet, so
   before it the warmed runtime had nobody to hold it and took the drain beneath
   it. A runtime nobody is involved with (an ``exec``, a wake delivery, a
   phone-only session) keeps the ordinary drain, which is the whole reason the
   window is keyed on the RECORD's claims rather than on "is this runtime idle".
2. Both keys are read through the registry's own path, at the moment a window
   is drawn — the ``#576`` failure (a key written nested and read flat) is
   invisible from every angle except this one.
3. The window is honoured by the REAL reaper on real seconds and small windows,
   so a residency under test costs a few seconds rather than five minutes, and
   the build-refresh check still fires INSIDE it (see ``_reaper``'s own
   docstring: the drain loop is where that check runs for exactly this case).
   The fake clock those cells used to run on was removed in review round 1 (F2):
   a drain tick reaches real machinery, so a pumped fake clock let the tick's
   latency decide the cell — see the section header above the drain cells.
4. One INSTALL's LRU (the cap is enforced over one config root, QA round 1
   Q-5): with six detached idle records, the two least recently detached give up
   their windows and the four newest keep theirs — ordered by ``detached_at``,
   not by pid and not by insertion. A record with a CLIENT attached is not
   charged at all, which is the reaper's own term rather than visibility
   (review round 1, F1).
5. Every way the LRU can fail to answer keeps the runtime, including the one
   that matters — a scan that cannot see our own record is not evidence that we
   are outside the cap.
6. ``detached_at`` is stamped by the server at the viewer's departure, cleared
   when one returns, and survives the round trip to the discovery record on
   disk, where an older reader drops it rather than refusing the record.
7. A SECOND departure inside one drain re-draws the window, so a re-open can
   never be refused a slot the runtime had already given up (QA round 1, Q-2) —
   the same contract as item 3, one layer out.
8. An EXPLICIT delete preempts the window it is standing in: the request is a
   file the runtime honours in its own drain, i.e. only when nothing is in
   flight, and the delete then proceeds in the same request (QA round 1, Q-1).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.session import cleanup as cleanup_mod
from local_operator.session.archived import read_archived, set_archived
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime import registry
from local_operator.session.runtime.process import (
    DEFAULT_GRACE_S,
    DEFAULT_KEEP_ALIVE_MAX,
    DEFAULT_KEEP_ALIVE_SECONDS,
    _drain_window_s,
    _keep_alive_candidates,
    _keep_alive_max,
    _keep_alive_seconds,
    _keep_alive_victim,
    _reaper,
)
from local_operator.session.runtime.types import SessionRecord

#: A pid no process on any platform this runs on can hold, for the ``stale``
#: arm of the candidate filter — the record is published, the owner is gone.
_DEAD_PID = 4_000_000


# -- fakes ---------------------------------------------------------------------


def _record(pid: int = 0, **overrides: Any) -> SessionRecord:
    values: dict[str, Any] = {
        "pid": pid,
        "kind": "daemon",
        "session_id": "keepalive01",
        "conversation_name": "keep-alive",
        "cwd": "/tmp",
        "model_label": "test/model",
        "control_port": 0,
        "control_key": "k",
    }
    values.update(overrides)
    return SessionRecord(**values)


class FakeRuntime:
    """The runtime as the reaper sees it: a record, a viewer count, idle work."""

    def __init__(
        self,
        *,
        pid: int = 4242,
        detached_at: float | None = None,
        engaged_at: float | None = None,
        attaches: int = 0,
        boot: Any = None,
    ) -> None:
        self._record = _record(pid=pid, detached=detached_at is not None)
        self._record.detached_at = detached_at
        # THE OTHER CLAIM, on its own axis: ``detached_at`` says a viewer LEFT,
        # this says a viewer was ASKED FOR (the spawn carried
        # ``types.ENGAGED_ENV``). A runtime can hold either, both or neither.
        self._record.engaged_at = engaged_at
        self._attaches = attaches
        # ATTACHMENT beside visibility, as the production record carries both:
        # ``detached`` is what a picker paints a row from, ``watching`` is what
        # forbids an exit (and what the cap charges a slot on).
        self._record.watching = attaches > 0
        self._boot_build = boot
        self.retiring: list[tuple[str, str, bool, str]] = []
        self.closed = False

    def attach_clients(self) -> int:
        return self._attaches

    async def announce_retiring(
        self, reason: str, *, to: str = "", draining: bool = False, leaving: str = ""
    ) -> None:
        self.retiring.append((reason, to, draining, leaving))

    async def aclose(self) -> None:
        self.closed = True


class FakeHandle:
    def __init__(self, *, busy: bool = False) -> None:
        self._busy = busy
        self.disposed = False
        self.denied = False

    def is_busy(self) -> bool:
        return self._busy

    def next_wake_due_at(self) -> int | None:
        return None

    def may_refresh(self) -> str:
        return "busy" if self._busy else ""

    def _deny_pending_gates(self) -> None:
        self.denied = True

    async def dispose(self) -> None:
        self.disposed = True


@pytest.fixture
def keep_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped policy, stated explicitly rather than inherited from config."""
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: float(DEFAULT_KEEP_ALIVE_SECONDS))
    monkeypatch.setattr(child_mod, "_keep_alive_max", lambda: DEFAULT_KEEP_ALIVE_MAX)


# -- 1. the window predicate ---------------------------------------------------


def test_a_never_viewed_runtime_keeps_the_ordinary_drain(keep_alive: None) -> None:
    """``exec``, a wake delivery, a phone-only session: nobody looked, so 3 s.

    This is the assertion that keeps the keep-alive from becoming a residency
    leak: the population it must NOT touch is every runtime spawned for one job,
    which is exactly the population the 3 s drain was written for.
    """
    assert _drain_window_s(DEFAULT_GRACE_S, FakeRuntime()) == (DEFAULT_GRACE_S, 0)


def test_a_viewed_runtime_gets_the_keep_alive_window(keep_alive: None) -> None:
    window_s, cap = _drain_window_s(DEFAULT_GRACE_S, FakeRuntime(detached_at=1.0))
    assert window_s == float(DEFAULT_KEEP_ALIVE_SECONDS)
    assert cap == DEFAULT_KEEP_ALIVE_MAX


def test_an_engaged_runtime_gets_the_keep_alive_window(keep_alive: None) -> None:
    """A runtime somebody ASKED for is held exactly like one somebody looked at.

    The second way a runtime acquires the window, and the reason it needs one: a
    warm engage (``net_session_engage`` over the mesh, a draft's first keystroke
    locally — both ``launch.WarmErrand``) spawns this process for a person who
    has not arrived yet. No viewer is attached and none has left, so before this
    claim the ordinary 3 s drain retired the runtime before the attach the warm
    existed to serve could land: measured on a two-device rig, the peer's
    ``--engage`` answered ``runtime joining`` and the runtime was gone about 3 s
    later, so the caller was promised a runtime that had already left and the
    next attach paid the cold start in full.
    """
    window_s, cap = _drain_window_s(DEFAULT_GRACE_S, FakeRuntime(engaged_at=1.0))
    assert window_s == float(DEFAULT_KEEP_ALIVE_SECONDS)
    assert cap == DEFAULT_KEEP_ALIVE_MAX


def test_an_engaged_runtime_a_viewer_left_is_read_from_the_later_claim(
    keep_alive: None,
) -> None:
    """One claim, two ways to acquire it, and the window runs from the newer.

    The two are the same fact stated at different moments — a person is involved
    with this runtime — so a runtime with both is held from the LATER statement
    (a viewer who left at 25 s is fresher news than an engage at 10 s), and the
    LRU orders the fleet on the same number. Nothing about the field is a "was
    it ever" flag, which is what makes it usable as an ordering.
    """
    runtime = FakeRuntime(engaged_at=10.0, detached_at=25.0)
    assert child_mod._claim_stamp(runtime._record) == 25.0
    runtime._record.detached_at = None  # the same runtime, engaged and never watched
    assert child_mod._claim_stamp(runtime._record) == 10.0
    runtime._record.engaged_at = 40.0  # a later engage outranks an older departure
    runtime._record.detached_at = 25.0
    assert child_mod._claim_stamp(runtime._record) == 40.0
    window_s, _cap = _drain_window_s(DEFAULT_GRACE_S, runtime)
    assert window_s == float(DEFAULT_KEEP_ALIVE_SECONDS)


def test_an_engage_claim_of_a_foreign_type_is_ignored(keep_alive: None) -> None:
    """``_claim_stamp``'s tolerance, on the field this change added.

    A record written by a build that spelled the field differently (or a test
    double) must not reach the arithmetic: the broken-record cell above pins the
    same rule for ``detached_at``, and a claim is only a claim if it is a number.
    """

    class Rotten:
        detached_at = None
        engaged_at = "this morning"

    class Runtime:
        _record = Rotten()

    assert _drain_window_s(0.5, Runtime()) == (0.5, 0)


def test_the_keep_alive_never_shortens_an_operators_drain(keep_alive: None) -> None:
    """``LOP_SESSION_GRACE_S`` widened by an operator still wins.

    The keep-alive exists to make a watched runtime outlive an unwatched one; a
    version that replaced a 600 s drain with 300 s would make it leave FIRST.
    """
    window_s, cap = _drain_window_s(600.0, FakeRuntime(detached_at=1.0))
    assert window_s == 600.0
    assert cap == DEFAULT_KEEP_ALIVE_MAX


def test_a_zero_window_disables_the_keep_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """The escape hatch, and it takes the registry scan with it (cap 0)."""
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: 0.0)
    assert _drain_window_s(DEFAULT_GRACE_S, FakeRuntime(detached_at=1.0)) == (DEFAULT_GRACE_S, 0)


def test_a_broken_record_reads_as_never_viewed(keep_alive: None) -> None:
    """A foreign type where a timestamp belongs must not reach arithmetic."""

    class Rotten:
        detached_at = "yesterday"

    class Runtime:
        _record = Rotten()

    assert _drain_window_s(DEFAULT_GRACE_S, Runtime()) == (DEFAULT_GRACE_S, 0)


# -- 2. both keys, through the registry's own path -------------------------------


def _write(key: str, value: Any, root: Path) -> None:
    """Write one setting the way the product writes it (``/settings``, the CLI)."""
    settings_io.write_setting(ConfigManager(root), settings_io.BY_KEY[key], value)


def test_the_keys_are_read_through_the_path_the_registry_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write through ``settings_io``, read through the consumer.

    A consumer reading the flat key ``"runtime.keep_alive_seconds"`` instead of
    the nested tuple would read a key nothing ever writes and fall back to its
    default forever — the ``#576`` reaper toggle, which looked correct from
    every angle but the value's route to the code.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _write("runtime.keep_alive_seconds", 45, tmp_path)
    _write("runtime.keep_alive_max", 2, tmp_path)
    assert _keep_alive_seconds() == 45.0
    assert _keep_alive_max() == 2
    # And the value is where the page says it is, not at the top level.
    assert ConfigManager(tmp_path).get_config().values["runtime"]["keep_alive_seconds"] == 45


def test_the_defaults_are_the_shipped_numbers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert _keep_alive_seconds() == float(DEFAULT_KEEP_ALIVE_SECONDS) == 300.0
    assert _keep_alive_max() == DEFAULT_KEEP_ALIVE_MAX == 4


def test_an_unreadable_config_uses_the_defaults_and_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config file that cannot be parsed must not decide residency.

    Falling back to the default (rather than to 0) is deliberate: the ordinary
    case is a machine whose config is fine, and reading "unreadable" as "turn
    the feature off" would silently give the operator a different product the
    first time a YAML file was hand-broken.
    """
    (tmp_path / "config.yml").write_text("values: [this is not a mapping\n", encoding="utf-8")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert _keep_alive_seconds() == float(DEFAULT_KEEP_ALIVE_SECONDS)
    assert _keep_alive_max() == DEFAULT_KEEP_ALIVE_MAX


def test_zero_seconds_is_read_as_off_and_not_as_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``0`` is the documented opt-out, so it must not be "refused as invalid"."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _write("runtime.keep_alive_seconds", 0, tmp_path)
    assert _keep_alive_seconds() == 0.0


def test_a_cap_of_zero_is_read_as_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cap of 0 would evict every window the instant it opened.

    So 0 reads as 1 rather than as "no runtimes": "do not keep anything warm"
    has a spelling that says so (``keep_alive_seconds: 0``), and a COUNT of zero
    silently meaning the same thing is how a knob stops being readable.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    # Bypass the registry's own minimum (1) to state the consumer's floor, which
    # is the half that has to hold against a hand-edited config file.
    (tmp_path / "config.yml").write_text(
        "values:\n  runtime:\n    keep_alive_max: 0\n", encoding="utf-8"
    )
    assert _keep_alive_max() == 1


def test_the_settings_registry_declares_both_keys() -> None:
    """The registry half of "Adding a configuration key" (AGENTS.md).

    The consumer defaults are asserted by ``test_settings_io``'s own
    ``_consumer_defaults`` sweep; what is pinned here is that both keys are
    discoverable at all — a key that exists only in the code that reads it can
    only be set by someone who already knows it exists.
    """
    for key, default, minimum in (
        ("runtime.keep_alive_seconds", DEFAULT_KEEP_ALIVE_SECONDS, 0),
        ("runtime.keep_alive_max", DEFAULT_KEEP_ALIVE_MAX, 1),
    ):
        setting = settings_io.BY_KEY[key]
        assert setting.section == "runtime"
        assert setting.default == default
        assert setting.minimum == minimum
        assert setting.path[0] == "runtime", "path and key namespace must agree"


# -- 3. the reaper, on real seconds ------------------------------------------------
#
# Every cell below that WATCHES a drain runs on real seconds and small windows — the
# convention the repo's own reaper tests use for their grace cells — and for a measured
# reason: a drain tick reaches real machinery (the build watch), so a pumped fake clock
# let the tick's latency decide the cell (review round 1, F2). The window's VALUE is not
# pinned here at all; it is pinned where it is decided, by the policy cells above.


@pytest.fixture
def dead_owner(monkeypatch, tmp_path, keep_alive):
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle

    monkeypatch.setattr(child_mod.macos_disclaim, "bootstrap_port_dead", lambda: True)
    runtime: Any = FakeRuntime(detached_at=time.time())
    runtime.phone_watchers = 0
    runtime._clients = {}
    runtime._other_observers = lambda: RuntimeServer._other_observers(runtime)
    runtime._observer_lock = threading.Lock()
    runtime._idle_exit_fence = False
    runtime._try_retire_unobserved = RuntimeServer._try_retire_unobserved.__get__(runtime)
    handle: Any = FakeHandle()
    handle._updating = handle._retiring_cause = ""
    handle._queued_asks_open = handle._draining = handle._disposing = False
    handle.live_inbox_drain = True
    handle._session = SimpleNamespace(
        transcript=SimpleNamespace(directory=tmp_path),
        _deferred_job_results={},
        running_subagents=lambda: 0,
        jobs=SimpleNamespace(list=lambda: []),
    )
    handle._prompt_queue = handle._pending_futures = []
    handle._mcp_grant_tasks = handle._mcp_reload_tasks = handle._background_tasks = set()
    handle._goal_loop = handle._prompt_drain_task = None
    handle.is_busy = ServingSessionHandle.is_busy.__get__(handle)
    handle.next_wake_due_at = ServingSessionHandle.next_wake_due_at.__get__(handle)
    handle.next_monitor_due_at = ServingSessionHandle.next_monitor_due_at.__get__(handle)
    handle.begin_retire = Mock(return_value=True)
    return handle, runtime


def test_dead_bootstrap_requires_positive_detached_idle_evidence(dead_owner, monkeypatch):
    handle, runtime = dead_owner
    eligible = child_mod._release_dead_keep_alive
    assert eligible(handle, runtime)
    for owner, key, value in (
        (runtime, "_attaches", 1),
        (runtime, "_clients", {1: SimpleNamespace(kind="attach")}),
        (runtime, "phone_watchers", 1),
        (runtime, "attach_clients", Mock(side_effect=OSError)),
        (runtime._record, "detached", False),
        (runtime._record, "pending", "ask"),
        (handle, "_queued_asks_open", True),
        (handle, "_updating", "moving"),
        (handle, "_disposing", True),
        (handle, "_draining", True),
        (handle._session, "is_streaming", True),
        (handle._session.jobs, "list", lambda: [SimpleNamespace(status="running")]),
        (handle._session.jobs, "list", Mock(side_effect=RuntimeError)),
        (handle._session, "_holding_job_results", 1),
        (handle, "is_busy", Mock(side_effect=RuntimeError)),
        (handle, "begin_retire", None),
        (handle, "next_wake_due_at", Mock(return_value=1)),
        (handle, "next_monitor_due_at", Mock(return_value=1)),
        (handle._session, "_deferred_job_results", {"job": object()}),
        (handle._session, "wake_scheduler", object()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, value, raising=False)
            assert not eligible(handle, runtime), key
    monkeypatch.setattr(child_mod.macos_disclaim, "bootstrap_port_dead", lambda: False)
    assert not eligible(handle, runtime)


@pytest.mark.asyncio
async def test_dead_bootstrap_preserves_grace_inbox_observers_and_latch(dead_owner, monkeypatch):
    handle, runtime = dead_owner
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.04")
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    stop = asyncio.Event()
    passes = []

    async def inbox(owner, *, strict):
        assert strict
        passes.append(time.monotonic())
        if len(passes) == 1:
            return True  # queued work wins
        if len(passes) == 2:
            await asyncio.sleep(0)
            runtime.phone_watchers = 1
            asyncio.get_running_loop().call_soon(setattr, runtime, "phone_watchers", 0)
        return False

    monkeypatch.setattr(child_mod, "_queued_work_arrived", inbox)
    handle.begin_retire.side_effect = [False, True]
    started = time.monotonic()
    assert await asyncio.wait_for(_reaper(handle, runtime, stop), 5)
    assert passes[0] - started >= 0.04
    assert len(passes) == 4  # inbox, late viewer, latch refusal, clean departure
    assert [call.args for call in handle.begin_retire.call_args_list] == [("idle-exit",)] * 2
    assert runtime._idle_exit_fence  # a refusal released it; the successful retry held it
    assert stop.is_set() and handle.disposed and runtime.closed and not runtime.retiring


@pytest.mark.asyncio
async def test_dead_bootstrap_keeps_deferred_inbox(dead_owner, monkeypatch, tmp_path):
    from local_operator.session.runtime.inbox import inbox_path

    handle, _ = dead_owner
    assert await child_mod._queued_work_arrived(handle, strict=True) is False
    inbox_path(tmp_path).write_bytes(b"pending")

    async def deferred(*args, **kwargs):
        return 0

    monkeypatch.setattr(child_mod, "_drain_inbox_into", deferred)
    assert await child_mod._queued_work_arrived(handle, strict=True) is None
    assert not await child_mod._queued_work_arrived(handle)


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", ["peer", "unknown", "refusal"])
async def test_dead_bootstrap_deferrals_keep_the_original_expiry(
    dead_owner, monkeypatch, tmp_path, defer
):
    from local_operator.session.runtime.inbox import (
        SOURCE_PEER,
        InboxLine,
        append_inbox,
        peek_inbox,
    )

    handle, runtime = dead_owner
    # One outer tick, then four ticks of warmth. Only the reaper's sleep
    # advances this clock; inbox I/O and the event loop keep their real time.
    ticks = 0

    async def tick(_delay):
        nonlocal ticks
        ticks += 1
        assert ticks <= 5, "an optional early exit redrew the ordinary window"
        await asyncio.sleep(0)

    monkeypatch.setattr(child_mod, "asyncio", Mock(wraps=asyncio, sleep=tick))
    monkeypatch.setattr(child_mod, "time", Mock(wraps=time, monotonic=lambda: ticks))
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "1")
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: 4)
    monkeypatch.setattr(child_mod, "_keep_alive_max", lambda: 0)
    if defer == "peer":
        # A pristine session cannot deliver this quiet row until the first turn.
        row = InboxLine(text="quiet note", sender={"session_id": "peer"}, source=SOURCE_PEER)
        assert append_inbox(tmp_path, row)
    elif defer == "unknown":
        handle.live_inbox_drain = False
    else:
        handle.begin_retire.side_effect = lambda cause: not runtime._idle_exit_fence

    stop = asyncio.Event()
    assert await _reaper(handle, runtime, stop)
    assert ticks == 5 and stop.is_set() and runtime.closed
    assert not runtime._idle_exit_fence
    assert handle.begin_retire.call_count == (4 if defer == "refusal" else 1)
    if defer == "peer":
        assert [line.text for line in peek_inbox(tmp_path)] == ["quiet note"]


@pytest.mark.asyncio
async def test_the_keep_alive_window_is_honoured_and_the_build_check_still_fires(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The window is honoured, and it still ENDS — on a base grace beneath it.

    REAL SECONDS, SMALL WINDOW, and that is this repo's existing convention for a
    grace a cell has to watch (``test_process_reaper`` uses 0.08-0.2 s ones). A
    fake clock would have to fake the drain's whole tick, and it does not: the
    tick reaches real machinery, so a pumped fake clock either overshot this
    assertion or stalled the reaper (measured both ways on CI, 2026-09-23). The
    window's VALUE is pinned where it is decided — ``_drain_window_s`` on a
    once-viewed runtime below, and the registry defaults test — while this cell
    pins the behaviour: the runtime stays past a base grace that has already
    expired, and then leaves.

    The negative half is the load-bearing one: it must be resident past the
    ``GRACE`` it would have left on before this change. The positive half is what
    stops a residency policy from becoming a leak: an exit that never arrives
    fails this test too, on a real deadline rather than on a stopped clock.
    """
    GRACE = 0.4
    WINDOW = 1.6
    monkeypatch.setenv("LOP_SESSION_GRACE_S", str(GRACE))
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: WINDOW)
    runtime = FakeRuntime(detached_at=time.time())
    monkeypatch.setattr(
        child_mod, "_keep_alive_candidates", lambda: [(time.time(), runtime._record.pid)]
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    started = time.monotonic()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(GRACE * 2)  # twice the base grace: it would be gone by now
    assert not stop.is_set(), "the runtime left on the base grace, not the window"
    assert not handle.disposed

    await asyncio.wait_for(stop.wait(), 5.0)
    assert 0.5 * WINDOW <= time.monotonic() - started < 5.0, "not the keep-alive window"
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_a_warmed_runtime_outlives_the_drain_it_used_to_die_on(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """THE CELL THIS CHANGE EXISTS FOR: a warmed runtime is still attachable
    after the grace it used to leave on.

    Same harness and same real seconds as the viewed-runtime cell above, with the
    ONE difference that was the defect: nothing has ever attached to this runtime
    and nothing has left it. That is precisely the state a warm engage creates —
    it exists so the attach that follows lands on a live process — so a runtime
    that passes ``GRACE * 2`` here is a warm that was not wasted, and one that
    leaves on the window after it proves the fix is a window rather than a leak.

    Before the change this cell failed at the first assertion: the runtime took
    the ordinary drain (3 s in production, ``GRACE`` here) because the reaper had
    no way to know it had been asked for.
    """
    GRACE = 0.4
    WINDOW = 1.6
    monkeypatch.setenv("LOP_SESSION_GRACE_S", str(GRACE))
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: WINDOW)
    runtime = FakeRuntime(engaged_at=time.time())
    monkeypatch.setattr(
        child_mod, "_keep_alive_candidates", lambda: [(time.time(), runtime._record.pid)]
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    started = time.monotonic()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(GRACE * 2)
    assert not stop.is_set(), (
        "a warmed runtime left on the base grace: nothing attached to it, and the "
        "reaper did not know it had been asked for"
    )
    # The claim it holds is the engage's alone — this is not the viewed case in
    # disguise (a ``detached_at`` set here would pass the assertion above for the
    # wrong reason).
    assert runtime._record.detached_at is None and runtime._record.engaged_at is not None
    assert not handle.disposed

    await asyncio.wait_for(stop.wait(), 5.0)
    assert 0.5 * WINDOW <= time.monotonic() - started < 5.0, "not the keep-alive window"
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_the_keep_alive_lru_scan_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The reaper's 5 s registry scan must not hold the serving loop.

    On a 29-record run dir the scan measured 3.4 ms CPU and 11.7 ms median /
    79 ms p95 wall (119.6 ms on a loaded host) — every 5 s inside this loop.
    Record the thread id of the scan the real ``_reaper`` performs and require
    it to be a worker thread, not the loop's.
    """
    GRACE = 0.4
    WINDOW = 1.0
    monkeypatch.setenv("LOP_SESSION_GRACE_S", str(GRACE))
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "KEEP_ALIVE_SCAN_S", 0.05)
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: WINDOW)
    runtime = FakeRuntime(detached_at=time.time())
    seen: list[int] = []

    def candidates() -> list[tuple[float, int]]:
        seen.append(threading.get_ident())
        return [(time.time(), runtime._record.pid)]

    monkeypatch.setattr(child_mod, "_keep_alive_candidates", candidates)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(FakeHandle(), runtime, stop))
    deadline = time.monotonic() + 2.0
    while not seen and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    main_thread = threading.get_ident()
    assert seen, "the keep-alive window never reached its LRU scan"
    assert all(thread != main_thread for thread in seen), seen
    await asyncio.wait_for(stop.wait(), 5.0)
    assert await task is True


@pytest.mark.asyncio
async def test_the_cap_outranks_an_engage_claim(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """A warmed runtime that is OUTSIDE the cap gives its window up.

    The memory bound is not overridden by an engage: an engage is another device's
    request, and a request that could outrank the cap would let one device make an
    unbounded number of processes resident on another. So the claim buys a window
    only while the runtime is inside ``keep_alive_max``; outside it the engage
    degrades to "no warm", which is the state it was in before this change.

    WHAT IS ASSERTED IS THE ORDER (cap before window), not the production
    cadence: the reaper asks the LRU every ``KEEP_ALIVE_SCAN_S`` (5 s), and a cell
    that waited for that would be measuring the wait. The window here is long
    enough that leaving before it ran out can only be the cap, which is the
    distinction that matters — and the reason the product's own corner case is
    "the runtime leaves about 5 s after the engage" rather than "instantly".
    """
    WINDOW = 3.0
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.4")
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "KEEP_ALIVE_SCAN_S", 0.2)
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: WINDOW)
    monkeypatch.setattr(child_mod, "_keep_alive_max", lambda: 4)
    runtime = FakeRuntime(engaged_at=time.time())
    own_pid = runtime._record.pid
    monkeypatch.setattr(
        child_mod,
        "_keep_alive_candidates",
        # Four claims NEWER than this runtime's, plus ITS OWN — because the
        # comparison refuses to place a runtime in a population that does not
        # contain it (``_keep_alive_victim``'s blind-instrument rule), so a cell
        # that omitted its own pid would pin "not a victim" and pass for the
        # wrong reason.
        lambda: [(time.time() + 10 * n, 9000 + n) for n in range(4)]
        + [(time.time() - 100, own_pid)],
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    started = time.monotonic()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.wait_for(stop.wait(), 3.0)
    elapsed = time.monotonic() - started
    assert elapsed < 0.5 * WINDOW, f"the cap did not preempt the window ({elapsed:.2f}s)"
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_a_viewer_that_comes_and_goes_inside_one_tick_still_starts_the_window(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The window belongs to the STATE, not to the sampling interval.

    The drain's deadline is drawn from the state at draw time, so a viewer that
    attaches and disposes inside one ``REAP_CHECK_S`` tick never makes
    ``_should_exit`` go false — the tick that would have cancelled the drain saw
    a viewer, and by the next one the viewer is gone. Left alone, that runtime
    exits on the grace it was drawn with, having just been looked at. Measured
    before this guard: ~1 run in 8 of a re-open bench took the cold spawn
    instead of the live attach, with the record's stamp present the whole time.

    Here the stamp appears inside a drain drawn WITHOUT one, and the assertion is
    that the runtime then holds the keep-alive window rather than the base grace
    it started with.

    REAL SECONDS, like the two cells that watch a drain to its end, and for the
    same measured reason: a tick reaches real machinery (the build watch), and on
    a fake clock driven by pump turns that latency decides the cell — this one
    read "the runtime left on the grace it drew before the viewer arrived" in 2
    runs of 10 at the grace it was never about, with the re-draw simply landing
    late. The spans are small enough to pay for in wall time.
    """
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.6")
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: 2.0)
    runtime = FakeRuntime()  # no viewer yet: the drain is drawn on the base grace
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: [(999.0, runtime._record.pid)])
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(0.4)  # inside the base grace
    assert not stop.is_set(), "the base grace ended before the state change"
    # A viewer arrives, is seen, and leaves — all inside one tick, AFTER the
    # drain was drawn on the pre-viewer state (which is the point: the tick that
    # would have cancelled that drain never saw the viewer).
    runtime._record.detached_at = time.time()
    runtime._record.detached = True

    # The base grace would have ended at ~0.6 s; the departure must carry the
    # deadline to the 2 s window drawn from it.
    await asyncio.sleep(1.2)
    assert not stop.is_set(), "the runtime left on the grace it drew before the viewer arrived"

    await asyncio.wait_for(stop.wait(), 3.0)
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_the_build_refresh_fires_inside_the_keep_alive_window(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The reaper's drain loop is where the refresh check must keep running.

    ``refresh_check`` runs on both loop levels precisely so a minutes-long grace
    does not starve it (see ``_reaper``'s own docstring); the keep-alive is the
    longest grace in this codebase, so a runtime sitting inside it is the case
    that would starve if this change had got the structure wrong. Here the build
    moves under the runtime inside the window and the runtime retires — long
    before the window would have ended.
    """
    from local_operator.update import BuildStamp

    new_build = BuildStamp(version="9.9.9", source_ref="deadbeef1234567")
    # REAL SECONDS AGAIN, for the reason the window cell above records: the
    # refresh path is exactly the part of the tick that touches real machinery.
    # The build moves AFTER the drain has started, so this proves the check keeps
    # running INSIDE the window rather than only at its start.
    WINDOW = 30.0
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.2")
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.05)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.05")
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: WINDOW)
    settled: list[Any] = [None]
    monkeypatch.setattr(child_mod, "_build_changed", lambda _boot: settled[0])

    runtime = FakeRuntime(detached_at=time.time(), boot=BuildStamp(version="1.0.0"))
    monkeypatch.setattr(
        child_mod, "_keep_alive_candidates", lambda: [(time.time(), runtime._record.pid)]
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    started = time.monotonic()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(0.4)
    assert not stop.is_set(), "the runtime left before the build moved"
    settled[0] = new_build

    await asyncio.wait_for(stop.wait(), 10.0)
    elapsed = time.monotonic() - started
    assert elapsed < WINDOW, "it waited out the window instead of refreshing"
    assert runtime.retiring and runtime.retiring[0][0] == "stale-build", runtime.retiring
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_an_unviewed_runtime_still_exits_on_the_base_grace(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The other side of the same mechanism: no stamp, no window, the base grace.

    REAL SECONDS like every cell that watches a drain (see the harness note in
    the PR body): the assertion is positive — it leaves — so a generous bound
    costs nothing and a pumped fake clock only adds a way to fail on how long a
    tick took.
    """
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.5")
    runtime = FakeRuntime()  # nobody ever attached
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.wait_for(stop.wait(), 30.0)
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_the_lru_is_not_consulted_for_an_unviewed_runtime(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """No viewer ever left, so no scan: the registry is not read at all.

    Real seconds, and the wait is LONGER than the cap's scan interval (5 s) on
    purpose: a runtime with no window must leave without ever reaching it.
    """
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.5")
    scans: list[int] = []

    def candidates() -> list[tuple[float, int]]:
        scans.append(1)
        return []

    monkeypatch.setattr(child_mod, "_keep_alive_candidates", candidates)
    runtime = FakeRuntime()
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))
    await asyncio.wait_for(stop.wait(), 30.0)
    assert await task is True
    assert scans == []


@pytest.mark.asyncio
async def test_a_lru_victim_leaves_before_its_window_ends(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The cap's whole purpose: the fleet settles at N, not at "as many as opened".

    Real seconds with a WINDOW LONGER THAN THE SCAN INTERVAL, so the assertions
    say what the cell means: the runtime is gone shortly after the first scan
    (``KEEP_ALIVE_SCAN_S`` = 5 s) and far short of a window it could otherwise
    have held (`_keep_alive_seconds` pinned to 30 s here).
    """
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: 30.0)
    runtime = FakeRuntime(detached_at=time.time() - 1.0)
    # Four more recently detached peers, so this one is fifth of five.
    monkeypatch.setattr(
        child_mod,
        "_keep_alive_candidates",
        lambda: [(1.0, runtime._record.pid)] + [(10.0 + i, 9000 + i) for i in range(4)],
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    started = time.monotonic()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    # The first scan lands at KEEP_ALIVE_SCAN_S, so the runtime goes soon after
    # it — and the assertion is that it is far short of the 30 s window.
    await asyncio.wait_for(stop.wait(), 30.0)
    assert time.monotonic() - started < 25.0, "it waited out the whole window first"
    assert handle.disposed and runtime.closed
    assert await task is True


@pytest.mark.asyncio
async def test_a_second_departure_inside_one_drain_redraws_the_window(
    monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """QA round 1, Q-2: the window follows the LAST departure, not the first.

    Two re-opens in a row, each closed again, land in ONE drain — and the drain
    used to draw its window once, so the second departure re-used the FIRST
    one's deadline: QA measured the second re-open spawning (1231 ms) with a 6 s
    window because the runtime left 6 s after the first detach. The re-open a
    user just made is the one the window exists for, so the deadline is drawn
    again from the newer stamp — and a drain nothing touches still draws exactly
    once, which is what keeps the config read off every other drain.

    REAL SECONDS, deliberately: see the sub-tick cell above for what a pumped
    fake clock does to a cell that watches the drain.
    """
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "0.5")
    monkeypatch.setattr(child_mod, "_keep_alive_seconds", lambda: 2.5)
    runtime = FakeRuntime(detached_at=time.time() - 0.5)
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: [(999.0, runtime._record.pid)])
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(0.4)  # the first window is running
    assert not stop.is_set()
    # A viewer arrives and leaves again, inside the SAME drain: the stamp moves.
    runtime._record.detached_at = None
    await asyncio.sleep(0.4)
    second = time.monotonic()
    runtime._record.detached_at = second

    # The FIRST window would have closed ~2.2 s after the first stamp; the second
    # departure must carry the deadline to ~2.5 s after ITSELF.
    await asyncio.sleep(2.0)
    assert not stop.is_set(), "the drain kept the first departure's deadline"
    await asyncio.wait_for(stop.wait(), 3.0)
    assert time.monotonic() - second >= 2.0, "the window was not drawn from the second departure"
    assert handle.disposed and runtime.closed
    assert await task is True


# -- 4. the LRU itself, with six fake records -------------------------------------


def _victim(stamp: float, cap: int = 4, pid: int = 4242) -> bool:
    return _keep_alive_victim(FakeRuntime(pid=pid, detached_at=stamp), cap)


def test_six_detached_records_keep_the_four_most_recent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six candidates, cap 4: the four most recently detached keep their windows.

    Stamps ascend with detach order, so 60..30 are the four newest and 20 and 10
    are the two that must give up. EVERY record is asked in turn, with OUR pid
    moved onto it, so the test states the whole partition rather than one row of
    it — and so the runtime always appears in the population it is judged
    against.
    """
    stamps = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    def population_with_ours(index: int) -> list[tuple[float, int]]:
        return [(stamp, 4242 if i == index else 1000 + i) for i, stamp in enumerate(stamps)]

    for index, stamp in enumerate(stamps):
        monkeypatch.setattr(
            child_mod, "_keep_alive_candidates", lambda i=index: population_with_ours(i)
        )
        # cap 4 keeps indices 2..5: the records detached most recently.
        assert _victim(stamp) is (index < 2), f"the record detached at {stamp} was mis-ranked"


def test_the_order_is_detached_at_and_not_pid_or_insertion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sorting by anything else evicts the conversation the user just left.

    The pids here run OPPOSITE to the stamps, so a pid-ordered implementation —
    or one that keeps the list in scan order — passes every other test in this
    file and fails this one.
    """
    population = [(100.0, 1), (300.0, 2), (200.0, 4242), (400.0, 4)]
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: list(population))
    # Cap 2 keeps stamps 400 and 300.
    assert _victim(200.0, cap=2) is True, "pid 4242 was ranked by pid, not by stamp"
    assert _victim(400.0, cap=2, pid=4) is False
    assert _victim(100.0, cap=2, pid=1) is True


def test_a_boundary_tie_is_broken_by_pid_rather_than_by_luck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A total order, so the same population always answers the same way.

    Stamps tie, so the pid decides: the order is ``(detached_at, pid)``
    descending, which means the LARGER pid is kept. That is arbitrary and it is
    the point — the alternative is an order that depends on scan order or dict
    iteration, where the same six records give different answers on different
    scans. The design accepts the resulting N±1 (see ``DEFAULT_KEEP_ALIVE_MAX``)
    precisely because the tie-break cannot be made meaningful.
    """
    population = [(500.0, 7), (500.0, 8), (500.0, 4242)]
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: list(population))
    assert _victim(500.0, cap=2, pid=7) is True, "the tie must resolve deterministically"
    assert _victim(500.0, cap=2, pid=8) is False
    assert _victim(500.0, cap=2, pid=4242) is False


def test_a_runtime_that_cannot_see_its_own_record_keeps_its_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead instrument returns a reading, not an error.

    Our own record missing from the scan (not yet published, unreadable, reaped)
    says nothing about where we sit in the LRU. Exiting on it would turn a
    moment of unreadability into an eviction — and the cost of the other
    direction is bounded, because the peers that CAN see themselves still
    preempt themselves.
    """
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: [(10.0, 9001), (9.0, 9002)])
    assert _victim(1.0) is False


def test_a_registry_that_will_not_read_keeps_the_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> list[tuple[float, int]]:
        raise OSError("run dir gone")

    monkeypatch.setattr(child_mod, "_keep_alive_candidates", boom)
    assert _victim(1.0) is False


def test_a_runtime_with_no_stamp_is_never_a_victim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(child_mod, "_keep_alive_candidates", lambda: [(10.0, 9001), (9.0, 9002)])
    assert _keep_alive_victim(FakeRuntime(pid=4242), 1) is False


# -- 4b. the explicit delete, which must not wait the window out -------------------


def _marked_store(root: Path) -> None:
    """A store ``remove_session_dir`` will remove from: it demands the marker."""
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    cleanup_mod.mark_store(sessions)


def _conversation(root: Path, session_id: str) -> Path:
    """A conversation on disk that ``is_user_session`` admits as the user's own."""
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(
        json.dumps({"type": "message", "payload": {"role": "user", "content": "hello"}}) + "\n",
        encoding="utf-8",
    )
    return directory


def _lease_for(root: Path, session_id: str) -> Path:
    """A lease naming THIS process, which is what makes the guard's probe real.

    The preempt identifies its target by the pid the lease names and checks it
    against the discovery record, so the fixture has to be a pair that agrees:
    one live pid, written in both places.
    """
    path = root / "sessions" / session_id / ".execution-lease"
    path.write_text(json.dumps({"generation": "g", "pid": os.getpid()}), encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_an_explicit_delete_preempts_the_keep_alive_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """QA round 1, Q-1: the delete ASKS, the runtime grants, the delete proceeds.

    The regression this pins: with the window at its shipped 300 s, a
    conversation the user had just closed could not be deleted — the explicit
    delete was refused with "That conversation is open in a running session.
    Stop it before deleting it." about a session nothing was running in, for up
    to five minutes, and the user's remedy was to hunt for a stop they had
    already performed by closing the conversation.

    The runtime here is the REAL ``_reaper`` over a fake handle and the REAL
    cleanup path; only the process boundary is collapsed (the runtime is a task,
    not a child), which is why the delete is called IN A THREAD — a synchronous
    caller that blocked this loop would stop the very reaper meant to answer,
    exactly as the desktop route would stop nothing at all if the runtime were
    in-process in production. QA round 2 exercises the cross-process route.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    lease = _lease_for(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)

    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    async def release_the_lease_on_exit() -> None:
        """What the runtime's own exit path does with its lease."""
        await stop.wait()
        lease.unlink()

    releaser = asyncio.ensure_future(release_the_lease_on_exit())

    await asyncio.sleep(0.6)  # parked in its keep-alive window
    assert not stop.is_set(), "the runtime left before anything asked it to"
    assert lease.exists()

    outcome = await asyncio.to_thread(cleanup_mod.delete_session, tmp_path, session_id, actor="tui")

    assert outcome.deleted is True, outcome.refusal
    assert not directory.exists()
    assert stop.is_set() and handle.disposed and runtime.closed
    assert await task is True
    releaser.cancel()


def test_the_delete_preempt_declines_a_runtime_with_work_or_a_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The predicate the preempt stands on, and the two ways it must say no.

    ``cleanup._keep_alive_resident`` may return a record ONLY for a conversation
    whose runtime the keep-alive alone is holding. Busy and WATCHED records are
    both somebody's work — and a request delivered to one of them would sit
    unread, because the runtime grants it inside its idle drain only, so the
    delete would refuse after the wait. Declining here is what makes the refusal
    immediate and, more importantly, what keeps the request away from a runtime
    whose work the delete has no business touching. The last assertion is the
    positive half: the idle, clientless record IS a target, so the two refusals
    are not the predicate failing everything.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    _lease_for(tmp_path, session_id)

    for extra in ({"busy": True}, {"watching": True}):
        record = _record(pid=os.getpid(), detached=True, **extra)
        record.detached_at = time.time() - 1.0
        registry.publish(record, tmp_path)
        assert cleanup_mod._keep_alive_resident(directory, tmp_path) is None, extra

    target = _record(pid=os.getpid(), detached=True)
    target.detached_at = time.time() - 1.0
    registry.publish(target, tmp_path)
    assert cleanup_mod._keep_alive_resident(directory, tmp_path) is not None


@pytest.mark.asyncio
async def test_a_rehearsal_does_not_withdraw_a_real_deletes_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """Review round 2, R2-1: the rehearsal must not defeat the act it rehearses.

    The bug this pins: the dry arm ran the WITHDRAWAL, which sits on the asking
    arm ("we asked and the delete still refuses"). A rehearsal asks nothing, so
    it had no request of its own to take back — and running the withdrawal there
    removed the file of a REAL delete waiting at that moment, so the runtime never
    saw it and the real delete refused after its whole bound. The reviewer
    measured exactly that: control deleted in 0.51 s; with a rehearsal running,
    refused after 2.01 s.

    The tick is slowed to ``REAP_CHECK_S`` = 1.2 s so the request CANNOT be
    granted while the rehearsal runs: that is what makes the file's survival the
    only variable. The real delete then proceeds inside its own 2 s bound once
    the slowed tick lands, which is the second half of the cell.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    lease = _lease_for(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 1.2)

    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    async def release_the_lease_on_exit() -> None:
        await stop.wait()
        lease.unlink()

    releaser = asyncio.ensure_future(release_the_lease_on_exit())
    await asyncio.sleep(0.6)
    assert not stop.is_set()

    request = registry.exit_request_path(directory)
    real = asyncio.ensure_future(
        asyncio.to_thread(cleanup_mod.delete_session, tmp_path, session_id, actor="tui")
    )
    for _ in range(200):  # the real delete's write lands here, well under 1.2 s
        if request.exists():
            break
        await asyncio.sleep(0.01)
    assert request.exists(), "the real delete never wrote its request"

    # THE REHEARSAL, WHILE THE REAL DELETE IS WAITING.
    rehearsal = await asyncio.to_thread(
        cleanup_mod.delete_session, tmp_path, session_id, actor="tui", dry_run=True
    )

    assert request.exists(), "the rehearsal withdrew a request it never wrote"
    assert rehearsal.deleted is True and rehearsal.refusal == "", (
        "the rehearsal must report what the real call would do, not the refusal it clears",
        rehearsal,
    )
    assert directory.is_dir(), "a rehearsal removes nothing"

    outcome = await real
    assert outcome.deleted is True, outcome.refusal
    assert await task is True
    releaser.cancel()


@pytest.mark.asyncio
async def test_the_request_path_logs_the_idle_time_it_measured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_alive: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Review round 2, R2-4: the misstatement F4 caught, on the new path.

    The request path leaves the drain early, so its exit line must report the
    seconds it ACTUALLY idled rather than the window it never ran: the LRU's path
    has printed the measured time since round 1, and this one still claimed the
    window ("idle for 300.0s" for a 0.15 s stay). The line's own parenthetical is
    the policy, not the measurement, and it stays.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)
    lease = _lease_for(tmp_path, session_id)
    registry.write_exit_request(
        directory,
        {
            "session_id": session_id,
            "pid": os.getpid(),
            "actor": "test",
            "requested_at": time.time(),
        },
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    async def release_the_lease_on_exit() -> None:
        await stop.wait()
        if lease.exists():
            lease.unlink()

    releaser = asyncio.ensure_future(release_the_lease_on_exit())
    with caplog.at_level(logging.INFO, logger="local_operator.session.runtime.process"):
        await asyncio.wait_for(stop.wait(), 10.0)
    assert await task is True
    releaser.cancel()

    lines = [record.getMessage() for record in caplog.records if "idle for" in record.getMessage()]
    assert lines, caplog.text
    measured = float(lines[-1].split("idle for ")[1].split("s")[0])
    assert measured < 5.0, lines[-1]


@pytest.mark.asyncio
async def test_a_stale_request_is_not_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """Review round 2, R2-2/R2-5: the request acts only while it is FRESH.

    The withdrawal is not atomic with the runtime's read, and a requester that
    dies between the write and the withdrawal leaves its file behind. Both are
    bounded by the request's own age: a stale file is a statement about an act
    that is over. Here a request stamped ten minutes ago is ignored (the runtime
    keeps its window) and a fresh one, written to the same path, ends it — so the
    bound is what decides, not the file's existence.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)
    lease = _lease_for(tmp_path, session_id)

    registry.write_exit_request(
        directory,
        {
            "session_id": session_id,
            "pid": os.getpid(),
            "actor": "test",
            "requested_at": time.time() - 600.0,
        },
    )
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    async def release_the_lease_on_exit() -> None:
        await stop.wait()
        if lease.exists():
            lease.unlink()

    releaser = asyncio.ensure_future(release_the_lease_on_exit())
    await asyncio.sleep(0.8)  # several ticks with the stale file in place
    assert not stop.is_set(), "a stale request ended a runtime it no longer described"

    registry.write_exit_request(
        directory,
        {
            "session_id": session_id,
            "pid": os.getpid(),
            "actor": "test",
            "requested_at": time.time(),
        },
    )
    await asyncio.wait_for(stop.wait(), 10.0)
    assert handle.disposed and runtime.closed
    assert await task is True
    releaser.cancel()


@pytest.mark.asyncio
async def test_a_preempted_request_is_withdrawn_when_the_delete_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """The request goes away with the act it belonged to.

    The preempt clears the LEASE, and the guard has other terms: here an armed
    wake keeps the conversation undeletable after the runtime has left. The
    refusal is the right answer, and the file the delete wrote must not outlive
    it — a request that stayed behind would end the NEXT runtime for this
    conversation at its first idle drain, which is a lost optimisation rather
    than a wrong exit, and still not a thing to leave behind.
    """
    from local_operator.wakes.store import entry_path

    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    lease = _lease_for(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)
    wake = entry_path(tmp_path, session_id)
    wake.parent.mkdir(parents=True, exist_ok=True)
    wake.write_text("{}", encoding="utf-8")

    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    async def release_the_lease_on_exit() -> None:
        await stop.wait()
        lease.unlink()

    releaser = asyncio.ensure_future(release_the_lease_on_exit())
    await asyncio.sleep(0.6)
    assert not stop.is_set(), "the runtime left before anything asked it to"

    outcome = await asyncio.to_thread(cleanup_mod.delete_session, tmp_path, session_id, actor="tui")

    assert outcome.deleted is False
    assert "wake" in outcome.refusal, outcome.refusal
    assert stop.is_set(), "the runtime was never asked to leave"
    assert not registry.exit_request_path(directory).exists(), "the request outlived the act"
    assert await task is True
    releaser.cancel()


@pytest.mark.asyncio
async def test_an_archive_does_not_share_the_delete_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: None
) -> None:
    """Q-1's second half, and it is a REGRESSION PIN rather than a fix.

    The finding asked whether archiving shares the guard the delete stands
    behind. It does not, and the reason is structural: an archive removes
    nothing, so there is nothing to refuse — the desktop route states it as its
    own contract ("archiving NEVER removes anything, so there is no guard, no
    refusal and no 409") and ``archived.set_archived`` is a write to an index.
    The keep-alive therefore cannot make an archive fail, before this change or
    after it, and the cell pins that WHILE a warm runtime sits on the
    conversation: the flag lands and the runtime is left alone, because an
    archived conversation is still on disk and still resumable and must not lose
    the runtime that keeps its re-open cheap.
    """
    session_id = "keepalive01"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    _marked_store(tmp_path)
    directory = _conversation(tmp_path, session_id)
    _lease_for(tmp_path, session_id)
    runtime = FakeRuntime(pid=os.getpid(), detached_at=time.time() - 1.0)
    registry.publish(runtime._record, tmp_path)

    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    await asyncio.sleep(0.6)
    assert not stop.is_set(), "the runtime left before the cell could ask"

    assert set_archived(tmp_path, session_id, True) is True
    assert session_id in read_archived(tmp_path)
    assert not stop.is_set() and not runtime.closed, "an archive ended the runtime"
    assert (directory / ".execution-lease").exists()

    stop.set()
    await task


# -- 5. the candidate population, read from a real registry ------------------------


def test_candidates_are_idle_clientless_live_records_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filter, against the real ``registry.scan`` over a real run directory.

    Five published records, four of which must not hold a cap slot: one whose
    viewer is VISIBLE (``detached=False``), one a multiplexing TUI has SWITCHED
    AWAY from — ``detached=True`` with a client still attached, which is the
    pair review round 1's F1 was about — one BUSY, and one whose owner is gone
    (``stale``). Only the live idle clientless one may come back, and it must
    come back with its stamp read off the FILE, which is the round trip that
    also proves the field is serialized at all.

    One record per pid, because the run directory is KEYED by pid: records
    sharing a pid would be one file. Liveness is stubbed at the registry's own
    probe (``registry.pid_alive``) rather than arranged with real child
    processes — the classification is the registry's subject, and what is under
    test here is the FILTER over its verdicts.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    alive = {9001, 9002, 9003, 9004}
    monkeypatch.setattr(registry, "pid_alive", lambda pid, *, check_zombie=False: pid in alive)

    def publish(pid: int, stamp: float, **flags: Any) -> None:
        flags.setdefault("detached", True)
        record = _record(pid=pid, **flags)
        record.detached_at = stamp
        registry.publish(record, tmp_path)

    publish(9001, 111.0)  # the one that counts
    publish(9002, 222.0, detached=False)  # somebody is watching it, on screen
    publish(9003, 333.0, busy=True)  # work in flight
    publish(9004, 555.0, watching=True)  # switched away, still holding a viewer
    publish(_DEAD_PID, 444.0)  # the owner is gone

    assert _keep_alive_candidates() == [(111.0, 9001)]


def test_an_engaged_record_holds_a_cap_slot_and_lists_as_a_live_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engage claim reaches the LRU through the FILE, and the row a peer
    reads while it holds is a LIVE one.

    Two halves of one story, both about the record rather than the process.

    CHARGED: the cap sees only what a scan of the run directory shows it, so an
    engaged runtime that was not charged would hold a window the LRU cannot
    count — and the population a warm engage can create in bulk (one per peer
    engage) is exactly the one the bound exists to hold down. The stamp is read
    off the published file, which is also the round trip that proves the field
    is serialized at all.

    LIVE: the same record, read the way a peer's ``net_catalog`` reads it, is a
    ``live`` row with a pid — not a ``stored`` one. A surface that shows a
    warmed session as cold while the process is up is showing the operator a
    state that would make them pay the cold start the warm already paid for.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "pid_alive", lambda pid, *, check_zombie=False: pid == 9201)
    record = _record(pid=9201, detached=True)
    record.engaged_at = 777.0
    registry.publish(record, tmp_path)

    assert _keep_alive_candidates() == [(777.0, 9201)]

    rows = [(row.session_id, state, row.pid) for row, state in registry.scan(tmp_path, reap=False)]
    assert rows == [("keepalive01", "live", 9201)]


# -- 6. the record field, end to end ----------------------------------------------


def test_an_older_reader_drops_the_stamp_rather_than_refusing_the_record() -> None:
    """The compatibility claim, verified here rather than taken on trust.

    ``from_json`` filters to ``SessionRecord``'s own fields, which is what makes
    a mixed-version fleet safe: an older runtime writes a record with no
    ``detached_at`` and drops the key a newer one wrote, and neither refuses the
    other's file. A field that instead moved ``PROTOCOL_VERSION`` would make
    every older peer refuse a record it can in fact use.
    """
    payload = _record(pid=7).to_json()
    payload["detached_at"] = 1234.5
    payload["a_field_from_the_future"] = {"nested": True}
    parsed = SessionRecord.from_json(payload)
    assert parsed.detached_at == 1234.5
    assert parsed.pid == 7

    without = _record(pid=7).to_json()
    without.pop("detached_at")
    older = SessionRecord.from_json(without)
    assert older.detached_at is None
    assert older.detached is False

    # THE SAME CLAIM FOR THE ENGAGE FIELD, because a mixed fleet is the point of
    # both: a record from a build that knows nothing about a warm engage must
    # read as "nobody asked" rather than as a broken record, and reading it must
    # not throw the field's ABSENCE away if a newer one wrote it.
    engaged = _record(pid=7).to_json()
    engaged["engaged_at"] = 999.5
    assert SessionRecord.from_json(engaged).engaged_at == 999.5

    no_claim = _record(pid=7).to_json()
    no_claim.pop("engaged_at")
    assert SessionRecord.from_json(no_claim).engaged_at is None


@pytest.mark.asyncio
async def test_the_server_stamps_on_the_departure_and_clears_it_on_a_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write side of ``detached_at``, through the production server.

    A real Session under the production ``RuntimeServer``, with the surface
    reader swapped for the two states a viewer can be in. What is asserted:
    nothing is stamped for a runtime nobody has looked at; the stamp appears at
    the 1->0 transition; it is CLEARED when a viewer comes back (a watched
    runtime must not be a keep-alive candidate); and the value reaches the
    discovery record on disk through the publisher, not only the in-memory
    object.
    """
    from local_operator.session.runtime.registry import RecordPublisher
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    directory = tmp_path / "sessions" / "keepalive"
    directory.mkdir(parents=True, exist_ok=True)
    session = build_session(directory, ScriptedStream([text_turn("ok")]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(directory))
    server = RuntimeServer(handle, kind="daemon")
    try:
        # A server that is never started has no publisher; wire one so the
        # republish path writes a real record — the same object the serve thread
        # installs (``RecordPublisher(self._record, self._config_root)``).
        server._config_root = tmp_path
        server._publisher = RecordPublisher(server._record, tmp_path)

        surfaces: set[str] = set()
        monkeypatch.setattr(server, "_visible_attach_surfaces", lambda: set(surfaces))

        server._republish_detached()  # deduped: nobody has ever attached
        assert server._record.detached_at is None

        surfaces = {"terminal"}  # a viewer arrives
        server._republish_detached()
        assert server._record.detached_at is None, "a watched runtime is not a candidate"

        surfaces = set()  # and leaves
        server._republish_detached()
        stamped = server._record.detached_at
        assert stamped is not None and stamped > 0

        def on_disk() -> SessionRecord:
            found = [
                record
                for record, _state in registry.scan(tmp_path, reap=False)
                if record.pid == server._record.pid
            ]
            assert found, "the server's record was not published"
            return found[0]

        assert on_disk().detached_at == stamped, "the stamp did not reach the record file"

        surfaces = {"terminal"}  # a viewer returns
        server._republish_detached()
        assert server._record.detached_at is None, "the stamp must be cleared on attach"
        assert on_disk().detached_at is None
    finally:
        await session.dispose()


# -- 7. the claim's route, from the spawn to the record ---------------------------
#
# The one hop neither of the sections above can see. Everything so far drives the
# policy and the record; the claim ORIGINATES in the parent, at the spawn, and a
# claim that never leaves the parent would leave every cell above passing while
# production kept the ordinary drain. So the two ends are pinned separately: the
# spawn's environment (with the ``spawn_disclaimed`` seam captured, so no process
# is created) and the boot's reading of it (through the production server).


class _FakeChild:
    """Enough of a ``Popen`` for ``_spawn_runtime``: it only reads the pid back."""

    pid = 4321
    returncode = None

    def poll(self) -> None:
        return None

    def kill(self) -> None:
        return None


def test_a_warm_spawn_carries_the_engage_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engagement's half of the spawn contract, on the production spawn.

    A warm engage delivers no frame BY DESIGN — ``launch``'s ``WarmErrand`` arm
    completes when a live runtime is reached — so the environment is the only
    channel this fact can travel on. Three directions are asserted: a WARM spawn
    carries the claim; a spawn that DEFERS materialisation for another reason
    does not (the claim is keyed on the errand, not on the deferral — review
    round 1, M4, and the generation probe in
    ``tests/e2e/test_install_generations_e2e.py`` is a live caller of exactly
    that shape); and an ordinary spawn SCRUBS it, because a parent that engaged
    something earlier must not hand its claim to a runtime that has real work to
    do.

    THE ORDER OF THE THREE SPAWNS IS LOAD-BEARING (review round 2, M1).
    ``_spawn_runtime`` seeds the child environment from ``dict(os.environ)``,
    so a claim already present in the parent is inherited by ANY spawn, the
    warm one included — and against a parent that carries it, the warm
    assertion below would pass even with production's own
    ``env[ENGAGED_ENV] = "1"`` deleted, which is exactly the deletion this
    cell exists to catch. The warm spawn therefore runs while this process
    holds NO claim (any ambient value is removed first), so the claim it
    carries can only have been ADDED by production. The two scrub directions
    then run AFTER a claim is planted in the parent, so their assertions
    prove the pop removes an inherited claim rather than passing on an
    environment that was clean to begin with.

    THE SEAM IS ``spawn_disclaimed`` AND THE COUNT COMES FROM IT (2026-10-10).
    #2139 (0a6054b625) rewired ``_spawn_runtime`` to spawn through
    ``spawn_disclaimed``; on macOS that is a real ``posix_spawn``, so the three
    spawns never touch ``subprocess.Popen`` — and the one entry a global
    ``Popen`` patch DID count there (``1 == 3``) was ``spawn_disclaimed``'s own
    spawn-chain read, ``subprocess.run(["ps", …])`` from inside the first
    spawn, not a spawn at all. On Linux the fallback reaches ``Popen``, but so
    can any other ``Popen`` in the process, which is how CI shard 1 saw
    ``4 == 3`` (run 38044747320, jobs 114192117996 / 114198677729). Patching
    the seam itself counts exactly the spawns this test makes, on either
    platform.
    """
    from local_operator.session.runtime import launch as launch_module
    from local_operator.session.runtime.types import ENGAGED_ENV

    seen: list[dict[str, str]] = []

    def fake_spawn(argv: list[str], **kwargs: Any) -> _FakeChild:
        seen.append(dict(kwargs.get("env") or {}))
        return _FakeChild()

    # ``spawn_disclaimed``, not ``subprocess.Popen``: the production seam as of
    # #2139. It receives ``env`` as a keyword (see its signature), so the
    # recorder reads the claim from exactly the dict the child would inherit.
    monkeypatch.setattr(launch_module, "spawn_disclaimed", fake_spawn)

    # THE WARM SPAWN RUNS ON A CLEAN PARENT (review round 2, M1): the child
    # environment is ``dict(os.environ)`` before production adds anything, so
    # a claim left in THIS process would reach the warm child whatever
    # production did — and the assert below would hold with production's own
    # assignment deleted. Removing any ambient value first makes the claim
    # the warm child receives (or fails to receive) proof of production's own
    # ``env[ENGAGED_ENV] = "1"`` and nothing else's.
    monkeypatch.delenv(ENGAGED_ENV, raising=False)
    warm = launch_module._spawn_runtime(
        "sess-warm01", str(tmp_path), defer_materialise=True, warm=True
    )

    # Now a claim IS left over in THIS process, which no non-warm spawn may
    # pass on: both scrub directions are asserted against a parent that holds
    # it, so the pops below are shown to remove an inherited claim.
    monkeypatch.setenv(ENGAGED_ENV, "1")
    deferred = launch_module._spawn_runtime("sess-defer01", str(tmp_path), defer_materialise=True)
    ordinary = launch_module._spawn_runtime("sess-cold01", str(tmp_path), defer_materialise=False)
    for process in (warm, deferred, ordinary):
        capture = getattr(process, "lop_capture_path", None)
        if capture is not None:
            capture.unlink(missing_ok=True)

    assert len(seen) == 3, "every spawn must reach the seam"
    assert seen[0][ENGAGED_ENV] == "1", "a warm spawn did not carry the claim"
    assert seen[0]["LOP_RUNTIME_DEFER_MATERIALISE"] == "1"
    assert seen[1]["LOP_RUNTIME_DEFER_MATERIALISE"] == "1"
    assert ENGAGED_ENV not in seen[1], "a deferred spawn that is not a warm bought the claim"
    assert ENGAGED_ENV not in seen[2], "an ordinary spawn inherited a stale claim"
    assert "LOP_RUNTIME_DEFER_MATERIALISE" not in seen[2]


@pytest.mark.asyncio
async def test_the_runtime_reads_the_claim_at_boot_and_publishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other end of the hop: the spawn's word reaches the record on disk.

    Through the production server, exactly as the departure stamp is asserted
    above, because the record is what the reaper of ANOTHER process reads (the
    LRU) and what a peer's catalogue turns into a row. Both states are driven on
    the same environment variable, so the cell cannot pass by reading it
    always-on or always-off: engaged at boot, and not engaged.

    IT CARRIES THE CHARGE AND THE GATE TOO (review round 1, M3 and N1). M3: the
    cap's arithmetic needs "a warmed boot lands CHARGEABLE", which was an
    inference across two files — ``server`` constructs the record detached and
    ``process`` charges a detached record holding a claim — so the real
    ``_keep_alive_candidates`` is run here over the real published file. N1: the
    claim belongs to a RUNTIME, and the tree's other two registrants
    (``exec_control``'s ``lop exec``, the TUI's own row) build a record from the
    same ``os.environ``, so the same boot is driven under a non-runtime kind and
    must come back holding no claim at all.
    """
    from local_operator.session.runtime.registry import RecordPublisher
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.runtime.types import ENGAGED_ENV, RUNTIME_RECORD_KIND
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    async def boot(
        label: str, *, engaged: bool, kind: str = RUNTIME_RECORD_KIND, viewer: bool = True
    ) -> SessionRecord:
        if engaged:
            monkeypatch.setenv(ENGAGED_ENV, "1")
        else:
            monkeypatch.delenv(ENGAGED_ENV, raising=False)
        directory = tmp_path / label / "keepalive"
        directory.mkdir(parents=True, exist_ok=True)
        session = build_session(directory, ScriptedStream([text_turn("ok")]))
        handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(directory))
        server = RuntimeServer(handle, kind=kind)
        try:
            server._config_root = tmp_path
            server._publisher = RecordPublisher(server._record, tmp_path)
            # A viewer keeps ``detached`` False; with none, the publish this
            # publisher already did at construction is the record on disk.
            surfaces: set[str] = {"terminal"} if viewer else set()
            monkeypatch.setattr(server, "_visible_attach_surfaces", lambda: set(surfaces))
            server._republish_detached()  # a change, so the record reaches the file
            assert server._publisher is not None
            found = [
                record
                for record, _state in registry.scan(tmp_path, reap=False)
                if record.pid == server._record.pid
            ]
            assert found, "the server's record was not published"
            return found[0]
        finally:
            await session.dispose()

    claimed = await boot("warm", engaged=True)
    assert claimed.engaged_at is not None and claimed.engaged_at > 0
    # The claim is the engage's alone: nothing has ever attached to this runtime,
    # so a ``detached_at`` here would mean the window was bought by the wrong fact.
    assert claimed.detached_at is None

    ordinary = await boot("cold", engaged=False)
    assert ordinary.engaged_at is None
    assert ordinary.detached_at is None

    # N1: the same environment, a kind that is not the reaper's population.
    foreign = await boot("foreign", kind="exec", engaged=True)
    assert foreign.engaged_at is None, "a non-runtime record claimed the warm window"
    # …and the variable really was set for that boot, so the arm above cannot be
    # passing because it was simply absent.
    assert os.environ[ENGAGED_ENV] == "1"

    # M3: the charge, from that same real boot, read the way the reaper reads it.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "pid_alive", lambda pid, *, check_zombie=False: True)
    charged = await boot("charged", engaged=True, viewer=False)
    assert charged.engaged_at is not None
    assert charged.detached is True, "a runtime born with no viewer is detached"
    assert _keep_alive_candidates() == [
        (charged.engaged_at, os.getpid())
    ], "a warmed boot did not land in the state the LRU cap charges"


def test_the_standby_contract_list_carries_the_claim() -> None:
    """The pair of spellings, pinned (review round 1, nit).

    ``standby.CONTRACT_KEYS`` spells the variable as a literal on purpose — that
    module imports nothing from ``local_operator`` at module level — so the two
    spellings can drift with nothing failing. What the list does is on the POOL
    side: ``_spawn_standby`` pops it, so a spare is born without a claim it never
    made. A rename that reached only one of the two spellings would make the
    spare a different thing from the cold child it stands in for.
    """
    from local_operator.session.runtime import standby
    from local_operator.session.runtime.types import ENGAGED_ENV

    assert ENGAGED_ENV in standby.CONTRACT_KEYS
