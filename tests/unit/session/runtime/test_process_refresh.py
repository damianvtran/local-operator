"""The runtime's self-refresh: an idle runtime whose build has moved under it
retires, announced, so the next engage runs the build on disk
(design-runtime-autorefresh §3.2/§3.4).

Same fakes as ``test_process_reaper.py``. The predicate under test is
``ServingSessionHandle.may_refresh`` reached through ``process._should_refresh``;
the fakes carry a ``may_refresh`` of their own so the reaper's branch can be
driven without a Session.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import create_model

from local_operator import buildwatch
from local_operator import update as update_mod
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime.process import (
    _build_changed,
    _reaper,
    _should_exit,
    _should_refresh,
)
from local_operator.tools import builtin
from local_operator.update import BuildStamp

OLD = BuildStamp(version="0.49.8", source_ref="46a4e9b1234567")
NEW = BuildStamp(version="0.49.9", source_ref="f4a70b991234567")


class FakeRegistrant:
    def __init__(self, *, attaches: int = 0, boot: BuildStamp | None = OLD) -> None:
        self.watch_supported = False
        self.phone_watchers = 0
        self._attaches = attaches
        self.closed = False
        self._boot_build = boot
        #: ``(reason, to, draining, leaving)`` — see the mirror in
        #: ``test_process_build_bound``: the caller decides the third term and
        #: the fourth (the phrase the same call publishes for the fleet).
        self.retiring: list[tuple[str, str, bool, str]] = []

    def attach_clients(self) -> int:
        return self._attaches

    async def announce_retiring(
        self, reason: str, *, to: str = "", draining: bool = False, leaving: str = ""
    ) -> None:
        self.retiring.append((reason, to, draining, leaving))

    async def aclose(self) -> None:
        self.closed = True


class FakeHandle:
    """Carries the SAME two-term predicate the real handle does."""

    def __init__(self, *, busy: bool = False, next_wake_ms: int | None = None) -> None:
        self._busy = busy
        self._next_wake_ms = next_wake_ms
        self.disposed = False
        self.probes = 0
        self.on_probe: Any = None

    def is_busy(self) -> bool:
        return self._busy

    def next_wake_due_at(self) -> int | None:
        return self._next_wake_ms

    def may_refresh(self) -> str:
        self.probes += 1
        if self.on_probe is not None:
            self.on_probe(self.probes)
        if self.is_busy():
            return "busy"
        if child_mod._wake_within_window(self):
            return "wake due within the warm window"
        return ""

    def _deny_pending_gates(self) -> None:
        pass

    async def dispose(self) -> None:
        self.disposed = True


def _now_ms() -> int:
    return int(time.time() * 1000)


@pytest.fixture
def disk(monkeypatch):
    """Control what ``installed_build``/``build_marker_age_s`` report."""
    state = {"build": NEW, "age": 999.0}
    monkeypatch.setattr(update_mod, "installed_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "disk_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "build_marker_age_s", lambda *_a, **_k: state["age"])
    monkeypatch.delenv("LOP_BUILD_SETTLE_S", raising=False)
    monkeypatch.delenv("LOP_BUILD_STAGGER_S", raising=False)
    monkeypatch.delenv("LOP_BUILD_PREFIX", raising=False)
    return state


# -- 4. the predicate -----------------------------------------------------------


def test_busy_never_refreshes(disk) -> None:
    assert _should_refresh(FakeHandle(busy=True), OLD) is None


def test_wake_inside_warm_window_never_refreshes(disk) -> None:
    handle = FakeHandle(next_wake_ms=_now_ms() + 30_000)
    assert _should_refresh(handle, OLD) is None


def test_wake_beyond_warm_window_refreshes(disk) -> None:
    handle = FakeHandle(next_wake_ms=_now_ms() + 3_600_000)
    assert _should_refresh(handle, OLD) == NEW


def test_attached_viewer_does_not_hold_a_refresh(disk) -> None:
    """THE operator's rule, pinned: term 3 of ``_should_exit`` holds a quiet
    exit, and must NOT hold a refresh — that is exactly what kept a
    five-hour-stale runtime resident while a `--resume` looked at it."""
    handle = FakeHandle()
    reg = FakeRegistrant(attaches=2)
    assert _should_exit(handle, reg) is False
    assert _should_refresh(handle, OLD) == NEW


def test_pristine_runtime_refreshes(disk) -> None:
    # Pristineness is not a term at all; an idle pristine runtime refreshes.
    assert _should_refresh(FakeHandle(), OLD) == NEW


def test_a_handle_without_the_probe_never_refreshes(disk) -> None:
    class Bare:
        pass

    class Broken:
        def may_refresh(self) -> str:
            raise RuntimeError("scheduler gone")

    assert _should_refresh(Bare(), OLD) is None
    assert _should_refresh(Broken(), OLD) is None


# -- 5. build change + settle ---------------------------------------------------


def test_same_stamp_is_no_change(disk) -> None:
    disk["build"] = OLD
    assert _build_changed(OLD) is None


def test_no_boot_stamp_is_no_change(disk) -> None:
    assert _build_changed(None) is None


def test_different_ref_inside_settle_waits(disk) -> None:
    disk["age"] = child_mod.BUILD_SETTLE_S / 2
    assert _build_changed(OLD) is None


def test_different_ref_past_settle_changes(disk) -> None:
    disk["age"] = child_mod.BUILD_SETTLE_S + 1
    assert _build_changed(OLD) == NEW


def test_unknown_marker_age_waits(disk) -> None:
    disk["age"] = None
    assert _build_changed(OLD) is None


def test_version_only_change_without_marker(disk) -> None:
    # A PyPI install: no ``.lop-source``; BuildStamp compares on version.
    disk["build"] = BuildStamp(version="0.50.0")
    assert _build_changed(BuildStamp(version="0.49.9")) == BuildStamp(version="0.50.0")


def test_unreadable_stamp_is_no_change(disk, monkeypatch) -> None:
    def boom(*_a, **_k):
        raise OSError("dist-info gone")

    monkeypatch.setattr(update_mod, "installed_build", boom)
    monkeypatch.setattr(update_mod, "disk_build", boom)
    assert _build_changed(OLD) is None


def test_settle_and_stagger_env_overrides(monkeypatch) -> None:
    monkeypatch.delenv("LOP_BUILD_SETTLE_S", raising=False)
    assert child_mod._build_settle_seconds() == child_mod.BUILD_SETTLE_S == 10.0
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "0.2")
    assert child_mod._build_settle_seconds() == 0.2
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "0")
    assert child_mod._build_settle_seconds() == 10.0, "zero is the torn-tree race; refused"
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "nope")
    assert child_mod._build_settle_seconds() == 10.0
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.5")
    assert child_mod._build_stagger_seconds() == 0.5


# -- 6. the reaper branch -------------------------------------------------------


async def _run_until(stop: asyncio.Event, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline and not stop.is_set():
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_busy_session_explains_unknown_arguments_only_on_a_newer_build(
    disk, monkeypatch
) -> None:
    # Today's schema already accepts the cursor. Recreate the caller's older
    # schema, leaving the actual validation, guidance and build watch intact.
    fields: dict[str, Any] = {
        name: (field.annotation, field)
        for name, field in builtin.SessionsParams.model_fields.items()
        if name != "scan_before"
    }
    old_params = create_model(
        "OldSessionsParams", __config__=builtin.SessionsParams.model_config, **fields
    )
    monkeypatch.setattr(builtin, "SessionsParams", old_params)
    args = dict(op="peek", session="example", query="text", scan_before="cursor")
    original = (
        "`scan_before` is not a sessions parameter. `peek` takes: session|target|pid, peer, "
        "query, steps, head, before_id, around_id, regex, digest. "
        "Call op='help' for the full per-op reference."
    )
    reads: list[int] = []

    def read(_prefix):
        reads.append(threading.get_ident())
        return disk["build"]

    monkeypatch.setattr(update_mod, "disk_build", read)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0)
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0)
    handle = FakeHandle(busy=True)
    reg = FakeRegistrant(boot=BuildStamp("0.127.0", "aaaaaaa"))
    judged, stop = asyncio.Event(), asyncio.Event()
    handle.on_probe = lambda _: judged.set()
    task = asyncio.create_task(_reaper(handle, reg, stop))
    try:
        # Observe a flip, then a same-version rebuild and an unreadable pointer.
        # Each must withdraw the stale hint, even after a positive observation.
        for version in ("0.127.1", "0.127.0", "0.127.1", None, "0.126.9", "unknown"):
            disk["build"] = BuildStamp(version, "bbbbbbb") if version else None
            judged.clear()
            async with asyncio.timeout(3):
                await judged.wait()
            before = len(reads)
            assert before and threading.get_ident() not in reads
            result = await builtin.execute_sessions("t", args)
            generic = await builtin.execute_glob(
                "t", {"pattern": "x", "bogus": 1}, None, None, None
            )
            wrong_type = await builtin.execute_sessions("t", {"op": "peek", "steps": "bad"})
            assert result.is_error and generic.is_error and wrong_type.is_error
            assert "0.127" not in wrong_type.text
            assert len(reads) == before, "a refusal must not probe the install"
            if version == "0.127.1":
                assert "`scan_before`" in result.text
                for text in (result.text, generic.text):
                    assert "running 0.127.0" in text and "installed 0.127.1" in text
                    assert "after this turn finishes" in text and "start a new session" in text
            else:
                assert result.text == original
                assert generic.text == "invalid arguments:\n- bogus: Extra inputs are not permitted"
    finally:
        stop.set()
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "busy, observed", [(False, OLD), (False, BuildStamp("0.50.1")), (True, OLD)]
)
async def test_hint_after_the_soft_refresh_stagger(disk, monkeypatch, busy, observed) -> None:
    # The poll saw NEW. A busy probe skips the read entirely; an idle one
    # sees the rollback or a further settled upgrade before the next poll.
    monkeypatch.setattr(buildwatch, "session_upgrade", (OLD.version, NEW.version))
    monkeypatch.setattr(child_mod.random, "uniform", lambda *_: 0.0)
    monkeypatch.setattr(child_mod, "_another_move_in_flight", lambda: 123)
    disk["build"] = observed
    handle = FakeHandle(busy=busy)
    assert not await child_mod._refresh_for(NEW, handle, FakeRegistrant(), asyncio.Event())
    result = await builtin.execute_glob("t", {"pattern": "x", "bogus": 1}, None, None, None)
    expected = NEW if busy else observed
    if expected == OLD:
        assert result.text == "invalid arguments:\n- bogus: Extra inputs are not permitted"
    else:
        assert f"installed {expected.version}" in result.text


@pytest.mark.asyncio
async def test_stamp_flip_announces_then_exits(disk, monkeypatch) -> None:
    """Flip mid-loop → ``retiring`` announced with both stamps, clean exit,
    ``stop`` set. A viewer being attached does not matter."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.03)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.05")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")  # the quiet exit must not win
    disk["build"] = OLD
    reg = FakeRegistrant(attaches=1)
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.1)
    assert not stop.is_set() and reg.retiring == []
    disk["build"] = NEW  # lop-update ran
    await _run_until(stop)
    assert stop.is_set()
    assert reg.retiring == [
        ("stale-build", NEW.label(), False, "")
    ], "the idle rung refuses nothing: the frame must not claim it does"
    assert handle.disposed and reg.closed
    await task


@pytest.mark.asyncio
async def test_work_arriving_after_the_announce_keeps_the_runtime(disk, monkeypatch) -> None:
    """The re-check after ``announce_retiring`` is load-bearing: a
    ``peer_message`` can open a turn in that await."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.02")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    reg = FakeRegistrant()
    handle = FakeHandle()

    async def announce(
        reason: str, *, to: str = "", draining: bool = False, leaving: str = ""
    ) -> None:
        reg.retiring.append((reason, to, draining, leaving))
        if len(reg.retiring) == 1:
            handle._busy = True  # a turn starts between announce and exit, ONCE

    reg.announce_retiring = announce  # type: ignore[method-assign]
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.25)
    assert reg.retiring, "the announce must have gone out"
    assert not stop.is_set() and not handle.disposed, "busy after the announce keeps it"
    handle._busy = False  # the turn ends; the next check retires
    await _run_until(stop)
    assert stop.is_set() and handle.disposed
    await task


@pytest.mark.asyncio
async def test_work_arriving_during_the_stagger_keeps_the_runtime(disk, monkeypatch) -> None:
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.3")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    monkeypatch.setattr(child_mod.random, "uniform", lambda a, b: b)
    reg = FakeRegistrant()
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.1)  # inside the stagger
    handle._busy = True
    await asyncio.sleep(0.4)
    assert reg.retiring == [], "no announce while busy"
    assert not stop.is_set()
    handle._busy = False
    await _run_until(stop, timeout=3.0)
    assert stop.is_set()
    await task


@pytest.mark.asyncio
async def test_a_stop_during_the_stagger_yields_to_it(disk, monkeypatch) -> None:
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "1.0")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    monkeypatch.setattr(child_mod.random, "uniform", lambda a, b: b)
    reg = FakeRegistrant()
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.1)
    stop.set()  # a /stop landed
    await asyncio.wait_for(task, timeout=2)
    assert reg.retiring == [] and not handle.disposed, "the stop path owns the exit"


@pytest.mark.asyncio
async def test_a_runtime_without_a_boot_stamp_never_refreshes(disk, monkeypatch) -> None:
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    reg = FakeRegistrant(attaches=1, boot=None)
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.2)
    assert not stop.is_set() and reg.retiring == []
    stop.set()
    await task


# -- 7. the stagger -------------------------------------------------------------


@pytest.mark.asyncio
async def test_stagger_is_bounded_by_build_stagger_s(disk, monkeypatch) -> None:
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.25")
    draws: list[tuple[float, float]] = []

    def uniform(a: float, b: float) -> float:
        draws.append((a, b))
        return b

    monkeypatch.setattr(child_mod.random, "uniform", uniform)
    reg = FakeRegistrant()
    handle = FakeHandle()
    stop = asyncio.Event()
    started = asyncio.get_running_loop().time()
    await asyncio.wait_for(_reaper(handle, reg, stop), timeout=3)
    elapsed = asyncio.get_running_loop().time() - started
    assert draws == [(0, 0.25)], "one draw, over [0, BUILD_STAGGER_S]"
    assert elapsed >= 0.25, "the retirement waited out the full stagger"
    assert stop.is_set()


# -- 8. the fleet gate (2026-10-01, wave C) -------------------------------------
#
# The random stagger spreads ONE runtime's exit; it cannot serialise a FLEET,
# which is how a fresh generation turned sixteen runtimes into a wave. The gate
# consults the registry — the existing namespace where a runtime states what it
# is doing — and defers to a sibling that is already inside its update window.


def _write_update_record(root: Path, *, pid: int, updating: str) -> None:
    """A real session record on disk, heartbeating now (so it reads ``live``)."""
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    record = SessionRecord(
        pid=pid,
        kind="tui",
        session_id=f"s-{pid}",
        conversation_name=f"c-{pid}",
        cwd="/",
        model_label="mock",
        control_port=0,
        control_key="k",
        updating=updating,
        heartbeat_at=time.time(),
    )
    path = registry.record_path(pid, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_json()), encoding="utf-8")


def test_the_fleet_gate_reads_only_live_other_movers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate's own seam: another LIVE record mid-window, and nothing else.

    Four populations are planted and the gate must name exactly one of them: a
    live mover (counts), a live idle runtime (does not), a dead mover (does
    not — a corpse cannot pin the fleet lane), and this process itself (does
    not). The registry is read in READER mode (nothing may be swept) and
    liveness is patched, because the pids are synthetic.
    """
    from local_operator.session.runtime import registry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "pid_alive", lambda pid, check_zombie=False: pid != 4003)

    assert child_mod._another_move_in_flight() is None, "an empty namespace holds no gate"

    _write_update_record(tmp_path, pid=4002, updating="")
    _write_update_record(tmp_path, pid=4003, updating="a → b")
    _write_update_record(tmp_path, pid=os.getpid(), updating="a → b")
    _write_update_record(tmp_path, pid=4001, updating="0.1 → 0.2")

    assert child_mod._another_move_in_flight() == 4001

    _write_update_record(tmp_path, pid=4001, updating="")
    assert child_mod._another_move_in_flight() is None, "the lane frees when the mover is done"


@pytest.mark.asyncio
async def test_a_fleet_mate_mid_update_defers_this_move(
    disk, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A holder defers the move without touching state; a freed lane proceeds.

    The gate sits between the stagger and the window: nothing is announced and
    no window opens while a fleet mate is moving, and the very next check —
    once the lane is free — takes the ordinary exit.
    """
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.02")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    gate: dict[str, int | None] = {"pid": 4242}
    monkeypatch.setattr(child_mod, "_another_move_in_flight", lambda: gate["pid"])
    reg = FakeRegistrant()
    handle = FakeHandle()
    stop = asyncio.Event()

    with caplog.at_level(logging.INFO, logger=child_mod.__name__):
        task = asyncio.ensure_future(_reaper(handle, reg, stop))
        await asyncio.sleep(0.3)
        assert reg.retiring == [], "a fleet mate mid-move must defer this runtime's move"
        assert not stop.is_set() and not handle.disposed
        assert any(
            "already inside its update window" in record.message for record in caplog.records
        ), caplog.text
        gate["pid"] = None  # the mate's window closed
        await _run_until(stop)
        assert stop.is_set() and reg.retiring and handle.disposed
    await task
