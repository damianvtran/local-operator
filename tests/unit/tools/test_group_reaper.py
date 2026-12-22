"""Orphaned-process-group reaper: reap ONLY genuine waste, never a live runner.

The reaper kills a bash process group iff the ``lop`` process that spawned it is
provably dead — the one leak the in-process ``_kill()`` paths cannot cover,
because a hard-SIGKILLed owner runs no cleanup and ``start_new_session`` already
stripped the group's SIGHUP. The central property this suite defends is the
inverse of retention's "nothing is ever deleted": here nothing is ever KILLED
unless owner-death is proven, because a 10h ML trainer and a 10h stuck pyright
are identical by every signal EXCEPT owner liveness.

Wherever possible identity is injected (a fake pid + start token + config dir)
rather than spawning real processes, mirroring retention's pid-injection style;
the few cases that need a real killable group spawn a short ``sleep`` in its own
session so the group-leader/pgid-reuse gate can be exercised for real.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from local_operator import procstate
from local_operator.tools import group_reaper
from local_operator.tools.group_reaper import (
    PROC_GROUPS_DIRNAME,
    ReaperSweepResult,
    kill_own_groups,
    register_group,
    sweep_orphan_groups,
    unregister_group,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _groups_dir(config_dir):
    return config_dir / PROC_GROUPS_DIRNAME


def _write_ledger(config_dir, owner_pid, owner_start, entries):
    """Fabricate a ledger for ``(owner_pid, owner_start)`` with raw entry dicts.

    Bypasses ``register_group`` so a test can point a ledger at any pid/token/
    pgid combination it wants (dead owner, wrong token, recycled pgid) without a
    real process behind every field.
    """
    path = group_reaper._ledger_path(config_dir, owner_pid, owner_start)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    return path


def _spawn_group(cmd="sleep 600"):
    """Spawn ``cmd`` in its own session/group, returning (Popen, pgid).

    ``start_new_session=True`` mirrors exactly how ``execute_bash`` spawns, so
    the group-leader-start (pgid-reuse) gate is exercised against a real leader.
    """
    proc = subprocess.Popen(
        ["/bin/sh", "-c", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    # Give sh a beat to exec the workload in place so getpgid is stable.
    for _ in range(50):
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            time.sleep(0.01)
            continue
        return proc, pgid
    raise AssertionError("group never became visible")


def _alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # The pgid is held by a process this user cannot signal. For a group we
        # spawned ourselves that can only mean the pgid was RECYCLED onto an
        # unrelated process after our group died — i.e. our group is gone. This
        # is the pgid-reuse race the reaper itself defends against; for a
        # liveness probe it means "not our group any more".
        return False


def _reaped(proc, pgid):
    """Deterministic proof a spawned group was killed: its leader process exits.

    ``os.killpg(pgid, 0)`` alone is racy in-test because the OS recycles the
    freed pgid onto an unrelated process within milliseconds. The child we
    spawned is the ground truth: SIGKILL to the group kills the leader, so
    ``proc.wait`` returns and ``returncode`` is the negative kill signal.
    """
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode is not None and proc.returncode != 0


def _reap_group(pgid):
    # Best-effort cleanup only. After a successful reap the pgid may already be
    # gone (ProcessLookupError) or recycled onto a group this user cannot signal
    # (PermissionError) — both mean "our group is already dead", so tolerate.
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# --------------------------------------------------------------------------- #
# register / unregister
# --------------------------------------------------------------------------- #
def test_register_writes_owner_keyed_ledger(tmp_path):
    """A registered group lands in ONE file keyed by the owner's identity."""
    pid = os.getpid()
    register_group(4242, "pyright .", config_dir=tmp_path, owner_pid=pid)
    files = list(_groups_dir(tmp_path).glob("*.jsonl"))
    assert len(files) == 1
    assert files[0].name.startswith(f"{pid}-")
    entry = json.loads(files[0].read_text().splitlines()[0])
    assert entry["pgid"] == 4242
    # Stage-4 rename: new ledgers carry the runtime_* identity keys only; the
    # old owner_* keys must NOT be written any more (the sweep dual-reads them
    # for one release — see _entry_owner_identity).
    assert entry["runtime_pid"] == pid
    assert isinstance(entry["runtime_start"], str)
    assert "owner_pid" not in entry
    assert "owner_start" not in entry
    assert entry["cmd"] == "pyright ."
    assert "ts" in entry  # written for diagnostics


def test_ts_is_never_a_decision_input():
    """The ``ts`` field must be write-only: no branch in the module reads it.

    Proven structurally rather than behaviourally — the design bans age/idle as
    inputs, and the cheapest durable guarantee is that ``ts`` is never compared.
    """
    src = __import__("pathlib").Path(group_reaper.__file__).read_text(encoding="utf-8")
    # The only permitted occurrences: the doc comment, the write, and _now's
    # docstring. Any comparison (ts <, ts >, entry["ts"]) would be a new line.
    read_sites = [
        ln
        for ln in src.splitlines()
        if "ts" in ln
        and ('["ts"]' in ln or "'ts'" in ln)
        and '"ts":' not in ln  # exclude the write
    ]
    assert read_sites == [], f"ts read as a decision input: {read_sites}"


def test_register_appends_multiple_groups_one_file(tmp_path):
    """Parallel bash calls from one owner append lines to a single ledger."""
    pid = os.getpid()
    register_group(11, "a", config_dir=tmp_path, owner_pid=pid)
    register_group(22, "b", config_dir=tmp_path, owner_pid=pid)
    files = list(_groups_dir(tmp_path).glob("*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    assert {json.loads(x)["pgid"] for x in lines} == {11, 22}


# --------------------------------------------------------------------------- #
# dual-read of the pre-rename owner_* ledger keys (stage4-owner-retirement §3)
# --------------------------------------------------------------------------- #
def test_entry_owner_identity_prefers_new_keys():
    """When both key spellings exist, the runtime_* pair wins."""
    entry = {
        "runtime_pid": 111,
        "runtime_start": "new-token",
        "owner_pid": 222,
        "owner_start": "old-token",
    }
    assert group_reaper._entry_owner_identity(entry) == (111, "new-token")


def test_entry_owner_identity_falls_back_to_old_keys():
    """An entry from an older binary resolves via owner_pid/owner_start."""
    entry = {"owner_pid": 222, "owner_start": "old-token"}
    assert group_reaper._entry_owner_identity(entry) == (222, "old-token")


@pytest.mark.parametrize(
    "entry",
    [
        {},  # neither spelling present
        {"runtime_pid": "not-an-int", "runtime_start": "tok"},  # wrong type
        {"runtime_pid": 111},  # missing start token
        {"owner_pid": 222},  # old key present but token missing
    ],
)
def test_entry_owner_identity_rejects_malformed(entry):
    """A malformed identity stays None in either spelling -> sweep errors out."""
    assert group_reaper._entry_owner_identity(entry) is None


def test_sweep_reaps_ledger_written_with_old_owner_keys(tmp_path):
    """A pre-rename ledger (owner_* keys only) is still reaped on owner death.

    This is the compat the dual-read exists for: without it a ledger written
    by an older binary would fail the identity check and be left in place
    forever, so a hard-killed older build's groups would leak (stage4-owner-
    retirement §3). Remove together with the fallback when the old keys are
    dropped after the release that follows this change.
    """
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "old-owner-token",
            [
                {
                    "pgid": pgid,
                    # Deliberately the PRE-RENAME keys only, as an older
                    # binary's register_group wrote them.
                    "owner_pid": dead.pid,
                    "owner_start": "old-owner-token",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        assert _alive(pgid)
        result = sweep_orphan_groups(tmp_path)
        assert result.reaped_groups == 1
        assert _reaped(proc, pgid)
        assert list(_groups_dir(tmp_path).glob("*.jsonl")) == []
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_unregister_drops_one_line_keeps_others(tmp_path):
    """Clean group death removes exactly its line, leaving siblings intact."""
    pid = os.getpid()
    register_group(11, "a", config_dir=tmp_path, owner_pid=pid)
    register_group(22, "b", config_dir=tmp_path, owner_pid=pid)
    unregister_group(11, config_dir=tmp_path, owner_pid=pid)
    files = list(_groups_dir(tmp_path).glob("*.jsonl"))
    lines = files[0].read_text().splitlines()
    assert {json.loads(x)["pgid"] for x in lines} == {22}


def test_unregister_last_line_unlinks_ledger(tmp_path):
    """Removing the final line drops the whole owner ledger file."""
    pid = os.getpid()
    register_group(11, "a", config_dir=tmp_path, owner_pid=pid)
    unregister_group(11, config_dir=tmp_path, owner_pid=pid)
    assert list(_groups_dir(tmp_path).glob("*.jsonl")) == []


def test_double_unregister_is_harmless(tmp_path):
    """A second unregister (or one for a missing pgid) never raises."""
    pid = os.getpid()
    register_group(11, "a", config_dir=tmp_path, owner_pid=pid)
    unregister_group(11, config_dir=tmp_path, owner_pid=pid)
    unregister_group(11, config_dir=tmp_path, owner_pid=pid)  # ledger already gone
    unregister_group(999, config_dir=tmp_path, owner_pid=pid)  # no such pgid


def test_register_best_effort_swallows_write_failure(tmp_path, monkeypatch):
    """A ledger that cannot be written must not raise into the caller."""

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("builtins.open", boom)
    # Must not raise.
    register_group(11, "a", config_dir=tmp_path, owner_pid=os.getpid())


# --------------------------------------------------------------------------- #
# sweep — owner truth table
# --------------------------------------------------------------------------- #
def test_owner_dead_reaps(tmp_path, monkeypatch):
    """Row 1: owner pid gone -> reap. Uses a fabricated dead owner + live group."""
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        # A dead owner pid: spawn+reap a throwaway child to get a surely-dead id.
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "any-start-token",
            [
                {
                    "pgid": pgid,
                    "owner_pid": dead.pid,
                    "owner_start": "any-start-token",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        assert _alive(pgid)
        result = sweep_orphan_groups(tmp_path)
        assert result.reaped_groups == 1
        # Group is gone and the ledger unlinked.
        assert _reaped(proc, pgid)
        assert list(_groups_dir(tmp_path).glob("*.jsonl")) == []
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_owner_alive_matching_token_never_reaps(tmp_path):
    """Row 2 — the LIVE-TRAINER GUARANTEE: owner alive + token match -> never reap."""
    proc, pgid = _spawn_group()
    try:
        my_pid = os.getpid()
        my_start = group_reaper._owner_start_token(my_pid)
        assert my_start is not None  # our own live process always has a token
        register_group(pgid, "sleep 600", config_dir=tmp_path, owner_pid=my_pid)
        # Sweep from a DIFFERENT self_pid so the "skip my own pid" shortcut is
        # not what protects it — the owner-liveness check must be what does.
        result = sweep_orphan_groups(tmp_path, self_pid=my_pid + 10_000_000)
        assert result.reaped_groups == 0
        assert result.skipped_live_owners == 1
        assert _alive(pgid)  # untouched
        # Ledger intact.
        path = group_reaper._ledger_path(tmp_path, my_pid, my_start)
        assert path.exists()
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_owner_alive_differing_token_reaps(tmp_path):
    """Row 3: pid alive but start token differs (pid reuse) -> reap."""
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        live_pid = os.getpid()  # alive...
        _write_ledger(
            tmp_path,
            live_pid,
            "DELIBERATELY-WRONG-START-TOKEN",  # ...but wrong identity
            [
                {
                    "pgid": pgid,
                    "owner_pid": live_pid,
                    "owner_start": "DELIBERATELY-WRONG-START-TOKEN",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        result = sweep_orphan_groups(tmp_path, self_pid=live_pid + 10_000_000)
        assert result.reaped_groups == 1
        assert _reaped(proc, pgid)
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_owner_alive_unreadable_token_never_reaps(tmp_path, monkeypatch):
    """Row 4: pid alive, current token unreadable -> ambiguous -> never reap."""
    proc, pgid = _spawn_group()
    try:
        live_pid = os.getpid()
        real_token = group_reaper._owner_start_token
        leader_start = real_token(pgid)

        def token(pid):
            # Owner token unreadable; leave the leader token readable so the
            # ambiguity is exclusively on the OWNER side.
            if pid == live_pid:
                return None
            return real_token(pid)

        _write_ledger(
            tmp_path,
            live_pid,
            "stored-token",
            [
                {
                    "pgid": pgid,
                    "owner_pid": live_pid,
                    "owner_start": "stored-token",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        monkeypatch.setattr(group_reaper, "_owner_start_token", token)
        result = sweep_orphan_groups(tmp_path, self_pid=live_pid + 10_000_000)
        assert result.reaped_groups == 0
        assert result.skipped_live_owners == 1
        assert _alive(pgid)  # untouched
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


# --------------------------------------------------------------------------- #
# sweep — victim (pgid-reuse) gate
# --------------------------------------------------------------------------- #
def test_victim_leader_gone_drops_no_kill(tmp_path):
    """Dead owner, but the group already died: drop the line, kill nothing."""
    dead = subprocess.Popen(["/bin/sh", "-c", "true"])
    dead.wait()
    # A pgid that is surely gone (the just-reaped child's own pid space).
    gone_pgid = dead.pid
    _write_ledger(
        tmp_path,
        dead.pid,
        "start",
        [
            {
                "pgid": gone_pgid,
                "owner_pid": dead.pid,
                "owner_start": "start",
                "grp_leader_start": "whatever",
                "cmd": "sleep 600",
                "ts": 1.0,
            }
        ],
    )
    result = sweep_orphan_groups(tmp_path)
    assert result.reaped_groups == 0
    assert list(_groups_dir(tmp_path).glob("*.jsonl")) == []  # ledger dropped


def test_victim_leader_recycled_different_start_drops_no_kill(tmp_path):
    """Dead owner, pgid now held by a DIFFERENT live group: never kill it."""
    innocent, innocent_pgid = _spawn_group()
    try:
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "start",
            [
                {
                    "pgid": innocent_pgid,  # pgid points at an innocent live group
                    "owner_pid": dead.pid,
                    "owner_start": "start",
                    # ...but the recorded leader start does NOT match the
                    # innocent group's real leader start.
                    "grp_leader_start": "STALE-LEADER-START-DOES-NOT-MATCH",
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        result = sweep_orphan_groups(tmp_path)
        assert result.reaped_groups == 0
        assert _alive(innocent_pgid)  # innocent survives
        assert list(_groups_dir(tmp_path).glob("*.jsonl")) == []
    finally:
        _reap_group(innocent_pgid)
        innocent.wait(timeout=2)


def test_victim_leader_alive_and_matches_kills(tmp_path):
    """Dead owner + leader alive + start token matches: this is our orphan -> kill."""
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "start",
            [
                {
                    "pgid": pgid,
                    "owner_pid": dead.pid,
                    "owner_start": "start",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        result = sweep_orphan_groups(tmp_path)
        assert result.reaped_groups == 1
        assert _reaped(proc, pgid)
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


# --------------------------------------------------------------------------- #
# robustness
# --------------------------------------------------------------------------- #
def test_torn_ledger_line_is_skipped(tmp_path):
    """A corrupt/torn JSONL line is skipped; valid lines still processed."""
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        path = group_reaper._ledger_path(tmp_path, dead.pid, "start")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{ this is not valid json\n")  # torn line
            handle.write(
                json.dumps(
                    {
                        "pgid": pgid,
                        "owner_pid": dead.pid,
                        "owner_start": "start",
                        "grp_leader_start": leader_start,
                        "cmd": "sleep 600",
                        "ts": 1.0,
                    }
                )
                + "\n"
            )
        result = sweep_orphan_groups(tmp_path)
        assert result.reaped_groups == 1  # the good line still acted on
        assert _reaped(proc, pgid)
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_double_sweep_is_idempotent(tmp_path):
    """Two sweeps of the same dead-owner ledger: second finds nothing, no raise."""
    proc, pgid = _spawn_group()
    try:
        leader_start = group_reaper._owner_start_token(pgid)
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "start",
            [
                {
                    "pgid": pgid,
                    "owner_pid": dead.pid,
                    "owner_start": "start",
                    "grp_leader_start": leader_start,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        first = sweep_orphan_groups(tmp_path)
        second = sweep_orphan_groups(tmp_path)
        assert first.reaped_groups == 1
        assert second.reaped_groups == 0
    finally:
        _reap_group(pgid)
        proc.wait(timeout=2)


def test_sweep_missing_dir_is_noop(tmp_path):
    """A config dir with no proc-groups directory sweeps cleanly to zero."""
    result = sweep_orphan_groups(tmp_path)
    assert result == ReaperSweepResult()


# --------------------------------------------------------------------------- #
# lock-husk cleanup (R4)
# --------------------------------------------------------------------------- #
def test_sweep_removes_dead_owner_lock_spares_live_owner(tmp_path):
    """A dead owner's ``.lock`` is reaped with its ledger; a live owner's is not.

    Two owners each have a ledger AND its ``.lock`` sidecar. The dead owner's
    pair must both be gone after the sweep (the husk cleanup the reaper's whole
    purpose demands); the LIVE owner's ledger and lock must both survive
    untouched — the live-trainer guarantee extended to the lock file.
    """
    # DEAD owner: fabricate a ledger keyed on a surely-dead pid, plus its lock.
    dead = subprocess.Popen(["/bin/sh", "-c", "true"])
    dead.wait()
    dead_ledger = _write_ledger(
        tmp_path,
        dead.pid,
        "dead-start",
        [
            {
                "pgid": 999_999,  # a pgid with no live leader: dropped, no kill
                "owner_pid": dead.pid,
                "owner_start": "dead-start",
                "grp_leader_start": None,
                "cmd": "sleep 600",
                "ts": 1.0,
            }
        ],
    )
    dead_lock = group_reaper._lock_path(dead_ledger)
    dead_lock.write_text("")

    # LIVE owner: our own pid, registered through the real path so the sweep's
    # owner-liveness check (not a pid shortcut) is what protects it.
    my_pid = os.getpid()
    my_start = group_reaper._self_start_token(my_pid)
    assert my_start is not None
    register_group(123456, "sleep 600", config_dir=tmp_path, owner_pid=my_pid)
    live_ledger = group_reaper._ledger_path(tmp_path, my_pid, my_start)
    live_lock = group_reaper._lock_path(live_ledger)
    live_lock.write_text("")

    # Sweep from a different self_pid so the "skip my own pid" shortcut is not
    # what spares the live owner — its liveness must be.
    sweep_orphan_groups(tmp_path, self_pid=my_pid + 10_000_000)

    assert not dead_ledger.exists()
    assert not dead_lock.exists()  # dead owner's husk reaped
    assert live_ledger.exists()
    assert live_lock.exists()  # live owner's lock untouched


def test_sweep_removes_orphan_lock_of_dead_owner(tmp_path):
    """A ``.lock`` with no ledger (clean-exit husk) whose pid is dead is reaped.

    The common accumulation path: a graceful shutdown compacts the ledger away
    but leaves the lock sidecar behind. There is no ledger to key on, so this is
    reaped by the orphan-lock pass on the pid-gone signal alone.
    """
    dead = subprocess.Popen(["/bin/sh", "-c", "true"])
    dead.wait()
    groups = _groups_dir(tmp_path)
    groups.mkdir(parents=True, exist_ok=True)
    orphan = groups / f"{dead.pid}-dead-start.jsonl.lock"
    orphan.write_text("")

    sweep_orphan_groups(tmp_path)

    assert not orphan.exists()


def test_sweep_spares_orphan_lock_of_live_owner(tmp_path):
    """A ledger-less ``.lock`` whose pid is still alive is NEVER removed."""
    groups = _groups_dir(tmp_path)
    groups.mkdir(parents=True, exist_ok=True)
    # Our own pid is unambiguously alive.
    orphan = groups / f"{os.getpid()}-live-start.jsonl.lock"
    orphan.write_text("")

    sweep_orphan_groups(tmp_path)

    assert orphan.exists()  # possibly-live owner's lock left in place


def test_sweep_leaves_unparseable_lock_name(tmp_path):
    """A ``.lock`` whose leading segment is not an integer is left untouched."""
    groups = _groups_dir(tmp_path)
    groups.mkdir(parents=True, exist_ok=True)
    weird = groups / "not-a-pid.jsonl.lock"
    weird.write_text("")

    sweep_orphan_groups(tmp_path)

    assert weird.exists()


def test_sweep_never_treats_lock_as_ledger(tmp_path):
    """The ledger glob (``*.jsonl``) must not pick up a ``.lock`` as a ledger."""
    groups = _groups_dir(tmp_path)
    groups.mkdir(parents=True, exist_ok=True)
    # A lone lock husk for a DEAD owner and nothing else: scanned_ledgers must be
    # zero (no ledger scanned) even though the lock is reaped.
    dead = subprocess.Popen(["/bin/sh", "-c", "true"])
    dead.wait()
    (groups / f"{dead.pid}-x.jsonl.lock").write_text("")

    result = sweep_orphan_groups(tmp_path)

    assert result.scanned_ledgers == 0  # the lock was never counted as a ledger


# --------------------------------------------------------------------------- #
# soft death
# --------------------------------------------------------------------------- #
def test_kill_own_groups_reaps_self_and_spares_sibling(tmp_path):
    """Soft death kills THIS owner's group and unlinks its ledger; a sibling
    owner's live group survives untouched (the scope proof)."""
    mine, my_pgid = _spawn_group()
    sibling, sib_pgid = _spawn_group()
    try:
        my_pid = os.getpid()
        # My own ledger, via the real register path.
        register_group(my_pgid, "sleep 600", config_dir=tmp_path, owner_pid=my_pid)
        # A sibling owner's ledger (a different, live pid) with a live group.
        sib_leader = group_reaper._owner_start_token(sib_pgid)
        _write_ledger(
            tmp_path,
            my_pid + 7_000_000,  # a different owner id
            group_reaper._owner_start_token(my_pid) or "x",
            [
                {
                    "pgid": sib_pgid,
                    "owner_pid": my_pid + 7_000_000,
                    "owner_start": "sibling",
                    "grp_leader_start": sib_leader,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        kill_own_groups(config_dir=tmp_path, owner_pid=my_pid)
        assert _reaped(mine, my_pgid)  # my group reaped
        assert _alive(sib_pgid)  # sibling untouched
        # My ledger gone; the sibling's remains.
        my_token = group_reaper._owner_start_token(my_pid)
        assert my_token is not None
        my_path = group_reaper._ledger_path(tmp_path, my_pid, my_token)
        assert not my_path.exists()
        assert len(list(_groups_dir(tmp_path).glob("*.jsonl"))) == 1
    finally:
        _reap_group(my_pgid)
        _reap_group(sib_pgid)
        mine.wait(timeout=2)
        sibling.wait(timeout=2)


def test_kill_own_groups_idempotent_when_ledger_absent(tmp_path):
    """A second soft-death call (ledger already unlinked) is a clean no-op."""
    kill_own_groups(config_dir=tmp_path, owner_pid=os.getpid())


# --------------------------------------------------------------------------- #
# platform gate
# --------------------------------------------------------------------------- #
def test_win32_is_a_total_noop(tmp_path, monkeypatch):
    """On Windows nothing is registered or reaped: the leak is POSIX-specific."""
    monkeypatch.setattr(group_reaper, "_REAPING_IS_SUPPORTED", False)
    register_group(11, "a", config_dir=tmp_path, owner_pid=os.getpid())
    assert not _groups_dir(tmp_path).exists()
    result = sweep_orphan_groups(tmp_path)
    assert result == ReaperSweepResult()
    kill_own_groups(config_dir=tmp_path, owner_pid=os.getpid())  # no raise


def test_win32_noop_says_so_once_rather_than_silently(tmp_path, monkeypatch, caplog):
    """The platform gate is the one part of this mechanism that cannot act, so
    it must SAY so — a missing safety net and a working one are otherwise
    indistinguishable in a session log. Once per process: this runs on every
    shell command, and a warning per command is noise a reader learns to skip."""
    monkeypatch.setattr(group_reaper, "_REAPING_IS_SUPPORTED", False)
    monkeypatch.setattr(group_reaper, "_unsupported_notice_logged", False)

    with caplog.at_level("WARNING", logger=group_reaper.logger.name):
        sweep_orphan_groups(tmp_path)
        sweep_orphan_groups(tmp_path)
        register_group(11, "a", config_dir=tmp_path, owner_pid=os.getpid())

    notices = [record for record in caplog.records if "POSIX-only" in record.getMessage()]
    assert len(notices) == 1, [record.getMessage() for record in caplog.records]
    message = notices[0].getMessage()
    assert "HARD death" in message  # names the consequence, not just the platform
    assert "Job Object" in message  # and the alternative a future fix would use


# --------------------------------------------------------------------------- #
# R2: the owner's own start token is derived once, not on every hot-path call.
# --------------------------------------------------------------------------- #
def _without_native_tokens(monkeypatch):
    """A host where ``ps`` is the only source of a start token."""
    monkeypatch.setattr(procstate, "native_local_lstart", lambda _pid: None)


def test_self_start_token_is_cached_across_calls(monkeypatch):
    """A repeated self lookup forks ``ps`` once; the value is memoized."""
    _without_native_tokens(monkeypatch)
    # Reset the module memo so this test sees a cold cache regardless of order.
    monkeypatch.setattr(group_reaper, "_SELF_START_TOKEN", None)
    calls: list[int] = []
    real = group_reaper._owner_start_token

    def counting(pid):
        calls.append(pid)
        return real(pid)

    monkeypatch.setattr(group_reaper, "_owner_start_token", counting)

    me = os.getpid()
    first = group_reaper._self_start_token(me)
    second = group_reaper._self_start_token(me)
    third = group_reaper._self_start_token(me)

    assert first == second == third
    # Exactly one underlying ``ps`` derivation for three self lookups.
    assert calls == [me]


def test_self_start_token_probes_foreign_pid_live(monkeypatch):
    """A pid that is not ours is always probed live, never served from the memo."""
    monkeypatch.setattr(group_reaper, "_SELF_START_TOKEN", "SELF-CACHED")
    seen: list[int] = []

    def probe(pid):
        seen.append(pid)
        return f"token-{pid}"

    monkeypatch.setattr(group_reaper, "_owner_start_token", probe)

    other = os.getpid() + 1
    assert group_reaper._self_start_token(other) == f"token-{other}"
    assert seen == [other]  # foreign pid hit the live probe, not the memo


def test_self_start_token_failure_is_not_cached(monkeypatch):
    """A transient ``ps`` failure must not poison the memo with a sticky None."""
    _without_native_tokens(monkeypatch)
    monkeypatch.setattr(group_reaper, "_SELF_START_TOKEN", None)
    outcomes = iter([None, "recovered-token"])
    monkeypatch.setattr(group_reaper, "_owner_start_token", lambda pid: next(outcomes))

    me = os.getpid()
    assert group_reaper._self_start_token(me) is None  # first probe failed
    assert group_reaper._self_start_token(me) == "recovered-token"  # retried, not stuck


# --------------------------------------------------------------------------- #
# R3: a concurrent register append is not lost by unregister's rewrite.
# --------------------------------------------------------------------------- #
def test_unregister_preserves_concurrent_register(tmp_path, monkeypatch):
    """A register that lands mid-rewrite survives: the exclusive lock serialises them.

    Simulates the race deterministically by appending a new group in the middle
    of unregister's read-modify-write (patched onto the read step). Without the
    lock ordering the appended line would be truncated away; with it, unregister
    is guaranteed to observe the append (it holds the file exclusive, so the
    append inside the patch is the test's own controlled interleave) and both
    survivors remain.
    """
    pid = os.getpid()
    register_group(11, "keep-a", config_dir=tmp_path, owner_pid=pid)
    register_group(22, "drop-me", config_dir=tmp_path, owner_pid=pid)

    token = group_reaper._self_start_token(pid)
    assert token is not None
    path = group_reaper._ledger_path(tmp_path, pid, token)

    real_read_text = type(path).read_text
    injected = {"done": False}

    def read_then_append(self, *args, **kwargs):
        # First read (the unregister's own): simulate a parallel register landing
        # right here by appending a fresh line before the filter/rewrite runs.
        text = real_read_text(self, *args, **kwargs)
        if self == path and not injected["done"]:
            injected["done"] = True
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"pgid": 33, "owner_pid": pid}) + "\n")
            # Re-read so the rewrite sees the appended line (models the lock
            # forcing the append to be visible before the truncating write).
            text = real_read_text(self, *args, **kwargs)
        return text

    monkeypatch.setattr(type(path), "read_text", read_then_append)
    unregister_group(22, config_dir=tmp_path, owner_pid=pid)

    lines = path.read_text().splitlines()
    pgids = {json.loads(x)["pgid"] for x in lines}
    assert pgids == {11, 33}  # the concurrently-registered 33 was not lost


def test_ledger_lock_degrades_when_unavailable(tmp_path, monkeypatch):
    """If the advisory lock cannot be taken, unregister still runs (best-effort)."""
    import builtins

    real_import = builtins.__import__

    def no_fcntl(name, *args, **kwargs):
        if name == "fcntl":
            raise ImportError("no fcntl here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_fcntl)

    pid = os.getpid()
    register_group(44, "a", config_dir=tmp_path, owner_pid=pid)
    register_group(55, "b", config_dir=tmp_path, owner_pid=pid)
    unregister_group(44, config_dir=tmp_path, owner_pid=pid)

    token = group_reaper._self_start_token(pid)
    assert token is not None
    path = group_reaper._ledger_path(tmp_path, pid, token)
    pgids = {json.loads(x)["pgid"] for x in path.read_text().splitlines()}
    assert pgids == {55}  # compaction still happened without the lock


# --------------------------------------------------------------------------- #
# The ledger lock must never park the caller (regression: /reload freeze)
# --------------------------------------------------------------------------- #
def _hold_ledger_lock(config_dir, owner_pid):
    """Hold this owner's ledger lock EXCLUSIVELY from another process.

    A separate process, not another thread, because it models the real failure:
    a live peer wedged while holding the lock, which is what was observed in the
    wild (several live ``lop`` processes parked in ``flock``+``close`` for hours)
    and what never releases. Note a SIGKILLed peer would NOT do — the kernel
    drops a flock when the holder dies, so the lock is granted immediately; what
    a hard death leaks is the ``.lock`` file, not the lock.

    A same-process holder would in fact contend (``_ledger_lock`` opens a fresh
    fd, hence a fresh open-file-description: measured errno 35 on darwin), so it
    is not that it would prove nothing — the separate process is chosen because
    it is the honest model of a cross-session contender and cannot be defeated
    by fd reuse inside the test.

    Returns (Popen, lock_path); the caller must kill the holder.
    """
    token = group_reaper._self_start_token(owner_pid)
    assert token is not None
    lock_path = group_reaper._lock_path(group_reaper._ledger_path(config_dir, owner_pid, token))
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, os, sys, time\n"
            "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX)\n"
            "print('held', flush=True)\n"
            "time.sleep(300)\n",
            str(lock_path),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "held"
    return holder, lock_path


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock only")
def test_ledger_lock_never_blocks_when_held_by_another_process(tmp_path):
    """Every ledger-touching entry point returns promptly against a held lock.

    This is the #401 bug shape in the reaper: the acquire used to be a bare
    blocking ``flock``, so a lock held by a wedged live peer parked the caller
    forever. The callers that actually park are ``register_group`` and
    ``unregister_group`` on the bash path — ``kill_own_groups`` never takes this
    lock and returns in 0.00s even pre-fix — and they run on asyncio worker
    threads that interpreter shutdown joins, so on ``/reload`` the process cannot
    exit after the TUI has restored the terminal. On macOS a parked thread also
    blocks the event loop's ``os.close(fd)``. The user gets a shell prompt, a
    live process that never exits, and a Ctrl+C that only echoes.

    ``kill_own_groups`` is asserted anyway: it must STAY prompt, since it is the
    teardown call the user is waiting on when the freeze becomes visible.

    NOTE the failure mode this test is built for: pre-fix it does not fail an
    assertion, it HANGS. The bound below is therefore a real timeout, not a
    performance assertion — each call runs on a daemon thread that the test
    abandons rather than joins, so a regression surfaces as a failed
    ``done.wait`` (and, under a wedged interpreter, as the suite's own timeout)
    instead of deadlocking the runner.
    """
    pid = os.getpid()
    register_group(101, "before", config_dir=tmp_path, owner_pid=pid)
    holder, _ = _hold_ledger_lock(tmp_path, pid)
    try:
        for label, call in (
            (
                "register_group",
                lambda: register_group(202, "x", config_dir=tmp_path, owner_pid=pid),
            ),
            ("unregister_group", lambda: unregister_group(101, config_dir=tmp_path, owner_pid=pid)),
            ("kill_own_groups", lambda: kill_own_groups(config_dir=tmp_path, owner_pid=pid)),
        ):
            done = threading.Event()

            def run(call=call, done=done):
                call()
                done.set()

            # Daemon so a regression cannot keep the interpreter alive at exit.
            threading.Thread(target=run, daemon=True).start()
            started = time.monotonic()
            assert done.wait(timeout=5.0), f"{label} parked on the contended ledger lock"
            elapsed = time.monotonic() - started
            # Generous vs the 0.3s bound (CI schedulers are noisy) but far below
            # the 5s hang threshold: this asserts BOUNDED, not fast.
            assert elapsed < 3.0, f"{label} took {elapsed:.1f}s against a held lock"
    finally:
        holder.kill()
        holder.wait(timeout=5)


# --------------------------------------------------------------------------- #
# survivors: a group that outlived its leader (``server & echo $!``)
# --------------------------------------------------------------------------- #
# These drive the REAL execute_bash against real subprocesses (no mocked ps or
# killpg) because the bug was in the seam: the shell leader exits, the server
# stays in the group, and the old unconditional unregister dropped the record.
import asyncio  # noqa: E402
import re  # noqa: E402

from local_operator.harness.types import ToolContext  # noqa: E402
from local_operator.tools import builtin  # noqa: E402


def _own_ledger_path(config_dir):
    """The ledger path with a start token pyright can see is not None."""
    start = group_reaper._owner_start_token(os.getpid())
    assert start is not None
    return group_reaper._ledger_path(config_dir, os.getpid(), start)


def _ledger_entries(config_dir):
    entries = []
    for ledger in _groups_dir(config_dir).glob("*.jsonl"):
        entries.extend(group_reaper._read_ledger(ledger))
    return entries


async def _run_bash_bg(command: str, session_id: str) -> str:
    result = await builtin.execute_bash(
        "t1", {"command": command, "timeout": 20}, None, None, ToolContext(session_id=session_id)
    )
    return json.dumps(result.model_dump(mode="json"))


def _bash_bg(command, session_id, config_dir, monkeypatch):
    """Run ``command`` through the real bash tool; return the pid it printed."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    text = asyncio.run(_run_bash_bg(command, session_id))
    match = re.search(r"pid=(\d+)", text)
    assert match, text
    return int(match.group(1))


def _pid_alive(pid):
    # A killed orphan can remain a zombie until init reaps it. Signal zero
    # proves only PID existence, not that the workload survived the reaper;
    # use the shared state probe without mistaking an unknown state for death.
    return procstate.pid_alive(pid) and not procstate.is_zombie(pid)


def _wait_dead(pid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(os.name != "posix", reason="unreaped zombies are a POSIX process state")
def test_wait_dead_accepts_a_confirmed_unreaped_child():
    # Keep the parent alive and deliberately do not poll/wait the child until
    # finally: an orphan's init may reap too quickly to discriminate the bug.
    # Signal zero must still succeed, proving that PID existence is not life.
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert _pid_alive(child.pid)
        assert not _wait_dead(child.pid, timeout=0.1)  # a running sibling stays live
        child.kill()
        deadline = time.monotonic() + 3
        while not procstate.is_zombie(child.pid):
            assert time.monotonic() < deadline, "owned child never reached zombie state"
            time.sleep(0.01)
        os.kill(child.pid, 0)
        assert _wait_dead(child.pid, timeout=0.2), "a confirmed corpse cannot keep executing"
    finally:
        # This is only our retained Popen child, never a PID/name discovered by
        # a scan. wait() also removes the intentional zombie on assertion failure.
        child.kill()
        child.wait(timeout=3)


@pytest.fixture
def _kill_pids():
    """Reap, by EXACT pid, anything a test started — never by pattern."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@contextmanager
def _survivor_diagnostics(config_dir):
    """Cache existing call results; emit only when this synthetic case fails.

    No extra ps, ledger read, registration or lifecycle call is made. Profiling
    observes this thread only and adds timing overhead; register's return alone
    cannot prove an append persisted. Unknown/unobserved facts stay unknown.
    An existing profiler is left untouched rather than chained or replaced.
    """
    functions = {
        group_reaper.register_group: "register",
        group_reaper.settle_group: "settle",
        group_reaper.unregister_group: "unregister",
        group_reaper._resolve_config_dir: "root",
        group_reaper._self_start_token: ".".join(("owner", "birth")),
        group_reaper._group_has_members: "group_present",
        group_reaper._group_survivors: "survivors",
        group_reaper._annotate_entry: "annotate",
        procstate.pid_liveness: "pid_liveness",
        procstate.is_zombie: "zombie",
        _ledger_entries: "ledger_read",
    }
    codes = {function.__code__: name for function, name in functions.items()}
    events = []
    previous = sys.getprofile()

    def observe(frame, event, result):
        if len(events) >= 64:
            return
        if frame.f_code is group_reaper.register_group.__code__ and event in {
            "c_return",
            "c_exception",
        }:
            operation = getattr(result, "__name__", "")
            if operation in {"write", "__exit__"} and getattr(
                result, "__self__", None
            ) is frame.f_locals.get("handle"):
                events.append({"stage": "register." + operation, "succeeded": event == "c_return"})
            return
        if event != "return" or frame.f_code not in codes:
            return
        name = codes[frame.f_code]
        # Rows deliberately mix a stage label with boolean/count/unknown facts.
        facts: dict[str, object] = {"stage": name}
        if name == "root":
            facts["matches_test_root"] = result == config_dir
        elif name == "owner.birth":
            facts["token_present"] = bool(result)
        elif name in {"group_present", "pid_liveness", "zombie"}:
            facts["result"] = result
        elif name in {"survivors", "ledger_read"}:
            facts["count"] = len(result) if isinstance(result, list) else None
        elif name == "register":
            facts["root_matches"] = frame.f_locals.get("resolved") == config_dir
            facts["entry_built"] = isinstance(frame.f_locals.get("entry"), dict)
            facts["token_present"] = bool(frame.f_locals.get("owner_start"))
            facts["session_matches"] = frame.f_locals.get("session_id") == "sess-a"
        elif name == "annotate":
            facts["matching_row"] = frame.f_locals.get("newest", -1) >= 0
        events.append(facts)

    if previous is None:
        sys.setprofile(observe)
    try:
        yield events
    except (AssertionError, ValueError):
        print(
            "survivor observation: "
            + json.dumps(
                {
                    "existing_profiler": previous is not None,
                    "event_limit_reached": len(events) == 64,
                    "events": events,
                }
            ),
            file=sys.stderr,
        )
        raise
    finally:
        if sys.getprofile() is observe:
            sys.setprofile(previous)


def test_survivor_diagnostics_are_silent_on_pass_and_preserve_failure(tmp_path, capsys):
    previous = sys.getprofile()
    with _survivor_diagnostics(tmp_path):
        assert _ledger_entries(tmp_path) == []
    assert capsys.readouterr().err == ""
    with pytest.raises(ValueError, match="original sentinel"):
        with _survivor_diagnostics(tmp_path):
            assert _ledger_entries(tmp_path) == []
            raise ValueError("original sentinel")
    output = capsys.readouterr()
    assert sys.getprofile() is previous
    assert str(tmp_path) not in output.err
    assert output.out == ""
    if previous is None:
        assert '"stage": "ledger_read", "count": 0' in output.err

    def other_profiler(frame, event, result):
        pass

    try:
        sys.setprofile(other_profiler)
        with pytest.raises(ValueError, match="external profiler sentinel"):
            with _survivor_diagnostics(tmp_path):
                assert sys.getprofile() is other_profiler
                raise ValueError("external profiler sentinel")
        assert sys.getprofile() is other_profiler
    finally:
        sys.setprofile(previous)
    assert '"existing_profiler": true' in capsys.readouterr().err


def test_survivor_stays_in_ledger_and_session_reap_kills_it(tmp_path, monkeypatch, _kill_pids):
    with _survivor_diagnostics(tmp_path):
        pid = _bash_bg("sleep 4242 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
        _kill_pids.append(pid)
        assert _pid_alive(pid)
        (entry,) = _ledger_entries(tmp_path)
        assert entry["session_id"] == "sess-a"
        assert pid in [s["pid"] for s in entry["survivors"]]
        assert "detached" not in entry

        assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 1
        assert _wait_dead(pid)
        assert _ledger_entries(tmp_path) == []  # idempotent: nothing left to do
        assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0


def test_session_reap_leaves_a_sibling_sessions_survivor(tmp_path, monkeypatch, _kill_pids):
    mine = _bash_bg("sleep 4243 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
    theirs = _bash_bg("sleep 4244 >/dev/null 2>&1 & echo pid=$!", "sess-b", tmp_path, monkeypatch)
    _kill_pids.extend([mine, theirs])
    group_reaper.reap_session_groups("sess-a", config_dir=tmp_path)
    assert _wait_dead(mine)
    assert _pid_alive(theirs)
    assert [e["session_id"] for e in _ledger_entries(tmp_path)] == ["sess-b"]


@pytest.mark.parametrize("word", ["nohup", "setsid", "disown"])
def test_detach_words_mark_a_command_detached_and_nothing_else_does(word):
    assert group_reaper._DETACH_RE.search(f"{word} sleep 1 &")
    assert not group_reaper._DETACH_RE.search("pnpm storybook & echo $!")
    assert not group_reaper._DETACH_RE.search("echo nohupped setsidx")


@pytest.mark.parametrize("prefix", ["nohup ", "disown; "])
def test_explicit_detach_is_spared(tmp_path, monkeypatch, _kill_pids, prefix):
    # `disown` goes after the job; the others prefix it. Any of the three words
    # marks the line detached. The trailing short sleep keeps the group LEADER
    # alive across the settle probe: with a leader that exits immediately, a
    # loaded host can see the group briefly empty and settle unregisters it (a
    # pre-existing race, observed once in three xdist runs), which would test
    # nothing rather than test the spare.
    cmd = (
        "sleep 4245 >/dev/null 2>&1 & echo pid=$!; disown; sleep 0.3"
        if prefix == "disown; "
        else f"{prefix}sleep 4245 >/dev/null 2>&1 & echo pid=$!; sleep 0.3"
    )
    pid = _bash_bg(cmd, "sess-a", tmp_path, monkeypatch)
    _kill_pids.append(pid)
    (entry,) = _ledger_entries(tmp_path)
    assert entry.get("detached") is True
    assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0
    assert _pid_alive(pid)
    # The process-exit and hard-death paths spare it too.
    kill_own_groups(config_dir=tmp_path)
    assert _pid_alive(pid)


def test_no_matching_member_kills_nothing(tmp_path, monkeypatch):
    """A recorded survivor that is gone (pgid maybe recycled onto a bystander)
    must drop the line and signal nothing."""
    bystander, bystander_pgid = _spawn_group()
    try:
        # Recorded survivor pid is a dead process; the pgid now belongs to the
        # live bystander group, exactly the recycled-pgid shape.
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        register_group(bystander_pgid, "x", config_dir=tmp_path, session_id="sess-a")
        group_reaper._annotate_entry(
            _own_ledger_path(tmp_path),
            bystander_pgid,
            {"survivors": [{"pid": dead.pid, "start": "Mon Jan  1 00:00:00 2001"}]},
        )
        assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0
        assert _alive(bystander_pgid)
        assert _ledger_entries(tmp_path) == []  # stale line dropped
    finally:
        _reap_group(bystander_pgid)
        bystander.wait(timeout=2)


def test_recorded_member_with_different_start_is_not_ours(tmp_path, monkeypatch):
    """Same pid + same pgid but a different start token = a recycled pid."""
    bystander, bystander_pgid = _spawn_group()
    try:
        register_group(bystander_pgid, "x", config_dir=tmp_path, session_id="sess-a")
        group_reaper._annotate_entry(
            _own_ledger_path(tmp_path),
            bystander_pgid,
            {"survivors": [{"pid": bystander.pid, "start": "Mon Jan  1 00:00:00 2001"}]},
        )
        assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0
        assert _alive(bystander_pgid)
    finally:
        _reap_group(bystander_pgid)
        bystander.wait(timeout=2)


def test_ps_failure_kills_nothing_and_keeps_the_line(tmp_path, monkeypatch, _kill_pids):
    pid = _bash_bg("sleep 4246 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
    _kill_pids.append(pid)

    def _boom(*_a, **_k):
        raise OSError("ps unavailable")

    # BOTH identity probes unreadable: the contract under test is "nothing can
    # establish the group is ours -> kill nothing, keep the line". Patching only
    # `ps` would now be answered by the fork-free listing, which is the point of
    # the fix, so the ambiguity has to be total to test the ambiguous branch.
    monkeypatch.setattr(group_reaper.subprocess, "run", _boom)
    monkeypatch.setattr(group_reaper, "_group_pids_fork_free", lambda _pgid: None)
    assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0
    monkeypatch.undo()
    assert _pid_alive(pid)
    assert len(_ledger_entries(tmp_path)) == 1  # ambiguous -> kept for a retry


def test_settle_with_no_survivors_unregisters_without_forking(tmp_path, monkeypatch):
    proc, pgid = _spawn_group("true")
    proc.wait(timeout=2)
    register_group(pgid, "true", config_dir=tmp_path, session_id="s")
    assert len(_ledger_entries(tmp_path)) == 1

    def _no_fork(*_a, **_k):
        raise AssertionError("hot path must not fork")

    monkeypatch.setattr(group_reaper.subprocess, "run", _no_fork)
    group_reaper.settle_group(pgid, config_dir=tmp_path)
    assert _ledger_entries(tmp_path) == []


def test_kill_own_groups_reaps_a_non_detached_survivor(tmp_path, monkeypatch, _kill_pids):
    pid = _bash_bg("sleep 4247 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
    _kill_pids.append(pid)
    kill_own_groups(config_dir=tmp_path)
    assert _wait_dead(pid)


def test_sweep_reaps_a_dead_owners_survivor(tmp_path, monkeypatch, _kill_pids):
    pid = _bash_bg("sleep 4248 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
    _kill_pids.append(pid)
    (ledger,) = _groups_dir(tmp_path).glob("*.jsonl")
    # Re-key the ledger to a dead owner, as a hard-killed lop would leave it.
    dead = subprocess.Popen(["/bin/sh", "-c", "true"])
    dead.wait()
    entries = group_reaper._read_ledger(ledger)
    ledger.unlink()
    for entry in entries:
        entry["runtime_pid"], entry["runtime_start"] = dead.pid, "gone"
    _write_ledger(tmp_path, dead.pid, "gone", entries)
    result = sweep_orphan_groups(tmp_path)
    assert result.reaped_groups == 1
    assert _wait_dead(pid)


def test_recycled_pgid_line_of_another_session_never_inherits_survivors(tmp_path):
    """Review M1: two lines, same pgid, different sessions. Session B's settle
    must annotate only B's (newest) line, so A's dispose cannot pass the
    ownership check against B's live group and kill it."""
    live, pgid = _spawn_group()
    try:
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        # Session A's stale line: its group is long gone, survivor pid is dead.
        register_group(pgid, "old", config_dir=tmp_path, session_id="sess-a")
        ledger = _own_ledger_path(tmp_path)
        group_reaper._annotate_entry(
            ledger, pgid, {"survivors": [{"pid": dead.pid, "start": "Mon Jan  1 00:00:00 2001"}]}
        )
        # The pgid is then handed to session B's live group, which settles.
        register_group(pgid, "new", config_dir=tmp_path, session_id="sess-b")
        group_reaper.settle_group(pgid, config_dir=tmp_path)

        by_session = {e["session_id"]: e for e in _ledger_entries(tmp_path)}
        # MEMBERSHIP, not an exact list: a group may legitimately hold more than
        # one member (a shell that forked rather than exec'd, a worker), and the
        # property under test is which session's line carries which survivor.
        assert live.pid in {s["pid"] for s in by_session["sess-b"]["survivors"]}
        # The regression: A's stale line must NOT have been stamped with B's
        # survivor (that is what let A's dispose kill B's group).
        assert live.pid not in {s["pid"] for s in by_session["sess-a"]["survivors"]}
        assert [s["pid"] for s in by_session["sess-a"]["survivors"]] == [dead.pid]

        assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 0
        assert _alive(pgid)  # B's group untouched
        remaining = _ledger_entries(tmp_path)
        assert [e["session_id"] for e in remaining] == ["sess-b"]  # A's stale line dropped only
    finally:
        _reap_group(pgid)
        live.wait(timeout=2)


def test_settle_records_survivors_even_when_the_token_read_fails(tmp_path, monkeypatch, _kill_pids):
    """CI regression: a slow/unreadable ``ps`` must not lose the survivor record.

    Membership comes from the fork-free listing; only the start token costs a
    ``ps``. The old full-table snapshot timed out under four-worker load (measured
    ``TimeoutExpired`` on 3/9 settles) and left the line with no members at all,
    which then read as "leader gone, group dead" and was dropped without a kill.
    A token-less survivor is still a proof of ownership, so the reap ends it.
    """
    monkeypatch.setattr(group_reaper, "_start_tokens", lambda _pids: {})
    pid = _bash_bg("sleep 4321 >/dev/null 2>&1 & echo pid=$!", "sess-a", tmp_path, monkeypatch)
    _kill_pids.append(pid)
    (entry,) = _ledger_entries(tmp_path)
    recorded = {s["pid"]: s["start"] for s in entry["survivors"]}
    assert pid in recorded and recorded[pid] == ""  # recorded, token unavailable
    assert group_reaper.reap_session_groups("sess-a", config_dir=tmp_path) == 1
    assert _wait_dead(pid)


# --------------------------------------------------------------------------- #
# B1 (review round 4): a dead creator pid proves NOTHING about a pgid
# --------------------------------------------------------------------------- #
def _orphaned_group(cmd="sleep 600"):
    """A group whose LEADER exits while a member stays in the same pgid.

    The shape the settle snapshot records: ``sh -c "<cmd> & exit"`` leaves the
    backgrounded child alone in the leader's group, so ``pgid`` names a live
    group whose creator pid is gone.
    """
    proc = subprocess.Popen(
        ["/bin/sh", "-c", f"{cmd} & exit 0"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    proc.wait(timeout=5)
    return proc.pid  # the creator pid, now dead, which IS the pgid


def test_dead_creator_pid_with_live_members_is_ambiguous_not_ours(tmp_path):
    """B1: a freed pgid can be taken by another session's group, and with the
    creator pid dead there is no token left to compare. Head used to answer True
    here and kill a group this session never started. It must be ``None``."""
    pgid = _orphaned_group()
    try:
        entry = {"pgid": pgid, "grp_leader_start": "SOME-OTHER-GROUPS-TOKEN", "cmd": "x"}
        assert group_reaper._leader_verdict(entry) is None
        assert group_reaper._reap_if_still_ours(entry) is False
        assert _alive(pgid)  # the third-party group survives
    finally:
        _reap_group(pgid)


def test_sweep_leaves_a_dead_creators_group_with_no_survivor_proof(tmp_path):
    """The same shape through the hard-death sweep: no kill, and no drop either."""
    pgid = _orphaned_group()
    try:
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "gone",
            [
                {
                    "pgid": pgid,
                    "runtime_pid": dead.pid,
                    "runtime_start": "gone",
                    "grp_leader_start": "SOME-OTHER-GROUPS-TOKEN",
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        assert sweep_orphan_groups(tmp_path).reaped_groups == 0
        assert _alive(pgid)
    finally:
        _reap_group(pgid)


def test_a_group_whose_creator_died_is_still_reaped_via_its_survivors(tmp_path):
    """The legitimate half: our own orphaned group carries the survivor proof the
    settle snapshot recorded, and that — not the dead creator pid — is what lets
    the reap end it."""
    pgid = _orphaned_group()
    try:
        survivors = group_reaper._group_survivors(pgid)
        assert survivors, "the fork-free listing must see the surviving member"
        dead = subprocess.Popen(["/bin/sh", "-c", "true"])
        dead.wait()
        _write_ledger(
            tmp_path,
            dead.pid,
            "gone",
            [
                {
                    "pgid": pgid,
                    "runtime_pid": dead.pid,
                    "runtime_start": "gone",
                    "grp_leader_start": "whatever-the-leader-recorded",
                    "survivors": survivors,
                    "cmd": "sleep 600",
                    "ts": 1.0,
                }
            ],
        )
        assert sweep_orphan_groups(tmp_path).reaped_groups == 1
        assert not _alive(pgid)
    finally:
        _reap_group(pgid)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS kernel reading")
def test_registering_a_group_starts_no_program_and_records_ps_text(tmp_path, monkeypatch):
    """One ``ps`` per bash command was ~260 ms of each (2026-12-22). The recorded tokens
    must still equal the ones the sweep reads from ``ps``."""
    child = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
    try:
        expected = [group_reaper._owner_start_token(pid) for pid in (os.getpid(), child.pid)]
        monkeypatch.setattr(group_reaper, "_SELF_START_TOKEN", None)
        with monkeypatch.context() as patched:
            patched.setattr(group_reaper, "_owner_start_token", lambda pid: pytest.fail("ran ps"))
            group_reaper.register_group(child.pid, "sleep 30", config_dir=tmp_path)
        ledger = group_reaper._ledger_path(tmp_path, os.getpid(), str(expected[0]))
        (entry,) = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert [entry["runtime_start"], entry["grp_leader_start"]] == expected
    finally:
        child.kill()
        child.wait()
