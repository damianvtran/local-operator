"""``scripts/affected_isolated.py``: ``make test-affected ISOLATED=<abs>``.

The selector runs in isolated HOST STATE under the node's one heavy slot, and
every refusal happens before the selector process exists. Everything here is
synthetic: fake ``/proc`` trees and fdinfo text, a fake ``lop``, flocks on temp
files this test creates. No real lease dir, slot, scope, user bus or selector.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator import heavy_scope
from scripts import affected_isolated as ai
from scripts import affected_tests
from scripts.pytest_plugins import affected_progress

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "affected_isolated.py"


@pytest.fixture(autouse=True)
def _no_real_heavy_state(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test may reach the real lop, lease marker, scope switch or /proc seam."""
    monkeypatch.setenv("LOP_AFFECTED_LOP", str(tmp_path_factory.getbasetemp() / "no-lop-here"))
    for name in ("LOCAL_OPERATOR_HEAVY_LEASE", "LOCAL_OPERATOR_HEAVY_SCOPE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LOP_AFFECTED_PROC_ROOT", raising=False)


# --- pinned contracts --------------------------------------------------------------


def test_constants_mirror_their_sources() -> None:
    assert ai.PROOF_ENV == affected_progress.PROOF_ENV
    assert ai.NONCE_ENV == affected_progress.NONCE_ENV
    assert ai.PROOF_PATH_VARS == affected_progress.PROOF_PATH_VARS
    assert ai.LEASE_ENV == affected_tests.HEAVY_LEASE_ENV
    assert ai.RESOLVED_MEMORY_MB_ENV == affected_tests.RESOLVED_MEMORY_MB_ENV
    assert ai.RUNTIME_MAX_MAX_S == heavy_scope.RUNTIME_MAX_MAX_S
    assert (affected_tests.SHORT_TMP_PARENT, affected_tests.SHORT_TMP_PREFIX) == ("/tmp", "lt-")


def _scope_ids(name: str) -> tuple[str, ...] | None:
    found = ai._SCOPE_NAME.fullmatch(name)
    return None if found is None else found.groups()[:2]


def test_scope_pattern_matches_exactly_the_names_heavy_scope_builds() -> None:
    assert _scope_ids(heavy_scope.unit_name(0, 4242, 1.5)) == ("0", "4242")
    assert _scope_ids(heavy_scope.bash_unit_name(3, 77)) == ("3", "77")
    assert _scope_ids(heavy_scope.unit_name(None, 4242, 1.5)) is None  # queue off


def test_the_shim_imports_only_the_stdlib_and_says_it_is_not_a_sandbox() -> None:
    """`-I` implies `-P`: the payload must not need anything from the checkout."""
    names = set()
    for node in ast.parse(SCRIPT.read_text()).body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names - {"__future__"} <= set(sys.stdlib_module_names), names
    line = ai.ISOLATION_LINE.format(iso="/x")
    assert "HOST STATE" in line and "NOT a filesystem sandbox" in line


def test_iso_env_is_an_allowlist_built_from_nothing() -> None:
    poison = {
        "GH_TOKEN": "t",
        "OPENAI_API_KEY": "k",
        "SSH_AUTH_SOCK": "/s",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/b",
        "XDG_RUNTIME_DIR": "/run/user/1",
        "LOP_AFFECTED_WORKERS": "8",
        "LOP_AFFECTED_PROC_ROOT": "/fake",
        "LOCAL_OPERATOR_FOO": "x",
        "LOCAL_OPERATOR_HEAVY_LEASE": "0:5",
        "PYTHONPATH": "/other",
        "CMUX_SOCKET": "/c",
        "HOME": "/home/real",
    }
    host = {"PATH": "/usr/bin", "TERM": "xterm", ai.RESOLVED_MEMORY_MB_ENV: "2048", **poison}
    env = ai.iso_env("/iso", host, "/iso/childpaths-n.jsonl", "n")
    assert (env["HOME"], env["TMPDIR"]) == ("/iso/home", "/iso/tmp")
    assert env["LOCAL_OPERATOR_CONFIG_DIR"] == "/iso/home/.local-operator"
    assert env[ai.RESOLVED_MEMORY_MB_ENV] == "2048"
    assert not any(env.get(name) == value for name, value in poison.items())
    assert set(env) - set(ai.iso_paths("/iso")) == {
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_TERMINAL_PROMPT",
        "GIT_ASKPASS",
        "LOCAL_OPERATOR_NO_NOTIFICATIONS",
        ai.PROOF_ENV,
        ai.NONCE_ENV,
        "PATH",
        "TERM",
        ai.RESOLVED_MEMORY_MB_ENV,
    }
    bad = ai.iso_env("/iso", {ai.RESOLVED_MEMORY_MB_ENV: "1;x"}, "p", "n")
    assert ai.RESOLVED_MEMORY_MB_ENV not in bad


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/usr/bin:/bin", "/venv/bin:/usr/bin:/bin"),
        ("/venv/bin-old:/bin", "/venv/bin:/venv/bin-old:/bin"),
        ("/venv/bin:/usr/bin", "/venv/bin:/usr/bin"),
        ("/venv/bin", "/venv/bin"),
        ("", "/venv/bin"),
        (None, "/venv/bin"),
    ],
)
def test_iso_env_prefers_selected_python_on_path(path: str | None, expected: str) -> None:
    host = {} if path is None else {"PATH": path}
    env = ai.iso_env("/iso", host, "p", "n", python="/venv/bin/python")
    assert env["PATH"] == expected


# --- preflight B: attestation of the HELD lease ---------------------------------------

HOLDER = 4_000_001
MIDDLE = 4_000_002


def _fake_proc(root: Path, *, own: int, chain: list[int], cgroup: str) -> Path:
    proc = root / "proc"
    (proc / "self").mkdir(parents=True)
    parent = chain[0] if chain else 0
    (proc / "self" / "stat").write_text(f"{own} (python3 (x)) S {parent} 1 1 0 -1\n")
    for index, pid in enumerate(chain):
        nxt = chain[index + 1] if index + 1 < len(chain) else 1
        (proc / str(pid)).mkdir()
        (proc / str(pid) / "stat").write_text(f"{pid} (lop) S {nxt} 1 1 0 -1\n")
    (proc / "self" / "cgroup").write_text(f"0::{cgroup}\n")
    return proc


def _scope_cgroup(slot: Any, pid: int) -> str:
    app = "/user.slice/user-1000.slice/user@1000.service/app.slice"
    return f"{app}/lop-heavy-{slot}-{pid}-1765000000000.scope"


def _lock_line(fd: int, pid: int, kind: str = "FLOCK", mode: str = "WRITE", **over: int) -> str:
    st = os.fstat(fd)
    major = over.get("major", os.major(st.st_dev))
    ino = over.get("ino", st.st_ino)
    arrow = "-> " if over.get("waiter") else ""
    return (
        f"lock:\t1: {arrow}{kind}  ADVISORY  {mode} {pid} "
        f"{major:02x}:{os.minor(st.st_dev):02x}:{ino} 0 EOF\n"
    )


class Lease:
    """A synthetic lease dir, fd, fake /proc and fdinfo, all under tmp_path."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.dir = tmp_path / "host" / "run" / "heavy-jobs"
        self.dir.mkdir(parents=True)
        self.lock = self.dir / "slot-0.lock"
        self.lock.touch()
        self.fd = os.open(self.lock, os.O_RDONLY)
        self.record(slot=0, pid=HOLDER)
        self.proc = _fake_proc(
            tmp_path, own=os.getpid(), chain=[MIDDLE, HOLDER], cgroup=_scope_cgroup(0, HOLDER)
        )
        self.fdinfo = tmp_path / "fdinfo"
        self.fdinfo.mkdir()
        self.info(_lock_line(self.fd, HOLDER))

    def record(self, **fields: Any) -> None:
        (self.dir / "slot-0.json").write_text(json.dumps(fields))

    def info(self, *locks: str) -> None:
        (self.fdinfo / str(self.fd)).write_text("pos:\t0\nflags:\t02100000\n" + "".join(locks))

    def attest(self, marker: str | None = None) -> ai.Attestation:
        marker = f"0:{self.fd}" if marker is None else marker
        return ai.attest_lease(self.dir, marker, proc=self.proc, fdinfo=self.fdinfo)

    def refused(self, needle: str, marker: str | None = None) -> None:
        with pytest.raises(ai.Refused) as caught:
            self.attest(marker)
        assert needle in str(caught.value)


@pytest.fixture
def lease(tmp_path: Path):
    made = Lease(tmp_path)
    yield made
    os.close(made.fd)


def test_attest_accepts_the_held_canonical_lease_of_an_ancestor(lease: Lease) -> None:
    got = lease.attest()
    assert (got.slot, got.fd, got.holder_pid) == (0, lease.fd, HOLDER)
    assert got.scope.startswith(f"lop-heavy-0-{HOLDER}-")


@pytest.mark.parametrize("marker", ["", "x", "0", "0:", ":5", "-1:3", "0:3:4"])
def test_attest_refuses_a_missing_or_malformed_marker(lease: Lease, marker: str) -> None:
    lease.refused("<slot>:<fd>", marker)


def test_attest_refuses_a_closed_fd_another_file_or_a_bad_lock_file(lease: Lease) -> None:
    lease.refused("cannot be read", "0:987654")
    other = lease.tmp / "other.lock"
    other.touch()
    fd = os.open(other, os.O_RDONLY)
    try:
        lease.refused("device/inode differ", f"0:{fd}")
    finally:
        os.close(fd)
    real = lease.tmp / "elsewhere.lock"
    lease.lock.rename(real)
    lease.lock.symlink_to(real)
    lease.refused("not a regular file")
    lease.lock.unlink()
    lease.refused("cannot be read")


@pytest.mark.parametrize(
    "lines, needle",
    [
        ([], "holds 0 locks"),
        (["waiter"], "holds 0 locks"),
        (["garbage"], "holds 0 locks"),
        (["held", "held"], "holds 2 locks"),
        (["read"], "not FLOCK ADVISORY WRITE"),
        (["posix"], "not FLOCK ADVISORY WRITE"),
        (["other_inode"], "lock is on"),
        (["other_device"], "btrfs subvolume"),
    ],
)
def test_attest_refuses_fdinfo_without_one_held_write_flock_on_the_file(
    lease: Lease, lines: list[str], needle: str
) -> None:
    fd, st = lease.fd, os.fstat(lease.fd)
    text = {
        "held": _lock_line(fd, HOLDER),
        "waiter": _lock_line(fd, HOLDER, waiter=1),
        "read": _lock_line(fd, HOLDER, mode="READ"),
        "posix": _lock_line(fd, HOLDER, kind="POSIX"),
        "garbage": "lock:\t1: FLOCK ADVISORY WRITE notapid zz:yy:ino 0 EOF\n",
        "other_inode": _lock_line(fd, HOLDER, ino=st.st_ino + 1),
        "other_device": _lock_line(fd, HOLDER, major=os.major(st.st_dev) + 1),
    }
    lease.info(*(text[name] for name in lines))
    lease.refused(needle)


def test_attest_refuses_unreadable_fdinfo(lease: Lease) -> None:
    (lease.fdinfo / str(lease.fd)).unlink()
    lease.refused("cannot be read")


@pytest.mark.parametrize(
    "body, needle",
    [
        (None, "missing or unparsable"),
        ("{not json", "missing or unparsable"),
        ('{"slot": 0}', "missing or unparsable"),
        ('{"slot": 1, "pid": 4000001}', "names slot 1"),
        ('{"slot": 0, "pid": 1}', "names slot 0 pid 1"),
    ],
)
def test_attest_refuses_a_missing_stale_or_unparsable_holder_record(
    lease: Lease, body: str | None, needle: str
) -> None:
    path = lease.dir / "slot-0.json"
    path.unlink() if body is None else path.write_text(body)
    lease.refused(needle)


@pytest.mark.parametrize(
    "holder, locker, needle",
    [
        ("self", "self", "is this process"),
        (4_000_999, 4_000_999, "not an ancestor"),
        # The record names an ancestor, but the kernel says another pid locked it.
        (HOLDER, MIDDLE, "taken by pid"),
    ],
)
def test_attest_refuses_a_holder_that_is_not_the_locking_ancestor(
    lease: Lease, holder: Any, locker: Any, needle: str
) -> None:
    holder = os.getpid() if holder == "self" else holder
    locker = os.getpid() if locker == "self" else locker
    lease.record(slot=0, pid=holder)
    lease.info(_lock_line(lease.fd, locker))
    lease.refused(needle)


@pytest.mark.parametrize(
    "cgroup, needle",
    [
        ("/user.slice/session-1.scope", "does not end in"),
        ("", "does not end in"),
        (_scope_cgroup("n", HOLDER), "does not end in"),
        (_scope_cgroup(1, HOLDER), "is not slot 0"),
        (_scope_cgroup(0, MIDDLE), "is not slot 0"),
        (_scope_cgroup(0, HOLDER) + "/sub", "does not end in"),
    ],
)
def test_attest_refuses_a_cgroup_that_is_not_this_slots_admitted_scope(
    lease: Lease, cgroup: str, needle: str
) -> None:
    (lease.proc / "self" / "cgroup").write_text(f"0::{cgroup}\n" if cgroup else "")
    lease.refused(needle)


def test_attest_refuses_a_relative_lease_dir(lease: Lease) -> None:
    with pytest.raises(ai.Refused, match="not absolute"):
        ai.attest_lease(Path("run/heavy-jobs"), f"0:{lease.fd}", proc=lease.proc)


def test_attest_with_a_real_flock_held_description_and_a_separately_opened_fd(
    tmp_path: Path,
) -> None:
    """The kernel fact itself: the holder's description shows the flock in
    /proc/self/fdinfo; a separately opened fd to the same file shows none."""
    if not Path("/proc/self/fdinfo").is_dir():
        pytest.skip("no /proc fdinfo")
    lease_dir = tmp_path / "lease"
    lease_dir.mkdir()
    lock = lease_dir / "slot-0.lock"
    lock.touch()
    fd = os.open(lock, os.O_RDONLY)
    # A holder process flocks OUR description (it inherits the fd), so the
    # lock's owner pid is the holder's and the description is shared, as under
    # heavy run.
    code = (
        f"import fcntl, os, sys\nfcntl.flock({fd}, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "print(os.getpid(), flush=True)\nsys.stdin.read()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", code],
        pass_fds=(fd,),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    separate = os.open(lock, os.O_RDONLY)
    try:
        assert holder.stdout is not None and holder.stdin is not None
        holder_pid = int(holder.stdout.readline())
        (lease_dir / "slot-0.json").write_text(json.dumps({"slot": 0, "pid": holder_pid}))
        proc = _fake_proc(
            tmp_path, own=os.getpid(), chain=[holder_pid], cgroup=_scope_cgroup(0, holder_pid)
        )
        real = Path("/proc/self/fdinfo")
        assert (
            ai.attest_lease(lease_dir, f"0:{fd}", proc=proc, fdinfo=real).holder_pid == holder_pid
        )
        with pytest.raises(ai.Refused, match="holds 0 locks"):
            ai.attest_lease(lease_dir, f"0:{separate}", proc=proc, fdinfo=real)
    finally:
        os.close(separate)
        if holder.stdin is not None:
            holder.stdin.close()
        holder.wait(timeout=30)
        os.close(fd)


def test_ancestors_reads_comm_with_spaces_and_parens(tmp_path: Path) -> None:
    proc = _fake_proc(tmp_path, own=10, chain=[20, 30], cgroup="/")
    assert ai.ancestors(proc) == (10, [20, 30, 1])


# --- E5: every controller and every started worker of THIS launch -----------------

NONCE = "cd" * 16
ISO = "/scratch/iso"
INTERP = "/repo/.venv/bin/python"
PRIVATE_TMP = "/tmp/lt-abcd1234"
EXPECT = ai.Expected(paths=ai.iso_paths(ISO), interpreter=INTERP)


def _paths(tmp: str = PRIVATE_TMP, **over: Any) -> dict[str, Any]:
    paths: dict[str, Any] = dict(ai.iso_paths(ISO))
    paths.update({"TMPDIR": tmp, "TMP": tmp, "TEMP": tmp}, **over)
    return paths


def _row(kind: str, pid: int, **fields: Any) -> dict[str, Any]:
    row = {"kind": kind, "nonce": NONCE, "pid": pid, "ppid": 1, "paths": _paths()}
    row.update(executable=INTERP, **fields)
    return row


def _launch(gateways: list[str], workers: list[str] | None = None) -> list[dict[str, Any]]:
    rows = [_row("open", 100, record="/rec.jsonl")]
    for gw in gateways if workers is None else workers:
        rows.append(_row("worker", 200 + len(rows), workerid=gw, controller_pid=100, ppid=100))
    return [*rows, _row("close", 100, gateways=gateways)]


def _problems(rows: list[Any]) -> list[str]:
    return ai.verify_proof_rows(rows, NONCE, EXPECT).problems


@pytest.mark.parametrize(
    "gateways, workers",
    [([], 0), (["gw0", "gw1"], 2), (["gw0", "gw1", "gw2"], 3)],  # the last: a replacement
)
def test_e5_a_complete_launch_passes(gateways: list[str], workers: int) -> None:
    report = ai.verify_proof_rows(_launch(gateways), NONCE, EXPECT)
    assert report.problems == [] and (report.controllers, report.workers) == (1, workers)


def _stale(rows: list[dict[str, Any]]) -> list[Any]:
    extra = _row("worker", 999, workerid="gw0", controller_pid=100, ppid=100, nonce="ef" * 16)
    return [rows[0], extra, *rows[1:]]


def _other_parent(rows: list[dict[str, Any]], field: str, value: int) -> list[Any]:
    rows[1][field] = value
    return list(rows)


@pytest.mark.parametrize(
    "rows, needle",
    [
        (_launch(["gw0", "gw1"], ["gw0"]), "worker gw1 has 0 proof rows"),  # 1 row != -n 2
        (_launch(["gw0", "gw1", "gw2"], ["gw0", "gw1"]), "gw2 has 0 proof rows"),  # replacement
        (_launch(["gw0"], ["gw0", "gw7"]), "(orphan)"),
        (_stale(_launch(["gw0"])), "stale nonce"),
        (_launch(["gw0"])[:-1], "never closed"),
        (_launch(["gw0"])[1:], "no open row"),
        (_other_parent(_launch(["gw0"]), "controller_pid", 101), "gw0 has 0 proof rows"),
        (_other_parent(_launch(["gw0"]), "ppid", 55), "not that controller's child"),
        ([*_launch([]), None], "not a JSON object"),
        ([_launch([])[0], *_launch([])], "two open rows"),
        ([_launch(["gw0"])[0], *_launch(["gw0"])[1:2], *_launch(["gw0"])[1:]], "2 proof rows"),
    ],
)
def test_e5_refuses_an_incomplete_stale_or_foreign_proof(rows: list[Any], needle: str) -> None:
    assert any(needle in p for p in _problems(rows)), _problems(rows)


@pytest.mark.parametrize(
    "index, paths, needle",
    [
        (0, _paths(HOME="/home/real"), "HOME is not the iso path"),
        (1, _paths(LOCAL_OPERATOR_CONFIG_DIR="/home/real/.lo"), "LOCAL_OPERATOR_CONFIG_DIR"),
        (1, _paths(XDG_CONFIG_HOME=None), "XDG_CONFIG_HOME"),
        (0, _paths(tmp="/tmp"), "TMPDIR/TMP/TEMP"),
        (0, _paths(tmp="/tmp/lt-abcd1234/../x"), "TMPDIR/TMP/TEMP"),
        # One path for all three, not a mix of iso and selector temp dirs.
        (0, _paths(TMP=f"{ISO}/tmp"), "TMPDIR/TMP/TEMP"),
    ],
)
def test_e5_refuses_any_row_outside_the_iso_paths(
    index: int, paths: dict[str, Any], needle: str
) -> None:
    rows = _launch(["gw0"])
    rows[index]["paths"] = paths
    if index == 0:
        rows[1]["paths"] = paths  # keep the worker equal, so only the rule speaks
    assert any(needle in p for p in _problems(rows)), _problems(rows)


def test_e5_tmp_is_one_path_per_controller_and_its_workers() -> None:
    rows = _launch(["gw0"])
    for row in rows:
        row["paths"] = _paths(tmp=f"{ISO}/tmp")
    assert _problems(rows) == []
    rows[1]["paths"] = _paths(tmp="/tmp/lt-zzzz9999")
    assert any("another TMPDIR" in p for p in _problems(rows))
    rows = _launch([])
    rows[0]["executable"] = "/usr/bin/python3"
    assert any("interpreter" in p for p in _problems(rows))


def _write(path: Path, rows: list[Any]) -> None:
    path.write_text("".join((json.dumps(r) if r is not None else "{torn") + "\n" for r in rows))


def _attempt(record: Path, finishes: int, started: float | None = None) -> None:
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started or time.time()))
    _write(record, [{"kind": "attempt", "started": when}, *[{"kind": "finish"}] * finishes])


def _e5(tmp_path: Path, rows: list[Any], record: str = "r.jsonl", finishes: int = 1) -> list[str]:
    iso, records = tmp_path / "iso", tmp_path / "records"
    iso.mkdir(parents=True, exist_ok=True)
    records.mkdir(exist_ok=True)
    if rows and isinstance(rows[0], dict):
        rows[0]["record"] = str(records / record)
    _write(iso / f"childpaths-{NONCE}.jsonl", rows)
    if record:
        _attempt(records / record, finishes)
    return ai.e5_problems(iso, NONCE, EXPECT, records, float(int(time.time())))[0]


def test_e5_files_pass_with_one_new_run_and_its_finish(tmp_path: Path) -> None:
    assert _e5(tmp_path, _launch(["gw0"])) == []


def test_e5_files_refuse_counts_the_selectors_record_does_not_show(tmp_path: Path) -> None:
    # A controller with no new attempt header, a header with no controller (a
    # concurrent run on this worktree names itself), and a finish mismatch.
    assert any("0 new run(s)" in p for p in _e5(tmp_path / "a", _launch([]), record=""))
    concurrent = _e5(tmp_path / "b", [])
    assert any("another test-affected run on this worktree" in p for p in concurrent)
    assert any(
        "0 finished session(s), 1 controller" in p
        for p in _e5(tmp_path / "c", _launch([]), finishes=0)
    )


def test_e5_files_refuse_an_old_attempt_a_missing_proof_or_a_stray_one(tmp_path: Path) -> None:
    since = float(int(time.time()))
    iso, records = tmp_path / "iso", tmp_path / "records"
    iso.mkdir()
    records.mkdir()
    assert "missing" in ai.e5_problems(iso, NONCE, EXPECT, None, since)[0][0]
    rows = _launch([])
    rows[0]["record"] = str(records / "r.jsonl")
    _write(iso / f"childpaths-{NONCE}.jsonl", rows)
    _attempt(records / "r.jsonl", 1, started=since - 3600)
    assert any("not a new one" in p for p in ai.e5_problems(iso, NONCE, EXPECT, records, since)[0])
    (iso / f"childpaths-{'ef' * 16}.jsonl").write_text("{}\n")
    assert any("not ours" in p for p in ai.e5_problems(iso, NONCE, EXPECT, None, since)[0])


# --- E1-E4 (reads only) -------------------------------------------------------------


def test_e1_counts_heavy_runs_own_rows(tmp_path: Path) -> None:
    audit = tmp_path / "heavy-lease.jsonl"
    rows = [
        {"event": "take", "pid": 7, "ts": 1001},
        {"event": "release", "pid": 7, "ts": 1002, "result": "ok"},
        {"event": "take", "pid": 8, "ts": 1001},
        {"event": "take", "pid": 7, "ts": 999},
    ]
    _write(audit, rows)
    problems, release = ai.e1_problems(audit, 7, 1000.0, payload_ran=True)
    assert problems == [] and release is not None and release["result"] == "ok"
    assert ai.e1_problems(audit, 8, 1000.0, payload_ran=False)[0]  # a take, no release
    assert ai.e1_problems(audit, 9, 1000.0, payload_ran=True)[0]
    # Refused before a take (require-scope 69, queue timeout 75): no rows is clean.
    assert ai.e1_problems(audit, 9, 1000.0, payload_ran=False) == ([], None)


def test_e2_reports_pids_still_on_the_iso_home_without_values(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    for pid, env in {
        "11": b"A=1\0HOME=/iso/home\0SECRET=x\0",
        "12": b"HOME=/iso/home2\0",
        "13": b"HOME=/iso/home\0",
    }.items():
        (proc / pid).mkdir(parents=True)
        (proc / pid / "environ").write_bytes(env)
    assert ai.e2_problems("/iso/home", proc) == [
        "E2: pid 11 still runs with the iso HOME",
        "E2: pid 13 still runs with the iso HOME",
    ]


def test_e3_reads_the_release_units_state_and_e4_the_slot_records(tmp_path: Path) -> None:
    unit = heavy_scope.unit_name(0, 42, 1.0)

    def runner(state: str) -> Callable[..., Any]:
        def run(argv: list[str], **_: Any) -> Any:
            assert argv[:3] == ["systemctl", "--user", "show"] and argv[-1] == unit
            return subprocess.CompletedProcess(argv, 0, stdout=state + "\n", stderr="")

        return run

    assert ai.e3_problems(unit, runner("inactive")) == []
    assert ai.e3_problems(unit, runner("active"))
    assert ai.e3_problems("evil;unit", runner("inactive"))
    (tmp_path / "slot-0.json").write_text(json.dumps({"slot": 0, "pid": 7}))
    (tmp_path / "slot-1.json").write_text("{bad")
    assert ai.e4_problems(tmp_path, 7) == ["E4: slot-0.json still names heavy run pid 7"]
    assert ai.e4_problems(tmp_path, 8) == []


# --- preflight A and the launch wiring (in-process, nothing real launched) ----------


class Rig:
    """launch_main's host: fake /proc (launcher and the selector's own_cgroup), a
    fake `lop`, a test HOME, and a recording `run_in_group`."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp, self.home = tmp_path, tmp_path / "hosthome"
        self.home.mkdir()
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
        monkeypatch.setenv("TEST_PYTHON", sys.executable)
        self.proc = tmp_path / "proc"
        (self.proc / "self").mkdir(parents=True)
        self.set_cgroup("/user.slice/session-1.scope")
        monkeypatch.setattr(ai, "PROC", self.proc)
        monkeypatch.setattr(affected_tests, "PROC_ROOT", self.proc)
        self.lop = tmp_path / "bin" / "lop"
        self.lop.parent.mkdir()
        self.set_lop_help("usage: lop services heavy run [--require-scope] [--runtime-max S]")
        monkeypatch.setenv("LOP_AFFECTED_LOP", str(self.lop))
        self.calls: list[dict[str, Any]] = []
        self.rc = 0

        def fake_run(argv: Any, *, env: Any, pass_fds: Any = ()) -> tuple[int, int]:
            self.calls.append({"argv": list(argv), "env": dict(env), "pass_fds": tuple(pass_fds)})
            return 4_100_000, self.rc

        monkeypatch.setattr(ai, "run_in_group", fake_run)
        self.iso = str(tmp_path / "iso")

    def set_cgroup(self, path: str) -> None:
        (self.proc / "self" / "cgroup").write_text(f"0::{path}\n")

    def set_lop_help(self, text: str, rc: int = 0) -> None:
        self.lop.write_text(f"#!/bin/sh\necho '{text}'\nexit {rc}\n")
        self.lop.chmod(0o755)

    def launch(self, *extra: str, iso: str | None = None) -> int:
        iso = self.iso if iso is None else iso
        return ai.main(["launch", "--since", "base", "--iso-root", iso, *extra])


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def test_launch_h_runs_heavy_run_require_scope_around_the_shim(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    assert rig.launch("--memory-mb", "3000", "--timeout", "9000") == 0
    ((call),) = rig.calls
    argv = call["argv"]
    heavy = [str(rig.lop), "services", "heavy", "run", "--require-scope"]
    assert argv[:8] == [*heavy, "--runtime-max", "9000", "--"]
    assert argv[8:12] == [sys.executable, "-I", str(SCRIPT), "payload"]
    assert argv[argv.index("--iso-root") + 1] == rig.iso
    lease_dir = rig.home / ".local-operator" / "run" / "heavy-jobs"
    assert argv[argv.index("--lease-dir") + 1] == str(lease_dir)
    # MEMORY_MB reaches only the scope budget; the selector never gets --memory-mb.
    assert call["env"][ai.RESOLVED_MEMORY_MB_ENV] == "3000" and "--memory-mb" not in argv
    assert "PYTHONPATH" not in call["env"] and call["pass_fds"] == ()
    assert stat.S_IMODE(os.stat(rig.iso).st_mode) == 0o700
    assert sorted(os.listdir(rig.iso)) == ["home", "tmp"]
    err = capsys.readouterr().err
    assert "NOT a filesystem sandbox" in err and "runtime limit: TIMEOUT=9000s" in err


def test_launch_h_without_timeout_uses_heavy_runs_default(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    assert rig.launch("--memory-mb", "", "--timeout", "") == 0
    argv = rig.calls[0]["argv"]
    assert "--runtime-max" not in argv[: argv.index("--")]
    assert "runtime limit: heavy run default" in capsys.readouterr().err


def test_launch_t_runs_the_shim_directly_with_the_lease_fd(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = rig.tmp / "slot-0.lock"
    lock.touch()
    fd = os.open(lock, os.O_RDONLY)
    try:
        rig.set_cgroup(_scope_cgroup(0, 4242))
        monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", f"0:{fd}")
        assert rig.launch() == 0
        ((call),) = rig.calls
        assert call["argv"][:4] == [sys.executable, "-I", str(SCRIPT), "payload"]
        assert call["pass_fds"] == (fd,)
        assert call["env"]["LOCAL_OPERATOR_HEAVY_LEASE"] == f"0:{fd}"
    finally:
        os.close(fd)


def _refused(rig: Rig, capsys: pytest.CaptureFixture[str], rc: int, needle: str) -> None:
    assert rc == ai.EXIT_PREFLIGHT
    assert rig.calls == [], "nothing may launch on a refusal"
    assert needle in capsys.readouterr().err


@pytest.mark.parametrize(
    "iso, needle",
    [
        ("relative/iso", "literal absolute path"),
        ("~/iso", "literal absolute path"),
        ("", "is empty"),
        (" ", "literal absolute path"),
        ("/", "normalised"),
        ("/tmp/../tmp/iso", "normalised"),
        ("/tmp//iso", "normalised"),
        ("/tmp/iso/", "normalised"),
        ("/tmp/./iso", "normalised"),
        ("/tmp/iso $HOME;touch CANARY\"x'y", "literal absolute path"),
        ("/tmp/a\nb", "literal absolute path"),
    ],
)
def test_launch_refuses_an_unsafe_iso_text(
    rig: Rig, capsys: pytest.CaptureFixture[str], iso: str, needle: str
) -> None:
    _refused(rig, capsys, rig.launch(iso=iso), needle)
    assert not os.path.lexists(rig.iso)


def test_launch_refuses_an_iso_root_in_the_checkout_host_config_symlink_or_non_empty(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _refused(rig, capsys, rig.launch(iso=str(REPO_ROOT / "iso")), "inside")
    _refused(rig, capsys, rig.launch(iso=str(rig.home / ".local-operator" / "iso")), "inside")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(rig.tmp / "cfg"))
    _refused(rig, capsys, rig.launch(iso=str(rig.tmp / "cfg" / "sessions" / "x")), "inside")
    (rig.tmp / "real").mkdir()
    (rig.tmp / "link").symlink_to(rig.tmp / "real")
    _refused(rig, capsys, rig.launch(iso=str(rig.tmp / "link" / "iso")), "symlink")
    (rig.tmp / "full").mkdir()
    (rig.tmp / "full" / "old").touch()
    _refused(rig, capsys, rig.launch(iso=str(rig.tmp / "full")), "absent or empty")


@pytest.mark.parametrize(
    "extra, needle",
    [
        (("--memory-mb", "0"), "MEMORY_MB=0"),
        (("--memory-mb", "12x"), "MEMORY_MB must be"),
        (("--memory-mb", "-5"), "MEMORY_MB must be"),
        (("--timeout", "0"), "TIMEOUT must be"),
        (("--timeout", "604801"), "TIMEOUT must be"),
        (("--timeout", "1;id"), "TIMEOUT must be"),
    ],
)
def test_launch_refuses_bad_numbers(
    rig: Rig, capsys: pytest.CaptureFixture[str], extra: tuple[str, ...], needle: str
) -> None:
    _refused(rig, capsys, rig.launch(*extra), needle)
    assert not os.path.lexists(rig.iso)


def test_launch_t_refuses_limits_the_scope_fixed_or_an_unverifiable_lease(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.set_cgroup(_scope_cgroup(0, 4242))
    _refused(rig, capsys, rig.launch("--memory-mb", "2000"), "cannot apply")
    _refused(rig, capsys, rig.launch("--timeout", "60"), "cannot apply")
    _refused(rig, capsys, rig.launch(), "without a verifiable lease")
    monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", "0:987654")
    _refused(rig, capsys, rig.launch(), "without a verifiable lease")
    assert not os.path.lexists(rig.iso)


def test_launch_h_refuses_a_preset_marker_no_lop_an_old_one_or_no_cgroup(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", "0:3")
    _refused(rig, capsys, rig.launch(), "outside any heavy scope")
    monkeypatch.delenv("LOCAL_OPERATOR_HEAVY_LEASE")
    rig.set_lop_help("usage: lop services heavy run [--runtime-max S]")
    _refused(rig, capsys, rig.launch(), "too old")
    rig.set_lop_help("boom", rc=2)
    _refused(rig, capsys, rig.launch(), "exited 2")
    monkeypatch.setenv("LOP_AFFECTED_LOP", str(rig.tmp / "missing-lop"))
    _refused(rig, capsys, rig.launch(), "never runs without the node's slot")
    (rig.proc / "self" / "cgroup").unlink()
    _refused(rig, capsys, rig.launch(), "cgroup v2")
    assert not os.path.lexists(rig.iso)


def test_launch_resume_needs_the_same_runs_iso_root_and_marker(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    _refused(rig, capsys, rig.launch("--resume"), "existing iso root")
    os.mkdir(rig.iso, 0o700)
    for name in ("home", "tmp"):
        os.mkdir(os.path.join(rig.iso, name), 0o700)
    head = affected_tests._git_out(REPO_ROOT, "rev-parse", "HEAD")
    marker = {"root": str(REPO_ROOT), "base": "other", "head": head}
    Path(rig.iso, "MARKER").write_text(json.dumps(marker))
    _refused(rig, capsys, rig.launch("--resume"), "same checkout")
    Path(rig.iso, "MARKER").write_text(json.dumps({**marker, "base": "base"}))
    assert rig.launch("--resume") == 0
    assert rig.calls[0]["argv"][-1] == "--resume"


def test_launch_fails_closed_on_leftovers_and_propagates_the_status(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    rig.rc = 1
    assert rig.launch() == 1  # a red pytest propagates; E passes
    shutil.rmtree(rig.iso)
    rig.rc = -9
    assert rig.launch() == 137
    shutil.rmtree(rig.iso)
    pid_dir = rig.proc / "4100777"
    pid_dir.mkdir()
    (pid_dir / "environ").write_bytes(b"HOME=" + rig.iso.encode() + b"/home\0")
    rig.rc = 0
    assert rig.launch() == ai.EXIT_REFUSED
    assert "E2: pid 4100777" in capsys.readouterr().err


# --- the payload shim --------------------------------------------------------------


def _iso(tmp_path: Path) -> Path:
    iso = tmp_path / "iso"
    iso.mkdir(mode=0o700)
    for name in ("home", "tmp"):
        (iso / name).mkdir(mode=0o700)
    return iso


def _shim(iso: Path, tmp_path: Path, python: str = sys.executable) -> list[str]:
    lease_dir = str(tmp_path / "host" / "run" / "heavy-jobs")
    return ai.payload_argv(python, str(iso), str(REPO_ROOT), lease_dir, "base", "h", "L1")


def test_payload_refuses_with_78_under_dash_i_and_never_execs_the_selector(
    tmp_path: Path,
) -> None:
    iso = _iso(tmp_path)
    env = {"PATH": os.environ.get("PATH", ""), "LOCAL_OPERATOR_HEAVY_LEASE": "0:3"}
    done = subprocess.run(_shim(iso, tmp_path), env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == ai.EXIT_REFUSED, done.stderr
    assert "no selector started" in done.stderr
    assert (iso / "REFUSED").read_text().strip()
    assert sorted(os.listdir(iso)) == ["REFUSED", "home", "tmp"]


def test_payload_after_attestation_writes_marker_and_execs_the_selector_in_iso_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso = _iso(tmp_path)
    seen: dict[str, Any] = {}

    def fake_attest(directory: Path, marker: str, **_: Any) -> ai.Attestation:
        seen["attest"] = (directory, marker)
        return ai.Attestation(slot=0, fd=5, holder_pid=4242, scope="lop-heavy-0-4242-1.scope")

    class Exec(Exception):
        pass

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        seen["exec"] = (path, argv, env, os.getcwd())
        raise Exec

    monkeypatch.setattr(ai, "attest_lease", fake_attest)
    monkeypatch.setattr(ai.os, "execve", fake_execve)
    monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", "0:5")
    monkeypatch.setenv("GH_TOKEN", "secret")
    monkeypatch.chdir(tmp_path)
    # Distinguish --python from both the running shim and the symlink's target.
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.setenv("PATH", "/usr/bin")
    with pytest.raises(Exec):
        ai.main(_shim(iso, tmp_path, str(python))[3:])
    assert seen["attest"] == (tmp_path / "host" / "run" / "heavy-jobs", "0:5")
    path, argv, env, cwd = seen["exec"]
    assert path == str(python) and cwd == str(REPO_ROOT)
    assert env["PATH"] == f"{python.parent}:/usr/bin"
    # No -I and no --memory-mb for the selector; exactly the resolved interpreter.
    selector = str(REPO_ROOT / "scripts" / "affected_tests.py")
    assert argv == [path, selector, "--since", "base", "--evidence", "--python", path]
    assert env["HOME"] == f"{iso}/home" and "GH_TOKEN" not in env
    assert "LOCAL_OPERATOR_HEAVY_LEASE" not in env
    marker = json.loads((iso / "MARKER").read_text())
    assert (marker["launch_id"], marker["holder_pid"], marker["slot"]) == ("L1", 4242, 0)
    proof = iso / f"childpaths-{marker['nonce']}.jsonl"
    assert env[ai.NONCE_ENV] == marker["nonce"] and env[ai.PROOF_ENV] == str(proof)
    assert proof.read_text() == "" and stat.S_IMODE(proof.stat().st_mode) == 0o600


def test_payload_b4_refuses_a_tampered_iso_root(tmp_path: Path) -> None:
    iso = _iso(tmp_path)
    check = lambda: ai.check_iso_tree(str(iso), resume=False, root="r", base="b", head="h")  # noqa
    check()
    (iso / "planted").touch()
    with pytest.raises(ai.Refused, match="besides home/tmp"):
        check()
    (iso / "planted").unlink()
    iso.chmod(0o755)
    with pytest.raises(ai.Refused, match="0700"):
        check()


def test_run_in_group_ignores_sigint_and_forwards_sigterm() -> None:
    script = "import os, signal, sys, time\nos.kill(os.getppid(), signal.SIGINT)\n"
    script += "time.sleep(0.5)\nsys.exit(3)\n"
    assert ai.run_in_group([sys.executable, "-c", script], env=dict(os.environ))[1] == 3
    previous = signal.getsignal(signal.SIGTERM)
    term = "import signal, sys, os, time\n"
    term += "signal.signal(signal.SIGTERM, lambda *a: sys.exit(42))\n"
    term += "os.kill(os.getppid(), signal.SIGTERM)\ntime.sleep(10)\nsys.exit(0)\n"
    assert ai.run_in_group([sys.executable, "-c", term], env=dict(os.environ))[1] == 42
    assert signal.getsignal(signal.SIGTERM) == previous


# --- the Make recipe: literal data, refusals, the unchanged default ----------------


def _project(tmp_path: Path, *, real_launcher: bool = False) -> tuple[Path, dict[str, str]]:
    proj, out = tmp_path / "proj", tmp_path / "out"
    (proj / "scripts").mkdir(parents=True)
    out.mkdir()
    shutil.copy(REPO_ROOT / "Makefile", proj / "Makefile")
    recorder = "import json, sys\nopen({!r}, 'w').write(json.dumps(sys.argv))\n"
    (proj / "scripts" / "affected_tests.py").write_text(recorder.format(str(out / "selector")))
    if real_launcher:
        shutil.copy(SCRIPT, proj / "scripts" / "affected_isolated.py")
    else:
        launcher = recorder.format(str(out / "launcher"))
        (proj / "scripts" / "affected_isolated.py").write_text(launcher)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "TEST_PYTHON": sys.executable,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    }
    return proj, env


def _make(proj: Path, env: dict[str, str], *assignments: str) -> subprocess.CompletedProcess[str]:
    if shutil.which("make") is None:
        pytest.skip("no make")
    return subprocess.run(
        ["make", "-s", "test-affected", *assignments],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_make_passes_isolated_and_numbers_as_literal_data(tmp_path: Path) -> None:
    proj, env = _project(tmp_path)
    hostile = f"/tmp/iso $HOME;touch {tmp_path}/CANARY\"q'`id`$(touch {tmp_path}/CANARY2)"
    done = _make(proj, env, f"ISOLATED={hostile}", "MEMORY_MB=1;x", "TIMEOUT=$(id)", "RESUME=1")
    assert done.returncode == 0, done.stderr
    argv = json.loads((tmp_path / "out" / "launcher").read_text())
    assert argv[1] == "launch" and argv[-1] == "--resume"
    assert argv[argv.index("--iso-root") + 1] == hostile
    assert argv[argv.index("--memory-mb") + 1] == "1;x"
    assert argv[argv.index("--timeout") + 1] == "$(id)"
    assert not list(tmp_path.glob("CANARY*")) and not (tmp_path / "out" / "selector").exists()


@pytest.mark.parametrize("name", ["ISOLATED", "MEMORY_MB", "TIMEOUT"])
def test_make_never_runs_a_shell_function_in_the_isolated_values(tmp_path: Path, name: str) -> None:
    """GNU make exports command-line variables to the recipe env, EXPANDING
    them: `$(shell ...)` would run before the launcher could refuse it."""
    proj, env = _project(tmp_path, real_launcher=True)
    canary = tmp_path / "CANARY"
    value = f"/x/$(shell touch {canary})"
    assignments = {"ISOLATED": str(tmp_path / "iso"), name: value}
    done = _make(proj, env, *(f"{k}={v}" for k, v in assignments.items()))
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refusing ISOLATED=" in done.stderr
    assert not canary.exists() and not (tmp_path / "out" / "selector").exists()


@pytest.mark.parametrize("value", ["", " "])
def test_make_refuses_an_empty_isolated_instead_of_running_the_host_recipe(
    tmp_path: Path, value: str
) -> None:
    proj, env = _project(tmp_path, real_launcher=True)
    done = _make(proj, env, f"ISOLATED={value}")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refusing ISOLATED=" in done.stderr
    assert not (tmp_path / "out" / "selector").exists()


def test_make_hostile_isolated_is_refused_by_the_real_launcher_and_nothing_runs(
    tmp_path: Path,
) -> None:
    proj, env = _project(tmp_path, real_launcher=True)
    done = _make(proj, env, f"ISOLATED=/tmp/iso $HOME;touch {tmp_path}/CANARY\"q'")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refusing ISOLATED=" in done.stderr
    assert not (tmp_path / "CANARY").exists() and not (proj / "CANARY").exists()
    assert not (tmp_path / "out" / "selector").exists() and not os.path.lexists("/tmp/iso $HOME")


def test_make_refuses_isolated_with_heavy_0_before_any_launch(tmp_path: Path) -> None:
    proj, env = _project(tmp_path)
    done = _make(proj, env, "ISOLATED=/tmp/x", "HEAVY=0")
    assert done.returncode == 2 and "HEAVY=0 is refused" in done.stderr
    assert list((tmp_path / "out").iterdir()) == []


def test_make_without_isolated_runs_todays_recipe_and_ignores_an_exported_one(
    tmp_path: Path,
) -> None:
    proj, env = _project(tmp_path)
    env.update(ISOLATED="/tmp/from-the-environment", LOP_AFFECTED_ISO_ROOT="/tmp/stale")
    done = _make(proj, env, "MEMORY_MB=2000")
    assert done.returncode == 0, done.stderr
    argv = json.loads((tmp_path / "out" / "selector").read_text())
    assert argv[1:] == ["--since", "", "--evidence", "--memory-mb", "2000"]
    assert not (tmp_path / "out" / "launcher").exists()
