"""``scripts/affected_isolated.py``: ``make test-affected ISOLATED=<abs>``.

The selector runs in isolated HOST STATE under the node's one heavy slot, and
every refusal happens before the selector process exists. Everything here is
synthetic: fake ``/proc`` trees and fdinfo text, a fake ``lop``, flocks on temp
files this test creates. No real lease dir, slot, scope, user bus or selector
run is touched.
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
from typing import Any

import pytest

from local_operator import heavy_scope
from scripts import affected_isolated as ai
from scripts import affected_tests
from scripts.pytest_plugins import affected_progress

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "affected_isolated.py"
HOSTILE = "/tmp/iso $HOME;touch CANARY\"x'y"


@pytest.fixture(autouse=True)
def _no_real_heavy_state(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test may reach the real lop, lease marker, scope switch or /proc seam."""
    monkeypatch.setenv("LOP_AFFECTED_LOP", str(tmp_path_factory.getbasetemp() / "no-lop-here"))
    for name in (
        "LOCAL_OPERATOR_HEAVY_LEASE",
        "LOCAL_OPERATOR_HEAVY_SCOPE",
        "LOP_AFFECTED_PROC_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)


# --- pinned contracts ----------------------------------------------------------


def test_constants_mirror_their_sources() -> None:
    assert ai.PROOF_ENV == affected_progress.PROOF_ENV
    assert ai.NONCE_ENV == affected_progress.NONCE_ENV
    assert ai.PROOF_PATH_VARS == affected_progress.PROOF_PATH_VARS
    assert ai.LEASE_ENV == affected_tests.HEAVY_LEASE_ENV
    assert ai.RESOLVED_MEMORY_MB_ENV == affected_tests.RESOLVED_MEMORY_MB_ENV
    assert ai.RUNTIME_MAX_MAX_S == heavy_scope.RUNTIME_MAX_MAX_S
    assert affected_tests.SHORT_TMP_PARENT == "/tmp" and affected_tests.SHORT_TMP_PREFIX == "lt-"


def test_scope_pattern_matches_exactly_the_names_heavy_scope_builds() -> None:
    assert ai._SCOPE_NAME.fullmatch(heavy_scope.unit_name(0, 4242, 1.5)).groups()[:2] == (
        "0",
        "4242",
    )
    assert ai._SCOPE_NAME.fullmatch(heavy_scope.bash_unit_name(3, 77)).groups()[:2] == ("3", "77")
    # No slot (queue off) is never a held slot.
    assert ai._SCOPE_NAME.fullmatch(heavy_scope.unit_name(None, 4242, 1.5)) is None


def test_the_shim_imports_only_the_stdlib_at_module_level() -> None:
    """`-I` implies `-P`: the payload must not need anything from the checkout."""
    tree = ast.parse(SCRIPT.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names - {"__future__"} <= set(sys.stdlib_module_names), names


def test_the_printed_line_says_it_is_not_a_sandbox() -> None:
    line = ai.ISOLATION_LINE.format(iso="/x")
    assert "HOST STATE" in line and "NOT a filesystem sandbox" in line


# --- the isolated environment ----------------------------------------------------


def test_iso_env_is_an_allowlist_built_from_nothing() -> None:
    host = {
        "PATH": "/usr/bin",
        "TERM": "xterm",
        "LANG": "C.UTF-8",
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
        ai.RESOLVED_MEMORY_MB_ENV: "2048",
    }
    env = ai.iso_env("/iso", host, "/iso/childpaths-n.jsonl", "n")
    assert env["HOME"] == "/iso/home"
    assert env["LOCAL_OPERATOR_CONFIG_DIR"] == "/iso/home/.local-operator"
    assert env["TMPDIR"] == "/iso/tmp"
    assert env[ai.RESOLVED_MEMORY_MB_ENV] == "2048"
    assert set(env) == {
        *ai.iso_paths("/iso"),
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_TERMINAL_PROMPT",
        "GIT_ASKPASS",
        "LOCAL_OPERATOR_NO_NOTIFICATIONS",
        ai.PROOF_ENV,
        ai.NONCE_ENV,
        "PATH",
        "TERM",
        "LANG",
        ai.RESOLVED_MEMORY_MB_ENV,
    }
    # A non-numeric budget is not carried.
    assert ai.RESOLVED_MEMORY_MB_ENV not in ai.iso_env(
        "/iso", {ai.RESOLVED_MEMORY_MB_ENV: "1;x"}, "p", "n"
    )


# --- preflight B: attestation of the HELD lease -------------------------------------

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


def _lock_line(
    fd: int, pid: int, kind: str = "FLOCK", mode: str = "WRITE", waiter: bool = False
) -> str:
    st = os.fstat(fd)
    arrow = "-> " if waiter else ""
    return (
        f"lock:\t1: {arrow}{kind}  ADVISORY  {mode} {pid} "
        f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 0 EOF\n"
    )


class Lease:
    """A synthetic lease dir, fd, fake /proc and fdinfo, all under tmp_path."""

    def __init__(self, tmp_path: Path, *, slot: int = 0) -> None:
        self.tmp = tmp_path
        self.slot = slot
        self.dir = tmp_path / "host" / "run" / "heavy-jobs"
        self.dir.mkdir(parents=True)
        self.lock = self.dir / f"slot-{slot}.lock"
        self.lock.touch()
        self.fd = os.open(self.lock, os.O_RDONLY)
        self.record(slot=slot, pid=HOLDER)
        self.proc = _fake_proc(
            tmp_path, own=os.getpid(), chain=[MIDDLE, HOLDER], cgroup=self.cgroup(slot, HOLDER)
        )
        self.fdinfo = tmp_path / "fdinfo"
        self.fdinfo.mkdir()
        self.info(_lock_line(self.fd, HOLDER))

    @staticmethod
    def cgroup(slot: Any, pid: int) -> str:
        app = "/user.slice/user-1000.slice/user@1000.service/app.slice"
        return f"{app}/lop-heavy-{slot}-{pid}-1765000000000.scope"

    def record(self, **fields: Any) -> None:
        (self.dir / f"slot-{self.slot}.json").write_text(json.dumps(fields))

    def info(self, *locks: str) -> None:
        (self.fdinfo / str(self.fd)).write_text("pos:\t0\nflags:\t02100000\n" + "".join(locks))

    def attest(self, marker: str | None = None) -> ai.Attestation:
        marker = f"{self.slot}:{self.fd}" if marker is None else marker
        return ai.attest_lease(self.dir, marker, proc=self.proc, fdinfo=self.fdinfo)

    def close(self) -> None:
        os.close(self.fd)


@pytest.fixture
def lease(tmp_path: Path):
    made = Lease(tmp_path)
    yield made
    made.close()


def test_attest_accepts_the_held_canonical_lease_of_an_ancestor(lease: Lease) -> None:
    got = lease.attest()
    assert (got.slot, got.fd, got.holder_pid) == (0, lease.fd, HOLDER)
    assert got.scope.startswith(f"lop-heavy-0-{HOLDER}-")


def _refused(lease: Lease, needle: str, marker: str | None = None) -> None:
    with pytest.raises(ai.Refused) as caught:
        lease.attest(marker)
    assert needle in str(caught.value)


@pytest.mark.parametrize("marker", ["", "x", "0", "0:", ":5", "-1:3", "0:3:4"])
def test_attest_refuses_a_missing_or_malformed_marker(lease: Lease, marker: str) -> None:
    _refused(lease, "<slot>:<fd>", marker)


def test_attest_refuses_a_closed_fd(lease: Lease) -> None:
    _refused(lease, "not open here", "0:987654")


def test_attest_refuses_an_fd_to_another_file(lease: Lease) -> None:
    other = lease.tmp / "other.lock"
    other.touch()
    fd = os.open(other, os.O_RDONLY)
    try:
        _refused(lease, "device/inode differ", f"0:{fd}")
    finally:
        os.close(fd)


def test_attest_refuses_a_symlinked_lock_file(lease: Lease) -> None:
    real = lease.tmp / "elsewhere.lock"
    lease.lock.rename(real)
    lease.lock.symlink_to(real)
    _refused(lease, "not a regular file")


def test_attest_refuses_a_missing_lock_file(lease: Lease) -> None:
    lease.lock.unlink()
    _refused(lease, "cannot be read")


@pytest.mark.parametrize(
    "lines, needle",
    [
        ([], "holds 0 locks"),
        (["waiter"], "holds 0 locks"),
        (["read"], "not FLOCK ADVISORY WRITE"),
        (["posix"], "not FLOCK ADVISORY WRITE"),
        (["held", "held"], "holds 2 locks"),
        (["garbage"], "holds 0 locks"),
    ],
)
def test_attest_refuses_fdinfo_without_exactly_one_held_write_flock(
    lease: Lease, lines: list[str], needle: str
) -> None:
    text = {
        "waiter": _lock_line(lease.fd, HOLDER, waiter=True),
        "read": _lock_line(lease.fd, HOLDER, mode="READ"),
        "posix": _lock_line(lease.fd, HOLDER, kind="POSIX"),
        "held": _lock_line(lease.fd, HOLDER),
        "garbage": "lock:\t1: FLOCK ADVISORY WRITE notapid zz:yy:ino 0 EOF\n",
    }
    lease.info(*(text[name] for name in lines))
    _refused(lease, needle)


def test_attest_refuses_a_lock_on_another_inode(lease: Lease) -> None:
    st = os.fstat(lease.fd)
    lease.info(
        f"lock:\t1: FLOCK  ADVISORY  WRITE {HOLDER} "
        f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino + 1} 0 EOF\n"
    )
    _refused(lease, "not ")


def test_attest_refuses_unreadable_fdinfo(lease: Lease) -> None:
    (lease.fdinfo / str(lease.fd)).unlink()
    _refused(lease, "fdinfo")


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
    if body is None:
        path.unlink()
    else:
        path.write_text(body)
    _refused(lease, needle)


def test_attest_refuses_a_holder_that_is_this_process(lease: Lease) -> None:
    lease.record(slot=0, pid=os.getpid())
    lease.info(_lock_line(lease.fd, os.getpid()))
    _refused(lease, "is this process")


def test_attest_refuses_a_holder_that_is_not_an_ancestor(lease: Lease) -> None:
    lease.record(slot=0, pid=4_000_999)
    lease.info(_lock_line(lease.fd, 4_000_999))
    _refused(lease, "not an ancestor")


def test_attest_refuses_a_lock_taken_by_someone_else(lease: Lease) -> None:
    # The record names an ancestor, but the kernel says another pid locked it.
    lease.info(_lock_line(lease.fd, MIDDLE))
    _refused(lease, "taken by pid")


@pytest.mark.parametrize(
    "cgroup, needle",
    [
        ("/user.slice/session-1.scope", "does not end in"),
        ("", "does not end in"),
        (Lease.cgroup("n", HOLDER), "does not end in"),
        (Lease.cgroup(1, HOLDER), "is not slot 0"),
        (Lease.cgroup(0, MIDDLE), "is not slot 0"),
        (Lease.cgroup(0, HOLDER) + "/sub", "does not end in"),
    ],
)
def test_attest_refuses_a_cgroup_that_is_not_this_slots_admitted_scope(
    lease: Lease, cgroup: str, needle: str
) -> None:
    (lease.proc / "self" / "cgroup").write_text(f"0::{cgroup}\n" if cgroup else "")
    _refused(lease, needle)


def test_attest_refuses_a_relative_lease_dir(lease: Lease) -> None:
    with pytest.raises(ai.Refused, match="not absolute"):
        ai.attest_lease(
            Path("run/heavy-jobs"), f"0:{lease.fd}", proc=lease.proc, fdinfo=lease.fdinfo
        )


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
    # A holder process flocks OUR description (it inherits the fd): the lock's
    # owner pid is the holder's, the description is shared, as under heavy run.
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, os, sys\n"
            f"fcntl.flock({fd}, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "print(os.getpid(), flush=True)\n"
            "sys.stdin.read()\n",
        ],
        pass_fds=(fd,),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    separate = os.open(lock, os.O_RDONLY)
    try:
        assert holder.stdout is not None
        holder_pid = int(holder.stdout.readline())
        (lease_dir / "slot-0.json").write_text(json.dumps({"slot": 0, "pid": holder_pid}))
        proc = _fake_proc(
            tmp_path, own=os.getpid(), chain=[holder_pid], cgroup=Lease.cgroup(0, holder_pid)
        )
        real = Path("/proc/self/fdinfo")
        got = ai.attest_lease(lease_dir, f"0:{fd}", proc=proc, fdinfo=real)
        assert got.holder_pid == holder_pid
        with pytest.raises(ai.Refused, match="holds 0 locks"):
            ai.attest_lease(lease_dir, f"0:{separate}", proc=proc, fdinfo=real)
    finally:
        os.close(separate)
        assert holder.stdin is not None
        holder.stdin.close()
        holder.wait(timeout=30)
        os.close(fd)


def test_ancestors_reads_comm_with_spaces_and_parens(tmp_path: Path) -> None:
    proc = _fake_proc(tmp_path, own=10, chain=[20, 30], cgroup="/")
    assert ai.ancestors(proc) == (10, [20, 30, 1])


# --- E5: every controller and every started worker of THIS launch ---------------

NONCE = "cd" * 16
ISO = "/scratch/iso"
INTERP = "/repo/.venv/bin/python"
PRIVATE_TMP = "/tmp/lt-abcd1234"


def _paths(tmp: str = PRIVATE_TMP, **over: str) -> dict[str, str]:
    paths = dict(ai.iso_paths(ISO))
    paths.update({"TMPDIR": tmp, "TMP": tmp, "TEMP": tmp})
    paths.update(over)
    return paths


def _row(kind: str, pid: int, **fields: Any) -> dict[str, Any]:
    row = {
        "kind": kind,
        "nonce": NONCE,
        "pid": pid,
        "ppid": 1,
        "paths": _paths(),
        "executable": INTERP,
        "package": str(REPO_ROOT / "local_operator"),
    }
    row.update(fields)
    return row


def _launch(
    gateways: list[str], workers: list[str] | None = None, *, down: list[str] | None = None
) -> list[dict]:
    rows = [_row("open", 100, record="/rec.jsonl")]
    for gw in gateways if workers is None else workers:
        rows.append(_row("worker", 200 + len(rows), workerid=gw, controller_pid=100, ppid=100))
    rows.append(
        {"kind": "close", "nonce": NONCE, "pid": 100, "gateways": gateways, "down": down or []}
    )
    return rows


EXPECT = ai.Expected(paths=ai.iso_paths(ISO), interpreter=INTERP, root=str(REPO_ROOT))


def test_e5_complete_launch_passes() -> None:
    report = ai.verify_proof_rows(_launch(["gw0", "gw1"]), NONCE, EXPECT)
    assert report.problems == [] and (report.controllers, report.workers) == (1, 2)


def test_e5_in_process_run_passes_with_no_workers() -> None:
    report = ai.verify_proof_rows(_launch([]), NONCE, EXPECT)
    assert report.problems == [] and (report.controllers, report.workers) == (1, 0)


def test_e5_one_worker_row_never_approves_two_workers() -> None:
    report = ai.verify_proof_rows(_launch(["gw0", "gw1"], ["gw0"]), NONCE, EXPECT)
    assert any("gw1 has 0 proof rows" in p for p in report.problems)


def test_e5_a_replacement_worker_must_prove_itself_too() -> None:
    ok = ai.verify_proof_rows(_launch(["gw0", "gw1", "gw2"], down=["gw0"]), NONCE, EXPECT)
    assert ok.problems == [] and ok.workers == 3
    missing = ai.verify_proof_rows(
        _launch(["gw0", "gw1", "gw2"], ["gw0", "gw1"], down=["gw0"]), NONCE, EXPECT
    )
    assert any("gw2 has 0 proof rows" in p for p in missing.problems)


def test_e5_refuses_an_orphan_worker() -> None:
    report = ai.verify_proof_rows(_launch(["gw0"], ["gw0", "gw7"]), NONCE, EXPECT)
    assert any("orphan" in p and "gw7" in p for p in report.problems)


def test_e5_refuses_a_stale_nonce_row() -> None:
    rows = _launch(["gw0"])
    rows.insert(
        1, _row("worker", 999, workerid="gw0", controller_pid=100, ppid=100, nonce="ef" * 16)
    )
    report = ai.verify_proof_rows(rows, NONCE, EXPECT)
    assert any("stale nonce" in p for p in report.problems)


def test_e5_refuses_a_missing_close_or_open() -> None:
    no_close = ai.verify_proof_rows(_launch(["gw0"])[:-1], NONCE, EXPECT)
    assert any("never closed" in p for p in no_close.problems)
    no_open = ai.verify_proof_rows(_launch(["gw0"])[1:], NONCE, EXPECT)
    assert any("no open row" in p for p in no_open.problems)


def test_e5_refuses_a_worker_of_another_controller_or_parent() -> None:
    rows = _launch(["gw0"])
    rows[1]["controller_pid"] = 101
    report = ai.verify_proof_rows(rows, NONCE, EXPECT)
    assert any("gw0 has 0 proof rows" in p for p in report.problems)
    rows = _launch(["gw0"])
    rows[1]["ppid"] = 55
    assert any(
        "not that controller's child" in p
        for p in ai.verify_proof_rows(rows, NONCE, EXPECT).problems
    )


def test_e5_refuses_duplicate_rows_and_torn_lines() -> None:
    rows = _launch(["gw0"])
    rows.insert(1, dict(rows[1]))
    assert any("2 proof rows" in p for p in ai.verify_proof_rows(rows, NONCE, EXPECT).problems)
    torn = [*_launch([]), None]
    assert any("not a JSON object" in p for p in ai.verify_proof_rows(torn, NONCE, EXPECT).problems)
    twice = [_launch([])[0], *_launch([])]
    assert any("two open rows" in p for p in ai.verify_proof_rows(twice, NONCE, EXPECT).problems)


@pytest.mark.parametrize(
    "which, paths, needle",
    [
        ("open", _paths(HOME="/home/real"), "HOME is not the iso path"),
        (
            "worker",
            _paths(LOCAL_OPERATOR_CONFIG_DIR="/home/real/.local-operator"),
            "LOCAL_OPERATOR_CONFIG_DIR",
        ),
        ("worker", _paths(XDG_CONFIG_HOME=None), "XDG_CONFIG_HOME"),
        ("open", _paths(tmp="/tmp"), "TMPDIR is not the iso path"),
        ("open", _paths(tmp="/tmp/lt-abcd1234/../x"), "TMPDIR is not the iso path"),
    ],
)
def test_e5_refuses_any_row_outside_the_iso_paths(which: str, paths: dict, needle: str) -> None:
    rows = _launch(["gw0"])
    rows[0 if which == "open" else 1]["paths"] = paths
    assert any(needle in p for p in ai.verify_proof_rows(rows, NONCE, EXPECT).problems)


def test_e5_accepts_the_iso_tmp_and_refuses_a_worker_tmp_that_differs() -> None:
    rows = _launch(["gw0"])
    rows[0]["paths"] = _paths(tmp=f"{ISO}/tmp")
    rows[1]["paths"] = _paths(tmp=f"{ISO}/tmp")
    assert ai.verify_proof_rows(rows, NONCE, EXPECT).problems == []
    rows[1]["paths"] = _paths(tmp="/tmp/lt-zzzz9999")
    assert any("another TMPDIR" in p for p in ai.verify_proof_rows(rows, NONCE, EXPECT).problems)


def test_e5_refuses_another_interpreter_or_checkout() -> None:
    rows = _launch([])
    rows[0]["executable"] = "/usr/bin/python3"
    rows[0]["package"] = "/elsewhere/local_operator"
    problems = ai.verify_proof_rows(rows, NONCE, EXPECT).problems
    assert any("interpreter" in p for p in problems) and any("this checkout" in p for p in problems)


def _attempt(record: Path, finishes: int, started: float | None = None) -> None:
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started or time.time()))
    lines = [{"kind": "attempt", "started": when}] + [
        {"kind": "finish", "exitstatus": 0}
    ] * finishes
    record.write_text("".join(json.dumps(x) + "\n" for x in lines))


def _e5_files(tmp_path: Path, rows: list[Any]) -> tuple[Path, Path]:
    iso = tmp_path / "iso"
    iso.mkdir(parents=True)
    (iso / f"childpaths-{NONCE}.jsonl").write_text(
        "".join((json.dumps(r) if r is not None else "{torn") + "\n" for r in rows)
    )
    records = tmp_path / "records"
    records.mkdir()
    return iso, records


def test_e5_files_pass_with_a_matching_record(tmp_path: Path) -> None:
    since = float(int(time.time()))
    rows = _launch(["gw0"])
    iso, records = _e5_files(tmp_path, rows)
    rec = records / "abc-sel.jsonl"
    rows[0]["record"] = str(rec)
    (iso / f"childpaths-{NONCE}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _attempt(rec, 1)
    problems, report = ai.e5_problems(iso, NONCE, EXPECT, records, since)
    assert problems == [] and report.controllers == 1


def test_e5_files_refuse_a_controller_count_the_record_does_not_show(tmp_path: Path) -> None:
    since = float(int(time.time()))
    iso, records = _e5_files(tmp_path, _launch([]))
    problems, _ = ai.e5_problems(iso, NONCE, EXPECT, records, since)
    assert any("0 new run(s)" in p for p in problems)
    # A new attempt with no controller proven (its rows went elsewhere).
    iso2, records2 = _e5_files(tmp_path / "b", [])
    _attempt(records2 / "x.jsonl", 1)
    problems, _ = ai.e5_problems(iso2, NONCE, EXPECT, records2, since)
    assert any("0 controller(s) proven" in p for p in problems)


def test_e5_files_refuse_a_finish_count_mismatch_and_an_old_attempt(tmp_path: Path) -> None:
    since = float(int(time.time()))
    rows = _launch([])
    iso, records = _e5_files(tmp_path, rows)
    rec = records / "r.jsonl"
    rows[0]["record"] = str(rec)
    (iso / f"childpaths-{NONCE}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _attempt(rec, 0)
    problems, _ = ai.e5_problems(iso, NONCE, EXPECT, records, since)
    assert any("0 finished session(s), 1 controller(s)" in p for p in problems)
    _attempt(rec, 1, started=since - 3600)
    problems, _ = ai.e5_problems(iso, NONCE, EXPECT, records, since)
    assert any("not a new one" in p for p in problems)


def test_e5_files_refuse_a_missing_proof_or_another_fresh_proof_file(tmp_path: Path) -> None:
    since = float(int(time.time()))
    iso = tmp_path / "iso"
    iso.mkdir()
    problems, _ = ai.e5_problems(iso, NONCE, EXPECT, None, since)
    assert problems == [f"proof file childpaths-{NONCE}.jsonl is missing"]
    (iso / f"childpaths-{NONCE}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in _launch([]))
    )
    (iso / f"childpaths-{'ef' * 16}.jsonl").write_text("{}\n")
    problems, _ = ai.e5_problems(iso, NONCE, EXPECT, None, since)
    assert any("not ours" in p for p in problems)


# --- the other E checks (reads only) ---------------------------------------------


def test_e1_counts_heavy_runs_own_rows(tmp_path: Path) -> None:
    audit = tmp_path / "heavy-lease.jsonl"
    since = 1000.0
    rows = [
        {"event": "take", "pid": 7, "ts": 1001},
        {"event": "release", "pid": 7, "ts": 1002, "result": "ok", "unit": "u"},
        {"event": "take", "pid": 8, "ts": 1001},
        {"event": "take", "pid": 7, "ts": 999},
    ]
    audit.write_text("".join(json.dumps(r) + "\n" for r in rows))
    problems, release = ai.e1_problems(audit, 7, since, payload_ran=True)
    assert problems == [] and release is not None and release["result"] == "ok"
    assert ai.e1_problems(audit, 9, since, payload_ran=True)[0]
    # Refused before a take (require-scope, queue timeout): no rows is clean.
    assert ai.e1_problems(audit, 9, since, payload_ran=False) == ([], None)


def test_e2_reports_pids_still_on_the_iso_home_without_values(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    for pid, env in {
        "11": b"A=1\0HOME=/iso/home\0SECRET=x\0",
        "12": b"HOME=/iso/home2\0",
        "13": b"HOME=/iso/home\0",
    }.items():
        (proc / pid).mkdir(parents=True)
        (proc / pid / "environ").write_bytes(env)
    problems = ai.e2_problems("/iso/home", proc)
    assert problems == [
        "E2: pid 11 still runs with the iso HOME",
        "E2: pid 13 still runs with the iso HOME",
    ]
    assert not any("SECRET" in p for p in problems)


def test_e3_reads_the_release_units_state(tmp_path: Path) -> None:
    unit = heavy_scope.unit_name(0, 42, 1.0)

    def runner(state: str, rc: int = 0):
        def run(argv: list[str], **_: Any) -> Any:
            assert argv[:3] == ["systemctl", "--user", "show"] and argv[-1] == unit
            return subprocess.CompletedProcess(argv, rc, stdout=state + "\n", stderr="")

        return run

    assert ai.e3_problems(unit, runner("inactive")) == []
    assert ai.e3_problems(unit, runner("active"))
    assert ai.e3_problems("evil;unit", runner("inactive"))


def test_e4_finds_a_slot_record_still_naming_heavy_run(tmp_path: Path) -> None:
    (tmp_path / "slot-0.json").write_text(json.dumps({"slot": 0, "pid": 7}))
    (tmp_path / "slot-1.json").write_text("{bad")
    assert ai.e4_problems(tmp_path, 7) == ["E4: slot-0.json still names heavy run pid 7"]
    assert ai.e4_problems(tmp_path, 8) == []


# --- preflight A and the launch wiring (in-process, nothing real launched) --------


class Rig:
    """A host for launch_main: fake /proc (for the launcher and the selector's
    own_cgroup), a fake `lop`, a test HOME, and a recording launcher."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.home = tmp_path / "hosthome"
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

        def fake_run(argv, *, env, pass_fds=()):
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
        return ai.main(
            ["launch", "--since", "base", "--iso-root", self.iso if iso is None else iso, *extra]
        )


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def test_launch_h_runs_heavy_run_require_scope_around_the_shim(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    assert rig.launch("--memory-mb", "3000", "--timeout", "9000") == 0
    (call,) = rig.calls
    argv = call["argv"]
    assert argv[:8] == [
        str(rig.lop),
        "services",
        "heavy",
        "run",
        "--require-scope",
        "--runtime-max",
        "9000",
        "--",
    ]
    assert argv[8:12] == [sys.executable, "-I", str(SCRIPT), "payload"]
    assert argv[argv.index("--iso-root") + 1] == rig.iso
    assert argv[argv.index("--lease-dir") + 1] == str(
        rig.home / ".local-operator" / "run" / "heavy-jobs"
    )
    assert call["env"][ai.RESOLVED_MEMORY_MB_ENV] == "3000"
    assert "PYTHONPATH" not in call["env"] and call["pass_fds"] == ()
    # The selector never gets --memory-mb (its guard sizes from the scope).
    assert "--memory-mb" not in argv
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
    assert ai.RESOLVED_MEMORY_MB_ENV not in rig.calls[0]["env"] or os.environ.get(
        ai.RESOLVED_MEMORY_MB_ENV
    )
    assert "runtime limit: heavy run default" in capsys.readouterr().err


def test_launch_t_runs_the_shim_directly_with_the_lease_fd(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = rig.tmp / "slot-0.lock"
    lock.touch()
    fd = os.open(lock, os.O_RDONLY)
    try:
        rig.set_cgroup(Lease.cgroup(0, 4242))
        monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", f"0:{fd}")
        assert rig.launch() == 0
        (call,) = rig.calls
        assert call["argv"][:4] == [sys.executable, "-I", str(SCRIPT), "payload"]
        assert call["pass_fds"] == (fd,)
        assert call["env"]["LOCAL_OPERATOR_HEAVY_LEASE"] == f"0:{fd}"
    finally:
        os.close(fd)


def _assert_refused(
    rig: Rig, capsys: pytest.CaptureFixture[str], rc: int, needle: str, *, created: bool = False
) -> None:
    assert rc == ai.EXIT_PREFLIGHT
    assert rig.calls == [], "nothing may launch on a refusal"
    assert needle in capsys.readouterr().err
    if not created:
        assert not os.path.lexists(rig.iso)


@pytest.mark.parametrize(
    "iso, needle",
    [
        ("relative/iso", "literal absolute path"),
        ("~/iso", "literal absolute path"),
        ("", "is empty"),
        ("/", "normalised"),
        ("/tmp/../tmp/iso", "normalised"),
        ("/tmp//iso", "normalised"),
        ("/tmp/iso/", "normalised"),
        ("/tmp/./iso", "normalised"),
        (HOSTILE, "literal absolute path"),
        ("/tmp/a\nb", "literal absolute path"),
    ],
)
def test_launch_refuses_an_unsafe_iso_text(
    rig: Rig, capsys: pytest.CaptureFixture[str], iso: str, needle: str
) -> None:
    _assert_refused(rig, capsys, rig.launch(iso=iso), needle)


def test_launch_refuses_an_iso_root_inside_the_checkout_or_host_config(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_refused(rig, capsys, rig.launch(iso=str(REPO_ROOT / "iso")), "inside")
    _assert_refused(
        rig, capsys, rig.launch(iso=str(rig.home / ".local-operator" / "iso")), "inside"
    )
    other = rig.tmp / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(other))
    _assert_refused(rig, capsys, rig.launch(iso=str(other / "sessions" / "x")), "inside")


def test_launch_refuses_a_symlinked_component_or_a_non_empty_root(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    real = rig.tmp / "real"
    real.mkdir()
    (rig.tmp / "link").symlink_to(real)
    _assert_refused(rig, capsys, rig.launch(iso=str(rig.tmp / "link" / "iso")), "symlink")
    full = rig.tmp / "full"
    full.mkdir()
    (full / "old").touch()
    _assert_refused(rig, capsys, rig.launch(iso=str(full)), "absent or empty", created=True)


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
    rig: Rig, capsys: pytest.CaptureFixture[str], extra: tuple, needle: str
) -> None:
    _assert_refused(rig, capsys, rig.launch(*extra), needle)


@pytest.mark.parametrize("extra", [("--memory-mb", "2000"), ("--timeout", "60")])
def test_launch_t_refuses_limits_the_bash_scope_already_fixes(
    rig: Rig, capsys: pytest.CaptureFixture[str], extra: tuple
) -> None:
    rig.set_cgroup(Lease.cgroup(0, 4242))
    _assert_refused(rig, capsys, rig.launch(*extra), "cannot apply")


def test_launch_t_refuses_a_scope_without_a_verifiable_lease(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.set_cgroup(Lease.cgroup(0, 4242))
    _assert_refused(rig, capsys, rig.launch(), "without a verifiable lease")
    monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", "0:987654")
    _assert_refused(rig, capsys, rig.launch(), "without a verifiable lease")


def test_launch_h_refuses_a_preset_marker(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_LEASE", "0:3")
    _assert_refused(rig, capsys, rig.launch(), "outside any heavy scope")


def test_launch_h_refuses_without_lop_or_with_an_old_one(
    rig: Rig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.set_lop_help("usage: lop services heavy run [--runtime-max S]")
    _assert_refused(rig, capsys, rig.launch(), "too old")
    rig.set_lop_help("boom", rc=2)
    _assert_refused(rig, capsys, rig.launch(), "exited 2")
    monkeypatch.setenv("LOP_AFFECTED_LOP", str(rig.tmp / "missing-lop"))
    _assert_refused(rig, capsys, rig.launch(), "never runs without the node's slot")


def test_launch_refuses_without_proc_cgroup(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    (rig.proc / "self" / "cgroup").unlink()
    _assert_refused(rig, capsys, rig.launch(), "cgroup v2")


def test_launch_resume_needs_the_same_runs_marker(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    _assert_refused(rig, capsys, rig.launch("--resume"), "existing iso root")
    os.mkdir(rig.iso, 0o700)
    for name in ("home", "tmp"):
        os.mkdir(os.path.join(rig.iso, name), 0o700)
    head = affected_tests._git_out(REPO_ROOT, "rev-parse", "HEAD")
    marker = {"root": str(REPO_ROOT), "base": "other", "head": head}
    Path(rig.iso, "MARKER").write_text(json.dumps(marker))
    _assert_refused(rig, capsys, rig.launch("--resume"), "same checkout", created=True)
    Path(rig.iso, "MARKER").write_text(json.dumps({**marker, "base": "base"}))
    assert rig.launch("--resume") == 0
    assert rig.calls[0]["argv"][-1] == "--resume"


def test_launch_runs_e_checks_and_fails_closed_on_leftovers(
    rig: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    # A leftover process with the iso HOME after the run: E2 fails the launch.
    pid_dir = rig.proc / "4100777"
    pid_dir.mkdir()
    (pid_dir / "environ").write_bytes(b"HOME=" + rig.iso.encode() + b"/home\0")
    assert rig.launch() == ai.EXIT_REFUSED
    assert "E2: pid 4100777" in capsys.readouterr().err


def test_launch_propagates_the_payload_status(rig: Rig) -> None:
    rig.rc = 1
    assert rig.launch() == 1
    rig.rc = -9
    os.rmdir(os.path.join(rig.iso, "home"))
    os.rmdir(os.path.join(rig.iso, "tmp"))
    assert rig.launch() == 137


# --- the payload shim, for real, under -I (refuses: there is no held lease) ------


def test_payload_refuses_with_78_and_never_execs_the_selector(tmp_path: Path) -> None:
    iso = tmp_path / "iso"
    iso.mkdir(mode=0o700)
    for name in ("home", "tmp"):
        (iso / name).mkdir(mode=0o700)
    argv = ai.payload_argv(
        sys.executable,
        iso=str(iso),
        root=str(REPO_ROOT),
        lease_dir=str(tmp_path / "host" / "run" / "heavy-jobs"),
        since="base",
        head="h",
        launch_id="l",
        resume=False,
    )
    env = {"PATH": os.environ.get("PATH", ""), "LOCAL_OPERATOR_HEAVY_LEASE": "0:3"}
    done = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == ai.EXIT_REFUSED, done.stderr
    assert "no selector started" in done.stderr
    assert (iso / "REFUSED").read_text().strip()
    assert sorted(os.listdir(iso)) == ["REFUSED", "home", "tmp"]


def test_payload_after_attestation_writes_marker_and_execs_the_selector_in_iso_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso = tmp_path / "iso"
    iso.mkdir(mode=0o700)
    for name in ("home", "tmp"):
        (iso / name).mkdir(mode=0o700)
    lease_dir = tmp_path / "host" / "run" / "heavy-jobs"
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
    argv = ai.payload_argv(
        sys.executable,
        iso=str(iso),
        root=str(REPO_ROOT),
        lease_dir=str(lease_dir),
        since="base",
        head="h",
        launch_id="L1",
        resume=False,
    )
    with pytest.raises(Exec):
        ai.main(argv[3:])
    assert seen["attest"] == (lease_dir, "0:5")
    path, exec_argv, env, cwd = seen["exec"]
    assert path == sys.executable and cwd == str(REPO_ROOT)
    # No -I and no --memory-mb for the selector; exactly the resolved interpreter.
    assert exec_argv == [
        sys.executable,
        str(REPO_ROOT / "scripts" / "affected_tests.py"),
        "--since",
        "base",
        "--evidence",
        "--python",
        sys.executable,
    ]
    assert env["HOME"] == f"{iso}/home" and "GH_TOKEN" not in env
    assert "LOCAL_OPERATOR_HEAVY_LEASE" not in env
    marker = json.loads((iso / "MARKER").read_text())
    assert (marker["launch_id"], marker["holder_pid"], marker["slot"]) == ("L1", 4242, 0)
    nonce = marker["nonce"]
    assert env[ai.NONCE_ENV] == nonce and env[ai.PROOF_ENV] == f"{iso}/childpaths-{nonce}.jsonl"
    proof = iso / f"childpaths-{nonce}.jsonl"
    assert proof.read_text() == "" and stat.S_IMODE(proof.stat().st_mode) == 0o600


def test_payload_b4_refuses_a_tampered_iso_root(tmp_path: Path) -> None:
    iso = tmp_path / "iso"
    iso.mkdir(mode=0o700)
    for name in ("home", "tmp"):
        (iso / name).mkdir(mode=0o700)
    ai.check_iso_tree(str(iso), resume=False, root="r", base="b", head="h")
    (iso / "planted").touch()
    with pytest.raises(ai.Refused, match="besides home/tmp"):
        ai.check_iso_tree(str(iso), resume=False, root="r", base="b", head="h")
    (iso / "planted").unlink()
    iso.chmod(0o755)
    with pytest.raises(ai.Refused, match="0700"):
        ai.check_iso_tree(str(iso), resume=False, root="r", base="b", head="h")


# --- signals: same group, ^C ignored, SIGTERM forwarded once -----------------------


def test_run_in_group_ignores_sigint_and_forwards_sigterm() -> None:
    script = (
        "import os, signal, sys, time\n"
        "os.kill(os.getppid(), signal.SIGINT)\n"
        "time.sleep(0.5)\n"
        "sys.exit(3)\n"
    )
    pid, rc = ai.run_in_group([sys.executable, "-c", script], env=dict(os.environ))
    assert rc == 3 and pid > 0
    forward = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, lambda *a: os._exit(42))\n"
        "os.kill(os.getppid(), signal.SIGTERM)\n"
        "time.sleep(30)\n"
    )
    previous = signal.getsignal(signal.SIGTERM)
    _, rc = ai.run_in_group([sys.executable, "-c", forward], env=dict(os.environ))
    assert rc == 42
    assert signal.getsignal(signal.SIGTERM) == previous


# --- the Make recipe: literal data, refusals, unchanged default ----------------------


def _project(tmp_path: Path, *, real_launcher: bool = False) -> tuple[Path, dict[str, str]]:
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "Makefile", proj / "Makefile")
    out = tmp_path / "out"
    out.mkdir()
    (proj / "scripts" / "affected_tests.py").write_text(
        "import json, sys\n"
        f"open({str(out / 'selector.json')!r}, 'w').write(json.dumps(sys.argv))\n"
    )
    if real_launcher:
        shutil.copy(SCRIPT, proj / "scripts" / "affected_isolated.py")
    else:
        (proj / "scripts" / "affected_isolated.py").write_text(
            "import json, sys\n"
            f"open({str(out / 'launcher.json')!r}, 'w').write(json.dumps(sys.argv))\n"
        )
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
    hostile = f"/tmp/iso $HOME;touch {tmp_path}/CANARY\"q'`id`"
    done = _make(proj, env, f"ISOLATED={hostile}", "MEMORY_MB=1;x", "TIMEOUT=$(id)", "RESUME=1")
    assert done.returncode == 0, done.stderr
    argv = json.loads((tmp_path / "out" / "launcher.json").read_text())
    assert argv[1] == "launch"
    assert argv[argv.index("--iso-root") + 1] == hostile
    assert argv[argv.index("--memory-mb") + 1] == "1;x"
    assert argv[argv.index("--timeout") + 1] == "$(id)"
    assert argv[-1] == "--resume"
    assert not (tmp_path / "CANARY").exists() and not (proj / "CANARY").exists()
    assert not (tmp_path / "out" / "selector.json").exists()


def test_make_hostile_isolated_is_refused_by_the_real_launcher_and_nothing_runs(
    tmp_path: Path,
) -> None:
    proj, env = _project(tmp_path, real_launcher=True)
    hostile = f"/tmp/iso $HOME;touch {tmp_path}/CANARY\"q'"
    done = _make(proj, env, f"ISOLATED={hostile}")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refusing ISOLATED=" in done.stderr
    assert not (tmp_path / "CANARY").exists() and not (proj / "CANARY").exists()
    assert not (tmp_path / "out" / "selector.json").exists()
    assert not os.path.lexists("/tmp/iso $HOME")


def test_make_refuses_isolated_with_heavy_0_before_any_launch(tmp_path: Path) -> None:
    proj, env = _project(tmp_path)
    done = _make(proj, env, "ISOLATED=/tmp/x", "HEAVY=0")
    assert done.returncode == 2
    assert "HEAVY=0 is refused" in done.stderr
    assert list((tmp_path / "out").iterdir()) == []


def test_make_without_isolated_runs_todays_recipe_and_ignores_an_exported_one(
    tmp_path: Path,
) -> None:
    proj, env = _project(tmp_path)
    env["ISOLATED"] = "/tmp/from-the-environment"
    env["LOP_AFFECTED_ISO_ROOT"] = "/tmp/stale"
    done = _make(proj, env, "MEMORY_MB=2000")
    assert done.returncode == 0, done.stderr
    argv = json.loads((tmp_path / "out" / "selector.json").read_text())
    assert argv[1:] == ["--since", "", "--evidence", "--memory-mb", "2000"]
    assert not (tmp_path / "out" / "launcher.json").exists()
    dry = subprocess.run(
        ["make", "-n", "test-affected"],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "affected_isolated" not in dry.stdout and "scripts/affected_tests.py" in dry.stdout
