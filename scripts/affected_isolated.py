#!/usr/bin/env python3
"""`make test-affected ISOLATED=<abs>`: the selector in isolated HOST STATE, under
the node's one heavy slot.

WHY THIS EXISTS
---------------
`scripts/affected_tests.py` plans the heavy slot from its own environment: the
host env gives it the node's real slot, but pytest then sees the live HOME,
config and credentials; an isolated env around `make` instead sends `lop` to a
PRIVATE lease dir, a second lock. Inside a `lop-heavy-*` scope the selector
takes neither path (NESTING in affected_tests.py: it never calls `lop` and never
reads a lease dir). So the selector is unchanged; only what runs OUTSIDE it is
new, and it is this file, in two modes:

  launch   host env, the Make recipe's interpreter. Preflight A (refusals, exit
           2, before anything is created or launched), then either
           (H) host shell:  `lop services heavy run --require-scope -- <shim>`,
           (T) bash tool:   the command already runs in a `lop-heavy-*` scope
               holding the slot, so the shim is started directly, with the
               inherited lease fd passed down.
           Afterwards the E checks (reads only; E never kills).
  payload  the shim, run with `python -I` inside the scope. Stdlib only and
           self-contained (`-I` implies `-P`: nothing from the checkout is
           importable, and nothing is imported). Preflight B attests that the
           slot is GENUINELY held for this launch (`attest_lease`), then
           `os.execve`s the selector with an environment built from nothing
           (`iso_env`). Any refusal: `<iso>/REFUSED`, exit 78, no selector.

THIS IS HOST-STATE ISOLATION, NOT A FILESYSTEM SANDBOX. HOME, the
local-operator config dir, XDG dirs, TMPDIR and the credential-bearing
environment are replaced; absolute paths, `pwd.getpwuid().pw_dir` and the host
`PATH`'s binaries still reach live files. Tests that need the systemd user bus
skip (its variables are not passed).

Nothing here takes, releases, overrides or writes a lease, a lock or a slot:
heavy_lease, heavy_cli and heavy_scope stay the only authority.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

#: Exit statuses. 2 = refused before anything was created or launched
#: (preflight A, like every other test-affected refusal); 78 (EX_CONFIG) =
#: refused inside the scope (preflight B) or an E check failed.
EXIT_PREFLIGHT = 2
EXIT_REFUSED = 78

#: The one place the isolation is described; printed before launch and quoted
#: by AGENTS.md. The NOT is the point: nobody should read it as a sandbox.
ISOLATION_LINE = (
    "test-affected: ISOLATED runs the selector in isolated HOST STATE (HOME, "
    "local-operator config, XDG dirs, TMPDIR, credential env) under {iso}; this is "
    "NOT a filesystem sandbox: absolute paths and host binaries still reach live files"
)

#: Where every /proc read in this file goes. A module constant, never an
#: environment variable or flag: a test points it at a fake tree in-process,
#: while a real launch has no way to redirect what preflight B reads.
PROC = Path("/proc")

#: local_operator.heavy_lease.HEAVY_LEASE_INHERITED_ENV (spelled here: stdlib only).
LEASE_ENV = "LOCAL_OPERATOR_HEAVY_LEASE"
#: local_operator.heavy_scope's budget variable; affected_tests.RESOLVED_MEMORY_MB_ENV.
RESOLVED_MEMORY_MB_ENV = "LOCAL_OPERATOR_RESOLVED_MEMORY_MB"
#: scripts/pytest_plugins/affected_progress.py PROOF_ENV / NONCE_ENV (pinned by a test).
PROOF_ENV = "LOP_AFFECTED_ISOLATED_PROOF"
NONCE_ENV = "LOP_AFFECTED_ISOLATED_NONCE"
#: affected_progress.PROOF_PATH_VARS: the process-state paths each row reports.
PROOF_PATH_VARS = (
    "HOME",
    "LOCAL_OPERATOR_CONFIG_DIR",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
)
_TMP_VARS = ("TMPDIR", "TMP", "TEMP")
#: The selector replaces TMPDIR/TMP/TEMP with a fresh private short dir
#: (affected_tests.make_child_tmp: `mkdtemp(prefix="lt-", dir="/tmp")`, mode
#: 0700, for AF_UNIX path length) before it starts pytest. That dir is the
#: selector's own, created fresh for this run, never host state; E5 accepts it
#: in place of `<iso>/tmp`, and only when the controller and all its workers
#: agree on it.
_SELECTOR_PRIVATE_TMP = re.compile(r"/tmp/lt-[A-Za-z0-9_]{8}")

#: `lop-heavy-<slot>-<pid>-<epoch ms>.scope`, heavy_scope.unit_name: built ONLY
#: from integers, so the pid in it is the one heavy_scope put there (heavy
#: run's own pid in H, the lop runtime's in T via bash_unit_name). `n` (no
#: slot: queue off) deliberately does not match.
_SCOPE_NAME = re.compile(r"lop-heavy-(\d+)-(\d+)-(\d+)\.scope")
#: The lease marker heavy run / the bash tool export: `<slot>:<fd>`.
_MARKER = re.compile(r"\s*(\d+):(\d+)\s*")
#: An iso root is a literal absolute path from a closed alphabet. WHY so
#: strict: it is typed on a make command line, travels through make and a
#: shell, and becomes HOME for a whole test run; a `$`, `;`, quote, space,
#: `~` or newline in it is a mistake or an attack, never a directory worth
#: supporting.
_ISO_TEXT = re.compile(r"/[A-Za-z0-9._@+/-]*")
_NONCE = re.compile(r"[0-9a-f]{32}")
_POSITIVE = re.compile(r"[1-9][0-9]*")
#: heavy_scope.RUNTIME_MAX_MAX_S: the largest `--runtime-max` heavy run accepts.
RUNTIME_MAX_MAX_S = 7 * 24 * 3600
#: Bound on the parent walk; a real chain is a dozen deep.
_MAX_HOPS = 128

#: The host variables the isolated selector may keep (copied only if present).
#: Everything else, every token, socket, bus, PYTHON*, LOP_*, CMUX_* and
#: LOCAL_OPERATOR_* variable (the lease marker included), is dropped by
#: construction: `iso_env` starts from an empty dict.
_COPIED = ("PATH", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "TZ")

MARKER_FILE = "MARKER"
REFUSED_FILE = "REFUSED"
_FRESH_LAYOUT = frozenset({"home", "tmp"})


class Refused(Exception):
    """A named preflight refusal."""


# --- the isolated environment ------------------------------------------------


def iso_paths(iso: str) -> dict[str, str]:
    """The HOME/config/XDG/TMPDIR values of an iso root, literally."""
    home = f"{iso}/home"
    return {
        "HOME": home,
        "LOCAL_OPERATOR_CONFIG_DIR": f"{home}/.local-operator",
        "XDG_CONFIG_HOME": f"{home}/.config",
        "XDG_CACHE_HOME": f"{home}/.cache",
        "XDG_DATA_HOME": f"{home}/.local/share",
        "XDG_STATE_HOME": f"{home}/.local/state",
        "TMPDIR": f"{iso}/tmp",
        "TMP": f"{iso}/tmp",
        "TEMP": f"{iso}/tmp",
    }


def iso_env(iso: str, host: Mapping[str, str], proof: str, nonce: str) -> dict[str, str]:
    """The selector's whole environment, built from nothing (an allowlist)."""
    env = dict(iso_paths(iso))
    env.update(
        {
            # git: no global/system config, credential helper or prompt.
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
            "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
            PROOF_ENV: proof,
            NONCE_ENV: nonce,
        }
    )
    for name in _COPIED:
        if name in host:
            env[name] = host[name]
    budget = host.get(RESOLVED_MEMORY_MB_ENV, "")
    # The scope's budget, so the selector sizes from it (a number or nothing).
    if re.fullmatch(r"[0-9]+", budget):
        env[RESOLVED_MEMORY_MB_ENV] = budget
    return env


# --- preflight B: is the slot genuinely held for THIS launch? ------------------


@dataclass(frozen=True)
class Attestation:
    slot: int
    fd: int
    holder_pid: int
    scope: str


def parse_fdinfo_locks(text: str) -> list[tuple[str, str, str, int, tuple[int, int, int]]]:
    """The HELD locks in a /proc/<pid>/fdinfo/<fd> text.

    One line per lock on that open file description, kernel format
    `lock:\\t1: FLOCK  ADVISORY  WRITE <pid> <maj>:<min>:<ino> <start> <end>`
    with maj/min in HEX. A `->` line is a WAITER, not a holder: skipped.
    """
    locks = []
    for line in text.splitlines():
        if not line.startswith("lock:") or "->" in line:
            continue
        parts = line.split()
        # ['lock:', '1:', 'FLOCK', 'ADVISORY', 'WRITE', pid, 'maj:min:ino', start, end]
        if len(parts) < 7:
            continue
        try:
            maj, minor, ino = parts[6].split(":")
            ident = (int(maj, 16), int(minor, 16), int(ino, 10))
            pid = int(parts[5])
        except ValueError:
            continue
        locks.append((parts[2], parts[3], parts[4], pid, ident))
    return locks


def _stat_fields(proc: Path, who: str) -> tuple[int, int]:
    """(pid, ppid) from /proc/<who>/stat; the comm field may hold spaces or `)`."""
    text = (proc / who / "stat").read_text()
    head, _, rest = text.rpartition(")")
    fields = rest.split()
    return int(head.split("(", 1)[0]), int(fields[1])


def ancestors(proc: Path) -> tuple[int, list[int]]:
    """(own pid, strict ancestors nearest first) through /proc stat ppid links."""
    own, parent = _stat_fields(proc, "self")
    chain: list[int] = []
    while parent > 0 and len(chain) < _MAX_HOPS:
        chain.append(parent)
        try:
            _, parent = _stat_fields(proc, str(parent))
        except (OSError, ValueError, IndexError):
            break
    return own, chain


def attest_lease(
    lease_dir: Path, marker: str, *, proc: Path | None = None, fdinfo: Path | None = None
) -> Attestation:
    """Prove, read-only, that this process runs under the HELD canonical lease.

    A lock-file identity alone is not enough (heavy_lease.inherited_lease:
    an fd to slot-<n>.lock is not a held lock; its step 4 proves that with a
    flock on the shared description, which this shim must never do). Four
    facts the kernel and admission already publish, all read-only:

    a. /proc/self/fdinfo/<fd> lists exactly one HELD `FLOCK ADVISORY WRITE`
       lock: fdinfo shows only locks on THAT open file description, so a
       separately opened fd to the same file shows none. Its maj:min:ino
       equals fstat(fd) and stat(<lease dir>/slot-<n>.lock) (a regular file,
       not a symlink): the inherited description holds the exclusive flock on
       the canonical slot file right now.
    b. <lease dir>/slot-<n>.json (heavy_lease writes it right after the flock,
       pid = the locker) parses; its slot is n; its pid is a strict ancestor
       of this process (never this process); and it is the pid the kernel
       records as the lock's owner (flock's fl_pid is the locking process).
    c. /proc/self/cgroup's `0::` path ENDS in `lop-heavy-<slot>-<pid>-<ms>.scope`
       with slot = n and pid = the holder: heavy run's own scope in shape H,
       the bash tool's scope named for the runtime pid in shape T.
    d. `lease_dir` is the HOST lease dir, passed literally by the launcher
       (never derived from this process's environment, which is about to be
       replaced).

    Any missing, stale, mismatched or unparsable fact raises Refused.
    """
    proc = PROC if proc is None else proc
    fdinfo = proc / "self" / "fdinfo" if fdinfo is None else fdinfo
    if not lease_dir.is_absolute():
        raise Refused(f"lease dir {lease_dir} is not absolute")
    found = _MARKER.fullmatch(marker)
    if found is None:
        raise Refused(f"${LEASE_ENV} is missing or not <slot>:<fd> (no held slot to run under)")
    slot, fd = int(found.group(1)), int(found.group(2))
    lock_path = lease_dir / f"slot-{slot}.lock"
    try:
        held = os.fstat(fd)
    except OSError:
        raise Refused(f"${LEASE_ENV} names fd {fd}, which is not open here") from None
    try:
        canonical = os.stat(lock_path, follow_symlinks=False)
    except OSError as exc:
        raise Refused(f"{lock_path} cannot be read ({exc.strerror or exc})") from None
    if not stat.S_ISREG(canonical.st_mode):
        raise Refused(f"{lock_path} is not a regular file")
    want = (os.major(canonical.st_dev), os.minor(canonical.st_dev), canonical.st_ino)
    if (os.major(held.st_dev), os.minor(held.st_dev), held.st_ino) != want:
        raise Refused(f"fd {fd} is not {lock_path} (device/inode differ)")
    try:
        info = (fdinfo / str(fd)).read_text()
    except OSError as exc:
        raise Refused(f"fdinfo of fd {fd} cannot be read ({exc.strerror or exc})") from None
    locks = parse_fdinfo_locks(info)
    if len(locks) != 1:
        raise Refused(
            f"fd {fd} holds {len(locks)} locks on its own description; a held slot shows "
            "exactly one (a separately opened fd shows none)"
        )
    kind, advisory, mode, lock_pid, ident = locks[0]
    if (kind, advisory, mode) != ("FLOCK", "ADVISORY", "WRITE"):
        raise Refused(f"fd {fd}'s lock is {kind} {advisory} {mode}, not FLOCK ADVISORY WRITE")
    if ident != want:
        raise Refused(f"fd {fd}'s lock is on {ident}, not {lock_path} {want}")

    record_path = lease_dir / f"slot-{slot}.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        holder = int(record["pid"])
        record_slot = int(record["slot"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(f"holder record {record_path} is missing or unparsable ({exc})") from None
    if record_slot != slot or holder <= 1:
        raise Refused(f"holder record {record_path} names slot {record_slot} pid {holder}")
    try:
        own, chain = ancestors(proc)
    except (OSError, ValueError, IndexError) as exc:
        raise Refused(f"cannot read this process's parent chain ({exc})") from None
    if holder == own:
        raise Refused(f"holder pid {holder} is this process, not an ancestor")
    if holder not in chain:
        raise Refused(f"holder pid {holder} is not an ancestor of this process")
    if lock_pid != holder:
        raise Refused(f"the lock was taken by pid {lock_pid}, the holder record names {holder}")

    try:
        lines = (proc / "self" / "cgroup").read_text().splitlines()
    except OSError as exc:
        raise Refused(f"cannot read this process's cgroup ({exc.strerror or exc})") from None
    rel = next((line[3:].strip() for line in lines if line.startswith("0::")), "")
    leaf = rel.rstrip("/").rsplit("/", 1)[-1]
    scope = _SCOPE_NAME.fullmatch(leaf)
    if scope is None:
        raise Refused(
            f"cgroup {rel or '(none)'} does not end in a lop-heavy-<slot>-<pid>-<ms>.scope"
        )
    if int(scope.group(1)) != slot or int(scope.group(2)) != holder:
        raise Refused(f"scope {leaf} is not slot {slot} held by pid {holder}")
    return Attestation(slot=slot, fd=fd, holder_pid=holder, scope=leaf)


# --- E5: every pytest process of this launch ran in the iso paths ------------


@dataclass
class ProofReport:
    problems: list[str] = field(default_factory=list)
    controllers: int = 0
    workers: int = 0
    #: The progress-record path each controller named (cross-checked by E5).
    records: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Expected:
    """What every proof row's paths must equal."""

    paths: Mapping[str, str]
    interpreter: str
    root: str


def _path_problems(row: Mapping[str, Any], expect: Expected) -> list[str]:
    who = f"{row.get('kind')} pid {row.get('pid')}"
    paths = row.get("paths") if isinstance(row.get("paths"), dict) else {}
    problems = []
    for name, want in expect.paths.items():
        got = paths.get(name)
        if name in _TMP_VARS:
            if got == want or (isinstance(got, str) and _SELECTOR_PRIVATE_TMP.fullmatch(got)):
                continue
        elif got == want:
            continue
        problems.append(f"{who}: {name} is not the iso path")
    if row.get("executable") != expect.interpreter:
        problems.append(f"{who}: interpreter is not {expect.interpreter}")
    package = row.get("package")
    real_root = os.path.realpath(expect.root)
    if not (isinstance(package, str) and os.path.realpath(package).startswith(real_root + os.sep)):
        problems.append(f"{who}: local_operator is not imported from this checkout")
    return problems


def verify_proof_rows(
    rows: Sequence[Any], nonce: str, expect: Expected | None = None
) -> ProofReport:
    """E5 over one launch's rows: EVERY controller and EVERY started worker.

    Passes only when each controller has one `open` and one `close` row; every
    gateway id a controller's close row lists has exactly one worker row with
    that controller's pid (handed down AND as the parent pid) and this nonce;
    there is no worker row no controller started (an orphan); and, with
    `expect`, every row's paths are the iso ones. xdist replaces a crashed
    worker under a NEW gateway id, so a replacement is just one more id that
    needs its own row. A row with another nonce is from another launch: stale.
    """
    report = ProofReport()
    problems = report.problems
    opens: dict[int, dict] = {}
    closes: dict[int, dict] = {}
    workers: list[dict] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"row {index + 1} is not a JSON object")
            continue
        if row.get("nonce") != nonce:
            problems.append(f"row {index + 1} is from another launch (stale nonce)")
            continue
        kind, pid = row.get("kind"), row.get("pid")
        if not isinstance(pid, int):
            problems.append(f"row {index + 1} has no pid")
            continue
        if kind in ("open", "close"):
            table = opens if kind == "open" else closes
            if pid in table:
                problems.append(f"controller {pid} has two {kind} rows")
            table[pid] = row
        elif kind == "worker":
            workers.append(row)
        else:
            problems.append(f"row {index + 1} has unknown kind {kind!r}")
    for pid in sorted(set(opens) | set(closes)):
        if pid not in opens:
            problems.append(f"controller {pid} has a close row but no open row")
        if pid not in closes:
            problems.append(f"controller {pid} never closed (killed, or its workers unknown)")
    claimed: set[int] = set()
    for pid, closed in closes.items():
        gateways = closed.get("gateways")
        if not isinstance(gateways, list) or not all(isinstance(g, str) for g in gateways):
            problems.append(f"controller {pid}'s close row has no gateway list")
            continue
        if len(set(gateways)) != len(gateways):
            problems.append(f"controller {pid} lists a gateway twice")
        for gateway in gateways:
            matches = [
                i
                for i, w in enumerate(workers)
                if w.get("workerid") == gateway and w.get("controller_pid") == pid
            ]
            if len(matches) != 1:
                problems.append(
                    f"controller {pid}'s worker {gateway} has {len(matches)} proof rows, not 1"
                )
                continue
            worker = workers[matches[0]]
            claimed.add(matches[0])
            if worker.get("ppid") != pid:
                problems.append(f"worker {gateway} of {pid} is not that controller's child")
            parent = opens.get(pid)
            if parent is not None:
                mine = {v: (worker.get("paths") or {}).get(v) for v in _TMP_VARS}
                theirs = {v: (parent.get("paths") or {}).get(v) for v in _TMP_VARS}
                if mine != theirs:
                    problems.append(
                        f"worker {gateway} of {pid} has another TMPDIR than its controller"
                    )
    for index, worker in enumerate(workers):
        if index not in claimed:
            problems.append(
                f"worker row {worker.get('workerid')!r} (pid {worker.get('pid')}) was started "
                "by no controller of this launch (orphan)"
            )
    if expect is not None:
        for row in [*opens.values(), *workers]:
            problems.extend(_path_problems(row, expect))
    report.controllers = len(opens)
    report.workers = len(claimed)
    report.records = [os.path.realpath(str(r.get("record") or "")) for r in opens.values()]
    return report


def read_proof(path: Path) -> list[Any]:
    """The rows of a proof file; an unparsable line becomes None (a problem)."""
    rows: list[Any] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            rows.append(None)
    return rows


#: affected_tests.start_attempt's `started` format.
_ATTEMPT_TIME = "%Y-%m-%dT%H:%M:%SZ"


def new_attempts(record_dir: Path, since: float) -> dict[str, int]:
    """{record file: `finish` rows after its last attempt} for attempts started
    at or after `since`: the selector's OWN per-run record (one attempt header
    per selector run, one `finish` row per pytest session that ended)."""
    floor = time.strftime(_ATTEMPT_TIME, time.gmtime(int(since)))
    found: dict[str, int] = {}
    try:
        candidates = sorted(record_dir.glob("*.jsonl"))
    except OSError:
        return found
    for path in candidates:
        try:
            if path.stat().st_mtime < int(since):
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        started: str | None = None
        finishes = 0
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            if entry.get("kind") == "attempt":
                started, finishes = str(entry.get("started") or ""), 0
            elif entry.get("kind") == "finish":
                finishes += 1
        if started is not None and started >= floor:
            found[os.path.realpath(path)] = finishes
    return found


def e5_problems(
    iso: Path,
    nonce: str,
    expect: Expected,
    record_dir: Path | None,
    since: float,
) -> tuple[list[str], ProofReport]:
    """E5 for one launch: its proof file, no stray file, and the record cross-check.

    Independent count: Make never passes `--chunk`, so one selector run
    launches at most ONE pytest controller, and the selector writes one
    attempt header into its per-run record before it does (`start_attempt`),
    and each ended session appends one `finish` row. So the controllers
    proven here must equal the new attempt headers, each controller must name
    one of those record files, and each file's `finish` rows must equal the
    controllers naming it.
    """
    problems: list[str] = []
    proof = iso / f"childpaths-{nonce}.jsonl"
    try:
        info = os.stat(proof, follow_symlinks=False)
    except OSError:
        return [f"proof file {proof.name} is missing"], ProofReport()
    if not stat.S_ISREG(info.st_mode):
        return [f"proof file {proof.name} is not a regular file"], ProofReport()
    for other in iso.glob("childpaths-*.jsonl"):
        if other.name != proof.name:
            try:
                fresh = other.stat().st_mtime >= int(since)
            except OSError:
                fresh = True
            if fresh:
                problems.append(f"{other.name} was written during this launch: not ours, refused")
    report = verify_proof_rows(read_proof(proof), nonce, expect)
    problems.extend(report.problems)
    if record_dir is not None:
        attempts = new_attempts(record_dir, since)
        if report.controllers != len(attempts):
            problems.append(
                f"{report.controllers} controller(s) proven, but the selector's record shows "
                f"{len(attempts)} new run(s)"
            )
        for record in report.records:
            if record not in attempts:
                problems.append(f"a controller names record {record!r}, not a new one of this run")
        for record, finishes in attempts.items():
            naming = report.records.count(record)
            if finishes != naming:
                problems.append(
                    f"record {Path(record).name}: {finishes} finished session(s), "
                    f"{naming} controller(s) proven"
                )
    return problems, report


# --- payload (shim): preflight B, then exec the selector ------------------------


def _iso_is_ours(iso: str) -> bool:
    try:
        info = os.lstat(iso)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()


def _read_marker(iso: str) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(iso, MARKER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def check_iso_tree(iso: str, *, resume: bool, root: str, base: str, head: str) -> None:
    """B4: the iso root still holds only what preflight A made (or, on a
    resume, what an earlier launch of the same root/base/head left)."""
    if not _ISO_TEXT.fullmatch(iso) or not _iso_is_ours(iso):
        raise Refused(f"iso root {iso!r} is not a directory owned by this user")
    if stat.S_IMODE(os.lstat(iso).st_mode) != 0o700:
        raise Refused("iso root is not mode 0700")
    entries = set(os.listdir(iso))
    for name in ("home", "tmp"):
        if not _iso_is_ours(os.path.join(iso, name)):
            raise Refused(f"iso {name} dir is missing or not ours")
    if not resume:
        if entries != _FRESH_LAYOUT:
            raise Refused(f"iso root holds {sorted(entries - _FRESH_LAYOUT)} besides home/tmp")
        return
    allowed = {*_FRESH_LAYOUT, MARKER_FILE, REFUSED_FILE}
    stray = [
        e
        for e in entries
        if e not in allowed and not re.fullmatch(r"childpaths-[0-9a-f]{32}\.jsonl", e)
    ]
    if stray:
        raise Refused(f"iso root holds unexpected entries {sorted(stray)}")
    marker = _read_marker(iso)
    if marker is None or (marker.get("root"), marker.get("base"), marker.get("head")) != (
        root,
        base,
        head,
    ):
        raise Refused("RESUME=1 needs this iso root's MARKER for the same checkout, base and head")


def _refuse_payload(iso: str, reason: str) -> int:
    print(
        f"test-affected: refused inside the heavy scope (no selector started): {reason}",
        file=sys.stderr,
    )
    if _iso_is_ours(iso) and not os.path.islink(os.path.join(iso, REFUSED_FILE)):
        try:
            with open(os.path.join(iso, REFUSED_FILE), "w", encoding="utf-8") as fh:
                fh.write(reason + "\n")
        except OSError:
            pass
    return EXIT_REFUSED


def _payload_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="affected_isolated.py payload")
    for name in (
        "--iso-root",
        "--root",
        "--python",
        "--lease-dir",
        "--since",
        "--head",
        "--launch-id",
    ):
        parser.add_argument(name, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def payload_argv(
    python: str,
    *,
    iso: str,
    root: str,
    lease_dir: str,
    since: str,
    head: str,
    launch_id: str,
    resume: bool,
) -> list[str]:
    """The shim's command line. `-I`: no PYTHON* variable, user site or
    script-dir import can reach the code that decides whether to exec."""
    argv = [python, "-I", str(Path(root, "scripts", "affected_isolated.py")), "payload"]
    argv += ["--iso-root", iso, "--root", root, "--python", python, "--lease-dir", lease_dir]
    argv += ["--since", since, "--head", head, "--launch-id", launch_id]
    return argv + (["--resume"] if resume else [])


def payload_main(argv: Sequence[str]) -> int:
    args = _payload_parser().parse_args(list(argv))
    iso = args.iso_root
    try:
        check_iso_tree(iso, resume=args.resume, root=args.root, base=args.since, head=args.head)
        # B3: exactly the interpreter A resolved, and this checkout's selector.
        selector = Path(args.root, "scripts", "affected_tests.py")
        if Path(__file__).resolve().parent.parent != Path(args.root).resolve():
            raise Refused("this shim is not the checkout's own scripts/affected_isolated.py")
        if not (os.path.isabs(args.python) and os.access(args.python, os.X_OK)):
            raise Refused(f"interpreter {args.python} is not an executable absolute path")
        if not selector.is_file():
            raise Refused(f"{selector} is not a regular file")
        lease = attest_lease(Path(args.lease_dir), os.environ.get(LEASE_ENV, ""))
    except Refused as exc:
        return _refuse_payload(iso, str(exc))

    # A fresh nonce per launch binds every proof row to THIS launch: rows from
    # an earlier launch (or a stray writer) carry another one and are refused.
    nonce = secrets.token_hex(16)
    proof = os.path.join(iso, f"childpaths-{nonce}.jsonl")
    try:
        os.close(os.open(proof, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        marker = {
            "launch_id": args.launch_id,
            "root": args.root,
            "base": args.since,
            "head": args.head,
            "slot": lease.slot,
            "scope": lease.scope,
            "holder_pid": lease.holder_pid,
            "nonce": nonce,
            "interpreter": args.python,
            "shim_pid": os.getpid(),
        }
        staging = os.path.join(iso, f".{MARKER_FILE}.{nonce}")
        with open(staging, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(marker, sort_keys=True) + "\n")
        os.replace(staging, os.path.join(iso, MARKER_FILE))
    except OSError as exc:
        return _refuse_payload(iso, f"cannot write the launch marker ({exc.strerror or exc})")
    print(
        f"test-affected: isolated payload: heavy slot {lease.slot} held by pid "
        f"{lease.holder_pid} in {lease.scope}; selector starts in host-state isolation",
        file=sys.stderr,
        flush=True,
    )
    env = iso_env(iso, os.environ, proof, nonce)
    selector_argv = [args.python, str(selector), "--since", args.since, "--evidence"]
    selector_argv += ["--python", args.python] + (["--resume"] if args.resume else [])
    os.chdir(args.root)
    # No -I for the selector: `import ci_scope` needs scripts/ on sys.path
    # (affected_tests.py's header); the env carries no PYTHON* anyway. The
    # inherited lease fd stays open (inheritable); the selector's Popen closes
    # it for its children.
    os.execve(args.python, selector_argv, env)
    return EXIT_REFUSED  # pragma: no cover - execve does not return


# --- launch (host side): preflight A, launch, E checks --------------------------


def _selector() -> Any:
    """affected_tests, for its stdlib helpers (launch mode only, never the shim)."""
    if __package__:
        from . import affected_tests
    else:  # run as a script: scripts/ is sys.path[0]
        import affected_tests
    return affected_tests


def iso_text_problem(raw: str) -> str | None:
    """Syntax only: an absolute, normalised path from a closed alphabet."""
    if not raw:
        return "ISOLATED= is empty"
    if not _ISO_TEXT.fullmatch(raw):
        return (
            "ISOLATED= must be a literal absolute path of letters, digits and ._@+-/ only "
            "(no ~, $, quotes, spaces or shell syntax)"
        )
    if os.path.normpath(raw) != raw or raw == "/":
        return "ISOLATED= must be normalised (no //, ., .. or trailing /) and not /"
    return None


def _inside(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def iso_location_problem(raw: str, *, root: Path, host_config: Iterable[str]) -> str | None:
    """Where an iso root may not be: under a symlink, the checkout or host config."""
    parts = raw.split("/")[1:]
    for depth in range(1, len(parts) + 1):
        prefix = "/" + "/".join(parts[:depth])
        try:
            if stat.S_ISLNK(os.lstat(prefix).st_mode):
                return f"ISOLATED= {prefix} is a symlink (the iso paths must be literal)"
        except FileNotFoundError:
            break
        except OSError as exc:
            return f"ISOLATED= {prefix} cannot be checked ({exc.strerror or exc})"
    forbidden = {str(root), os.path.realpath(root)}
    for config in host_config:
        if config:
            forbidden |= {config, os.path.realpath(config)}
    for place in sorted(forbidden):
        if _inside(raw, place):
            return f"ISOLATED= is inside {place} (the checkout or the host's local-operator config)"
    return None


def host_config_dirs(env: Mapping[str, str]) -> list[str]:
    home = env.get("HOME") or os.path.expanduser("~")
    return [env.get("LOCAL_OPERATOR_CONFIG_DIR", ""), os.path.join(home, ".local-operator")]


def prepare_iso(raw: str, *, resume: bool, root: str, base: str, head: str) -> None:
    """Create a fresh 0700 iso root (or accept a resumable one). Last step of A."""
    if resume:
        if not _iso_is_ours(raw):
            raise Refused("RESUME=1 needs the existing iso root of the interrupted run")
        check_iso_tree(raw, resume=True, root=root, base=base, head=head)
        return
    if os.path.lexists(raw):
        if not _iso_is_ours(raw) or os.path.islink(raw):
            raise Refused("ISOLATED= exists and is not a directory owned by this user")
        if os.listdir(raw):
            raise Refused("ISOLATED= must be absent or empty (a fresh iso root per run)")
    else:
        parent = os.path.dirname(raw)
        if not os.path.isdir(parent):
            raise Refused(f"ISOLATED='s parent {parent} does not exist")
        os.mkdir(raw, 0o700)
    os.chmod(raw, 0o700)
    for name in ("home", "tmp"):
        os.mkdir(os.path.join(raw, name), 0o700)


def require_scope_supported(lop: str, env: Mapping[str, str], timeout: float) -> str:
    """'' when `lop services heavy run --help` exits 0 and lists --require-scope."""
    try:
        done = subprocess.run(
            [lop, "services", "heavy", "run", "--help"],
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"`lop services heavy run --help` failed ({exc.__class__.__name__})"
    if done.returncode != 0:
        return f"`lop services heavy run --help` exited {done.returncode}"
    if "--require-scope" not in done.stdout:
        return "this `lop` has no `services heavy run --require-scope` (too old); update it"
    return ""


def _number(raw: str, name: str, limit: int | None = None) -> int | None:
    if raw == "":
        return None
    if not _POSITIVE.fullmatch(raw) or (limit is not None and int(raw) > limit):
        bound = f" up to {limit}" if limit else ""
        raise Refused(f"{name} must be a positive whole number{bound} (got {raw!r})")
    return int(raw)


def run_in_group(
    argv: Sequence[str], *, env: Mapping[str, str], pass_fds: Sequence[int] = ()
) -> tuple[int, int]:
    """Run `argv` in OUR process group and wait for it; (pid, status).

    Same group (no new session): a terminal ^C reaches the whole tree exactly
    as today, and heavy run forwards it once. This process ignores SIGINT and
    keeps waiting, so the E checks still run after teardown; SIGTERM/SIGHUP
    sent to this launcher alone are forwarded once to the child.
    """
    proc = subprocess.Popen(list(argv), env=dict(env), pass_fds=tuple(pass_fds))
    forwarded: set[int] = set()

    def forward(signum: int, _frame: object) -> None:
        if signum not in forwarded and proc.returncode is None:
            forwarded.add(signum)
            try:
                os.kill(proc.pid, signum)
            except OSError:
                pass

    previous = {
        signal.SIGINT: signal.signal(signal.SIGINT, signal.SIG_IGN),
        signal.SIGTERM: signal.signal(signal.SIGTERM, forward),
        signal.SIGHUP: signal.signal(signal.SIGHUP, forward),
    }
    try:
        status = proc.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return proc.pid, status


def _audit_rows(path: Path, pid: int, since: float) -> list[dict[str, Any]]:
    rows = []
    for candidate in (path.with_name(path.name + ".1"), path):
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            ts = row.get("ts") if isinstance(row, dict) else None
            if isinstance(ts, (int, float)) and ts >= since and row.get("pid") == pid:
                rows.append(row)
    return rows


def e1_problems(
    audit: Path, pid: int, since: float, payload_ran: bool
) -> tuple[list[str], dict | None]:
    """E1 (H): heavy run's own take/release rows. One of each when the payload
    ran; none, or one of each, when it was refused before the selector."""
    rows = _audit_rows(audit, pid, since)
    takes = [r for r in rows if r.get("event") == "take"]
    releases = [r for r in rows if r.get("event") == "release"]
    release = releases[-1] if releases else None
    if payload_ran and (len(takes), len(releases)) != (1, 1):
        return [
            f"E1: {len(takes)} take / {len(releases)} release rows for heavy run pid {pid}, not 1/1"
        ], release
    if len(takes) != len(releases) or len(takes) > 1:
        return [
            f"E1: {len(takes)} take / {len(releases)} release rows for heavy run pid {pid}"
        ], release
    return [], release


def e2_problems(iso_home: str, proc: Path | None = None) -> list[str]:
    """E2: no process of this uid still runs with HOME=<iso>/home. Match only:
    environments carry secrets, so neither values nor command lines are read
    out or logged; a match names its pid."""
    proc = PROC if proc is None else proc
    needle = b"HOME=" + os.fsencode(iso_home) + b"\0"
    me, uid = os.getpid(), os.getuid()
    left = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            data = (entry / "environ").read_bytes()
        except OSError:
            continue
        if data.startswith(needle) or b"\0" + needle in data:
            left.append(entry.name)
    return [f"E2: pid {pid} still runs with the iso HOME" for pid in sorted(left, key=int)]


def e3_problems(unit: str, runner: Callable[..., Any] = subprocess.run) -> list[str]:
    """E3 (H): the release row's scope is no longer loaded (read-only `show`)."""
    if not _SCOPE_NAME.fullmatch(unit):
        return [f"E3: release row names no lop-heavy scope ({unit!r})"]
    try:
        done = runner(
            ["systemctl", "--user", "show", "-p", "ActiveState", "--value", unit],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"E3: cannot read {unit}'s state ({exc.__class__.__name__})"]
    state = (done.stdout or "").strip()
    if done.returncode != 0 or state != "inactive":
        return [f"E3: {unit} is {state or 'unreadable'}, not inactive"]
    return []


def e4_problems(lease_dir: Path, pid: int) -> list[str]:
    """E4 (H): no slot record still names heavy run's pid."""
    left = []
    for record in sorted(lease_dir.glob("slot-*.json")):
        try:
            if json.loads(record.read_text(encoding="utf-8")).get("pid") == pid:
                left.append(record.name)
        except (OSError, ValueError, AttributeError):
            continue
    return [f"E4: {name} still names heavy run pid {pid}" for name in left]


def _launch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="affected_isolated.py launch")
    parser.add_argument("--iso-root", required=True)
    parser.add_argument("--since", required=True)
    parser.add_argument("--resume", action="store_true")
    # Empty = not given (the Make recipe always passes both, possibly empty).
    parser.add_argument("--memory-mb", default="")
    parser.add_argument("--timeout", default="")
    return parser


def launch_main(argv: Sequence[str]) -> int:
    args = _launch_parser().parse_args(list(argv))
    env = dict(os.environ)
    root = Path(__file__).resolve().parent.parent
    try:
        # A5: Linux with cgroup v2 only; the non-isolated path is unchanged.
        if os.name == "nt" or not (PROC / "self" / "cgroup").is_file():
            raise Refused(
                "ISOLATED= needs Linux /proc and cgroup v2 (macOS/Windows: run without it)"
            )
        # A1 (syntax and location first: nothing about a hostile value is used).
        iso = args.iso_root
        problem = iso_text_problem(iso) or iso_location_problem(
            iso, root=root, host_config=host_config_dirs(env)
        )
        if problem:
            raise Refused(problem)
        if args.memory_mb == "0":
            # Today MEMORY_MB=0 turns the guard off. Here it would become
            # RESOLVED_MEMORY_MB=0: heavy_scope then sets NO MemoryMax while
            # the selector re-arms its default guard (an inherited 0 is the
            # caller's guard-off, not this run's choice): the opposite of what
            # was asked, so it is refused rather than reinterpreted.
            raise Refused("MEMORY_MB=0 (guard off) cannot be honoured under ISOLATED=")
        memory_mb = _number(args.memory_mb, "MEMORY_MB")
        timeout = _number(args.timeout, "TIMEOUT", RUNTIME_MAX_MAX_S)
        at = _selector()
        # A2: the selector's own interpreter rule (abspath, never realpath).
        chosen = at.resolve_interpreter(root, None, env)
        if isinstance(chosen, str):
            raise Refused(chosen)
        if not chosen.present:
            raise Refused(f"no interpreter at {chosen.path}: build this checkout's .venv first")
        python = chosen.path
        lease_dir = at.heavy_audit_path(env).parent  # d: the HOST lease dir, literally
        scope = at.heavy_scope_of(at.own_cgroup())
        head = at._git_out(root, "rev-parse", "HEAD").strip()
        if not head:
            raise Refused("cannot read this checkout's HEAD")
        if scope is not None:
            # (T): the bash tool's scope already fixes memory and runtime.
            if memory_mb is not None or timeout is not None:
                raise Refused(
                    f"inside {scope}, whose MemoryMax and RuntimeMaxSec the caller already set: "
                    "MEMORY_MB=/TIMEOUT= cannot apply; set memory_mb/timeout on the bash call"
                )
            slot, fd, why = at.inherited_lease_fd(env)
            if fd is None:
                raise Refused(f"inside {scope} without a verifiable lease ({why or 'no marker'})")
            lop = None
        else:
            if env.get(LEASE_ENV, "").strip():
                raise Refused(
                    f"${LEASE_ENV} is set outside any heavy scope: its holder cannot be proven"
                )
            lop, why = at.find_lop(env, root)
            if lop is None:
                raise Refused(f"{why}; ISOLATED= never runs without the node's slot")
            why = require_scope_supported(lop, at.lop_env(env), at.HEAVY_PROBE_TIMEOUT)
            if why:
                raise Refused(why)
            fd = None
        prepare_iso(iso, resume=args.resume, root=str(root), base=args.since, head=head)
    except (Refused, OSError) as exc:
        print(f"test-affected: refusing ISOLATED= (nothing launched): {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT

    launch_id = secrets.token_hex(8)
    shim = payload_argv(
        python,
        iso=iso,
        root=str(root),
        lease_dir=str(lease_dir),
        since=args.since,
        head=head,
        launch_id=launch_id,
        resume=args.resume,
    )
    print(ISOLATION_LINE.format(iso=iso), file=sys.stderr)
    runtime = f"TIMEOUT={timeout}s" if timeout is not None else "heavy run default"
    if lop is None:
        runtime = f"the caller's {scope}"
    print(f"test-affected: runtime limit: {runtime}", file=sys.stderr, flush=True)
    since = float(int(time.time()))
    if lop is not None:
        argv = [lop, "services", "heavy", "run", "--require-scope"]
        argv += ["--runtime-max", str(timeout)] if timeout is not None else []
        child_env = at.lop_env(env)
        if memory_mb is not None:
            # The scope's MemoryMax only; the selector sizes its guard from
            # the scope's memory.max (0.9x), so it always sits below it.
            child_env[RESOLVED_MEMORY_MB_ENV] = str(memory_mb)
        pid, rc = run_in_group([*argv, "--", *shim], env=child_env)
    else:
        assert fd is not None
        pid, rc = run_in_group(shim, env=env, pass_fds=(fd,))

    problems: list[str] = []
    marker = _read_marker(iso)
    ran = marker is not None and marker.get("launch_id") == launch_id
    if not ran and os.path.isfile(os.path.join(iso, REFUSED_FILE)):
        print("test-affected: the isolated payload refused; no selector ran", file=sys.stderr)
    if lop is not None:
        e1, release = e1_problems(at.heavy_audit_path(env), pid, since, ran)
        problems += e1
        if ran and marker is not None and marker.get("holder_pid") != pid:
            problems.append(
                f"E1: the payload attested holder {marker.get('holder_pid')}, not heavy run {pid}"
            )
        if release is not None:
            print(
                "test-affected: heavy run release: result {result}, oom_kills {oom}, "
                "memory_max_mb {mem}, runtime_max_s {rt}".format(
                    result=release.get("result"),
                    oom=release.get("oom_kills"),
                    mem=release.get("memory_max_mb"),
                    rt=release.get("runtime_max_s"),
                ),
                file=sys.stderr,
            )
            problems += e3_problems(str(release.get("unit") or ""))
        problems += e4_problems(lease_dir, pid)
    problems += e2_problems(iso_paths(iso)["HOME"])
    if ran and marker is not None:
        expect = Expected(paths=iso_paths(iso), interpreter=python, root=str(root))
        e5, report = e5_problems(
            Path(iso), str(marker.get("nonce") or ""), expect, at.record_dir(root), since
        )
        problems += [f"E5: {p}" for p in e5]
        print(
            f"test-affected: child paths: {report.controllers} controller(s), "
            f"{report.workers} worker(s) proven in the iso paths",
            file=sys.stderr,
        )
    for problem in problems:
        print(f"test-affected: {problem}", file=sys.stderr)
    if problems:
        return EXIT_REFUSED
    return rc if rc >= 0 else 128 - rc


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["payload"]:
        return payload_main(argv[1:])
    if argv[:1] == ["launch"]:
        return launch_main(argv[1:])
    print("usage: affected_isolated.py launch|payload ...", file=sys.stderr)
    return EXIT_PREFLIGHT


if __name__ == "__main__":
    sys.exit(main())
