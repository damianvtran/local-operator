#!/usr/bin/env python3
"""`make test-affected ISOLATED=<abs>`: the selector in isolated HOST STATE, under
the node's one heavy slot.

WHY: from its own environment, `scripts/affected_tests.py` either gets the
node's slot (host env: pytest then sees the live HOME, config and credentials)
or a PRIVATE lease dir (isolated env around make: a second lock). Inside a
`lop-heavy-*` scope it does neither (NESTING in affected_tests.py: no `lop`, no
lease dir), so the selector is unchanged and only what runs outside it is new:

  launch   host env. Preflight A refuses (exit 2) before anything is created
           or launched. Then (H) host shell: `lop services heavy run
           --require-scope -- <shim>`; or (T) inside a heavy bash call, whose
           scope already holds the slot: the shim directly, with the inherited
           lease fd. Afterwards the E checks, which only read (E never kills).
  payload  the shim, `python -I` inside the scope, stdlib only (`-I` implies
           `-P`, so nothing from the checkout is importable). Preflight B
           attests the slot is GENUINELY held (`attest_lease`), then execs the
           selector with an environment built from nothing (`iso_env`). Any
           refusal writes `<iso>/REFUSED` and exits 78; no selector starts.

This is HOST-STATE isolation, NOT a filesystem sandbox: absolute paths,
`pwd.getpwuid().pw_dir` and host binaries still reach live files. Nothing here
takes, releases or writes a lease, lock or slot; heavy_lease/heavy_cli/
heavy_scope stay the only authority.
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
from typing import Any, Callable, Mapping, Sequence

#: 2: refused before anything was created or launched (like every other
#: test-affected refusal). 78 (EX_CONFIG): refused in the scope, or an E check failed.
EXIT_PREFLIGHT = 2
EXIT_REFUSED = 78

ISOLATION_LINE = (
    "test-affected: ISOLATED runs the selector in isolated HOST STATE (HOME, "
    "local-operator config, XDG dirs, TMPDIR, credential env) under {iso}; this is "
    "NOT a filesystem sandbox: absolute paths and host binaries still reach live files"
)

#: Every /proc read. A module constant, never an env var or flag: tests patch
#: it in-process, and a real launch cannot redirect what preflight B reads.
PROC = Path("/proc")

# Spelled here (the shim is stdlib only); a unit test pins each to its source.
LEASE_ENV = "LOCAL_OPERATOR_HEAVY_LEASE"
RESOLVED_MEMORY_MB_ENV = "LOCAL_OPERATOR_RESOLVED_MEMORY_MB"
PROOF_ENV = "LOP_AFFECTED_ISOLATED_PROOF"
NONCE_ENV = "LOP_AFFECTED_ISOLATED_NONCE"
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
RUNTIME_MAX_MAX_S = 7 * 24 * 3600  # heavy_scope.RUNTIME_MAX_MAX_S
#: affected_tests.make_child_tmp's fresh private dir, which the selector puts in
#: TMPDIR/TMP/TEMP before pytest starts (short, for AF_UNIX paths).
_SELECTOR_TMP = re.compile(r"/tmp/lt-[A-Za-z0-9_]{8}")
#: heavy_scope.unit_name: built ONLY from integers. `n` (queue off) never matches.
_SCOPE_NAME = re.compile(r"lop-heavy-(\d+)-(\d+)-(\d+)\.scope")
_MARKER = re.compile(r"\s*(\d+):(\d+)\s*")
#: An iso root is typed on a make command line and becomes HOME for a whole
#: run: a closed alphabet, so `$`, `;`, quotes, spaces, `~` or newlines are refused.
_ISO_TEXT = re.compile(r"/[A-Za-z0-9._@+/-]*")
_POSITIVE = re.compile(r"[1-9][0-9]*")
_PROOF_FILE = re.compile(r"childpaths-[0-9a-f]{32}\.jsonl")
#: The only host variables the selector keeps; `iso_env` starts from nothing,
#: so tokens, sockets, the bus, PYTHON*, LOP_*, CMUX_* and LOCAL_OPERATOR_*
#: (the lease marker included) are dropped by construction.
_COPIED = ("PATH", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
MARKER_FILE = "MARKER"
REFUSED_FILE = "REFUSED"


class Refused(Exception):
    """A named refusal."""


def iso_paths(iso: str) -> dict[str, str]:
    home = f"{iso}/home"
    return {
        "HOME": home,
        "LOCAL_OPERATOR_CONFIG_DIR": f"{home}/.local-operator",
        "XDG_CONFIG_HOME": f"{home}/.config",
        "XDG_CACHE_HOME": f"{home}/.cache",
        "XDG_DATA_HOME": f"{home}/.local/share",
        "XDG_STATE_HOME": f"{home}/.local/state",
        **{name: f"{iso}/tmp" for name in _TMP_VARS},
    }


def iso_env(
    iso: str, host: Mapping[str, str], proof: str, nonce: str, *, python: str | None = None
) -> dict[str, str]:
    """The selector's whole environment: an allowlist built from nothing."""
    env = iso_paths(iso)
    env.update(
        {
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
            "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
            PROOF_ENV: proof,
            NONCE_ENV: nonce,
        }
    )
    env.update({name: host[name] for name in _COPIED if name in host})
    # Bare python3 in child scripts should use the selected venv too. Resolving
    # the executable symlink would put the base interpreter's bin first instead.
    if python is not None:
        bindir = os.path.dirname(python)
        path = env.get("PATH", "")
        if path.partition(os.pathsep)[0] != bindir:
            env["PATH"] = bindir + os.pathsep + path if path else bindir
    # The scope's budget, so the selector sizes its guard from it: digits only.
    if re.fullmatch(r"[0-9]+", host.get(RESOLVED_MEMORY_MB_ENV, "")):
        env[RESOLVED_MEMORY_MB_ENV] = host[RESOLVED_MEMORY_MB_ENV]
    return env


# --- preflight B: is the canonical slot GENUINELY held for this launch? ---------


@dataclass(frozen=True)
class Attestation:
    slot: int
    fd: int
    holder_pid: int
    scope: str


def _stat_pids(proc: Path, who: str) -> tuple[int, int]:
    """(pid, ppid) from /proc/<who>/stat; comm may hold spaces or `)`."""
    head, _, rest = (proc / who / "stat").read_text().rpartition(")")
    return int(head.split("(", 1)[0]), int(rest.split()[1])


def ancestors(proc: Path) -> tuple[int, list[int]]:
    """(own pid, strict ancestors nearest first), bounded at 128 hops."""
    own, parent = _stat_pids(proc, "self")
    chain: list[int] = []
    while parent > 0 and len(chain) < 128:
        chain.append(parent)
        try:
            parent = _stat_pids(proc, str(parent))[1]
        except (OSError, ValueError, IndexError):
            break
    return own, chain


def attest_lease(
    lease_dir: Path, marker: str, *, proc: Path | None = None, fdinfo: Path | None = None
) -> Attestation:
    """Prove, READ-ONLY, that this process runs under the held canonical lease.

    An fd to slot-<n>.lock is not a held lock (heavy_lease.inherited_lease
    proves that with a flock, which this shim must never take). Instead:
    a. /proc/self/fdinfo/<fd> shows exactly one held `FLOCK ADVISORY WRITE`
       (fdinfo lists only locks on THAT open description: a separately opened
       fd shows none) whose dev:ino (hex major:minor) equals fstat(fd) and
       stat(slot-<n>.lock), a regular file;
    b. slot-<n>.json names slot n and a pid that is a strict ancestor (never
       this process) AND the kernel's lock owner (flock's owner pid is the
       locker's tgid, and heavy_lease writes the record from that process);
    c. /proc/self/cgroup ENDS in lop-heavy-<n>-<that pid>-<ms>.scope (heavy
       run's own scope in H; the bash tool's, named for the runtime, in T);
    d. `lease_dir` is the host's, passed literally by the launcher.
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
        canonical = os.stat(lock_path, follow_symlinks=False)
    except OSError as exc:
        raise Refused(f"fd {fd} or {lock_path} cannot be read ({exc.strerror})") from None
    if not stat.S_ISREG(canonical.st_mode):
        raise Refused(f"{lock_path} is not a regular file")
    want = (os.major(canonical.st_dev), os.minor(canonical.st_dev), canonical.st_ino)
    if (os.major(held.st_dev), os.minor(held.st_dev), held.st_ino) != want:
        raise Refused(f"fd {fd} is not {lock_path} (device/inode differ)")
    try:
        info = (fdinfo / str(fd)).read_text()
    except OSError as exc:
        raise Refused(f"the fdinfo of fd {fd} cannot be read ({exc.strerror})") from None
    locks = []
    for line in info.splitlines():
        parts = line.split()
        # lock:  1: FLOCK  ADVISORY  WRITE <pid> <maj>:<min>:<ino> <start> <end>
        # A `->` line is a waiter, not a holder.
        if parts[:1] != ["lock:"] or "->" in parts or len(parts) < 7:
            continue
        try:
            maj, minor, ino = parts[6].split(":")
            locks.append((parts[2:5], int(parts[5]), (int(maj, 16), int(minor, 16), int(ino))))
        except ValueError:
            continue
    if len(locks) != 1:
        raise Refused(
            f"fd {fd} holds {len(locks)} locks on its own description; a held slot shows "
            "exactly one (a separately opened fd shows none)"
        )
    kind, lock_pid, ident = locks[0]
    if kind != ["FLOCK", "ADVISORY", "WRITE"]:
        raise Refused(f"fd {fd}'s lock is {' '.join(kind)}, not FLOCK ADVISORY WRITE")
    if ident[2] == want[2] and ident[:2] != want[:2]:
        # fdinfo prints the superblock's device; stat on a btrfs subvolume
        # reports an anonymous one. Unsupported (like macOS), never relaxed.
        raise Refused(
            f"fd {fd}'s lock is on inode {ident[2]} of device {ident[0]}:{ident[1]}, but stat "
            f"says device {want[0]}:{want[1]} (a btrfs subvolume? unsupported)"
        )
    if ident != want:
        raise Refused(f"fd {fd}'s lock is on {ident}, not {lock_path} {want}")

    record_path = lease_dir / f"slot-{slot}.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        holder, record_slot = int(record["pid"]), int(record["slot"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(f"holder record {record_path} is missing or unparsable ({exc})") from None
    if record_slot != slot or holder <= 1:
        raise Refused(f"holder record {record_path} names slot {record_slot} pid {holder}")
    try:
        own, chain = ancestors(proc)
        lines = (proc / "self" / "cgroup").read_text().splitlines()
    except (OSError, ValueError, IndexError) as exc:
        raise Refused(f"cannot read this process's parents or cgroup ({exc})") from None
    if holder == own:
        raise Refused(f"holder pid {holder} is this process, not an ancestor")
    if holder not in chain:
        raise Refused(f"holder pid {holder} is not an ancestor of this process")
    if lock_pid != holder:
        raise Refused(f"the lock was taken by pid {lock_pid}, the holder record names {holder}")
    rel = next((line[3:].strip() for line in lines if line.startswith("0::")), "")
    leaf = rel.rsplit("/", 1)[-1]
    scope = _SCOPE_NAME.fullmatch(leaf)
    if scope is None:
        raise Refused(f"cgroup {rel or '(none)'} does not end in lop-heavy-<slot>-<pid>-<ms>.scope")
    if (int(scope.group(1)), int(scope.group(2))) != (slot, holder):
        raise Refused(f"scope {leaf} is not slot {slot} held by pid {holder}")
    return Attestation(slot=slot, fd=fd, holder_pid=holder, scope=leaf)


# --- E5: every controller and every started worker of THIS launch ---------------


@dataclass
class ProofReport:
    problems: list[str] = field(default_factory=list)
    controllers: int = 0
    workers: int = 0
    #: The progress record each controller named (realpath), for the cross-check.
    records: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Expected:
    paths: Mapping[str, str]
    interpreter: str


def _row_paths(row: Mapping[str, Any]) -> dict[str, Any]:
    paths = row.get("paths")
    return paths if isinstance(paths, dict) else {}


def _path_problems(row: Mapping[str, Any], expect: Expected) -> list[str]:
    who = f"{row.get('kind')} pid {row.get('pid')}"
    paths = _row_paths(row)
    problems = [
        f"{who}: {name} is not the iso path"
        for name, want in expect.paths.items()
        if name not in _TMP_VARS and paths.get(name) != want
    ]
    # TMPDIR/TMP/TEMP: ONE path, either <iso>/tmp or the selector's own fresh
    # /tmp/lt-*; the caller also requires workers to equal their controller.
    tmp = {paths.get(name) for name in _TMP_VARS}
    value = next(iter(tmp)) if len(tmp) == 1 else None
    if not (
        isinstance(value, str)
        and (value == expect.paths["TMPDIR"] or _SELECTOR_TMP.fullmatch(value))
    ):
        problems.append(f"{who}: TMPDIR/TMP/TEMP are not one iso or selector temp path")
    if row.get("executable") != expect.interpreter:
        problems.append(f"{who}: interpreter is not {expect.interpreter}")
    return problems


def verify_proof_rows(
    rows: Sequence[Any], nonce: str, expect: Expected | None = None
) -> ProofReport:
    """Each controller: one `open` and one `close` row. Each gateway a close
    row lists (a crashed worker's replacement is a NEW id): exactly one worker
    row with that controller's pid, handed down AND as its parent. No orphan
    worker rows. Every row carries this launch's nonce (another one: stale).
    With `expect`, every row's paths are the iso ones."""
    report = ProofReport()
    problems = report.problems
    opens: dict[int, dict[str, Any]] = {}
    closes: dict[int, dict[str, Any]] = {}
    workers: list[dict[str, Any]] = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"row {number} is not a JSON object")
        elif row.get("nonce") != nonce:
            problems.append(f"row {number} is from another launch (stale nonce)")
        elif not isinstance(row.get("pid"), int):
            problems.append(f"row {number} has no pid")
        elif row.get("kind") in ("open", "close"):
            table = opens if row["kind"] == "open" else closes
            if row["pid"] in table:
                problems.append(f"controller {row['pid']} has two {row['kind']} rows")
            table[row["pid"]] = row
        elif row.get("kind") == "worker":
            workers.append(row)
        else:
            problems.append(f"row {number} has unknown kind {row.get('kind')!r}")
    for pid in sorted(set(opens) - set(closes)):
        problems.append(f"controller {pid} never closed (killed, or its workers unknown)")
    for pid in sorted(set(closes) - set(opens)):
        problems.append(f"controller {pid} has a close row but no open row")
    claimed: set[int] = set()
    for pid, closed in closes.items():
        gateways = closed.get("gateways")
        if not isinstance(gateways, list) or len(set(map(str, gateways))) != len(gateways):
            problems.append(f"controller {pid}'s close row has no clean gateway list")
            continue
        for gateway in gateways:
            matches = [
                i
                for i, w in enumerate(workers)
                if w.get("workerid") == gateway and w.get("controller_pid") == pid
            ]
            if len(matches) != 1:
                problems.append(
                    f"controller {pid}'s worker {gateway} has {len(matches)} proof rows"
                )
                continue
            worker = workers[matches[0]]
            claimed.add(matches[0])
            if worker.get("ppid") != pid:
                problems.append(f"worker {gateway} of {pid} is not that controller's child")
            parent = _row_paths(opens.get(pid, {}))
            if any(_row_paths(worker).get(v) != parent.get(v) for v in _TMP_VARS):
                problems.append(f"worker {gateway} of {pid} has another TMPDIR than its controller")
    for index, worker in enumerate(workers):
        if index not in claimed:
            problems.append(
                f"worker row {worker.get('workerid')!r} (pid {worker.get('pid')}) was started "
                "by no controller of this launch (orphan)"
            )
    if expect is not None:
        for row in [*opens.values(), *workers]:
            problems.extend(_path_problems(row, expect))
    report.controllers, report.workers = len(opens), len(claimed)
    report.records = [os.path.realpath(str(r.get("record") or "")) for r in opens.values()]
    return report


def new_attempts(record_dir: Path, since: float) -> dict[str, int]:
    """{record (realpath): `finish` rows after its last attempt header} for the
    selector's per-run records whose last attempt started at or after `since`."""
    floor = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(since)))
    found: dict[str, int] = {}
    for path in sorted(record_dir.glob("*.jsonl")) if record_dir.is_dir() else ():
        started, finishes = None, 0
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            kind = entry.get("kind") if isinstance(entry, dict) else None
            if kind == "attempt":
                started, finishes = str(entry.get("started") or ""), 0
            elif kind == "finish":
                finishes += 1
        if started is not None and started >= floor:
            found[os.path.realpath(path)] = finishes
    return found


def e5_problems(
    iso: Path, nonce: str, expect: Expected, record_dir: Path | None, since: float
) -> tuple[list[str], ProofReport]:
    """E5: this launch's proof file only, then the controller count against
    the selector's OWN per-run record. Make never passes `--chunk`, so one
    selector run writes one attempt header and launches at most one controller,
    whose session appends one `finish` row."""
    proof = iso / f"childpaths-{nonce}.jsonl"
    if not (proof.is_file() and not proof.is_symlink()):
        return [f"proof file {proof.name} is missing or not a regular file"], ProofReport()
    problems = [
        f"{other.name} was written during this launch: not ours, refused"
        for other in iso.glob("childpaths-*.jsonl")
        if other.name != proof.name and other.stat().st_mtime >= int(since)
    ]
    rows: list[Any] = []
    for line in proof.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            rows.append(None)
    report = verify_proof_rows(rows, nonce, expect)
    problems += report.problems
    if record_dir is None:
        return problems, report
    attempts = new_attempts(record_dir, since)
    if report.controllers != len(attempts):
        # record_dir is per worktree and branch: a concurrent test-affected run
        # there also writes one. Refused with that reason named (fail closed).
        problems.append(
            f"{report.controllers} controller(s) proven, but the selector's record shows "
            f"{len(attempts)} new run(s): another test-affected run on this worktree/branch, "
            "or a controller that wrote no proof; rerun alone"
        )
    for record in report.records:
        if record not in attempts:
            problems.append(f"a controller names record {record!r}, not a new one of this run")
    for record, finishes in attempts.items():
        if finishes != report.records.count(record):
            problems.append(
                f"record {Path(record).name}: {finishes} finished session(s), "
                f"{report.records.count(record)} controller(s) proven"
            )
    return problems, report


# --- payload (the shim): preflight B, then exec the selector --------------------


def _owned_dir(path: str) -> bool:
    try:
        info = os.lstat(path)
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
    """The iso root holds only what preflight A made: a 0700 dir of ours with
    home/ and tmp/. On a resume, also what an earlier launch of the SAME
    checkout, base and head left (its MARKER says so)."""
    if not (_ISO_TEXT.fullmatch(iso) and _owned_dir(iso)):
        raise Refused(f"iso root {iso!r} is not a directory owned by this user")
    if stat.S_IMODE(os.lstat(iso).st_mode) != 0o700:
        raise Refused("iso root is not mode 0700")
    if not all(_owned_dir(os.path.join(iso, name)) for name in ("home", "tmp")):
        raise Refused("iso home/ or tmp/ is missing or not ours")
    extra = set(os.listdir(iso)) - {"home", "tmp"}
    if not resume:
        if extra:
            raise Refused(f"iso root holds {sorted(extra)} besides home/tmp")
        return
    stray = extra - {MARKER_FILE, REFUSED_FILE}
    if any(not _PROOF_FILE.fullmatch(name) for name in stray):
        raise Refused(f"iso root holds unexpected entries {sorted(stray)}")
    marker = _read_marker(iso) or {}
    if (marker.get("root"), marker.get("base"), marker.get("head")) != (root, base, head):
        raise Refused("RESUME=1 needs this iso root's MARKER for the same checkout, base and head")


def payload_argv(python: str, *values: str, resume: bool = False) -> list[str]:
    """The shim's command line: `values` are --iso-root, --root, --lease-dir,
    --since, --head, --launch-id in that order. `-I`: no PYTHON* variable, user
    site or script-dir import reaches the code that decides whether to exec."""
    iso, root, lease_dir, since, head, launch_id = values
    script = str(Path(root, "scripts", "affected_isolated.py"))
    return [
        python,
        "-I",
        script,
        "payload",
        "--iso-root",
        iso,
        "--root",
        root,
        "--python",
        python,
        "--lease-dir",
        lease_dir,
        "--since",
        since,
        "--head",
        head,
        "--launch-id",
        launch_id,
    ] + (["--resume"] if resume else [])


def payload_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="affected_isolated.py payload")
    for flag in ("--iso-root", "--root", "--python", "--lease-dir", "--since", "--head"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(list(argv))
    iso, selector = args.iso_root, Path(args.root, "scripts", "affected_tests.py")
    try:
        check_iso_tree(iso, resume=args.resume, root=args.root, base=args.since, head=args.head)
        if Path(__file__).resolve().parent.parent != Path(args.root).resolve():
            raise Refused("this shim is not the checkout's own scripts/affected_isolated.py")
        if not (os.path.isabs(args.python) and os.access(args.python, os.X_OK)):
            raise Refused(f"interpreter {args.python} is not an executable absolute path")
        if not selector.is_file():
            raise Refused(f"{selector} is not a regular file")
        lease = attest_lease(Path(args.lease_dir), os.environ.get(LEASE_ENV, ""))
        # A fresh nonce binds every proof row to THIS launch; the file is
        # created here (O_EXCL), so the plugin only ever appends to ours.
        nonce = secrets.token_hex(16)
        proof = os.path.join(iso, f"childpaths-{nonce}.jsonl")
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
        }
        staging = os.path.join(iso, f".{MARKER_FILE}.{nonce}")
        with open(staging, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(marker, sort_keys=True) + "\n")
        os.replace(staging, os.path.join(iso, MARKER_FILE))
    except (Refused, OSError) as exc:
        print(
            f"test-affected: refused in the heavy scope (no selector started): {exc}",
            file=sys.stderr,
        )
        if _owned_dir(iso) and not os.path.islink(os.path.join(iso, REFUSED_FILE)):
            Path(iso, REFUSED_FILE).write_text(f"{exc}\n", encoding="utf-8")
        return EXIT_REFUSED
    print(
        f"test-affected: heavy slot {lease.slot} held by pid {lease.holder_pid} in "
        f"{lease.scope}; selector starts in host-state isolation",
        file=sys.stderr,
        flush=True,
    )
    argv_ = [args.python, str(selector), "--since", args.since, "--evidence", "--python"]
    os.chdir(args.root)
    # No -I for the selector: `import ci_scope` needs scripts/ on sys.path,
    # and the env carries no PYTHON* anyway. The inherited lease fd stays
    # open; the selector's Popen(close_fds) keeps it from pytest. No
    # --memory-mb: the selector sizes its guard from the scope's memory.max.
    os.execve(
        args.python,
        [*argv_, args.python, *(["--resume"] if args.resume else [])],
        iso_env(iso, os.environ, proof, nonce, python=args.python),
    )
    return EXIT_REFUSED  # pragma: no cover - execve does not return


# --- launch (host side): preflight A, the launch, the E checks ------------------


def _selector() -> Any:
    """affected_tests' stdlib helpers (launch mode only, never the shim)."""
    if __package__:
        from . import affected_tests
    else:  # run as a script: scripts/ is sys.path[0]
        import affected_tests
    return affected_tests


def check_iso_root(raw: str, root: Path, env: Mapping[str, str]) -> None:
    """A1 before anything is touched: a literal, normalised absolute path with
    no symlinked component, outside the checkout and the host config."""
    if not raw:
        raise Refused("ISOLATED= is empty")
    if not _ISO_TEXT.fullmatch(raw):
        raise Refused(
            "ISOLATED= must be a literal absolute path of letters, digits and ._@+-/ only "
            "(no ~, $, quotes, spaces or shell syntax)"
        )
    if os.path.normpath(raw) != raw or raw == "/":
        raise Refused("ISOLATED= must be normalised (no //, ., .. or trailing /) and not /")
    parts = raw.split("/")[1:]
    for depth in range(1, len(parts) + 1):
        prefix = "/" + "/".join(parts[:depth])
        if not os.path.lexists(prefix):
            break
        if os.path.islink(prefix):
            raise Refused(f"ISOLATED= {prefix} is a symlink (the iso paths must be literal)")
    home = env.get("HOME") or os.path.expanduser("~")
    configs = (env.get("LOCAL_OPERATOR_CONFIG_DIR", ""), os.path.join(home, ".local-operator"))
    for place in {str(root), *(c for c in configs if c)}:
        for spelled in {place, os.path.realpath(place)}:
            if raw == spelled or raw.startswith(spelled.rstrip("/") + "/"):
                raise Refused(
                    f"ISOLATED= is inside {spelled} (the checkout or the host's "
                    "local-operator config)"
                )


def prepare_iso(raw: str, *, resume: bool, root: str, base: str, head: str) -> None:
    """Last step of A: a fresh 0700 iso root (or the resumable one, checked)."""
    if resume:
        if not _owned_dir(raw):
            raise Refused("RESUME=1 needs the existing iso root of the interrupted run")
        check_iso_tree(raw, resume=True, root=root, base=base, head=head)
        return
    if os.path.lexists(raw):
        if not _owned_dir(raw):
            raise Refused("ISOLATED= exists and is not a directory owned by this user")
        if os.listdir(raw):
            raise Refused("ISOLATED= must be absent or empty (a fresh iso root per run)")
    elif not os.path.isdir(os.path.dirname(raw)):
        raise Refused(f"ISOLATED='s parent {os.path.dirname(raw)} does not exist")
    else:
        os.mkdir(raw, 0o700)
    os.chmod(raw, 0o700)
    for name in ("home", "tmp"):
        os.mkdir(os.path.join(raw, name), 0o700)


def _number(raw: str, name: str, limit: int) -> int | None:
    if raw == "":
        return None
    if not _POSITIVE.fullmatch(raw) or int(raw) > limit:
        raise Refused(f"{name} must be a positive whole number up to {limit} (got {raw!r})")
    return int(raw)


def run_in_group(
    argv: Sequence[str], *, env: Mapping[str, str], pass_fds: Sequence[int] = ()
) -> tuple[int, int]:
    """Run `argv` in OUR process group and wait: (pid, status). A terminal ^C
    reaches the whole tree as today (heavy run forwards it once); this process
    ignores SIGINT and keeps waiting, so the E checks still run after the
    teardown. SIGTERM/SIGHUP sent to the launcher alone are forwarded once."""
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


def e1_problems(
    audit: Path, pid: int, since: float, payload_ran: bool
) -> tuple[list[str], dict[str, Any] | None]:
    """E1 (H only): heavy run's own take/release rows since launch. One of
    each when the payload ran; none, or one of each, when it never did."""
    rows: list[dict[str, Any]] = []
    for candidate in (audit.with_name(audit.name + ".1"), audit):
        try:
            lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            ts = row.get("ts") if isinstance(row, dict) else None
            if isinstance(ts, (int, float)) and ts >= since and row.get("pid") == pid:
                rows.append(row)
    takes = sum(r.get("event") == "take" for r in rows)
    releases = [r for r in rows if r.get("event") == "release"]
    release = releases[-1] if releases else None
    counts = (takes, len(releases))
    if counts != (1, 1) and (payload_ran or counts != (0, 0)):
        return [f"E1: {takes} take / {len(releases)} release rows for heavy run pid {pid}"], release
    return [], release


def e2_problems(iso_home: str, proc: Path | None = None) -> list[str]:
    """E2: no process of this uid still runs with HOME=<iso>/home. Match only:
    environments carry secrets, so nothing is read out or logged but the pid."""
    proc = PROC if proc is None else proc
    needle = b"HOME=" + os.fsencode(iso_home) + b"\0"
    left = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            data = (entry / "environ").read_bytes()
        except OSError:
            continue
        if data.startswith(needle) or b"\0" + needle in data:
            left.append(int(entry.name))
    return [f"E2: pid {pid} still runs with the iso HOME" for pid in sorted(left)]


def e3_problems(unit: str, runner: Callable[..., Any] = subprocess.run) -> list[str]:
    """E3 (H only): the release row's scope is no longer loaded (read-only)."""
    if not _SCOPE_NAME.fullmatch(unit):
        return [f"E3: release row names no lop-heavy scope ({unit!r})"]
    argv = ["systemctl", "--user", "show", "-p", "ActiveState", "--value", unit]
    try:
        done = runner(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"E3: cannot read {unit}'s state ({exc.__class__.__name__})"]
    state = (done.stdout or "").strip()
    if done.returncode != 0 or state != "inactive":
        return [f"E3: {unit} is {state or 'unreadable'}, not inactive"]
    return []


def e4_problems(lease_dir: Path, pid: int) -> list[str]:
    """E4 (H only): no slot record still names heavy run's pid."""
    left = []
    for record in sorted(lease_dir.glob("slot-*.json")):
        try:
            if json.loads(record.read_text(encoding="utf-8")).get("pid") == pid:
                left.append(record.name)
        except (OSError, ValueError, AttributeError):
            continue
    return [f"E4: {name} still names heavy run pid {pid}" for name in left]


def launch_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="affected_isolated.py launch")
    parser.add_argument("--iso-root", required=True)
    parser.add_argument("--since", required=True)
    parser.add_argument("--resume", action="store_true")
    # "" = not given: the Make recipe always passes both, possibly empty.
    parser.add_argument("--memory-mb", default="")
    parser.add_argument("--timeout", default="")
    args = parser.parse_args(list(argv))
    env, iso = dict(os.environ), args.iso_root
    root = Path(__file__).resolve().parent.parent
    try:
        if os.name == "nt" or not (PROC / "self" / "cgroup").is_file():
            raise Refused(
                "ISOLATED= needs Linux /proc and cgroup v2 (macOS/Windows: run without it)"
            )
        check_iso_root(iso, root, env)  # first: nothing about a hostile value is used
        if args.memory_mb == "0":
            # Would become RESOLVED_MEMORY_MB=0: heavy_scope sets NO MemoryMax
            # while the selector re-arms its default guard (an inherited 0 is
            # the caller's guard-off): the opposite of what was asked.
            raise Refused("MEMORY_MB=0 (guard off) cannot be honoured under ISOLATED=")
        memory_mb = _number(args.memory_mb, "MEMORY_MB", 1 << 30)
        timeout = _number(args.timeout, "TIMEOUT", RUNTIME_MAX_MAX_S)
        at = _selector()
        chosen = at.resolve_interpreter(root, None, env)  # abspath rule, never realpath
        if isinstance(chosen, str):
            raise Refused(chosen)
        if not chosen.present:
            raise Refused(f"no interpreter at {chosen.path}: build this checkout's .venv first")
        python = chosen.path
        lease_dir = at.heavy_audit_path(env).parent  # the HOST lease dir, literally
        scope = at.heavy_scope_of(at.own_cgroup())
        head = at._git_out(root, "rev-parse", "HEAD")
        if not head:
            raise Refused("cannot read this checkout's HEAD")
        lop, fd = None, None
        if scope is not None:  # (T): the bash call's scope fixed memory and runtime
            if memory_mb is not None or timeout is not None:
                raise Refused(
                    f"inside {scope}, whose MemoryMax and RuntimeMaxSec the caller already set: "
                    "MEMORY_MB=/TIMEOUT= cannot apply; set memory_mb/timeout on the bash call"
                )
            _, fd, why = at.inherited_lease_fd(env)
            if fd is None:
                raise Refused(f"inside {scope} without a verifiable lease ({why or 'no marker'})")
        else:  # (H)
            if env.get(LEASE_ENV, "").strip():
                raise Refused(f"${LEASE_ENV} is set outside any heavy scope: unprovable holder")
            lop, why = at.find_lop(env, root)
            if lop is None:
                raise Refused(f"{why}; ISOLATED= never runs without the node's slot")
            probe = subprocess.run(
                [lop, "services", "heavy", "run", "--help"],
                env=at.lop_env(env),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=at.HEAVY_PROBE_TIMEOUT,
                check=False,
            )
            if probe.returncode != 0:
                raise Refused(f"`lop services heavy run --help` exited {probe.returncode}")
            if "--require-scope" not in probe.stdout:
                raise Refused("this `lop` has no `services heavy run --require-scope` (too old)")
        prepare_iso(iso, resume=args.resume, root=str(root), base=args.since, head=head)
    except (Refused, OSError, subprocess.SubprocessError) as exc:
        print(f"test-affected: refusing ISOLATED= (nothing launched): {exc}", file=sys.stderr)
        return EXIT_PREFLIGHT

    launch_id = secrets.token_hex(8)
    shim = payload_argv(
        python, iso, str(root), str(lease_dir), args.since, head, launch_id, resume=args.resume
    )
    limit = f"TIMEOUT={timeout}s" if timeout is not None else "heavy run default"
    if lop is None:
        limit = f"the caller's {scope}"
    print(ISOLATION_LINE.format(iso=iso), file=sys.stderr)
    print(f"test-affected: runtime limit: {limit}", file=sys.stderr, flush=True)
    since = float(int(time.time()))
    if lop is not None:
        heavy = [lop, "services", "heavy", "run", "--require-scope"]
        heavy += ["--runtime-max", str(timeout)] if timeout is not None else []
        child_env = at.lop_env(env)
        if memory_mb is not None:  # the scope's MemoryMax only, never the selector's flag
            child_env[RESOLVED_MEMORY_MB_ENV] = str(memory_mb)
        pid, rc = run_in_group([*heavy, "--", *shim], env=child_env)
    else:
        pid, rc = run_in_group(shim, env=env, pass_fds=(fd,) if fd is not None else ())

    problems: list[str] = []
    marker = _read_marker(iso) or {}
    ran = marker.get("launch_id") == launch_id
    if lop is not None:  # E1/E3/E4 are heavy run's; in T the bash call's release owns them
        e1, release = e1_problems(at.heavy_audit_path(env), pid, since, ran)
        problems += e1
        if ran and marker.get("holder_pid") != pid:
            problems.append(f"E1: payload attested holder {marker.get('holder_pid')}, not {pid}")
        if release is not None:
            fields = ("result", "oom_kills", "memory_max_mb", "runtime_max_s")
            print(
                "test-affected: heavy run release: "
                + ", ".join(f"{k} {release.get(k)}" for k in fields),
                file=sys.stderr,
            )
            problems += e3_problems(str(release.get("unit") or ""))
        problems += e4_problems(lease_dir, pid)
    problems += e2_problems(iso_paths(iso)["HOME"])
    if ran:
        e5, report = e5_problems(
            Path(iso),
            str(marker.get("nonce") or ""),
            Expected(iso_paths(iso), python),
            at.record_dir(root),
            since,
        )
        problems += [f"E5: {p}" for p in e5]
        print(
            f"test-affected: child paths: {report.controllers} controller(s), "
            f"{report.workers} worker(s) proven",
            file=sys.stderr,
        )
    elif os.path.isfile(os.path.join(iso, REFUSED_FILE)):
        print("test-affected: the isolated payload refused; no selector ran", file=sys.stderr)
    for problem in problems:
        print(f"test-affected: {problem}", file=sys.stderr)
    if problems:
        return EXIT_REFUSED
    return rc if rc >= 0 else 128 - rc


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    modes = {"payload": payload_main, "launch": launch_main}
    if argv[:1] and argv[0] in modes:
        return modes[argv[0]](argv[1:])
    print("usage: affected_isolated.py launch|payload ...", file=sys.stderr)
    return EXIT_PREFLIGHT


if __name__ == "__main__":
    sys.exit(main())
