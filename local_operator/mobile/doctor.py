"""`lop mobile doctor`: one read-only, redacted diagnosis of phone access.

WHY THIS EXISTS. Diagnosing a teammate's "Asleep / Not answering" phone took
shell commands (`curl` the health route, `lsof` the daemon, `grep` its logs)
that a non-technical user cannot run, and that an agent cannot even SEND over
Team Bridge: Radient's WAF refuses message bodies carrying `curl`/`lsof`/`grep`.
This module answers the same questions in one step, and the same JSON is served
to the desktop's "Copy diagnostics" button (`GET /v1/desktop/mobile/doctor`).

CONSTRAINTS, each load-bearing:

* READ-ONLY. Nothing here starts, stops, repairs or writes anything — not the
  daemon, not the tunnel, not the credential store. Every store open is
  ``read_only`` (which creates no ``auth.db`` or lock file when there is none),
  no OAuth token is ever refreshed (an expired one makes the duplicate check
  "not checked"), and the tunnel state is read without the login verdict that
  would refresh it. The one network read is the account's tunnel LIST (a GET,
  bounded at `DUPLICATE_CHECK_TIMEOUT_S`), for the duplicate check.
  * A FIX ON EVERY PROBLEM. Each warn/fail summary says what is wrong in plain
  words and what to do about it; codes (connector reasons, skip reasons) live
  in ``data`` only.
* SHAREABLE. The output is meant to be pasted into a support thread, so it
  carries no token, cookie, password or email, and the home directory is
  written ``~``. Values are chosen from fixed fields, never copied from logs or
  provider bodies, and `_scrub` is a final pass over the whole result; a test
  seeds secrets into config, logs, the store and the environment and asserts
  none of them comes out.
* CALM ABOUT ABSENCE. A daemon that was never installed, or is not running, is
  ``not running`` — never the "OPEN (boundary failure)" an unreachable health
  probe used to be printed as (probe 6d779936753a, fix #2) — and the command's
  exit status is 0 whenever it could produce a report: the doctor reports, it
  does not alarm.

Each check is ``{"id", "status": pass|warn|fail, "summary", "data"}``: the
summary is the plain-language sentence (keyed copy, `mobile.doctor`), the data
the machine-readable facts behind it.
"""

from __future__ import annotations

import asyncio
import datetime
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from local_operator.i18n.keys import mobile_doctor as _md
from local_operator.i18n.text import tr

_t = tr("mobile.doctor")

SCHEMA = 1
PASS, WARN, FAIL = "pass", "warn", "fail"

#: A healthy daemon answers `/healthz` in single-digit milliseconds on loopback;
#: above this the phone's own request budget is at risk, so it is a warning, not
#: a failure. The probe itself keeps `install.health`'s existing 3 s timeout.
SLOW_HEALTH_MS = 1000
#: Warn at this share of the soft limit: the remaining headroom is what a burst
#: of phone reconnects (one SSE stream each) plus sqlite opens draws on.
FILES_WARN_RATIO = 0.8
#: The log window: "the last day", bounded in BYTES too so a huge un-rotated
#: launchd log stays a cheap read (the tail is what holds the last day anyway).
LOG_WINDOW_S = 24 * 3600
LOG_TAIL_BYTES = 8 * 1024 * 1024
#: EMFILE only: this process's own descriptor limit. ENFILE's text ("Too many
#: open files in system", errno 23) is the whole machine's table, a different
#: fault with a different fix, so it is excluded rather than counted here (R1-2).
#:
#: Classified by the ERRNO a line reports, never by the word "EMFILE" (R5-1):
#: what an EMFILE error actually prints is Python's `OSError` rendering,
#: "[Errno 24] Too many open files" (EMFILE is 24 on macOS and Linux alike), or
#: its strerror alone. A bare "EMFILE" is prose, not a report: since #3971
#: `mobile/accept_backoff.py`'s recovery line names every errno it handles
#: ("... (EMFILE/ENFILE/ENOBUFS/ENOMEM) ..."), so matching the word counted
#: every recovery, including one after an ENOBUFS episode, as an EMFILE. No
#: emitter here prints a structured EMFILE field, so there is none to accept.
_EMFILE = re.compile(r"\[Errno 24\]|Too many open files(?! in system)")
_SQLITE_OPEN = re.compile(r"unable to open database file")
#: asyncio's accept-failure record, and the count `mobile/log_collapse.py`
#: appends to the copy it keeps: each suppressed copy is one more EMFILE, so
#: the scan adds it back rather than reporting one line a minute.
_ACCEPT_FAILURE = re.compile(r"socket\.accept\(\) out of system resource")
_SUPPRESSED = re.compile(r"\[(\d+) similar suppressed in the last \d+s\]")
_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
#: The optional desktop-app version a caller may pass; anything else is dropped.
_VERSION = re.compile(r"^[0-9A-Za-z.+-]{1,40}$")


def _check(check_id: str, status: str, summary: str, **data: Any) -> dict[str, Any]:
    return {"id": check_id, "status": status, "summary": summary, "data": data}


# --- versions ------------------------------------------------------------------


def _cloudflared() -> str:
    """cloudflared's version, or why it does not apply.

    With the built-in relay (`tunnels.config.relay_offered`) cloudflared is not
    needed at all, which is worth saying rather than reporting it "missing".
    """
    try:
        from local_operator.tunnels import config as tunnel_config

        if tunnel_config.relay_offered():
            return "n/a (built-in relay)"
    except (OSError, ValueError, ImportError):
        pass
    binary = shutil.which("cloudflared")
    if binary is None:
        return "not installed"
    try:
        out = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "--version"], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    match = re.search(r"version (\S+)", out)
    return match.group(1) if match else "unknown"


def check_versions(desktop_app: str | None = None) -> dict[str, Any]:
    try:
        lop = importlib.metadata.version("local-operator")
    except importlib.metadata.PackageNotFoundError:
        lop = "unknown"
    python = platform.python_version()
    if sys.platform == "darwin":
        system = f"macOS {platform.mac_ver()[0]} {platform.machine()}"
    else:
        system = f"{platform.system()} {platform.release()} {platform.machine()}"
    desktop = desktop_app if desktop_app and _VERSION.match(desktop_app) else None
    return _check(
        "versions",
        PASS,
        _t(_md.versions_ok(lop=lop, python=python, platform=system)),
        lop=lop,
        python=python,
        platform=system,
        desktop_app=desktop or "unknown",
        cloudflared=_cloudflared(),
    )


# --- the daemon ------------------------------------------------------------------


def daemon_pid(port: int) -> int | None:
    """The phone service's pid: the supervisor's answer, else the port's listener.

    The supervisor is asked first (`install._supervised_pid`, which already
    refuses to inspect a job a sandboxed run does not own); a foreground `lop
    mobile serve` has no supervisor, so the single process listening on the
    port answers instead. Two listeners, or no way to ask, is ``None``.
    """
    from local_operator.mobile import install

    try:
        pid = install._supervised_pid()
    except (OSError, subprocess.SubprocessError, ValueError):
        pid = None
    if pid is not None:
        return pid
    listeners = install._listening_pids(port)
    if listeners and len(listeners) == 1:
        only = next(iter(listeners))
        return int(only) if only.isdigit() else None
    return None


def open_files(pid: int | None) -> dict[str, Any]:
    """``{"open", "soft", "hard", "source"}`` for ``pid``; unknowns are ``None``.

    Linux reads `/proc/<pid>/fd` and `/proc/<pid>/limits` directly. macOS has no
    procfs: the count comes from `lsof -p` (bounded by a timeout) and the limit
    from the record the daemon writes at start (`fdlimit.recorded`). psutil is
    deliberately not used — it is not a dependency of this project.
    """
    from local_operator.mobile import fdlimit

    result: dict[str, Any] = {"open": None, "soft": None, "hard": None, "source": "unknown"}
    if pid is None:
        return result
    proc = Path(f"/proc/{pid}")
    if proc.is_dir():
        try:
            result["open"] = len(os.listdir(proc / "fd"))
            result["source"] = "proc"
        except OSError:
            pass
        try:
            for line in (proc / "limits").read_text().splitlines():
                if line.startswith("Max open files"):
                    parts = line.split()
                    soft, hard = parts[3], parts[4]
                    result["soft"] = int(soft) if soft.isdigit() else None
                    result["hard"] = int(hard) if hard.isdigit() else None
        except OSError:
            pass
    elif shutil.which("lsof"):
        try:
            listed = subprocess.run(  # noqa: S603 — fixed argv, no shell
                ["lsof", "-nP", "-p", str(pid), "-Ff"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            # One `f<descriptor>` line per open file; cwd/txt/mem rows carry a
            # non-numeric descriptor and are not counted against the limit.
            result["open"] = sum(
                1 for line in listed.splitlines() if line[:1] == "f" and line[1:].isdigit()
            )
            result["source"] = "lsof"
        except (OSError, subprocess.SubprocessError):
            pass
    if result["soft"] is None:
        record = fdlimit.recorded(pid)
        if record is not None:
            result["soft"], result["hard"] = record.get("soft"), record.get("hard")
    return result


def check_daemon(port: int) -> tuple[dict[str, Any], int | None]:
    from local_operator.mobile import install

    installed = install.registration_present()
    started = time.monotonic()
    probe = install.health(port)
    latency_ms = round((time.monotonic() - started) * 1000)
    if probe is None:
        pid = daemon_pid(port)
        if pid is not None:
            # A process HOLDS the port but did not answer: the "Asleep / Not
            # answering" report. Measured on a rig at its descriptor limit: the
            # kernel still completes the TCP handshake, the event loop's accept()
            # fails with EMFILE, and the request hangs — so this is a failure,
            # and the pid is handed on so the files check can show the ceiling.
            return (
                _check(
                    "daemon",
                    FAIL,
                    _t(_md.daemon_not_answering()),
                    installed=installed,
                    state="not answering",
                    pid=pid,
                    port=port,
                    healthz_ms=None,
                    gate="unknown",
                ),
                pid,
            )
        summary = _md.daemon_not_running() if installed else _md.daemon_not_installed()
        # Never installed is an ordinary state (warn, not fail): the doctor is
        # also run on machines that never set phone access up.
        return (
            _check(
                "daemon",
                FAIL if installed else WARN,
                _t(summary),
                installed=installed,
                state="not running",
                pid=None,
                port=port,
                healthz_ms=None,
                gate="not running",
            ),
            None,
        )
    pid = daemon_pid(port)
    closed = install.gate_closed(port)
    if not closed:
        status, summary = FAIL, _t(_md.daemon_gate_open())
    elif latency_ms > SLOW_HEALTH_MS:
        status, summary = WARN, _t(_md.daemon_slow(ms=str(latency_ms)))
    else:
        status, summary = PASS, _t(_md.daemon_ok(ms=str(latency_ms)))
    return (
        _check(
            "daemon",
            status,
            summary,
            installed=installed,
            state="running",
            pid=pid,
            port=port,
            healthz_ms=latency_ms,
            gate="closed" if closed else "open",
            sessions=probe.get("sessions") if isinstance(probe, dict) else None,
        ),
        pid,
    )


def check_files(pid: int | None, running: bool) -> dict[str, Any]:
    if not running:
        return _check("files", PASS, _t(_md.files_not_running()), **open_files(None))
    files = open_files(pid)
    used, soft = files["open"], files["soft"]
    if used is None or soft is None:
        return _check("files", WARN, _t(_md.files_unknown()), **files)
    ratio = used / soft if soft else 1.0
    if ratio >= FILES_WARN_RATIO:
        # AT the limit is a failure (accept() is already returning EMFILE and
        # the phone hangs); near it is a warning. Each has its own sentence
        # (Q4): "close to its limit" under a fail at 64 of 64 understated it.
        at_limit = used >= soft
        args = {"open": str(used), "limit": str(soft)}
        summary = _md.files_at_limit(**args) if at_limit else _md.files_near(**args)
        status = FAIL if at_limit else WARN
        return _check("files", status, _t(summary), ratio=round(ratio, 3), **files)
    summary = _md.files_ok(open=str(used), limit=str(soft))
    return _check("files", PASS, _t(summary), ratio=round(ratio, 3), **files)


# --- file watches (Linux inotify) -------------------------------------------------

#: Same threshold as open files: warn at 80 %, fail at the limit.
WATCHES_WARN_RATIO = 0.8
_INOTIFY_LIMITS = Path("/proc/sys/fs/inotify")


def inotify_usage(proc: Path = Path("/proc")) -> dict[str, Any] | None:
    """This user's inotify watches and instances against the kernel's limits.

    WHY THE WHOLE USER, NOT THE DAEMON. ``fs.inotify.max_user_watches`` is a
    per-UID budget, and the process that spent it is rarely the one that fails:
    on node2 (2026-11-17) ``lop serve`` held 126,757 of 126,814 watches and it
    was systemd that reported "No space left on device". So this sums every
    inotify fd of this user's processes and names the biggest holder — the
    answer to "who do I restart". Linux only (``None`` elsewhere, or when the
    limits cannot be read).

    COST. One ``readlink`` per open fd of this user's processes, and one
    ``fdinfo`` read per inotify fd (one line per watch): measured 435 ms on
    node2 at ~156k watches over 46 processes, and it runs off the event loop
    with the doctor's other probes. Another user's processes are skipped
    unread, so nothing here needs privileges.
    """
    try:
        limit = int((_INOTIFY_LIMITS / "max_user_watches").read_text().strip())
        instance_limit = int((_INOTIFY_LIMITS / "max_user_instances").read_text().strip())
    except (OSError, ValueError):
        return None
    # A terminating guard, not a conditional expression: scripts/xplat_probe.py
    # only reads this shape as POSIX-gated, and None is the documented non-Linux answer.
    if not hasattr(os, "getuid"):
        return None
    uid = os.getuid()
    watches = instances = 0
    top_pid: int | None = None
    top_watches = 0
    # Ranked separately: when max_user_instances is the bottleneck, the process
    # to restart is the one holding the most inotify FDS, which can be a
    # different process from the biggest watch holder (watchdog opens one
    # instance per scheduled path, each with a handful of watches).
    top_instance_pid: int | None = None
    top_instances = 0
    try:
        pids = [name for name in os.listdir(proc) if name.isdigit()]
    except OSError:
        return None
    for pid in pids:
        base = proc / pid
        try:
            if base.stat().st_uid != uid:
                continue
            fds = os.listdir(base / "fd")
        except OSError:
            continue  # exited, or not ours to read
        held = owned = 0
        for fd in fds:
            try:
                if os.readlink(base / "fd" / fd) != "anon_inode:inotify":
                    continue
                # fdinfo is "pos:/flags:/mnt_id:/ino:" then one "inotify wd:…"
                # line per watch, so counting line starts counts watches.
                held += (base / "fdinfo" / fd).read_bytes().count(b"\ninotify")
                owned += 1
            except OSError:
                continue
        watches += held
        instances += owned
        if held > top_watches:
            top_pid, top_watches = int(pid), held
        if owned > top_instances:
            top_instance_pid, top_instances = int(pid), owned
    return {
        "watches": watches,
        "limit": limit,
        "instances": instances,
        "instance_limit": instance_limit,
        "top_pid": top_pid,
        "top_watches": top_watches,
        "top_instance_pid": top_instance_pid,
        "top_instances": top_instances,
    }


def _process_name(proc: Path, pid: int) -> str | None:
    """What ``ps`` would call ``pid``: its ``comm``, so a bare number is not all
    the user gets (design D3). ``None`` once it has exited."""
    try:
        name = (proc / str(pid) / "comm").read_text(errors="replace").strip()
    except OSError:
        return None
    return name or None


#: The systemd units whose restart is NOT a remedy: the user's own service
#: manager (restarting it ends every user service at once) and the slices and
#: scopes a login shell or terminal lives in, which have no restart to name.
#:
#: ``local-operator-`` (review M1): Local Operator's own units are never named
#: to ``systemctl``. Their remedies are lop's own commands, matched by argv
#: before the cgroup is read; anything else in those units is a child, such as a
#: session runtime, an eval worker or a dev server an agent started. Restarting
#: ``local-operator-wakes.service`` for one of those would end every running
#: agent session, and restarting the serve unit would bypass the in-place reload.
_NOT_RESTARTABLE_UNIT_PREFIXES = ("user@", "user-runtime-dir@", "systemd-", "local-operator-")

#: Upper bound on the one ``systemctl show`` the doctor runs. Measured on this
#: host on 2026-11-18: n=12 runs (8 user, 4 system), median 0.00 s, max 0.04 s.
#: Two seconds sits well above that and still fails closed promptly when
#: the bus is wedged.
_SYSTEMCTL_TIMEOUT_S = 2.0


def _unit_main_pid(unit: str, *, user: bool) -> int | None:
    """The ``MainPID`` systemd reports for ``unit``, or ``None`` if it can't be read.

    WHY ASK SYSTEMD (review M1). A cgroup names every process in a unit, but
    ``systemctl restart`` replaces only what the unit started. A child (an ssh
    login's ``tsc --watch`` under a ``KillMode=process`` sshd) can outlive the
    restart, and a restart for a child also takes down everything else the unit
    runs. Only systemd knows which pid is the main one. A cgroup's first pid is
    not equivalent, because forking services and helpers reorder it. Every
    failure answers ``None`` (no systemctl, no user bus, timeout, a stopped
    unit's ``0``), so the caller falls back to "restart that program".
    """
    command = ["systemctl", *(["--user"] if user else []), "show", "-p", "MainPID", "--value"]
    try:
        result = subprocess.run(
            [*command, unit],
            capture_output=True,
            text=True,
            timeout=_SYSTEMCTL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        pid = int(result.stdout.strip())
    except ValueError:
        return None
    return pid or None


def restart_command(proc: Path, pid: int) -> str | None:
    """The exact command that restarts ``pid``, when one can be known (design D3).

    WHY ONLY THESE. A command is named only when restarting through it really
    releases the process's inotify instances: Local Operator's own daemons
    (``lop serve`` reloads in place, and its inotify fd is close-on-exec, so the
    re-exec drops every watch — #4193), and a process that is its unit's
    ``MainPID`` (see :func:`_unit_main_pid`), which ``systemctl restart``
    replaces outright. Anything else (a terminal's editor, a desktop app, a child
    inside some service) has no restart command a doctor can know, and guessing
    one would send a non-expert to the wrong program; the summary then names
    the program and asks for it to be restarted.
    """
    try:
        argv = (proc / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        argv = []
    # setproctitle renames these to "Local Operator", so the module in the
    # argv (not comm) is what tells the phone service from the serve daemon.
    if b"local_operator.mobile.service" in argv:
        return "lop mobile restart"
    # services.is_serve_command is the one owner of "is this a serve daemon":
    # the module form, the `lop serve` console script started from a terminal
    # (review n1), and the desktop app's `-c` backend. `lop services restart`
    # reloads every live serve in the registry, so it is the remedy for each.
    from local_operator import services

    if services.is_serve_command(" ".join(part.decode(errors="replace") for part in argv)):
        return "lop services restart"
    try:
        cgroup = (proc / str(pid) / "cgroup").read_text()
    except OSError:
        return None
    for line in cgroup.splitlines():
        # cgroup v2 is the single "0::<path>" line; v1 hierarchies carry the
        # same unit path under name=systemd.
        _, _, path = line.partition("::") if line.startswith("0::") else ("", "", "")
        if not path and ":name=systemd:" in line:
            path = line.split(":name=systemd:", 1)[1]
        parts = [part for part in path.split("/") if part]
        if not parts or not parts[-1].endswith(".service"):
            continue
        unit = parts[-1]
        if unit.startswith(_NOT_RESTARTABLE_UNIT_PREFIXES):
            return None
        # Under user@<uid>.service it is the user's own manager's unit; anywhere
        # else it is a system unit, which only an administrator may restart.
        user = any(part.startswith("user@") for part in parts[:-1])
        if _unit_main_pid(unit, user=user) != pid:
            return None  # a child, or unknown: fail closed (review M1)
        if user:
            return f"systemctl --user restart {unit}"
        return f"sudo systemctl restart {unit}"
    return None


def check_watches(proc: Path = Path("/proc")) -> dict[str, Any]:
    usage = inotify_usage(proc)
    if usage is None:
        return _check("watches", WARN, _t(_md.watches_unknown()))
    limit, instance_limit = usage["limit"], usage["instance_limit"]
    watch_ratio = usage["watches"] / limit if limit else 1.0
    instance_ratio = usage["instances"] / instance_limit if instance_limit else 1.0
    ratio = max(watch_ratio, instance_ratio)
    args = {
        "watches": str(usage["watches"]),
        "limit": str(limit),
        "instances": str(usage["instances"]),
        "instance_limit": str(instance_limit),
    }
    if ratio >= WATCHES_WARN_RATIO:
        # WHICH BUDGET (design D1, review M3). The two limits fail differently:
        # a full max_user_watches makes inotify_add_watch fail with ENOSPC ("No
        # space left on device"), a full max_user_instances makes inotify_init
        # fail with EMFILE ("Too many open files"). The row quotes the error the
        # user will actually have seen and names the one sysctl that raises it.
        # A tie goes to watches, the budget node2's incident spent.
        by_instances = instance_ratio > watch_ratio
        if by_instances:
            at_limit = usage["instances"] >= instance_limit
            top = usage["top_instance_pid"]
        else:
            at_limit = usage["watches"] >= limit
            top = usage["top_pid"]
        # With either count > 0 its top holder is set; it is unknown only at a
        # zero limit, or when the holder exited before its comm was read.
        name = _process_name(proc, top) if top is not None else None
        command = restart_command(proc, top) if top is not None and name is not None else None
        # The problem line counts only the budget that is short; the other one
        # stays in the check's data (and in the ok line). Without a known holder
        # the row drops the holder clause rather than printing "? (process ?)"
        # (review m1): `other` is "ask an administrator" alone.
        if command:
            how = "command"
        elif name is not None:
            how = "program"
        else:
            how = "other"
        named = {
            "pid": str(top) if top is not None else "",
            "name": name or "",
            "how": how,
            "command": command or "",
        }
        if by_instances:
            counts = {"instances": args["instances"], "instance_limit": args["instance_limit"]}
            summary = (
                _md.watches_instances_at_limit(**counts, **named)
                if at_limit
                else _md.watches_instances_near(**counts, **named)
            )
        else:
            counts = {"watches": args["watches"], "limit": args["limit"]}
            summary = (
                _md.watches_at_limit(**counts, **named)
                if at_limit
                else _md.watches_near(**counts, **named)
            )
        status = FAIL if at_limit else WARN
        return _check(
            "watches",
            status,
            _t(summary),
            ratio=round(ratio, 3),
            bottleneck="instances" if by_instances else "watches",
            top_name=name,
            restart_command=command,
            **usage,
        )
    # The same keys as a problem row, null where nothing is named, so a --json
    # reader sees one shape whatever the status (QA Q2).
    return _check(
        "watches",
        PASS,
        _t(_md.watches_ok(**args)),
        ratio=round(ratio, 3),
        bottleneck=None,
        top_name=None,
        restart_command=None,
        **usage,
    )


# --- logs ------------------------------------------------------------------------


def _scan_log(path: Path, *, now: float) -> dict[str, int] | None:
    """Count EMFILE and sqlite-open lines from the last day of ``path``'s tail.

    COUNTS ONLY — no log text leaves this function, because a log line can
    carry anything (a path, a prompt, a provider sentence). A line with no
    timestamp of its own (a traceback continuation) inherits the last stamp
    seen; lines before the first stamp count only when the file was written
    within the window.
    """
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_BYTES))
            tail = handle.read().decode("utf-8", "replace")
        modified = path.stat().st_mtime
    except OSError:
        return None
    recent = now - modified <= LOG_WINDOW_S
    counts = {"emfile": 0, "sqlite_unable_to_open": 0}
    # Per-record state. A suppressed count is added back as EMFILE only when
    # its record is the accept failure AND that record's own exception is
    # EMFILE (R1-2): the collapse keys on the exception, so an ENFILE or
    # ENOBUFS accept record carries a count of ITS copies, which are not
    # "too many open files". The count is written before the traceback's
    # final line, so it is held until the record ends.
    accept_record = record_emfile = False
    pending = 0

    def close_record() -> None:
        if accept_record and record_emfile:
            counts["emfile"] += pending

    for line in tail.splitlines():
        stamp = _STAMP.match(line)
        if stamp:
            close_record()
            accept_record = bool(_ACCEPT_FAILURE.search(line))
            record_emfile, pending = False, 0
            try:
                at = datetime.datetime.fromisoformat(f"{stamp.group(1)} {stamp.group(2)}")
                recent = now - at.timestamp() <= LOG_WINDOW_S
            except ValueError:
                pass
        if not recent:
            continue
        if _EMFILE.search(line):
            counts["emfile"] += 1
            record_emfile = True
        collapsed = _SUPPRESSED.search(line) if accept_record else None
        if collapsed:
            pending += int(collapsed.group(1))
        if _SQLITE_OPEN.search(line):
            counts["sqlite_unable_to_open"] += 1
    close_record()
    return counts


def check_logs(now: float | None = None) -> dict[str, Any]:
    from local_operator.paths import RUNTIME_LOG_FILENAME, log_dir

    moment = time.time() if now is None else now
    files: dict[str, Any] = {}
    totals = {"emfile": 0, "sqlite_unable_to_open": 0}
    for name in ("mobile.log", "mobile.log.1", RUNTIME_LOG_FILENAME):
        counts = _scan_log(log_dir() / name, now=moment)
        if counts is None:
            continue
        files[name] = counts
        for key in totals:
            totals[key] += counts[key]
    # The counts cover each file's last `LOG_TAIL_BYTES`, so under a flood they
    # are a lower bound — said in the data rather than implied.
    data = {
        "window_hours": LOG_WINDOW_S // 3600,
        "tail_mib_per_file": LOG_TAIL_BYTES // (1024 * 1024),
        "files": files,
        **totals,
    }
    if totals["emfile"] or totals["sqlite_unable_to_open"]:
        summary = _md.logs_errors(
            emfile=str(totals["emfile"]), sqlite=str(totals["sqlite_unable_to_open"])
        )
        return _check("logs", WARN, _t(summary), **data)
    return _check("logs", PASS, _t(_md.logs_clean()), **data)


# --- login and tunnel --------------------------------------------------------------


def _radient_rows() -> list[Any]:
    from contextlib import closing

    from local_operator.providers.auth_store import AuthStore, AuthStoreError

    try:
        with closing(AuthStore(read_only=True)) as store:
            return [r for r in store.list_credentials("radient") if r.credential_type == "oauth"]
    except (AuthStoreError, OSError, ValueError):
        return []


def check_login() -> dict[str, Any]:
    signed_in = bool(_radient_rows())
    summary = _md.login_ok() if signed_in else _md.login_missing()
    # A yes/no only: no account label, email or token-derived field.
    return _check("login", PASS if signed_in else WARN, _t(summary), signed_in=signed_in)


def _harness_hostname(record: dict[str, Any]) -> str | None:
    """The phone portal's hostname, shortened to its first label plus ``…``.

    The report is pasted into support threads (R1-7). The full hostname is the
    portal's public address — password-gated, not secret, but nothing a support
    reader needs: the first label is enough to tell two tunnels apart.
    """
    for harness in record.get("harnesses") or []:
        if isinstance(harness, dict) and harness.get("id") == "local-operator":
            host = harness.get("hostname")
            if not isinstance(host, str) or not host:
                return None
            label, dot, _rest = host.partition(".")
            return f"{label}…" if dot else label
    return None


#: The whole duplicate check's budget (R1-6). A healthy list read is one GET
#: that QA's loopback control plane answered in milliseconds; the bound only has
#: to stop a hung Radient from holding the CLI and the desktop's diagnostics
#: route. It is also the request's own timeout, passed explicitly, so no
#: client default (the tunnel family's 30 s) can override it.
DUPLICATE_CHECK_TIMEOUT_S = 10.0

#: Why the duplicate check did not run, as `data.reason` codes. The two LOGIN
#: reasons get a sign-in sentence; the rest a connection sentence.
_LOGIN_SKIPS = frozenset({"no_login", "login_stale"})


def _pinned_bearer(credential: int) -> tuple[str | None, str]:
    """The tunnel's pinned access token if it is usable AS STORED, else a reason.

    READ-ONLY BY CONSTRUCTION (R1-1, Q1): ``AuthStore(read_only=True)`` creates
    no file when ``auth.db`` is absent and opens an existing one ``mode=ro``
    (no schema DDL, no WAL, no chmod). A token that is expired, or inside the
    store's own refresh skew, is NOT refreshed: a refresh rotates the grant,
    writes the row and POSTs to Radient, and a short-lived CLI that tears the
    exchange down leaves the store's send marker armed (tunnels/report.py's
    "BOUNDED, NOT CANCELLED"). The doctor reports "not checked" instead; the
    running app refreshes on its own schedule.
    """
    from contextlib import closing

    from local_operator.providers.auth_store import AuthStore, AuthStoreError

    try:
        with closing(AuthStore(read_only=True)) as store:
            row = store.get_credential(credential)
    except (AuthStoreError, OSError, ValueError):
        return None, "no_login"
    if row is None or row.provider != "radient" or row.credential_type != "oauth":
        return None, "no_login"
    token = row.data.get("access")
    if not isinstance(token, str) or not token:
        return None, "no_login"
    if AuthStore._needs_refresh(row.data):
        return None, "login_stale"
    return token, ""


async def _list_device_tunnels(value: dict[str, Any]) -> tuple[int | None, str]:
    """How many of the account's tunnels belong to THIS device, and why not.

    The duplicate a 503-then-409 setup can leave behind: two cloud records for
    one computer, the phone paired to the stale one. Matched on the stored
    record's ``device_id`` (falling back to its name), through the tunnel's own
    pinned login, with one GET. Any failure is ``(None, reason)`` ("not
    checked"), never a guess.

    Deliberately NOT `RadientTunnels.request`: that path opens the credential
    store writable and runs `ensure_oauth_fresh_or_raise`, which refreshes an
    expired bearer (R1-1), and it pins its own 30 s timeout (R1-6). The GET
    below carries the same bearer, URL, no-redirect rule and envelope check.
    """
    import httpx

    from local_operator.async_http import tls_options
    from local_operator.tunnels import api

    stored = value.get("record")
    record: dict[str, Any] = stored if isinstance(stored, dict) else {}
    device, name = record.get("device_id"), record.get("name")
    credential = value.get("credential_id")
    if not isinstance(credential, int) or isinstance(credential, bool) or not (device or name):
        return None, "incomplete"
    # On a thread: the read-only sqlite open may wait on a busy lock, and the
    # event loop is the desktop server's own when this runs behind the route.
    token, skipped = await asyncio.to_thread(_pinned_bearer, credential)
    if token is None:
        return None, skipped
    try:
        async with httpx.AsyncClient(trust_env=False, **tls_options()) as client:
            response = await client.get(
                api.DEFAULT_API_URL + "/v1/tunnels",
                headers={"Authorization": f"Bearer {token}"},
                timeout=DUPLICATE_CHECK_TIMEOUT_S,
                follow_redirects=False,
            )
    except (OSError, httpx.HTTPError):
        return None, "unreachable"
    # The body is never copied: a provider error body may echo the bearer.
    if response.status_code >= 400:
        return None, "unreachable"
    try:
        envelope = response.json()
    except ValueError:
        return None, "unreadable"
    listed = envelope.get("result") if isinstance(envelope, dict) else None
    if isinstance(listed, dict):
        listed = listed.get("tunnels")
    if not isinstance(listed, list):
        return None, "unreadable"
    key, wanted = ("device_id", device) if device else ("name", name)
    return sum(1 for item in listed if isinstance(item, dict) and item.get(key) == wanted), ""


async def _tunnels_for_this_device(value: dict[str, Any]) -> tuple[int | None, str]:
    """`_list_device_tunnels` under one total bound (R1-6, Q2): ``timeout``."""
    try:
        return await asyncio.wait_for(_list_device_tunnels(value), DUPLICATE_CHECK_TIMEOUT_S)
    except TimeoutError:
        return None, "timeout"


#: Connector reasons (`tunnels.gateway`) mapped to a plain sentence that names
#: the fix (R1-3). The code itself stays in ``data`` for support; a reader of
#: the summary never sees "parked" or a snake_case reason. A reason this build
#: does not know falls to the generic "not running" sentence, never to a code.
_REASON_COPY: dict[str, Any] = {
    "login_required": _md.tunnel_login_needed,
    "authorization_refused": _md.tunnel_login_needed,
    "owner_missing": _md.tunnel_setup_again,
    "login_superseded": _md.tunnel_setup_again,
    "tunnel_not_authorized": _md.tunnel_setup_again,
    "reenrolment_required": _md.tunnel_setup_again,
    "control_plane_unreachable": _md.tunnel_offline,
    "control_plane_timeout": _md.tunnel_offline,
    "authorization_deferred": _md.tunnel_connecting,
    "credential_store_busy": _md.tunnel_connecting,
    "authorization_lease_pending": _md.tunnel_connecting,
}


def _connector_summary(value: dict[str, Any], state: str, reason: str) -> tuple[str, Any]:
    """``(status, Msg)`` for a connector that is not connected."""
    if state == "stopped" and value.get("stopped"):
        # The operator turned it off: an ordinary choice, said with the way back.
        return WARN, _md.tunnel_turned_off()
    status = FAIL if state == "parked" else WARN
    known = _REASON_COPY.get(reason)
    if known is not None:
        return status, known()
    if state == "connecting":
        return status, _md.tunnel_connecting()
    return status, _md.tunnel_not_running()


async def check_tunnel(*, remote: bool = True) -> list[dict[str, Any]]:
    from local_operator.tunnels import config as tunnel_config
    from local_operator.tunnels import report

    try:
        value = tunnel_config.load()
    except (OSError, ValueError):
        value = None
    if not value:
        return [_check("tunnel", WARN, _t(_md.tunnel_not_configured()), configured=False)]
    stored = value.get("record")
    record: dict[str, Any] = stored if isinstance(stored, dict) else {}
    # `connector_state`, not `local_payload` (R1-1): the payload also computes
    # the login verdict, which refreshes a due bearer (a store write and a
    # Radient POST). The doctor only needs the connector: the park file and one
    # loopback health probe, both reads.
    try:
        connector = await report.connector_state(value)
    except (OSError, ValueError, KeyError, TypeError):
        connector = {}
    state = str(connector.get("state") or "unknown")
    reason = str(connector.get("reason") or "")
    data = {
        "configured": True,
        "tunnel_id": value.get("tunnel_id"),
        "hostname": _harness_hostname(record),
        "connector_state": state,
        "connector_reason": reason,
        "cloud_status": record.get("status"),
    }
    if state == "connected":
        tunnel = _check("tunnel", PASS, _t(_md.tunnel_ok()), **data)
    else:
        status, problem = _connector_summary(value, state, reason)
        tunnel = _check("tunnel", status, _t(problem), **data)
    count, skipped = await _tunnels_for_this_device(value) if remote else (None, "local_only")
    if count is None:
        unchecked = (
            _md.tunnel_list_skipped() if skipped in _LOGIN_SKIPS else _md.tunnel_list_unchecked()
        )
        duplicates = _check("tunnel_duplicates", WARN, _t(unchecked), checked=False, reason=skipped)
    elif count > 1:
        duplicates = _check(
            "tunnel_duplicates",
            FAIL,
            _t(_md.tunnel_duplicates(count=str(count))),
            checked=True,
            count=count,
        )
    else:
        duplicates = _check(
            "tunnel_duplicates", PASS, _t(_md.tunnel_single()), checked=True, count=count
        )
    return [tunnel, duplicates]


# --- assembly ----------------------------------------------------------------------


def _homes() -> list[str]:
    from local_operator import supervisors

    found = {str(Path.home())}
    real = supervisors.real_home()
    if real is not None:
        found.add(str(real))
    return sorted((h for h in found if h and h != "/"), key=len, reverse=True)


def _scrub(value: Any, homes: list[str]) -> Any:
    """Final redaction pass: home → ``~``, emails removed, recursively.

    A second line of defence, not the first: every field is chosen from fixed
    facts above. It is here so a future field that carries a path or an account
    label cannot leak the operator's home or address into a pasted report.
    """
    if isinstance(value, dict):
        return {k: _scrub(v, homes) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, homes) for v in value]
    if isinstance(value, str):
        for home in homes:
            value = value.replace(home, "~")
        return _EMAIL.sub("<email>", value)
    return value


async def collect(
    *, port: int | None = None, desktop_app: str | None = None, remote: bool = True
) -> dict[str, Any]:
    """Every check, redacted. Blocking probes run off the event loop."""
    from local_operator.mobile.daemon import DEFAULT_PORT

    chosen = DEFAULT_PORT if port is None else port
    versions = await asyncio.to_thread(check_versions, desktop_app)
    daemon, pid = await asyncio.to_thread(check_daemon, chosen)
    alive = daemon["data"]["state"] in ("running", "not answering")
    files = await asyncio.to_thread(check_files, pid, alive)
    # Linux only: inotify is the one watch API with a per-user budget that a
    # long-lived process can exhaust for everyone else (see inotify_usage).
    watches = [await asyncio.to_thread(check_watches)] if sys.platform.startswith("linux") else []
    logs = await asyncio.to_thread(check_logs)
    login = await asyncio.to_thread(check_login)
    tunnel = await check_tunnel(remote=remote)
    checks = [versions, daemon, files, *watches, logs, *tunnel, login]
    statuses = {c["status"] for c in checks}
    overall = FAIL if FAIL in statuses else WARN if WARN in statuses else PASS
    report = {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "overall": overall,
        "checks": checks,
    }
    return _scrub(report, _homes())


def text(report: dict[str, Any]) -> str:
    """The human rendering: one line per check, status first."""
    lines = [f"overall: {report['overall']}"]
    for check in report["checks"]:
        lines.append(f"[{check['status']}] {check['id']}: {check['summary']}")
    return "\n".join(lines)
