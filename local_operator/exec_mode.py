"""Headless ``exec`` mode — run one task and exit.

README contract: ``local-operator exec "<task>"`` executes the task and
exits 0 on success, non-zero on error. Two execution shapes:

- foreground: build a session via the shared factory, run the prompt through
  the print renderer, return 0/1;
- ``--background``: spawn ``python -m local_operator.exec_worker`` detached
  (``start_new_session=True``) with stdout/stderr redirected to a timestamped
  log under :func:`logs_dir` (``~/.local-operator/logs/`` by default, and the
  override's ``logs/`` when ``LOCAL_OPERATOR_CONFIG_DIR`` is set), record the
  job in the lightweight JSONL ledger, print the job id + log path, and return
  0 immediately. The worker is what actually runs the task; it appends a
  terminal record (``finished_at`` + ``exit_code``) to the same ledger on exit.

No engine imports at module level — the session factory and renderer are
imported inside the foreground path so ``import local_operator.exec_mode``
stays cheap for the CLI's parser tests.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from local_operator.i18n.keys import wire_exec as _wd
from local_operator.i18n.text import tr
from local_operator.interpreter import session_python_argv
from local_operator.macos_disclaim import DeadBootstrapError, spawn_disclaimed
from local_operator.procstate import O_BINARY

#: The render-point resolver for this module's copy (RFC §3.1): ``_t(msg)``
#: renders a ``wire.exec`` message in the active locale. Module-level because
#: the resolver reads root and locale at each call, so a locale move is picked
#: up without re-binding; it pulls no engine imports (the module's cheap-import
#: contract stands).
_t = tr("wire.exec")


def logs_dir() -> Path:
    """Root for detached-exec logs and the jobs ledger: ``config_dir()/logs``.

    Shares :data:`local_operator.paths.LOG_DIRNAME` with the app's rotating
    log rather than spelling ``"logs"`` a second time. Under an override the
    two therefore land in one directory, which is fine and deliberate: the
    filenames are disjoint (``local-operator.log`` vs ``exec-*.log`` /
    ``exec-jobs.jsonl``) and both roots are created 0700.

    A FUNCTION, not the module constant this used to be, for the reason
    :func:`local_operator.paths.config_dir` states in its own docstring: a
    constant freezes whatever the first importer saw, and the override is read
    from the environment on every call. The old constant was
    ``Path.home() / ".local-operator" / "logs"``, written in the original CLI
    rewrite BEFORE ``paths.py`` and ``LOCAL_OPERATOR_CONFIG_DIR`` existed at all
    — which is what its "the legacy config dir" comment recorded. Three sibling
    copies of that same expression in this file (the foreground factory, the
    background worker's factory, and the preflight resolver) have since been
    fixed to resolve through ``config_dir()``; this was the last one, and it
    split the jobs ledger away from the root the rest of exec mode honours: with
    the override set, ``exec --background`` wrote its config and agents under the
    override while its log and ledger landed in the operator's real home.

    Resolution is UNCHANGED when no override is set — ``config_dir()`` is itself
    ``~/.local-operator`` — so an existing install's logs and ledger stay exactly
    where they are. Only an overridden run moves, which is the whole point.
    """
    from local_operator.paths import LOG_DIRNAME, config_dir

    return config_dir() / LOG_DIRNAME


#: Ledger of spawned background jobs (lightweight; the harness AsyncJobManager
#: is in-process and cannot track a detached OS process across CLI runs).
#: Append-only JSONL (CL-11): one JSON record per line, written with
#: O_APPEND so concurrent spawns never lose each other's records (the old
#: read-modify-write JSON array had a lost-update race).
JOBS_FILE = "exec-jobs.jsonl"

#: Returns a session or an awaitable session. Tests monkeypatch this to inject
#: scripted fakes without touching the real engine.
SessionFactory = Callable[[], Any]
default_session_factory: SessionFactory | None = None


@dataclass
class ExecArgs:
    """CLI-facing options for one ``exec`` invocation.

    Field names mirror the parser dests; ``agent_id`` is the additive
    ``exec --agent-id`` selector (by id instead of by name); ``train``
    carries the legacy ``--train`` flag through to the worker (CL-05).
    """

    background: bool = False
    json_mode: bool = False
    agent_name: str | None = None
    agent_id: str | None = None
    yolo: bool = False
    hosting: str | None = None
    model: str | None = None
    train: bool = False
    #: Session id to resume, or the `@latest` sentinel. Accepted because the
    #: shared parent parser offers `--resume` on every subcommand; carried
    #: through so `exec` continues a session rather than silently starting a new
    #: one and reporting success against the wrong history.
    resume: str | None = None
    #: Publish a discovery record and serve the control socket for this run, so
    #: an external supervisor can steer, cancel and answer gates mid-run. OFF by
    #: default — the reasoning for opt-in (session-list pollution, daemon
    #: adoption, heartbeat cadence, import weight) is in
    #: :mod:`local_operator.session.runtime.exec_control`, which owns the
    #: mechanism. Carried through to the worker so `--background --control` is
    #: the same request run elsewhere, exactly like ``resume``.
    control: bool = False
    #: The descriptor a supervised run hands its own capability UP (stage E).
    #: Carried as an INTEGER, not a flag, because the supervisor's socketpair end
    #: is created before this process starts — the number is only meaningful to
    #: the process it was inherited by, which is why it must survive the
    #: ``--background`` argv boundary unaltered if it is serialized at all.
    #: ``None`` (the default) means no supervisor is holding the other end, and
    #: the run then holds no capability and every authority-increasing request
    #: that does not carry a signature is refused — the fail-closed state.
    supervisor_fd: int | None = None
    team: str | None = None
    profile: str | None = None
    #: Comma-separated tools this run may reach, and the only ones. Reaches the
    #: session through ``exec_startup.apply_startup``, so a declaration holds for
    #: the foreground CLI and for the detached worker alike (``STARTUP_FIELDS``
    #: carries it across that boundary). ``None`` — the default — leaves the
    #: session unrestricted, exactly as every run before this flag existed.
    tools: str | None = None
    #: The operator asked for this run as a LONG-LIVED PARALLEL WORKSTREAM, so
    #: it is published rather than hidden: listed in the sidebar, ``/resume`` and
    #: the phone list, labelled with the session that opened it, and steerable.
    #:
    #: OFF by default, and that direction is the whole point: every caller that
    #: predates this flag gets the ephemeral behaviour it already had — an
    #: agent-opened run is stamped ``agent-shell`` and hidden everywhere — so the
    #: list only ever grows by the runs the operator actually asked for.
    #:
    #: INDEPENDENT OF :attr:`control`. Every exec run publishes its discovery
    #: record and serves the control socket already, so the row is followable
    #: and steerable without it; ``control`` changes the APPROVAL posture (gates
    #: park instead of denying, ``tools`` stops standing as the approval), which
    #: is not something choosing a row's visibility may change behind the
    #: caller's back (PR #1436 agent review round 1, F1).
    #: Meaningful only under an agent's shell — that is where the run is stamped
    #: ``agent-workstream``; outside one nothing is stamped and the flag is a
    #: no-op, so the run is an ordinary session either way.
    workstream: bool = False
    #: ``lop exec --temporary``: mark the fresh session a temporary chat
    #: (``session/temporary.py``). Refused with ``--resume``/``--workstream``
    #: and from an agent's shell, before any directory exists (``cli``).
    temporary: bool = False
    goal: str | None = None
    clear_goal: bool = False
    loop: int | None = None
    loop_goal: str | None = None
    name: str | None = None
    effort: str | None = None
    saver: str | None = None
    #: Enforce the format of the assistant's FINAL response
    #: (``markdown`` | ``json`` | ``yaml`` | ``toml``), or ``None`` for no
    #: enforcement — the default, and byte-identical to every run before this
    #: flag existed. Validation and application both live in
    #: ``exec_startup`` (``resolve_startup`` / ``apply_startup``), so the
    #: foreground and detached-worker paths cannot disagree about what the
    #: flags mean.
    output_format: str | None = None
    #: Schema the decoded payload must satisfy. A FILE PATH, unlike the SDK's
    #: type-or-mapping spelling, and made ABSOLUTE by ``cli.py`` before this
    #: object crosses the ``--background`` process boundary: the worker
    #: resolves it from its own cwd, so a relative path would silently name a
    #: different file there (or none). ``STARTUP_FIELDS`` carries it as
    #: ``--output-schema=<abspath>`` with no special case.
    output_schema: str | None = None
    #: Max retries after a rejected final response (0-5; default 2 when set).
    output_retries: int | None = None
    #: Completion verification override (``"on"`` via ``--verify``, ``"off"``
    #: via ``--no-verify``, or ``None`` for default ``"auto"`` on workspace runs
    #: and ``"off"`` on no-workspace runs).
    completion_verification: str | None = None
    #: Claimed at startup for this process only. Never serialized to a worker.
    activity_fd: int | None = None


def slugify(command: str, max_length: int = 40) -> str:
    """Log-name slug: first ``max_length`` chars, non-alphanumerics -> '-'.

    Spec-literal mapping (no trailing-dash strip) so log names are
    predictable from the prompt; only an empty input needs a fallback.
    """
    chars = []
    for char in command.strip()[:max_length]:
        chars.append(char if char.isalnum() else "-")
    slug = "".join(chars)
    return slug or "task"


def build_worker_argv(command: str, exec_args: ExecArgs) -> list[str]:
    """Serialize the exec request into ``python -m local_operator.exec_worker``
    argv. Only set flags are passed so defaults stay in one place (worker)."""
    # ``session_python_argv``: an independent background session follows the
    # current generation rather than its launcher's pinned build, and
    # `exec --background` is launched from wherever the user
    # happens to be standing, and the worker imports the whole harness
    # (session_factory, agents, config) — so a run started inside a checkout of
    # this project would execute that checkout rather than the installed build,
    # silently answering with different code than `lop --version` reports.
    # Same defect as the runtime spawn; see :mod:`local_operator.interpreter`.
    # EVERY value-carrying option uses the `--opt=value` form, never two argv
    # items. argparse reads a following token that starts with `-` as the next
    # OPTION, so `--name -nightly` (or a prompt phrased `-- verify everything`)
    # dies at the worker's parse_args — before `--job-id` is honoured, so no
    # terminal ledger row is ever written and reconciliation reports the run as
    # `interrupted`: the vocabulary reserved for a worker killed mid-flight,
    # for a run that never started. The `=` form is unambiguous for any value.
    argv = session_python_argv("-m", "local_operator.exec_worker", f"--prompt={command}")
    from local_operator.exec_startup import STARTUP_FIELDS

    for field in STARTUP_FIELDS:
        value = getattr(exec_args, field)
        if value is None or value is False:
            continue
        option = "--" + field.replace("_", "-")
        # `True` is a store_true flag, which carries no value to attach.
        argv.append(option if value is True else f"{option}={value}")
    if exec_args.json_mode:
        argv.append("--json")
    if exec_args.yolo:
        argv.append("--yolo")
    if exec_args.train:
        argv.append("--train")
    if exec_args.agent_name:
        argv.append(f"--agent={exec_args.agent_name}")
    if exec_args.agent_id:
        argv.append(f"--agent-id={exec_args.agent_id}")
    if exec_args.hosting:
        argv.append(f"--hosting={exec_args.hosting}")
    if exec_args.model:
        argv.append(f"--model={exec_args.model}")
    if exec_args.control:
        # A detached run is the one that most needs steering — nobody is
        # watching its log — so the flag has to survive the process boundary.
        # Dropped here it would be accepted by the front end and silently lost,
        # the identical failure the ``resume`` note below records.
        argv.append("--control")
    if exec_args.supervisor_fd is not None:  # pragma: no cover — refused upstream
        # NEVER REACHED: the front end refuses ``--background --supervisor-fd``
        # (see :func:`reject_detached_supervisor_fd`) because ``--background``
        # detaches the worker and its launcher exits, closing the other end of the
        # supervisor's socketpair. A descriptor serialized past that point names a
        # number the worker does not hold, and the failure would surface as an
        # EPIPE in the run rather than as the configuration error it is. The
        # append stays as the assertion of intent and is guarded so it can never
        # be a silent pass — the branch that would produce it raises first.
        raise AssertionError("a detached run must not be given a supervisor descriptor")
    if exec_args.resume:
        # Serialized like every other field, because `--background` is supposed to
        # be the same request run elsewhere. Omitted, `exec --background --resume`
        # silently started a FRESH session in the worker and reported success
        # against the wrong history — the failure `ExecArgs.resume` exists to
        # prevent, one process boundary further out.
        argv.append(f"--resume={exec_args.resume}")
    if exec_args.completion_verification == "on":
        argv.append("--verify")  # i18n: ignore flag token, not copy
    elif exec_args.completion_verification == "off":
        argv.append("--no-verify")  # i18n: ignore flag token, not copy
    return argv


def _ensure_logs_dir() -> Path:
    """Create :func:`logs_dir` owner-only (CL-10): the directory holds job logs
    and the ledger, neither of which other users should read or tamper with.

    Returns the resolved directory so a caller that needs the path uses the
    SAME resolution this created, rather than calling the resolver a second
    time — the override could differ between the two calls, and a log written
    to a directory that was never created is the failure this prevents.
    """
    directory = logs_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(directory, 0o700)  # umask may have clipped the mode on mkdir
    except OSError:
        pass
    return directory


def _open_log_file(log_path: Path) -> Any:
    """Open a job log for append, forcing 0600 regardless of umask (CL-10)."""
    descriptor = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
    return os.fdopen(descriptor, "ab")


def _append_job_record(
    log_path: Path,
    prompt: str,
    pid: int,
    job_id: str | None = None,
    *,
    requested_team: str | None = None,
) -> str:
    """Append the detached run as one JSONL record and return the job id.

    O_APPEND single-write (CL-11): POSIX guarantees atomicity for small
    writes on O_APPEND fds, so concurrent spawns cannot lose or interleave
    each other's records. Readers tolerate a partial trailing line.
    ``finished_at``/``exit_code`` start unset; the worker appends a terminal
    record carrying both when the run exits (CL-09).
    """
    jobs_path = _ensure_logs_dir() / JOBS_FILE

    job_id = job_id or uuid4().hex[:12]
    record = {
        "id": job_id,
        "started_at": datetime.now().astimezone().isoformat(),
        "prompt": prompt,
        "log": str(log_path),
        "pid": pid,
        "process_generation": _process_generation(pid),
        "status": "starting",
        "requested_team": requested_team,
        "finished_at": None,
        "exit_code": None,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        fd = os.open(str(jobs_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        # Best-effort ledger: never let bookkeeping kill the spawn.
        pass
    return job_id


def read_job_records() -> list[dict[str, Any]]:
    """Parse the JSONL ledger; tolerate a partial final line and any stray
    corruption by skipping it (the ledger must never break a reader)."""
    records: list[dict[str, Any]] = []
    # Resolved, not created: a read must not be the thing that materialises the
    # logs directory on a root that has none.
    jobs_path = logs_dir() / JOBS_FILE
    if not jobs_path.exists():
        return records
    try:
        text = jobs_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return records
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            loaded = json.loads(line)
        except ValueError:
            continue  # partial trailing line or corrupt record — skip
        if isinstance(loaded, dict):
            records.append(loaded)
    return records


#: Exit codes that mean "stopped by a signal/interrupt" (128 + SIGINT, 128 + SIGTERM).
_STOP_EXIT_CODES = (130, 143)


def classify_exit(exit_code: int, stop: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """``(status, detail)`` for a worker's exit: the ledger's stop vocabulary.

    WHY 130/143 IS NO LONGER JUST ``cancelled``. Exit 130 is shared by a stop a
    person or supervisor asked for and a SIGTERM nobody explained; mapping both to
    ``cancelled`` is what made twelve unexplained terminations on 2026-09-30 read
    as twelve cancellations. So the status follows the EVIDENCE the worker carried
    (``stop``, filled by ``exec_worker``):

    * a supervisor ``stop`` (``via == "control-stop"``) or a SIGTERM that paired to
      a covering DELIBERATE stop marker -> ``cancelled``, ``stop_class: deliberate``;
    * a SIGTERM paired to a covering involuntary marker (``deliberate: false``)
      -> ``interrupted``, ``stop_class: attributed-involuntary`` — someone named
      themselves, but nobody asked for the stop;
    * a SIGTERM with no covering marker, or an interrupt with none ->
      ``interrupted``, ``stop_class: unattributed-signal``. The sender is
      unknowable on this platform and the row says so rather than claiming a
      cancellation.

    A clean exit (0) or an ordinary failure carries no detail at all. The mapping
    is deliberately ONE function: reverting to the old vocabulary is a one-line
    change here.
    """
    if exit_code == 0:
        return "succeeded", {}
    if exit_code not in _STOP_EXIT_CODES:
        return "failed", {}
    from local_operator.session.runtime import signal_receipt

    facts = stop or {}
    entry = facts.get("signal") if isinstance(facts.get("signal"), dict) else None
    detail: dict[str, Any] = {}
    if facts.get("via") == "control-stop":
        stop_class = signal_receipt.CLASS_DELIBERATE
    elif entry is not None:
        stop_class = signal_receipt.stop_class_of(entry)
    else:
        stop_class = signal_receipt.CLASS_UNATTRIBUTED_SIGNAL
    marker = entry.get("stop_marker") if entry is not None else None
    stop_obj: dict[str, Any] = {"via": facts.get("via") or ("signal" if entry else "exit-code")}
    if entry is not None:
        stop_obj["signal"] = {
            key: entry.get(key) for key in ("name", "number", "at", "sender", "sanction")
        }
    if isinstance(marker, dict):
        stop_obj["marker"] = marker
        if marker.get("sweep_id"):
            detail["sweep_id"] = marker["sweep_id"]
    detail["stop_class"] = stop_class
    detail["stop"] = stop_obj
    status = "cancelled" if stop_class == signal_receipt.CLASS_DELIBERATE else "interrupted"
    return status, detail


#: Statuses the ledger can hold, ranked so a fold never lets a late row
#: regress a worker's ready/terminal record (the order ``job_status`` folds
#: with; shared here so the append-reader below cannot spell a second one).
_STATUS_RANK = {
    "starting": 0,
    "running": 1,
    "succeeded": 2,
    "failed": 2,
    "cancelled": 2,
    "interrupted": 2,
}


def read_job_records_since(path: Path, offset: int) -> tuple[int, list[dict[str, Any]]]:
    """Complete JSONL rows appended after ``offset``, and the new offset to
    resume from.

    THE WAITERS' READER (readiness poll below; the bulk-resume follow-up). The
    ledger is append-only, so a watcher only ever needs the bytes written since
    its last look — while :func:`read_job_records` re-reads and re-parses the
    WHOLE file on every call, and the launcher used to call it on a 50 ms grid
    for up to 5 s. Measured on the operator's machine: the live ledger is
    ~682 KB / ~690 rows, so the old shape re-parsed the full history ~100 times
    per launch and every one of those parses ran again in each child of a bulk
    resume (15 children x ~50 polls, i.e. ~750 full-file parses for one
    morning's set — pure repeated work, none of it new information).

    Only COMPLETE lines are consumed: a partial trailing line (the writer's
    ``O_APPEND`` write is atomic per row, but a reader can still catch an
    in-flight one) is left unconsumed and returned unread on the next call,
    so no caller ever sees a torn row. Corruption is skipped exactly as
    :func:`read_job_records` skips it.

    A file that is MISSING or has SHRUNK (truncated, replaced, cleaned by
    retention) answers ``(0, [])``: the caller's next call then re-reads from
    the start, which is the correct fallback and cannot lose a row it needed —
    the durable fold always remains :func:`job_status`'s job.

    Never raises: any read problem yields ``(offset, [])`` so a waiter can
    keep polling exactly as before.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return 0, []
    if size < offset:
        return 0, []
    if size == offset:
        return offset, []
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read(size - offset)
    except OSError:
        return offset, []
    cut = data.rfind(b"\n")
    if cut < 0:
        # Only a partial line so far; keep the offset and let the writer finish.
        return offset, []
    new_offset = offset + cut + 1
    rows: list[dict[str, Any]] = []
    for line in data[:cut].decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            loaded = json.loads(line)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            rows.append(loaded)
    return new_offset, rows


def update_job_exit(job_id: str, exit_code: int, stop: dict[str, Any] | None = None) -> None:
    """Append the terminal record for ``job_id`` (CL-09): ``finished_at`` +
    ``exit_code``. Append-only keeps this race-free; consumers take the
    latest record per id, so the terminal record supersedes the spawn one.

    ``stop`` is what the worker learned about how it was stopped; see
    :func:`classify_exit` for how it shapes ``status`` and the additive
    ``stop_class`` / ``stop`` / ``sweep_id`` keys. Optional so older callers are
    unchanged; a normal exit writes none of those keys.
    """
    jobs_path = _ensure_logs_dir() / JOBS_FILE
    try:
        status, detail = classify_exit(exit_code, stop)
    except Exception:  # noqa: BLE001 — classification must never cost the terminal row
        status = (
            "succeeded" if exit_code == 0 else "cancelled" if exit_code in (130, 143) else "failed"
        )
        detail = {}
    update = {
        "id": job_id,
        "finished_at": datetime.now().astimezone().isoformat(),
        "exit_code": exit_code,
        "pid": os.getpid(),
        "process_generation": _process_generation(os.getpid()),
        "status": status,
        **detail,
    }
    try:
        fd = os.open(str(jobs_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
        try:
            os.write(fd, (json.dumps(update, ensure_ascii=False) + "\n").encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        pass


def _process_generation(pid: int) -> str | None:
    # Reuse the resource reaper's locale-stable start token; bare PID liveness
    # must never credit a recycled process with keeping this job alive.
    from local_operator.tools.group_reaper import _owner_start_token

    return _owner_start_token(pid)


def update_job_running(job_id: str, session: Any) -> None:
    from local_operator.session.runtime.registry import record_path

    update = {
        "id": job_id,
        "session_id": session.session_id,
        "pid": os.getpid(),
        "process_generation": _process_generation(os.getpid()),
        "status": "running",
        "team": session.active_team_name,
        "session_directory": str(session._transcript.directory),
        "runtime_path": str(record_path(os.getpid())),
    }
    _append_job_update(update)


def _append_job_update(update: dict[str, Any]) -> None:
    path = _ensure_logs_dir() / JOBS_FILE
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_BINARY, 0o600)
    try:
        os.write(fd, (json.dumps(update, ensure_ascii=False) + "\n").encode())
    finally:
        os.close(fd)


def job_status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
    """Fold the existing append-only ledger without allowing late spawn rows
    to regress a worker's ready/terminal record. Dead owners are interrupted,
    never successful, and reconciliation never acts on their resources.
    """
    result: dict[str, Any] = {}
    rank = _STATUS_RANK
    current = -1
    for row in read_job_records():
        if row.get("id") != job_id:
            continue
        level = rank.get(row.get("status", "starting"), 0)
        if level < current:
            for key, value in row.items():
                result.setdefault(key, value)
            continue
        result.update(row)
        current = level
    if reconcile and result.get("status") in ("starting", "running"):
        from local_operator.tools.group_reaper import _owner_is_dead

        generation = result.get("process_generation")
        pid = result.get("pid")
        if pid and generation and _owner_is_dead(pid, generation) is True:
            # ``stop_class`` names WHICH interruption this is: the owner is dead
            # and left no terminal row, so nothing — not even a catchable signal —
            # was recorded by the worker. That is the SIGKILL-class bucket (kill -9,
            # crash, OOM, power loss), distinct from ``unattributed-signal``, where
            # the worker was alive to say it had been signalled.
            update = {
                "id": job_id,
                "status": "interrupted",
                "stop_class": "unattributed-death",
                "finished_at": datetime.now().astimezone().isoformat(),
            }
            _append_job_update(update)
            result.update(update)
    if result.get("status") == "running":
        # "Waiting for you" and "working" are the two states a detached run can
        # be in, and they are the ones a user must tell apart — a supervised run
        # parked on a gate reports `running` forever, and neither --status nor
        # the log said so. `lop sessions` already computes this from the live
        # runtime record; read the same field rather than inventing a second
        # source of truth. NOT persisted to the ledger: it is live state that
        # goes stale the moment the gate is answered, whereas every ledger row
        # is a durable fact about the run.
        result["pending"] = _live_pending(result.get("runtime_path"))
    return result


def _live_pending(runtime_path: str | None) -> str | None:
    """What the live runtime says this run is blocked on, or ``None``.

    Reads the record the run already publishes. Absent/unreadable/older-runtime
    records answer ``None`` — an unknown answer must never be reported as a
    parked gate, and a status read must not fail because a worker just exited.
    """
    if not runtime_path:
        return None
    try:
        with open(runtime_path, encoding="utf-8") as handle:
            return json.load(handle).get("pending") or None
    except (OSError, ValueError):
        return None


def resolve_hosting_model_dry(exec_args: ExecArgs) -> tuple[str, str]:
    """Preflight hosting/model resolution WITHOUT spawning (CL-09).

    Uses the exact same precedence path the worker will use (agent > flag >
    team > config) via the composition root's ``resolve_agent``/
    ``resolve_hosting_model`` plus the registry's agent-id lookup, raising
    ``ValueError`` with the legacy message shapes when unconfigured.
    """
    from local_operator.agents import AgentRegistry, agents_store_present
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir
    from local_operator.session_factory import resolve_agent, resolve_hosting_model

    # config_dir(), not ``Path.home() / ".local-operator"``: the same missed copy
    # fixed in ``_make_default_session_factory`` below. Preflight's whole purpose
    # is to resolve hosting/model through the EXACT path the worker will use, so
    # reading a different config root than the worker does defeats it — with
    # LOCAL_OPERATOR_CONFIG_DIR set this validated against the developer's real
    # agents and config and then spawned a worker that used the override's.
    base_dir = config_dir()
    config_manager = ConfigManager(base_dir)
    # GUARDED (review round 2, finding 1): build the registry only when it has
    # something to answer — an agent selector, or a store already on disk.
    # ``resolve_agent`` returns ``None`` for a selector-less call WITHOUT
    # reading the registry, so on a truly fresh root the old unconditional
    # construction wrote ``config/agents/`` for an answer nothing consumed,
    # and it did so on BOTH launch arms before the deny-trap advisory could
    # reach its fresh-root branch (foreground: the ``cli.py`` preflight then
    # ``run_exec``; background: ``_spawn_background``). A selector keeps the
    # construction exactly as it was — ``--agent`` creates on a miss, so the
    # registry is load-bearing there — and a store that EXISTS is still
    # constructed (migrations included) even without one, preserving prior
    # behaviour byte for byte.
    agent_registry: AgentRegistry | None = (
        AgentRegistry(base_dir)
        if (exec_args.agent_name or exec_args.agent_id) or agents_store_present(base_dir)
        else None
    )
    # THE TEAM RUNG (§4.4) for `exec --team` (QA round 1, Q1): the worker's
    # ladder falls back to the resolved team's stored model suggestion below
    # agent/flag and above config, so the dry preflight must carry the same
    # value or its key check validates a provider the run will not use --
    # refusing a runnable suggestion where the config default is unkeyed, and
    # letting an unkeyed suggestion die mid-boot on the mirror. Resolved by
    # name from the same registry ``exec_startup.resolve_startup`` reads, and
    # carried as the SAME ``team_model_suggestion`` attribute the session args
    # carry, so ``session_factory._team_suggestion_pair`` stays the pair's one
    # reader (a half pair degrades to None there, never a torn value here).
    team_suggestion = None
    if exec_args.team:
        from local_operator.teams import TeamRegistry

        team = TeamRegistry(base_dir).get_team_by_name(exec_args.team)
        team_suggestion = team.model_suggestion if team is not None else None
    selector_args = argparse.Namespace(
        hosting=exec_args.hosting,
        model=exec_args.model,
        agent_name=exec_args.agent_name,
        agent_id=exec_args.agent_id,
        # Preflight must resolve the same saved selection as the session factory;
        # otherwise a resume can be refused for an unrelated global provider key.
        resume=exec_args.resume,
        team_model_suggestion=team_suggestion,
    )
    # ``agent_registry`` is None only when no selector is present (the guard
    # above) — which is exactly the case ``resolve_agent`` answers with
    # ``None`` before it reads the registry, so this branch is that same
    # answer without the construction's write.
    agent = resolve_agent(selector_args, agent_registry) if agent_registry is not None else None
    return resolve_hosting_model(agent, selector_args, config_manager)


def _spawn_background(command: str, exec_args: ExecArgs) -> int:
    """Spawn the detached worker, register the job, report, return 0.

    Detachment semantics: ``start_new_session=True`` on POSIX so the worker
    survives this CLI process exiting (Windows has no sessions — the child is
    detached by virtue of not being waited on). stdout/stderr go to the log
    file so the worker's full run is inspectable after the fact.

    Preflight (CL-09): hosting/model (and agent-id lookup) are validated via
    the same resolution path the worker uses BEFORE any spawn; a failure
    prints the legacy error shape and returns non-zero without spawning.
    """
    try:
        resolve_hosting_model_dry(exec_args)
    except ValueError as exc:
        print(  # i18n: ignore SGR colour codes around extracted copy, not prose
            "\n\033[1;31m" + _t(_wd.error_line(error=str(exc))) + "\033[0m",
            file=sys.stderr,
        )
        # Return 1, not -1: this becomes the process exit code via exit(main()),
        # and a negative return maps to exit 255 (item 18's contract is that a
        # preflight failure exits with a clean non-zero, not a wrapped -1).
        return 1
    except Exception as exc:  # noqa: BLE001 — never spawn blind
        print(  # i18n: ignore SGR colour codes around extracted copy, not prose
            "\n\033[1;31m" + _t(_wd.error_preflight(error=str(exc))) + "\033[0m",
            file=sys.stderr,
        )
        return 1

    logs_root = _ensure_logs_dir()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = uuid4().hex[:12]
    log_path = logs_root / f"exec-{timestamp}-{slugify(command)}-{job_id}.log"
    argv = build_worker_argv(command, exec_args)
    argv.append(f"--job-id={job_id}")
    # The worker is spawned through ``macos_disclaim.spawn_disclaimed`` — the
    # one helper that detaches per platform AND, on macOS, disclaims the
    # responsibility chain this CLI inherited, so a force-quit of the desktop
    # app at the root of that chain can never sweep an exec worker
    # (2026-10-09 incident). The helper owns ``start_new_session``,
    # ``close_fds`` and stdio wholesale, and falls back to the previous
    # ``subprocess.Popen(..., **detached_popen_kwargs())`` shape exactly where
    # the platform lacks the lever; see the module for the fallback contract.
    # It also records ``LOP_SPAWN_CHAIN`` for the worker's signal receipt.

    # Name the detached worker in the OS process listing, keyed by the job id
    # this call already prints to the user, so `ps` and `lop`'s own job output
    # agree on one handle. `spawn_identity` supplies BOTH axes as a pair: the
    # label is `argv[0]` when a branded image was planted, and where one could
    # not be, the interpreter arrives unlabelled — a label on its own would be
    # EXECUTED as a path on POSIX, and on Linux it would also empty the child's
    # `sys.executable` (see `procname.spawn_identity`).
    from local_operator import procname

    # Branding must describe the selected generation too. Replacing only
    # argv[0] with this parent's image would silently undo current selection.
    if argv[0] == sys.executable:
        argv0, executable = procname.spawn_identity(procname.LABEL_EXEC, job=job_id)
    else:
        argv0, executable = procname.spawn_identity_for_interpreter(
            procname.LABEL_EXEC, argv[0], job=job_id
        )
    argv = list(argv)
    argv[0] = argv0

    with _open_log_file(log_path) as log_handle:
        log_handle.write(
            f"# local-operator exec background job\n# prompt: {command}\n".encode("utf-8")
        )
        log_handle.flush()
        try:
            process = spawn_disclaimed(
                argv,
                executable=executable,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        except DeadBootstrapError:
            # The port died during preflight. No worker owns this job log.
            log_path.unlink(missing_ok=True)
            raise

    _append_job_record(log_path, command, process.pid, job_id=job_id, requested_team=exec_args.team)
    # --json and --background are independent flags, so these notices must not
    # land on stdout: a consumer parsing the event stream would hit two
    # unparseable lines before any event.
    import time

    # Readiness is not completion: bound the launcher's wait and report an
    # honest 'starting' receipt when provider/session initialization is slow.
    #
    # THE WAIT READS THE LEDGER BY APPEND ONLY. The old shape called
    # ``job_status`` every 50 ms, and ``job_status`` re-parses the WHOLE ledger
    # — ~682 KB of it on this host's live store — so one launch spent ~100
    # full-file parses waiting on rows that can only ever be APPENDED. The
    # delta reader consumes exactly the new bytes, which makes the wait's cost
    # track the worker's own progress instead of the file's whole history (the
    # bulk-resume children were paying this ~50 times each). The fold here is
    # deliberately minimal: it only decides WHEN TO STOP WAITING, and the
    # authoritative receipt below still comes from a full ``job_status`` read,
    # so a missed row can at worst make the wait run to its full 5 s — never
    # change what is printed.
    deadline = time.monotonic() + 5.0
    state = job_status(job_id, reconcile=False)
    jobs_path = logs_dir() / JOBS_FILE
    try:
        offset = jobs_path.stat().st_size
    except OSError:
        offset = 0
    while state.get("status") == "starting" and time.monotonic() < deadline:
        if process.poll() is not None:
            break
        time.sleep(0.05)
        offset, appended = read_job_records_since(jobs_path, offset)
        for row in appended:
            if row.get("id") != job_id:
                continue
            # Rank-guarded like ``job_status``'s fold: a newer row may only
            # advance the status, so a stray late 'starting' cannot stall the
            # wait and an out-of-order read cannot regress it.
            current = _STATUS_RANK.get(str(state.get("status") or ""), 0)
            if _STATUS_RANK.get(str(row.get("status") or ""), 0) >= current:
                state.update(row)
    state = job_status(job_id)
    status = state.get("status", "starting")
    # The job/session split is the receipt's whole reason for existing, but two
    # twelve-hex ids in the same shape do not carry it on their own: say which
    # is the execution receipt and which is the conversation, and give each an
    # imperative rather than leaving `Session:` a bare parenthetical.
    failure = _worker_failure(log_path) if status == "failed" else ""
    # The reason is already written to a file whose path we hold, and the
    # launcher is still in the foreground: making the user open a log to read a
    # one-line validation error is a gap we can close for free.
    receipt = f"Background job {job_id}: {status}"
    # The receipt's skeleton (``Background job ``, the id, ``: ``, the status
    # token) is the machine contract §1.2.2 pins — it is composed HERE, never
    # catalogue-side, so no translation can move it. The prose around it
    # (the "execution receipt" clarifier and the failure tail) is catalogue-
    # owned and joins after the token.
    receipt += (
        _t(_wd.receipt_failure_suffix(failure=failure)) if failure else _t(_wd.receipt_suffix())
    )
    print(receipt, file=sys.stderr)
    if state.get("session_id"):
        print(_t(_wd.session_pointer(session_id=str(state["session_id"]))), file=sys.stderr)
    print(_t(_wd.status_pointer(job_id=str(job_id))), file=sys.stderr)
    print(_t(_wd.log_pointer(log_path=str(log_path))), file=sys.stderr)
    if getattr(exec_args, "control", False):
        # A supervised run can park on a gate and sit at `running` indefinitely.
        # `lop sessions` is the one command that shows what a run NEEDS, and it
        # was the one command this receipt never mentioned.
        print(_t(_wd.waiting_on_you()), file=sys.stderr)
    elif status in ("starting", "running"):
        # The receipt is where a launch is read back, so a run nobody can
        # approve has to say so HERE rather than only in a transcript of
        # denials (see ``_deny_trapped_advisory``). Printed only while the run
        # is live: a launch that already failed carries its own reason above.
        advisory = _deny_trapped_advisory(exec_args)
        if advisory is not None:
            print(advisory, file=sys.stderr)
    return 1 if status in ("failed", "cancelled", "interrupted") else 0


def _worker_failure(log_path: Path) -> str:
    """The worker's own last error line, for a launch that already failed.

    Best-effort by contract: the receipt is strictly better with the reason and
    must never be lost to a race on the log file, so any read problem yields an
    empty string and the caller prints the plain status it already had.
    """
    try:
        lines = [line.strip() for line in log_path.read_text(errors="replace").splitlines()]
    except OSError:
        return ""
    for line in reversed(lines):
        if line and not line.startswith("#"):
            return line[:200]
    return ""


def _make_default_session_factory(exec_args: ExecArgs, team: Any | None = None) -> SessionFactory:
    """Bind the shared composition root to this exec invocation.

    Builds the legacy managers from the app config dir and an argparse
    namespace carrying the effective selectors. All engine imports stay
    inside :mod:`local_operator.session_factory`; ``create_session`` is
    async, so this factory returns an awaitable the runner awaits.

    ``team`` is the resolved ``--team`` team, when the run has one. Its stored
    model suggestion travels into the session args as its OWN attribute --
    never synthesized ``--hosting``/``--model`` flags: a synthesized flag is
    indistinguishable from one the user typed, and resume treats a typed flag
    as a deliberate override (``session.session._restore_selected_model``'s
    skip-set), which a stored suggestion must never become. The session
    factory reads the attribute on the FRESH path only, below agent row and
    flag and above the config default (design §4.4).
    """

    def factory() -> Any:
        from local_operator.agents import AgentRegistry
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir
        from local_operator.session_factory import create_session

        # config_dir(), not ``Path.home() / ".local-operator"``: this was the
        # last hardcoded copy of that path, and it made `exec` the one entry
        # point that ignored LOCAL_OPERATOR_CONFIG_DIR — so an exec run wrote
        # its transcript, its autosave agent and its session directory into
        # the developer's real config dir even when the environment pointed
        # somewhere else, which is precisely the divergence paths.py exists
        # to prevent (and which makes exec impossible to isolate in a test or
        # a benchmark).
        base_dir = config_dir()
        config_manager = ConfigManager(base_dir)
        agent_registry = AgentRegistry(base_dir)

        session_args = argparse.Namespace(
            hosting=exec_args.hosting,
            model=exec_args.model,
            agent_name=exec_args.agent_name,
            agent_id=exec_args.agent_id,
            yolo=exec_args.yolo,
            train=exec_args.train,
            resume=exec_args.resume,
            # Read by ``session_factory._prepare`` through the stamp, its only
            # consumer: the value decides which ``origin.json`` the run gets,
            # and therefore whether every listing hides it. Carried in BOTH
            # narrow namespaces (here and the detached worker's) because the
            # factory receives this namespace and nothing wider.
            workstream=exec_args.workstream,
            # The team-launch model suggestion (§4.4), or None for every run
            # without a team. ``session_factory.resolve_hosting_model_with_source``
            # reads it on the fresh path, below agent/flag and above config;
            # an ordinary attribute, so it can never masquerade as a user flag.
            team_model_suggestion=team.model_suggestion if team is not None else None,
        )
        # ``lop exec --temporary``: read by ``session_factory._prepare`` (via
        # ``getattr``, default off) on the FRESH path only, which writes and
        # verifies the mark before the first turn. Bound ONLY when asked: this
        # namespace is pinned field-for-field to ``SessionSpec.to_namespace``
        # (the SDK's published eight-field shape, which has no temporary
        # chats), so an ordinary run must hand the factory exactly that shape.
        if exec_args.temporary:
            session_args.temporary = True
        # Exec constructs an in-process Session, so it never calls _spawn_runtime.
        # Keep the shared resolver here at that separate lifetime boundary.
        # A RESUME HONOURS THE SESSION'S RECORDED MOVE, like every other path that
        # starts a session without being told where. `lop exec --resume` spawned at
        # the PROCESS's cwd, which is a caller naming a directory for a session
        # whose own record may already say it lives somewhere else: the child's boot
        # then reconcile-settled a real move as ``superseded``, so the documented
        # remedy for a viewer-less session ("it starts in the destination the next
        # time it is engaged -- a message, a wake, or `lop exec`") destroyed the
        # move instead (QA round 1, Q1).
        #
        # The resolver keeps an explicit choice: a cwd that is neither the record's
        # source nor its destination is honoured untouched. A record that cannot be
        # read becomes a refusal -- reported as "exec failed: <why>" -- rather than
        # a spawn in the wrong tree. Shared with the ``--background`` worker, which
        # had no such block at all (see ``exec_session.resume_start_cwd``).
        from local_operator.exec_session import resume_start_cwd

        session_cwd = resume_start_cwd(base_dir, exec_args.resume)
        return create_session(session_args, config_manager, agent_registry, cwd=session_cwd)

    return factory


#: The conventional "read the prompt from stdin" argument, as codex and other
#: CLI harnesses spell it. Supervisors pipe a composed prompt file rather than
#: passing it in argv, which is both visible in ``ps`` and bounded by ARG_MAX.
STDIN_PROMPT_SENTINEL = "-"


def resolve_prompt(
    command: str | None, *, stdin_text: str | None = None, has_loop: bool = False
) -> str:
    """Return the prompt to run, reading stdin when ``command`` is ``-``.

    Resolved BEFORE the ``--background`` branch on purpose: the background
    worker receives its prompt through argv (:func:`build_worker_argv`), so a
    stdin prompt left unresolved would spawn a worker whose prompt is the
    literal ``-`` — the same class of silent-wrong-input bug the ``resume``
    field documents having already been fixed once, one process boundary out.

    ``has_loop`` reports that ``--loop``/``--loop-goal`` was given, which is a
    DECLARATION that this run has no prompt. Without it an omitted positional
    fell through to an unbounded ``sys.stdin.read()`` on any non-TTY stdin, and
    a pipe whose writer stays open never sends EOF — so the documented
    ``lop exec --goal X --loop 3`` hung forever, with no output, under every
    supervisor that hands its child an inherited pipe (a CI runner, a cmux
    surface, ``Popen(stdin=PIPE)``). An explicit ``-`` still reads, because
    that is the user asking for stdin rather than merely inheriting one.

    ``stdin_text`` is injectable so the behaviour is testable without a real
    pipe on the process.
    """
    if command is None:
        if stdin_text is None and (has_loop or sys.stdin.isatty()):
            return ""
    elif command != STDIN_PROMPT_SENTINEL:
        return command
    text = sys.stdin.read() if stdin_text is None else stdin_text
    return text.strip()


def reject_detached_supervisor_fd(args: ExecArgs) -> str | None:
    """Why ``--background --supervisor-fd`` is refused, or ``None`` when it is fine.

    THE COMBINATION CANNOT WORK, so it is refused rather than degraded. The
    descriptor names one end of a socketpair the SUPERVISOR holds; ``--background``
    detaches a worker and the launcher that owns that end exits immediately, so the
    run's upward capability write finds a closed peer. The observable outcome would
    be a run that appears supervised and whose cards nobody can approve — the
    failure mode the whole stage exists to remove. The design names the row: a
    detached ``--background --control`` run has no live supervisor, and unattended
    approval there is ``--yolo`` or ``tool_approval_mode: auto``.

    Also refused WITHOUT ``--control``: nothing installs a supervisor's gate on an
    unsupervised run, so a descriptor there asks for authority over a surface that
    does not exist.
    """
    if args.supervisor_fd is None:
        return None
    if args.background:
        return (
            "--supervisor-fd cannot be combined with --background: the background "
            "launcher exits, so nothing holds the other end of the supervisor's "
            "socket and the run could never hand its capability up. Use --yolo or "
            "tool_approval_mode: auto for an unattended run."
        )
    if not args.control:
        return (
            "--supervisor-fd requires --control: only a supervised run installs the "
            "gates a supervisor credential could answer"
        )
    return None


def _declared_by_profile(name: str | None) -> bool:
    """Whether the named role's own allow-list answers the deny trap (M2).

    ``--tools`` is not the only declaration that stands as the approval for
    its own members in an unattended run: a ``lop exec --profile reviewer``
    run resolves its inventory from the seed's ``tools:`` list
    (``exec_startup.declared_tool_inventory``), and that list is exactly what
    approves its write/exec members where nobody can be asked. The advisory
    must consult the same source of truth, or it tells a run that will work
    that it will be denied (review round 1, M2).

    Resolution is best-effort and matches the session side by value, not by
    identity: an unresolvable name resolves to "no declaration" and leaves
    the advisory on — ``resolve_startup`` refuses such runs before this is
    reached anyway.

    DOCUMENTED LIMITS (post-merge review of #1597). This is a launch-time
    oracle, and it is narrower than the session's own resolution in two known
    ways. ``--resume`` restores a stored role attachment INSIDE the session,
    with no ``--profile`` on this command line, so a resumed run whose role
    declares tools still prints the advisory — the copy stays true (calls that
    need approval will be denied; the role's own members do not need it), but
    the suppression is narrower than the session's. Conversely, a role's
    allow-list approves only its members, so a call outside it still denies
    with no advisory: the declaration bounds reach rather than approving the
    run. Sharing one predicate with ``exec_startup.declared_tool_inventory``
    would close both gaps, but that function needs the live session and runs
    after this point; it is a recorded follow-up, not a claim of equivalence.
    """
    if not name:
        return False
    try:
        from local_operator.agent_profiles import resolve_profile_or_specialist
        from local_operator.agents import AgentRegistry, agents_store_present
        from local_operator.paths import config_dir

        config_root = config_dir()
        # GUARDED so a best-effort probe cannot WRITE: ``AgentRegistry``'s
        # constructor creates ``config_dir`` and ``config_dir/agents`` when
        # missing (then runs its migrations), and a launch-path check has no
        # business creating directories (post-merge review of #1597; round 1,
        # finding 2). ``agents_store_present`` counts BOTH shapes — the
        # per-agent tree and a legacy ``agents.json`` — so a legacy root still
        # resolves its registered roles here rather than being reported as
        # "no declaration" (round 1, finding 3); a truly fresh root constructs
        # nothing and the packaged seeds resolve without a registry. The same
        # predicate guards the sibling writer in
        # ``exec_startup.resolve_startup``, which fires before this probe.
        #
        # Flagged for review, not settled here: on a legacy ``agents.json``
        # root the construction this predicate permits still runs the
        # registry's migrations — a write triggered by a name check. That
        # migration is what the session side runs too, so name resolution
        # stays identical; whether a launch-time CHECK should be what triggers
        # a migration is a question for the store's design, not this probe.
        registry = AgentRegistry(config_root) if agents_store_present(config_root) else None
        _kind, profile, _prompt, _display = resolve_profile_or_specialist(name, registry=registry)
    except Exception:  # noqa: BLE001 — an odd registry means "no declaration"
        return False
    return profile is not None and bool(profile.tools)


def _saved_auto_approval() -> bool:
    """Whether ``tool_approval_mode: auto`` is saved in this run's config root.

    A detached run requires a saved choice, like a mesh request. The read
    does not create a config directory or quarantine an unreadable file.
    """
    from local_operator.session_factory import saved_tool_approval_is_auto

    return saved_tool_approval_is_auto()


def _deny_trapped_advisory(args: ExecArgs) -> str | None:
    """The launch advisory for a run whose approval calls nobody can answer.

    A headless run has no terminal to prompt on, and ``--background``'s worker
    is spawned with ``stdin=DEVNULL``, so every write/exec tool call is denied
    by the CLI's headless gate unless one of the flags that makes the run
    answerable is present: ``--control`` (cards park for a supervisor),
    ``--yolo`` (approve every tier inline), or a tool declaration (``--tools``,
    or a role whose own allow-list resolves through ``--profile`` — both are
    the declaration ``exec_startup.apply_startup`` lets stand as the approval
    exactly where nobody can be asked), or the operator's saved default —
    ``tool_approval_mode: auto``, which the headless gate itself reads (see
    ``ConfigManager.tool_approval_decision``). Before this advisory the
    operator's
    first evidence of the trap was a transcript of denials for calls no user
    had seen; this is the same news told BEFORE the run, which is the half
    that was missing.

    Returns the two-line advisory to print to stderr, or ``None`` when the run
    can be approved on (a foreground tty) or a flag answers the gate. A tty
    gets ``None`` because its y/N prompt IS the answer, and the advisory must
    not decorate a run that already works.
    """
    if args.control or args.yolo:
        return None
    from local_operator.exec_startup import parse_tool_inventory

    if parse_tool_inventory(getattr(args, "tools", None)):
        return None
    if _declared_by_profile(getattr(args, "profile", None)):
        return None
    if not args.background and (sys.stdin is not None and sys.stdin.isatty()):
        return None
    # THE SAVED DEFAULT IS AN ANSWER TOO (2026-09-28 addendum). The headless
    # gate reads ``tool_approval_mode`` now
    # (``ConfigManager.tool_approval_decision``), so a config-``auto`` run's
    # calls answer inline — and warning "any tool call ... will be denied" over
    # it is the M2 hazard wearing its other face: telling a run that will work
    # that it will be denied. Best-effort on purpose; see the helper.
    from local_operator.session_factory import local_tool_approval_is_auto

    # Only the foreground local path adopts Auto without a saved choice.
    if _saved_auto_approval() if args.background else local_tool_approval_is_auto():
        return None
    return _t(_wd.approval_advisory())


def run_exec(command: str | None, args: ExecArgs) -> int:
    """Entry point for the ``exec`` subcommand (README contract: exit 0 on
    success, non-zero on error).

    ``--background`` detaches and returns 0 immediately; foreground builds a
    session via the shared factory (or the monkeypatched test factory) and
    runs one prompt headless through :func:`run_print_mode` — subscribe
    first, prompt once, map error/abort to exit 1. A ``prompt()`` that
    RAISES also maps to exit 1 with the error on stderr (CL-19), never the
    interactive red banner: exec is machine-driven.

    A ``command`` of ``-`` means "read the prompt from stdin"; it is resolved
    here so the foreground and ``--background`` paths run the same text.

    ``--control`` wraps the foreground run in a session runtime (record +
    control socket) so a supervisor can steer and cancel it; the endpoint goes
    to STDERR because stdout is the payload stream.
    """
    from local_operator.exec_startup import resolve_startup
    from local_operator.secrets import access as secrets_access

    # A `lop exec` started from a tool's shell hosts a NEW session (here, or in the
    # ``--background`` worker spawned from this environment), so the tool's
    # ``LOCAL_OPERATOR_SESSION_ID`` names its parent, not it (#3436 review R1-1).
    secrets_access.forget_inherited_session_id()

    refusal = reject_detached_supervisor_fd(args)
    if refusal is not None:
        print(
            # i18n: ignore stable prefix + dynamic payload
            f"exec failed: {refusal}",
            file=sys.stderr,
        )
        return 1
    has_loop = args.loop is not None or args.loop_goal is not None
    try:
        team = resolve_startup(args)
        command = resolve_prompt(command, has_loop=has_loop)
    except (ValueError, OSError) as exc:
        print(
            # i18n: ignore stable prefix + dynamic payload
            f"exec failed: {exc}",
            file=sys.stderr,
        )
        return 1
    # The positional is optional so a loop-only or piped run can omit it
    # (argparse cannot express "required unless --loop/--loop-goal/stdin"), so
    # the requirement is enforced here — naming the ways to supply one rather
    # than reporting a bare "empty prompt". Each refusal below answers the
    # BELIEF that produced it, not merely the missing argument: a user who
    # typed --goal expected the TUI's /goal, which also sends the text.
    if not command.strip() and not has_loop:
        if args.clear_goal:
            # `exec failed: ` is the machine-stable prefix §1.2.2 pins; the
            # sentence after it is catalogue-owned (the anchor never enters a
            # translation unit).
            print(
                f"exec failed: {_t(_wd.clear_goal_needs_start())}",
                file=sys.stderr,
            )
        elif args.goal:
            print(
                f"exec failed: {_t(_wd.goal_only_sets_objective())}",
                file=sys.stderr,
            )
        else:
            print(
                f"exec failed: {_t(_wd.no_prompt())}",
                file=sys.stderr,
            )
        return 1
    if args.background:
        from local_operator.macos_disclaim import bootstrap_port_dead

        try:
            # Refuse before model preflight or creating a prompt-bearing log.
            # The actual spawn checks again in case the port dies in between.
            if not bootstrap_port_dead():
                return _spawn_background(command, args)
        except DeadBootstrapError:
            pass
        from local_operator.session.runtime.launch import RuntimeStartupError

        print(
            # i18n: ignore stable prefix + dynamic payload
            f"exec failed: {RuntimeStartupError.dead_bootstrap()}",
            file=sys.stderr,
        )
        return 1

    # Foreground, non-tty only: say what will happen before it does. The
    # background half prints inside its launch receipt (see
    # ``_spawn_background``); a tty run gets nothing because its y/N prompt is
    # the answer the advisory would otherwise describe as missing.
    advisory = _deny_trapped_advisory(args)
    if advisory is not None:
        print(advisory, file=sys.stderr)

    import asyncio

    from local_operator.exec_session import run_session

    factory = default_session_factory or _make_default_session_factory(args, team)

    async def runner() -> int:
        session = factory()
        if asyncio.iscoroutine(session):
            session = await session
        run = run_session(session, command, args, team)
        if args.activity_fd is not None:
            from local_operator.exec_activity import observe_exec

            return await observe_exec(args.activity_fd, session, run)
        return await run

    try:
        return asyncio.run(runner())
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception as exc:  # noqa: BLE001 — CL-19: raising prompt = exit 1
        print(
            # i18n: ignore stable prefix + dynamic payload
            f"exec failed: {exc}",
            file=sys.stderr,
        )
        return 1
