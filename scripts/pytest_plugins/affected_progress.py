"""Per-test progress record for `scripts/affected_tests.py --run/--evidence`.

Loaded into the child pytest through `PYTEST_PLUGINS=affected_progress` (with
this directory prepended to PYTHONPATH) so the pasteable pytest argv in the
evidence block stays unchanged. Inert unless `LOP_AFFECTED_RECORD` names a file.

WHY its own append-only JSONL record and not pytest's `--junitxml`: #5008's
239-target run was OOM-killed at ~81% with the whole systemd scope, controller
included. JUnit XML is written once, at session finish, so that run left
nothing, and its `classname`/`name` pair does not round-trip to a node id a
resume could deselect. Here every finished test is one line, flushed as it
lands: a SIGKILL of the scope loses at most the line being written (flush hands
the bytes to the kernel, which keeps them across a process kill; no fsync, the
host staying up is assumed), and a worker crash or INTERNALERROR that ends the
session early leaves every test finished before it on disk.

Lines (one JSON object each, `kind` first):
  collected  {"ids": [...]}     node ids this session will run (post-deselection)
  done       {"nodeid", "outcome"} one per finished test (after its teardown)
  crashed    {"nodeid"}         xdist lost the worker mid-test: NOT done, so a
                                resume runs it again rather than inheriting a
                                verdict that was never reached
  internalerror / finish {"exitstatus"}  how the session ended, when it did

Only the controller writes (an xdist worker has `config.workerinput`), so the
file has one writer. Deselection of `LOP_AFFECTED_DONE` ids (a resume) runs
wherever collection runs: in-process, or on every xdist worker identically.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import IO, Any

import pytest

RECORD_ENV = "LOP_AFFECTED_RECORD"
DONE_ENV = "LOP_AFFECTED_DONE"
#: The name `scripts/affected_tests.py` puts in PYTEST_PLUGINS.
PLUGIN_NAME = "affected_progress"

#: Worst outcome wins when a test's phases disagree (a passing call with a
#: failing teardown is an error, a skip at setup is a skip).
_RANK = {"passed": 0, "skipped": 1, "xfailed": 2, "xpassed": 3, "error": 4, "failed": 5}

#: Where the controller reads its own cgroup (module constants: tests point
#: them at a fake tree).
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")

#: The line the controller prints at session start (Linux cgroup v2 only):
#: where THIS pytest process runs, and that cgroup's own memory.max, read from
#: inside the run. affected_tests.py parses it from the run's own output (its
#: `_CGROUP_LINE`) into the evidence block, so "was it under `lop services
#: heavy run`, with which kernel ceiling" is answered by the process that ran,
#: not inferred from how it was launched. Not a record line: a second run of
#: the same head and selection truncates the shared record when it starts.
#: xdist workers are forked from the controller: same cgroup.
CGROUP_LINE = "test-affected: pytest pid {pid} cgroup {cgroup} memory.max {memory_max}"


def cgroup_view() -> dict[str, Any] | None:
    """This process's cgroup v2 path and that cgroup's memory.max, or None.

    None off Linux / without cgroup v2 (no `0::` line): there is nothing to
    report, and the evidence then says "not recorded" rather than guessing.
    memory.max is the cgroup's OWN value (`max` = no limit set there); a
    `lop-heavy-*.scope` sets it from the run's memory budget.
    """
    try:
        lines = PROC_SELF_CGROUP.read_text().splitlines()
    except OSError:
        return None
    rel = next((line[3:].strip() for line in lines if line.startswith("0::")), None)
    if not rel:
        return None
    try:
        raw = (CGROUP_ROOT / rel.lstrip("/") / "memory.max").read_text().strip()
    except OSError:
        raw = "unreadable"
    return {"pid": os.getpid(), "cgroup": rel, "memory_max": raw}


def _is_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workerinput")


def _phase_outcome(report: pytest.TestReport) -> str:
    wasxfail = hasattr(report, "wasxfail")
    if report.failed:
        return "failed" if report.when == "call" else "error"
    if report.skipped:
        return "xfailed" if wasxfail else "skipped"
    if report.when == "call" and wasxfail:
        return "xpassed"
    return "passed"


class Recorder:
    """The controller-side writer; one instance per session."""

    def __init__(self, path: str) -> None:
        self._fh: IO[str] = open(path, "a", encoding="utf-8")
        self._outcomes: dict[str, str] = {}
        self._collected = False

    def _write(self, kind: str, **fields: Any) -> None:
        self._fh.write(json.dumps({"kind": kind, **fields}, sort_keys=True) + "\n")
        self._fh.flush()

    def _collected_once(self, ids: list[str]) -> None:
        # Every xdist worker reports the same collection; the first is enough.
        if not self._collected:
            self._collected = True
            self._write("collected", ids=ids)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        # In-process only: xdist's controller never collects (DSession returns
        # True from pytest_collection), so this does not fire there.
        self._collected_once([item.nodeid for item in session.items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node: Any, ids: list[str]) -> None:
        self._collected_once(list(ids))

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when not in ("setup", "call", "teardown"):
            # xdist's handle_crashitem reports `when="???"`; teardown never follows.
            self._outcomes.pop(report.nodeid, None)
            self._write("crashed", nodeid=report.nodeid)
            return
        outcome = _phase_outcome(report)
        previous = self._outcomes.get(report.nodeid, "passed")
        if _RANK[outcome] > _RANK[previous]:
            previous = outcome
        if report.when == "teardown":
            self._outcomes.pop(report.nodeid, None)
            self._write("done", nodeid=report.nodeid, outcome=previous)
        else:
            self._outcomes[report.nodeid] = previous

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        view = cgroup_view()
        if view is None:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(CGROUP_LINE.format(**view))

    def pytest_internalerror(self) -> None:
        self._write("internalerror")

    def pytest_sessionfinish(self, exitstatus: int) -> None:
        self._write("finish", exitstatus=int(exitstatus))

    def pytest_unconfigure(self) -> None:
        self._fh.close()


# --- isolated child-path proof (scripts/affected_isolated.py, E5) -------------
#
# WHY: `make test-affected ISOLATED=<abs>` claims that EVERY pytest process of
# its launch ran with the isolated HOME/config/XDG/TMPDIR. Only those processes
# can attest that, and a single row cannot approve `-n 2`: the launcher must be
# able to match each controller to every xdist gateway it started (a crashed
# worker's replacement gets a NEW gateway id) and each gateway to exactly one
# worker row. So, when PROOF_ENV is set (the shim sets it, with a fresh nonce,
# to a file it pre-created), each process appends JSON rows:
#   open    controller, at configure: its paths and the record it writes
#   worker  each worker, at configure: its id, the controller pid handed down
#           through workerinput, its ppid, its paths
#   close   controller, at unconfigure: every gateway id it started / saw down
# One os.write per row on an O_APPEND fd: rows from concurrent processes never
# interleave. No O_CREAT: a missing file fails loudly, never a silent proof.

PROOF_ENV = "LOP_AFFECTED_ISOLATED_PROOF"
NONCE_ENV = "LOP_AFFECTED_ISOLATED_NONCE"
#: The workerinput key the controller passes its own pid down with.
CONTROLLER_PID_KEY = "lop_affected_controller_pid"
#: The process-state paths each row reports (scripts/affected_isolated.py
#: compares them with the iso ones).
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


def _append_proof(path: str, row: dict[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, (json.dumps(row, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def _process_facts(nonce: str) -> dict[str, Any]:
    """What this process itself runs with. `package` is where `local_operator`
    resolves from, found without importing it (find_spec of a top-level
    package executes nothing)."""
    import importlib.util
    import sys

    try:
        spec = importlib.util.find_spec("local_operator")
    except (ImportError, ValueError):
        spec = None
    origin = spec.origin if spec is not None else None
    return {
        "nonce": nonce,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "paths": {name: os.environ.get(name) for name in PROOF_PATH_VARS},
        "executable": sys.executable,
        "package": os.path.dirname(origin) if origin else None,
    }


class ProofRecorder:
    """Controller side: hand the pid down, list every gateway, close the proof."""

    def __init__(self, path: str, nonce: str) -> None:
        self._path = path
        self._nonce = nonce
        self._gateways: list[str] = []
        self._down: list[str] = []

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_newgateway(self, gateway: Any) -> None:
        # Fires for every worker xdist starts, replacements included.
        self._gateways.append(str(gateway.id))

    @pytest.hookimpl(optionalhook=True)
    def pytest_configure_node(self, node: Any) -> None:
        # Runs before workerinput is sent, so the worker can name its controller.
        node.workerinput[CONTROLLER_PID_KEY] = os.getpid()

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any, error: object) -> None:
        self._down.append(str(node.gateway.id))

    def pytest_unconfigure(self) -> None:
        _append_proof(
            self._path,
            {
                "kind": "close",
                "role": "controller",
                "nonce": self._nonce,
                "pid": os.getpid(),
                "gateways": list(self._gateways),
                "down": list(self._down),
            },
        )


def _proof_configure(config: pytest.Config) -> None:
    path = os.environ.get(PROOF_ENV, "")
    if not path:
        return
    nonce = os.environ.get(NONCE_ENV, "")
    facts = _process_facts(nonce)
    if _is_worker(config):
        workerinput = config.workerinput  # type: ignore[attr-defined]
        _append_proof(
            path,
            {
                "kind": "worker",
                "role": "worker",
                "workerid": workerinput.get("workerid"),
                "controller_pid": workerinput.get(CONTROLLER_PID_KEY),
                **facts,
            },
        )
        return
    _append_proof(
        path,
        {"kind": "open", "role": "controller", "record": os.environ.get(RECORD_ENV), **facts},
    )
    config.pluginmanager.register(ProofRecorder(path, nonce), "affected-progress-proof")


def pytest_configure(config: pytest.Config) -> None:
    _proof_configure(config)
    path = os.environ.get(RECORD_ENV, "")
    if path and not _is_worker(config):
        config.pluginmanager.register(Recorder(path), "affected-progress-recorder")


def _scrub_environment() -> None:
    """Take this plugin's variables out of the process environment.

    WHY: the suite itself spawns pytest and `lop` children (this repo's own
    tests of affected_tests, conftest and run_bounded do), and a child that
    inherited them would load this plugin, append ITS tests to the outer
    run's record and deselect by the outer run's done list. Called once
    collection is over in a process that runs tests (in-process, or an xdist
    worker), never on the xdist controller, which needs them to (re)spawn
    workers and runs no test itself. The recorder's file is already open.
    """
    os.environ.pop(RECORD_ENV, None)
    os.environ.pop(DONE_ENV, None)
    # A nested pytest a test spawns must not append to the launch's proof.
    os.environ.pop(PROOF_ENV, None)
    os.environ.pop(NONCE_ENV, None)
    plugins = [p for p in os.environ.get("PYTEST_PLUGINS", "").split(",") if p.strip()]
    kept = [p for p in plugins if p.strip() != PLUGIN_NAME]
    if kept != plugins:
        if kept:
            os.environ["PYTEST_PLUGINS"] = ",".join(kept)
        else:
            os.environ.pop("PYTEST_PLUGINS", None)
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    rest = [p for p in paths if os.path.abspath(p) != here]
    if rest != paths:
        if rest:
            os.environ["PYTHONPATH"] = os.pathsep.join(rest)
        else:
            os.environ.pop("PYTHONPATH", None)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect the ids an earlier attempt already finished (a `--resume`).

    trylast: after `-m`/`-k` deselection, so the remainder is computed on the
    same set the earlier attempt recorded as collected.
    """
    done_file = os.environ.get(DONE_ENV, "")
    _scrub_environment()
    if not done_file:
        return
    with open(done_file, encoding="utf-8") as fh:
        done = {line.rstrip("\n") for line in fh if line.strip()}
    kept = [item for item in items if item.nodeid not in done]
    dropped = [item for item in items if item.nodeid in done]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
