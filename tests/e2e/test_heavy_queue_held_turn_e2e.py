"""A queued heavy command is never lost behind a finished turn (PR #5654, M1).

A session that ends cancels its background jobs, and one that is killed drops them,
so every turn stays open for the commands it queued. Each case runs in its own HOME
against a scripted loopback model while THIS process holds the one heavy-job slot:
``lop exec``, a subagent, the headless REPL and the session runtime as real processes,
a scheduled run, a chat request and an SDK session through their own classes.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from local_operator import heavy_lease
from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.session import naming
from local_operator.session.attached import AttachedSession
from local_operator.session.runtime import registry
from tests.e2e.harness import NO_NOTIFY_ENV

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not heavy_lease.supported(), reason="the heavy-job queue needs flock"),
]

QUEUED = re.compile(r"job ([0-9a-f]{12}): QUEUED")


class Rig:
    """The model's script, the slot, and one CLI process."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.marker = tmp_path / "ran"
        self.command = f"echo payload >> {self.marker}; echo payload-output"
        self.child = False
        self.cancel_queued = False
        self.cancel_child = False
        self.fail_after_queueing = False
        self.idle = threading.Event()  # the queueing model has said its last word
        self.wires: list[str] = []
        self.slot: heavy_lease.Lease | None = None
        self.process: subprocess.Popen[str] | None = None

    # -- the model
    def reply(self, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | str:
        messages = body.get("messages", [])
        naming_prompts = (naming.TITLE_SYSTEM_PROMPT, naming.THEME_SYSTEM_PROMPT)
        is_naming = (
            messages
            and messages[0].get("role") == "system"
            and messages[0].get("content") in naming_prompts
        )
        # Prompt-door naming shares the provider endpoint: answer title/retitle calls
        # with the no-title sentinel without appending naming wires or running turn/child
        # tool routing, so `self.wires` holds only real turn bodies.
        if is_naming:
            return "<title/>"
        wire = json.dumps(messages)
        self.wires.append(wire)
        called = [
            call["function"]["name"]
            for message in messages
            for call in message.get("tool_calls") or []
        ]
        if self.child and "CHILD_TASK" not in json.dumps(messages[-1:]) and "task" in called:
            if self.cancel_child and "jobs" not in called:
                assert self.idle.wait(60)
                time.sleep(1)
                return "jobs", {"op": "cancel", "job_id": "queued-child"}
            if "wait" not in called:
                return "wait", {"job_id": "queued-child", "wait_ms": 90000}
            return "Parent finished"
        if self.child and "QUEUE_FIXTURE" in wire and not called:
            if "CHILD_TASK" not in wire:
                return "task", {
                    "label": "queued-child",
                    "prompt": "CHILD_TASK QUEUE_FIXTURE: run the tests",
                    "agent": "coder",
                }
        if "bash" not in called:
            return "bash", {"command": self.command, "memory_mb": 2048, "background": True}
        queued = QUEUED.search(wire)
        if self.cancel_queued and queued and "jobs" not in called:
            return "jobs", {"op": "cancel", "job_id": queued.group(1)}
        if "HEAVY JOB QUEUE FULL" in wire:
            return "The tests never got a slot"
        if "payload-output" in wire.replace(json.dumps(self.command)[1:-1], ""):
            code = re.search(r"exit code: (\d+)", wire)
            return f"The tests ran, exit {code.group(1) if code else '?'}"
        self.idle.set()
        if self.fail_after_queueing:
            raise RuntimeError("fixture provider error")
        return "Started the tests; they are queued."

    # -- the process
    def start(
        self, env: dict[str, str], wait_s: str = "", piped: str = ""
    ) -> subprocess.Popen[str]:
        """``lop exec``, or the headless REPL when its input is ``piped``."""
        if wait_s:
            env = {**env, heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV: wait_s}
        stdin: Any = subprocess.DEVNULL
        if piped:
            source = self.tmp / "piped"
            source.write_text(piped)
            stdin = source.open()
        args = ["--yolo"] if piped else ["exec", "--yolo", "QUEUE_FIXTURE"]
        self.process = subprocess.Popen(
            [sys.executable, "-m", "local_operator.cli", *args],
            env=env,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.tmp,
            start_new_session=True,
        )
        return self.process

    def finish(self) -> tuple[int, str, str]:
        assert self.process is not None
        out, err = self.process.communicate(timeout=120)
        print("EXIT", self.process.returncode, "\nSTDOUT", out, "\nSTDERR", err)
        return self.process.returncode, out, err

    def release(self) -> None:
        if self.slot is not None:
            self.slot.release()
            self.slot = None


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Rig, dict[str, str]]]:
    home = tmp_path / "home"
    root = home / ".local-operator"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for key in (heavy_lease.HEAVY_LEASE_INHERITED_ENV, heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    state = Rig(tmp_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"object": "list", "data": [{"id": "m", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                reply = state.reply(body)
            except RuntimeError as exc:
                error = json.dumps(
                    {"error": {"message": str(exc), "type": "invalid_request_error"}}
                )
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(error)))
                self.end_headers()
                self.wfile.write(error.encode())
                return
            delta: dict[str, Any] = {"role": "assistant"}
            if isinstance(reply, str):
                delta["content"] = reply
            else:
                name, arguments = reply
                function = {"name": name, "arguments": json.dumps({"i": "Testing", **arguments})}
                delta["tool_calls"] = [
                    {"index": 0, "id": f"c{len(state.wires)}", "type": "function"}
                    | {"function": function}
                ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            finish = "stop" if isinstance(reply, str) else "tool_calls"
            for part, reason in ((delta, None), ({}, finish)):
                chunk = {
                    "id": "f",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "m",
                    "choices": [{"index": 0, "delta": part, "finish_reason": reason}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ConfigManager(root).update_config(
        {
            "hosting": "openai-compatible",
            "model_name": "m",
            "providers": {
                "openai-compatible": {
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "models": {"m": {"context_window": 100000, "supports_tools": True}},
                }
            },
        }
    )
    directory = heavy_lease.lease_dir()
    directory.mkdir(parents=True)
    state.slot = heavy_lease.try_acquire(directory, 1, command="pnpm build")
    assert state.slot is not None
    env = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_")} | NO_NOTIFY_ENV
    try:
        yield state, env
    finally:
        state.release()
        if state.process is not None and state.process.poll() is None:
            os.killpg(state.process.pid, signal.SIGKILL)
            state.process.wait()
        server.shutdown()
        server.server_close()


Started = tuple[Rig, dict[str, str]]
hosts = pytest.mark.parametrize("child", [False, True], ids=["exec", "subagent"])


def _until(check: Callable[[], object], timeout: float = 90) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


@hosts
@pytest.mark.parametrize("code", [0, 3])
def test_the_turn_stays_open_until_the_queued_command_ran(
    rig: Started, child: bool, code: int
) -> None:
    state, env = rig
    state.child = child
    state.command += f"; exit {code}"
    process = state.start(env)
    assert state.idle.wait(90)
    time.sleep(2)  # on the reviewed head the process is gone by now
    assert process.poll() is None and not state.marker.exists()
    state.release()
    status, out, _ = state.finish()
    assert status == 0 and state.marker.read_text() == "payload\n"
    answer = f"The tests ran, exit {code}"
    assert answer in (state.wires[-1] if child else out)


@hosts
def test_a_command_the_model_withdrew_does_not_hold_the_turn(rig: Started, child: bool) -> None:
    state, env = rig
    state.child, state.cancel_queued = child, True
    state.start(env)
    status, _, err = state.finish()  # the slot is never released
    assert status == 0 and not state.marker.exists() and "did not run" not in err


@hosts
def test_a_command_refused_at_the_limit_is_reported(rig: Started, child: bool) -> None:
    state, env = rig
    state.child = child
    state.start(env, wait_s="3")
    status, out, _ = state.finish()
    assert status == 0 and not state.marker.exists()
    assert "never got a slot" in (state.wires[-1] if child else out)


def test_a_run_stopped_while_queued_fails_and_names_the_command(rig: Started) -> None:
    state, env = rig
    process = state.start(env)
    assert state.idle.wait(90)
    time.sleep(1)
    process.send_signal(signal.SIGINT)
    status, _, err = state.finish()
    assert status != 0 and not state.marker.exists()
    assert "did not run: it was still waiting for the heavy-job slot" in " ".join(err.split())
    _until(lambda: not heavy_lease.waiting_line(heavy_lease.lease_dir()), 10)


@hosts
def test_a_turn_that_fails_while_its_command_waits_says_so(rig: Started, child: bool) -> None:
    state, env = rig
    state.child, state.fail_after_queueing = child, True
    state.start(env)
    status, _, err = state.finish()
    told = state.wires[-1] if child else " ".join(err.split())
    assert (status == 0) is child and not state.marker.exists()
    assert "did not run: it was still waiting for the heavy-job slot" in told


def test_a_child_stopped_while_queued_runs_nothing(rig: Started) -> None:
    state, env = rig
    state.child = state.cancel_child = True
    state.start(env)
    status, _, _ = state.finish()
    assert status == 0 and not state.marker.exists()
    # A trailing cold-verifier QA request is a separate subagent, not the parent's continuation.
    parent_wires = [w for w in state.wires if "You are an independent QA auditor" not in w]
    assert parent_wires and "cancelled" in parent_wires[-1]
    assert not heavy_lease.waiting_line(heavy_lease.lease_dir())


# -- hosts that run in this process


async def _scheduled(root: Path, tmp: Path) -> str:
    """One scheduled run, through the job ledger its caller reads."""
    from datetime import datetime, timedelta, timezone

    from local_operator.console import VerbosityLevel
    from local_operator.env import EnvConfig
    from local_operator.jobs import JobManager
    from local_operator.scheduler_service import SchedulerService
    from local_operator.types import OperatorType, Schedule, ScheduleUnit

    registry, agent = _agent(root)
    jobs = JobManager()
    service = SchedulerService(
        agent_registry=registry,
        config_manager=ConfigManager(root),
        env_config=EnvConfig(),
        operator_type=OperatorType.CLI,
        verbosity_level=VerbosityLevel.QUIET,
        job_manager=jobs,
    )
    schedule = Schedule(
        agent_id=agent.id,
        prompt="QUEUE_FIXTURE",
        interval=1,
        unit=ScheduleUnit.HOURS,
        start_time_utc=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    state = registry.load_agent_state(agent.id)
    state.schedules.append(schedule)
    registry.save_agent_state(agent.id, state)
    await service._trigger_agent_task(str(agent.id), str(schedule.id), schedule.prompt)
    job = await jobs.get_job(str(schedule.id))
    assert job.result is not None
    return f"{job.status.value}: {job.result.response or job.result.error}"


async def _chat(root: Path, tmp: Path) -> str:
    """One chat request, through the operator every chat route builds."""
    from local_operator.env import get_env_config
    from local_operator.server.utils.operator import create_operator

    registry, _ = _agent(root)
    operator = create_operator("", "", ConfigManager(root), registry, get_env_config())
    try:
        _, answer = await operator.handle_user_input("QUEUE_FIXTURE")
    except RuntimeError as exc:
        return f"failed: {exc}"
    return f"completed: {answer}"


async def _sdk(root: Path, tmp: Path) -> str:
    """An SDK program, which declares nothing: the default must be the safe side."""
    from local_operator.harness.types import AgentEndEvent, Message
    from local_operator.sdk import (
        ApprovalPolicy,
        SessionRoots,
        SessionSpec,
        open_session,
    )

    roots = SessionRoots(config_dir=root, agent_home=root.parent, cwd=tmp, allow_volatile=True)
    spec = SessionSpec(
        hosting="openai-compatible", model="m", approvals=ApprovalPolicy.declared(["bash", "jobs"])
    )
    ends: list[AgentEndEvent] = []
    async with open_session(spec, roots=roots) as session:
        session.subscribe(lambda e: ends.append(e) if isinstance(e, AgentEndEvent) else None)
        await session.prompt("QUEUE_FIXTURE")
    return "completed: " + str([m.text for m in ends[-1].messages if isinstance(m, Message)][-1])


def _agent(root: Path) -> tuple[AgentRegistry, Any]:
    from tests.unit.test_session_factory import _agent_fields

    registry = AgentRegistry(root)
    fields = _agent_fields("queued").model_copy(
        update={"hosting": "openai-compatible", "model": "m"}
    )
    return registry, registry.create_agent(fields)


Host = Callable[[Path, Path], Any]


async def _release_once_idle(state: Rig) -> None:
    """Free the slot well after the model's last word, as in the CLI cases."""
    assert await asyncio.to_thread(state.idle.wait, 90)
    await asyncio.sleep(2)
    assert not state.marker.exists()
    state.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [_scheduled, _chat, _sdk])
async def test_every_other_host_waits_for_the_command_too(rig: Started, host: Host) -> None:
    state, _ = rig
    releasing = asyncio.create_task(_release_once_idle(state))
    answer = await host(heavy_lease.lease_dir().parents[1], state.tmp)
    await releasing
    assert answer.endswith("The tests ran, exit 0") and answer.startswith("completed: ")
    assert state.marker.read_text() == "payload\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [_scheduled, _chat])
async def test_a_host_names_the_command_its_failed_turn_left_behind(
    rig: Started, host: Host
) -> None:
    state, _ = rig
    state.fail_after_queueing = True
    answer = await host(heavy_lease.lease_dir().parents[1], state.tmp)
    assert answer.startswith("failed: ") and not state.marker.exists()
    assert "did not run: it was still waiting for the heavy-job slot" in answer


@pytest.mark.asyncio
async def test_a_scheduled_run_that_times_out_names_the_command(
    rig: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, _ = rig

    def _once_idle(self: Any) -> float:
        return 25.0

    from local_operator.scheduler_service import SchedulerService

    monkeypatch.setattr(SchedulerService, "_run_timeout_seconds", _once_idle)
    answer = await _scheduled(heavy_lease.lease_dir().parents[1], state.tmp)
    assert state.idle.is_set() and not state.marker.exists()
    assert answer.startswith("failed: ") and "timed out" in answer
    assert "did not run: it was still waiting for the heavy-job slot" in answer


def test_piped_repl_input_runs_the_command_it_queued(rig: Started) -> None:
    """The REPL ends at the end of its input, so it must not leave the turn early."""
    state, env = rig
    process = state.start(env, piped="QUEUE_FIXTURE\n")
    assert state.idle.wait(90)
    time.sleep(2)
    assert process.poll() is None and not state.marker.exists()
    state.release()
    status, out, _ = state.finish()
    assert status == 0 and state.marker.read_text() == "payload\n"
    assert "The tests ran, exit 0" in out


# -- the session runtime, which stays open between turns but can die or be replaced

SESSION = "queuedheld01"

#: The real runtime with a removable stand-in for its install, and short clocks.
GONE_INSTALL = """
import sys
from pathlib import Path
from local_operator.session.runtime import process
tree = Path(sys.argv.pop())
process.REAP_CHECK_S = 0.1
process.BUILD_CHECK_S = 0.2
process.GONE_INSTALL_DRAIN_S = 4.0
process.random.uniform = lambda a, b: 0.0
process._successor_install_ready = lambda: True
process._tree_is_replaceable = lambda: True
process._loaded_tree_paths = lambda: (tree,)
sys.exit(process.main())
"""


class Runtime:
    """One real session runtime at a time over one conversation."""

    def __init__(self, state: Rig) -> None:
        self.state = state
        self.root = heavy_lease.lease_dir().parents[1]
        self.directory = self.root / "sessions" / SESSION
        self.child: subprocess.Popen[bytes] | None = None
        self.viewer: Any = None
        config = ConfigManager(self.root)
        config.update_config({"tool_approval_mode": "auto"})
        self.directory.mkdir(parents=True)
        (self.directory / "transcript.jsonl").write_text("")

    async def start(self, *command: str) -> None:
        from tests.e2e.test_cut_off_turns_e2e import _child_env, _never_take_over

        self.child = subprocess.Popen(
            [sys.executable, *(command or ("-m", "local_operator.session.runtime.process"))],
            env=_child_env(self.root, SESSION) | {"LOP_BUILD_SETTLE_S": "0.2"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        # Its own record, not the one its killed predecessor left behind.
        pid = self.child.pid
        await _settled(lambda: any(r.pid == pid for r, _ in registry.scan(self.root)))
        (record,) = [r for r, _ in registry.scan(self.root) if r.pid == pid]
        self.viewer = await AttachedSession.connect(
            record, SESSION, config_dir=self.root, takeover_factory=_never_take_over
        )

    async def say(self, text: str) -> None:
        """Prompt, and return once the scripted model has said its last word."""
        self.state.idle.clear()
        await self.viewer.prompt(text)
        assert await asyncio.to_thread(self.state.idle.wait, 90)

    async def turn_closed(self) -> None:
        """Wait until a kill can no longer cut the turn off.

        The turn journal closes last, after the viewer and the transcript have the
        end. A kill before that is reported as a cut-off for any turn, queued
        command or not, so it would add an incident these cases are not about.
        """
        await _settled(lambda: not self.viewer.frontend_state.streaming)
        await _settled(
            lambda: (registry.read_turn_journal(self.directory) or {}).get("open") is False
        )

    async def stop(self) -> None:
        """SIGKILL: no exit path runs."""
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGKILL)
            await asyncio.to_thread(self.child.wait)
        if self.viewer is not None:
            try:
                await self.viewer.dispose()
            except Exception:  # noqa: BLE001 - its owner was just killed
                pass
            self.viewer = None

    def incidents(self) -> int:
        from tests.e2e.test_cut_off_turns_e2e import _incidents

        return len(_incidents(self.directory))


async def _settled(check: Callable[[], object], timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_a_killed_runtime_reports_the_queued_command_once(rig: Started) -> None:
    from tests.e2e.test_cut_off_turns_e2e import _successor_boot

    state, _ = rig
    runtime = Runtime(state)
    try:
        await runtime.start()
        await runtime.say("QUEUE_FIXTURE")
        await asyncio.sleep(1)
        await runtime.stop()
        state.release()  # the slot is free, but its waiter is gone

        await runtime.start()
        await runtime.say("what happened?")
        # The system prompt explains incidents, so read past it.
        wire = json.dumps([m for m in json.loads(state.wires[-1]) if m["role"] != "system"])
        print(wire)
        assert wire.count("[session incident]") == 1 and "cut-off" in wire
        assert "then it may not have run" in wire and str(state.marker) in wire
        await runtime.turn_closed()
        await runtime.stop()

        again = await _successor_boot(runtime.directory)
        await again.dispose()
        assert runtime.incidents() == 1 and not state.marker.exists()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_a_runtime_that_lost_its_install_leaves_the_successor_a_turn(rig: Started) -> None:
    state, _ = rig
    tree = state.tmp / "installed"
    tree.write_text("x")
    runtime = Runtime(state)
    try:
        await runtime.start("-c", GONE_INSTALL, str(tree))
        await runtime.say("QUEUE_FIXTURE")
        tree.unlink()
        child = runtime.child
        assert child is not None
        await _settled(lambda: child.poll() is not None)
        await runtime.stop()

        state.idle.clear()
        await runtime.start()  # nobody types: the turn is the one left for it
        assert await asyncio.to_thread(state.idle.wait, 90)
        assert "Continue the task from where it left off" in state.wires[-1]
        assert "then it may not have run" in state.wires[-1] and not state.marker.exists()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_a_command_that_finished_is_never_reported_as_lost(rig: Started) -> None:
    state, _ = rig
    runtime = Runtime(state)
    try:
        await runtime.start()
        await runtime.say("QUEUE_FIXTURE")
        await asyncio.sleep(1)
        assert runtime.viewer.frontend_state.streaming, "the turn did not wait"
        # A person who types meanwhile is answered now, and the wait goes on.
        await runtime.viewer.prompt("are you there?")
        await _settled(lambda: "are you there?" in state.wires[-1], 10)
        await asyncio.sleep(1)
        assert runtime.viewer.frontend_state.streaming and not state.marker.exists()
        state.release()
        await _settled(state.marker.exists)
        await runtime.turn_closed()
        assert "payload-output" in state.wires[-1]
        await runtime.stop()

        await runtime.start()
        await runtime.viewer.prompt("what happened?")
        await _settled(lambda: "what happened?" in state.wires[-1])
        assert runtime.incidents() == 0
        assert state.marker.read_text() == "payload\n"
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_any_number_of_messages_typed_during_the_wait_reach_the_model(rig: Started) -> None:
    """More than the loop's limit of 8, one at a time and then all at once."""
    state, _ = rig
    runtime = Runtime(state)
    one_by_one = [f"typed-{n}-alone" for n in range(12)]
    at_once = [f"typed-{n}-burst" for n in range(12)]
    try:
        await runtime.start()
        await runtime.say("QUEUE_FIXTURE")
        for text in one_by_one:
            await runtime.viewer.prompt(text)
            await _settled(lambda: text in state.wires[-1], 10)
        for text in at_once:
            await runtime.viewer.prompt(text)
        await _settled(lambda: all(text in state.wires[-1] for text in at_once), 20)
        assert all(text in state.wires[-1] for text in one_by_one)
        await asyncio.sleep(1)
        assert runtime.viewer.frontend_state.streaming and not state.marker.exists()

        state.release()
        await runtime.turn_closed()
        assert "payload-output" in state.wires[-1] and runtime.incidents() == 0
        assert state.marker.read_text() == "payload\n"
        assert "kept being asked" not in (runtime.directory / "transcript.jsonl").read_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_what_else_happens_during_the_wait_reaches_the_model(rig: Started) -> None:
    """Another job's result is not held back, and a cancel from outside is told."""
    from local_operator.session.runtime.serving import spawn_owned_session

    state, _ = rig
    ConfigManager(heavy_lease.lease_dir().parents[1]).update_config({"tool_approval_mode": "auto"})
    handle = await spawn_owned_session(asyncio.get_running_loop(), cwd=str(state.tmp))
    session: Any = handle._session
    try:
        turn = asyncio.create_task(session.prompt("QUEUE_FIXTURE"))
        assert await asyncio.to_thread(state.idle.wait, 90)

        async def _child(*_: Any) -> str:
            return "child-report"

        session.jobs.register("task", "child", _child)
        await _settled(lambda: "child-report" in state.wires[-1], 20)
        await asyncio.sleep(1)
        assert not turn.done()

        (queued,) = session.jobs.turn_holds()
        await session.jobs.cancel(queued)
        await asyncio.wait_for(turn, 20)
        assert "cancelled" in state.wires[-1].split("child-report")[-1]
        assert not state.marker.exists()
    finally:
        await handle.dispose()
