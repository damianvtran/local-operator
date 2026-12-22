"""A queued heavy command is never lost behind a finished turn (PR #5654, M1).

Most hosts dispose the session when its turn ends, and dispose cancels background
jobs. Each case runs in its own HOME against a scripted loopback model while THIS
process holds the one heavy-job slot: ``lop exec`` and a subagent through the real
CLI, a scheduled run, a chat request and an SDK session through their own classes.
"""

from __future__ import annotations

import argparse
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
    def start(self, env: dict[str, str], wait_s: str = "") -> subprocess.Popen[str]:
        if wait_s:
            env = {**env, heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV: wait_s}
        self.process = subprocess.Popen(
            [sys.executable, "-m", "local_operator.cli", "exec", "--yolo", "QUEUE_FIXTURE"],
            env=env,
            stdin=subprocess.DEVNULL,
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
    assert "cancelled" in state.wires[-1]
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


@pytest.mark.asyncio
async def test_only_a_host_that_declares_it_outlives_the_turn_is_not_held(
    rig: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default waits; the session runtime and the headless REPL opt out."""
    from local_operator import cli
    from local_operator.session.runtime.serving import spawn_owned_session

    state, _ = rig
    root = heavy_lease.lease_dir().parents[1]
    config, registry = ConfigManager(root), AgentRegistry(root)
    args = argparse.Namespace(
        hosting=None, model=None, agent_name=None, agent_id=None, yolo=True, train=False
    )
    built: list[Any] = []
    create = cli.create_session

    async def _create(*a: Any, **kw: Any) -> Any:
        built.append(await create(*a, **kw))
        return built[-1]

    async def _held(session: Any) -> bool:
        async def _never(*_: Any) -> str:
            await asyncio.sleep(3600)
            return ""

        session.jobs.hold_turn_for(session.jobs.register("bash", "bash: x", _never))
        try:
            await asyncio.wait_for(session._wait_for_held_jobs(), 1)
        except asyncio.TimeoutError:
            return True
        return False

    plain = await create(args, config, registry)
    try:
        assert await _held(plain)
    finally:
        await plain.dispose()

    handle = await spawn_owned_session(asyncio.get_running_loop(), cwd=str(state.tmp))
    try:
        assert not await _held(handle._session)
    finally:
        await handle.dispose()

    def _eof(_: str) -> str:
        raise EOFError

    monkeypatch.setattr(cli, "create_session", _create)
    monkeypatch.setattr("builtins.input", _eof)
    await cli._run_headless_repl(args, config, registry)
    assert built[0]._outlives_turn
