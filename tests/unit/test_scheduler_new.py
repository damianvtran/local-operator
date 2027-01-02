"""Unit tests for the rewritten SchedulerService (new engine, CL-07).

Covers: one-time fires once and pops, interval schedules reschedule,
end_time deactivates, past-due one-time replays on load, run failures are
recorded as FAILED without killing the loop, and the schedules.jsonl
persistence round trip. Session creation is faked by monkeypatching
``local_operator.session_factory.create_session``.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from local_operator import scheduler_service as scheduler_module
from local_operator import session_factory
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.config import ConfigManager
from local_operator.console import VerbosityLevel
from local_operator.env import EnvConfig
from local_operator.harness.types import (
    AgentEndEvent,
    EventHandler,
    ImageContent,
    Message,
)
from local_operator.jobs import JobManager, JobStatus
from local_operator.scheduler_service import SchedulerService
from local_operator.server.utils.event_broker import EventBroker, job_channel
from local_operator.session.protocol import RuntimeLocality
from local_operator.types import OperatorType, Schedule, ScheduleUnit

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeSession:
    """Minimal stand-in for the rewritten engine's Session.

    Implements the parts the scheduler uses: ``subscribe`` / ``prompt`` /
    ``dispose``. Emits one real ``AgentEndEvent`` per successful prompt —
    the scheduler narrows on the event and message TYPES, so a look-alike
    namespace would silently exercise a path production never takes.
    """

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    def __init__(self, fail: BaseException | None = None):
        self.prompts: list[str] = []
        self.disposed = False
        self.cwd: str | None = None
        self._fail = fail
        self._handlers: list[EventHandler] = []

    def subscribe(self, handler: EventHandler) -> Callable[[], None]:
        self._handlers.append(handler)

        def _unsubscribe() -> None:
            if handler in self._handlers:
                self._handlers.remove(handler)

        return _unsubscribe

    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        self.prompts.append(text)
        if self._fail is not None:
            raise self._fail
        end = AgentEndEvent(
            messages=[
                Message.user(text),
                Message.assistant(f"scheduled response #{len(self.prompts)}"),
            ],
        )
        for handler in list(self._handlers):
            outcome = handler(end)
            if inspect.isawaitable(outcome):
                await outcome

    async def dispose(self) -> None:
        self.disposed = True

    @property
    def variables(self) -> Any:
        """Memory-only store for ``/credential``. Created on first use so
        tests that never touch credentials pay nothing for the property."""
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )


class FakeSessionFactory:
    """Async stand-in for ``session_factory.create_session``."""

    def __init__(self, fail: BaseException | None = None):
        self.fail = fail
        self.calls: list[argparse.Namespace] = []
        self.sessions: list[FakeSession] = []

    async def __call__(
        self,
        args,
        config_manager,
        agent_registry,
        *,
        has_ui=False,
        cwd=None,
    ):
        session = FakeSession(fail=self.fail)
        self.calls.append(args)
        self.sessions.append(session)
        session.cwd = cwd
        return session


class SlowSessionFactory(FakeSessionFactory):
    """Factory whose session's prompt hangs forever (for the timeout test)."""

    async def __call__(self, args, config_manager, agent_registry, *, has_ui=False, cwd=None):
        session = FakeSession()

        async def _hanging_prompt(text: str) -> None:
            session.prompts.append(text)
            await asyncio.sleep(3600)

        session.prompt = _hanging_prompt  # type: ignore[method-assign]
        self.calls.append(args)
        self.sessions.append(session)
        return session


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def registry(tmp_path: Path) -> AgentRegistry:
    return AgentRegistry(config_dir=tmp_path / "config")


def _make_agent(registry: AgentRegistry, name: str = "sched-agent") -> Any:
    return registry.create_agent(
        AgentEditFields(
            name=name,
            security_prompt=None,
            hosting="openai",
            model="gpt-4o",
            description=None,
            tags=[],
            categories=[],
            last_message=None,
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=".",
        )
    )


def _add_schedule(registry: AgentRegistry, agent_id: str, **overrides: Any) -> Schedule:
    state = registry.load_agent_state(agent_id)
    schedule = Schedule(
        agent_id=uuid.UUID(agent_id),
        prompt=overrides.pop("prompt", "run the scheduled thing"),
        interval=overrides.pop("interval", 5),
        unit=overrides.pop("unit", ScheduleUnit.MINUTES),
        **overrides,
    )
    state.schedules.append(schedule)
    registry.save_agent_state(agent_id, state)
    return schedule


def _make_service(
    registry: AgentRegistry,
    job_manager: JobManager | None = None,
    event_broker: EventBroker | None = None,
) -> SchedulerService:
    return SchedulerService(
        agent_registry=registry,
        config_manager=ConfigManager(registry.config_dir),
        env_config=EnvConfig(),
        operator_type=OperatorType.CLI,
        verbosity_level=VerbosityLevel.QUIET,
        job_manager=job_manager or JobManager(),
        event_broker=event_broker,
    )


async def _wait_for(predicate, timeout: float = 15.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("timed out waiting for condition")


# ---------------------------------------------------------------------------
# Import-graph contract
# ---------------------------------------------------------------------------


def test_module_import_graph_has_no_langchain():
    import sys

    import local_operator.scheduler_service  # noqa: F401

    leaks = [
        m
        for m in sys.modules
        if m.split(".")[0] in ("langchain", "langchain_community", "langchain_core")
    ]
    assert not leaks, f"scheduler_service module graph must not import langchain: {leaks}"


# ---------------------------------------------------------------------------
# Behavior tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_time_fires_once_and_pops(registry, monkeypatch):
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    broker = EventBroker()
    service = _make_service(registry, job_manager, broker)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry,
        agent.id,
        one_time=True,
        interval=0,
        start_time_utc=datetime.now(timezone.utc) + timedelta(seconds=0.5),
    )

    await service.start()
    try:
        job_id = str(schedule.id)
        await _wait_for(
            lambda: job_id in job_manager.jobs
            and job_manager.jobs[job_id].status == JobStatus.COMPLETED,
            timeout=20.0,
        )

        # One run only, via the train/yolo session contract
        assert len(factory.sessions) == 1
        args = factory.calls[0]
        assert args.agent_id == agent.id
        assert args.train is True
        assert args.yolo is True
        assert schedule.prompt in factory.sessions[0].prompts[0]
        assert factory.sessions[0].disposed is True

        # Schedule popped from the agent's persisted state
        state = registry.load_agent_state(agent.id)
        assert all(s.id != schedule.id for s in state.schedules)

        # Ledger + SSE stream captured the outcome. The socket fan-out that
        # used to be asserted here was the second destination for the same
        # frame; the SSE broker is now the only one (the /v1/ws transport was
        # removed).
        job = job_manager.jobs[job_id]
        assert job.result is not None
        assert job.result.response and "scheduled response" in job.result.response
        streamed = broker.retained(job_channel(job_id))
        assert any(ev.data.get("status") == "completed" for ev in streamed)

        # Extra scheduler ticks: a one-time schedule never fires twice
        await asyncio.sleep(2.0)
        assert len(factory.sessions) == 1
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_interval_reschedules_and_stamps_last_run(registry, monkeypatch):
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry,
        agent.id,
        one_time=False,
        interval=15,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=datetime.now(timezone.utc) + timedelta(minutes=10),
    )

    await service.start()
    try:
        job_id = str(schedule.id)
        armed = service.scheduler.get_job(job_id)
        assert armed is not None, "recurring schedule must be armed in APScheduler"
        assert armed.next_run_time is not None

        # Simulate two consecutive fires: the job reschedules each time.
        for expected_runs in (1, 2):
            await service._trigger_agent_task(agent.id, job_id, schedule.prompt)
            assert len(factory.sessions) == expected_runs
            state = registry.load_agent_state(agent.id)
            item = next((s for s in state.schedules if s.id == schedule.id), None)
            assert item is not None, "recurring schedule must remain after a run"
            assert item.is_active
            assert item.last_run_at is not None
            assert item.last_run_at.tzinfo is not None

        assert service.scheduler.get_job(job_id) is not None, "recurring job must reschedule"
        assert job_manager.jobs[job_id].status == JobStatus.COMPLETED
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_end_time_deactivates_on_load(registry, monkeypatch):
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    service = _make_service(registry)
    agent = _make_agent(registry)
    now = datetime.now(timezone.utc)
    schedule = _add_schedule(
        registry,
        agent.id,
        one_time=False,
        interval=1,
        unit=ScheduleUnit.HOURS,
        start_time_utc=now - timedelta(days=2),
        end_time_utc=now - timedelta(hours=1),
    )

    await service.start()
    try:
        # Ended schedules are not armed and are purged from persistence on load
        assert service.scheduler.get_job(str(schedule.id)) is None
        state = registry.load_agent_state(agent.id)
        assert all(s.id != schedule.id for s in state.schedules)
        assert not factory.sessions
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_end_time_deactivates_at_trigger(registry, monkeypatch):
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry)
    now = datetime.now(timezone.utc)

    await service.start()
    try:
        # Schedule added after load, already past its end time
        schedule = _add_schedule(
            registry,
            agent.id,
            one_time=False,
            interval=1,
            unit=ScheduleUnit.MINUTES,
            start_time_utc=now - timedelta(hours=2),
            end_time_utc=now - timedelta(minutes=5),
        )
        await service._trigger_agent_task(agent.id, str(schedule.id), schedule.prompt)

        state = registry.load_agent_state(agent.id)
        item = next(s for s in state.schedules if s.id == schedule.id)
        assert not item.is_active, "end-time trigger must deactivate the schedule"
        assert not factory.sessions, "an ended schedule must not run"
        assert str(schedule.id) not in job_manager.jobs, "no ledger entry for an ended schedule"
        assert service.scheduler.get_job(str(schedule.id)) is None
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_past_due_one_time_replays_on_load(registry, monkeypatch):
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry,
        agent.id,
        one_time=True,
        interval=0,
        start_time_utc=datetime.now(timezone.utc) - timedelta(minutes=30),
    )

    await service.start()
    try:
        job_id = str(schedule.id)
        await _wait_for(
            lambda: job_id in job_manager.jobs
            and job_manager.jobs[job_id].status == JobStatus.COMPLETED,
            timeout=15.0,
        )
        assert len(factory.sessions) == 1
        state = registry.load_agent_state(agent.id)
        assert all(s.id != schedule.id for s in state.schedules)
        assert service.scheduler.get_job(job_id) is None
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_failed_run_records_failed_and_loop_survives(registry, monkeypatch):
    factory = FakeSessionFactory(fail=RuntimeError("provider exploded"))
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry, agent.id, one_time=False, interval=5, unit=ScheduleUnit.MINUTES
    )

    await service.start()
    try:
        job_id = str(schedule.id)
        await service._trigger_agent_task(agent.id, job_id, schedule.prompt)

        job = job_manager.jobs[job_id]
        assert job.status == JobStatus.FAILED
        assert job.result is not None
        assert "provider exploded" in (job.result.error or "")

        # Legacy semantics: no last_run_at stamp on failure (retries keep firing)
        state = registry.load_agent_state(agent.id)
        item = next(s for s in state.schedules if s.id == schedule.id)
        assert item.last_run_at is None
        assert item.is_active

        # The scheduler loop is alive: a subsequent run still executes
        factory.fail = None
        await service._trigger_agent_task(agent.id, job_id, schedule.prompt)
        assert len(factory.sessions) == 2
        assert job_manager.jobs[job_id].status == JobStatus.COMPLETED
        assert service.scheduler.running
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_run_timeout_records_failed_and_disposes(registry, monkeypatch):
    factory = SlowSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    monkeypatch.setenv(scheduler_module.RUN_TIMEOUT_ENV_VAR, "0.3")
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry, agent.id, one_time=False, interval=5, unit=ScheduleUnit.MINUTES
    )

    await service.start()
    try:
        job_id = str(schedule.id)
        await service._trigger_agent_task(agent.id, job_id, schedule.prompt)
        job = job_manager.jobs[job_id]
        assert job.status == JobStatus.FAILED
        assert job.result is not None
        assert "timed out" in (job.result.error or "")
        assert factory.sessions[0].disposed is True, "timed-out session must be disposed"
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_a_missing_event_broker_still_completes_the_run(registry, monkeypatch):
    """The scheduler's SSE fan-out is optional: absent, the run must still land.

    This replaces the case that asserted graceful degradation against a
    websocket manager shaped wrong - that manager, and the fan-out it stood in
    for, no longer exist. The surviving optional dependency is the broker, so
    this pins the same property for the one that is left.
    """
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager, event_broker=None)
    agent = _make_agent(registry)
    schedule = _add_schedule(
        registry, agent.id, one_time=False, interval=5, unit=ScheduleUnit.MINUTES
    )

    await service.start()
    try:
        await service._trigger_agent_task(agent.id, str(schedule.id), schedule.prompt)
        assert job_manager.jobs[str(schedule.id)].status == JobStatus.COMPLETED
    finally:
        await service.shutdown()


def test_schedules_jsonl_round_trip(registry):
    agent = _make_agent(registry)
    now = datetime.now(timezone.utc)
    start = now + timedelta(minutes=10)
    end = start + timedelta(days=1)
    schedule = Schedule(
        agent_id=uuid.UUID(agent.id),
        prompt="round trip",
        interval=30,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=start.replace(tzinfo=None),  # naive input must coerce to UTC
        end_time_utc=end,
        last_run_at=now.replace(tzinfo=None),
        one_time=False,
    )
    state = registry.load_agent_state(agent.id)
    state.schedules.append(schedule)
    registry.save_agent_state(agent.id, state)

    # On disk: one JSON line per schedule in the agent's schedules.jsonl
    schedules_file = registry.config_dir / "agents" / agent.id / "schedules.jsonl"
    lines = schedules_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["prompt"] == "round trip"
    assert payload["interval"] == 30
    assert payload["unit"] == "minutes"

    # Reload through a fresh registry: fields and UTC coercion preserved
    fresh = AgentRegistry(config_dir=registry.config_dir)
    state2 = fresh.load_agent_state(agent.id)
    assert len(state2.schedules) == 1
    loaded = state2.schedules[0]
    assert loaded.id == schedule.id
    assert loaded.prompt == "round trip"
    assert loaded.interval == 30
    assert loaded.unit == ScheduleUnit.MINUTES
    assert loaded.start_time_utc is not None and loaded.start_time_utc.tzinfo == timezone.utc
    assert loaded.last_run_at is not None and loaded.last_run_at.tzinfo == timezone.utc
    assert loaded.start_time_utc.replace(tzinfo=None) == start.replace(tzinfo=None)


@pytest.mark.asyncio
async def test_load_all_agent_schedules_offloads_disk_io_and_isolates_errors(
    registry, monkeypatch, caplog
):
    """Disk I/O runs off-loop; APScheduler mutations & spawns run on-loop; errors stay isolated."""
    import logging
    import threading

    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    service = _make_service(registry)

    agent_ok = _make_agent(registry, name="agent-ok")
    agent_broken = _make_agent(registry, name="agent-broken")
    agent_past = _make_agent(registry, name="agent-past")

    now = datetime.now(timezone.utc)
    active_sched = _add_schedule(
        registry,
        agent_ok.id,
        one_time=False,
        interval=15,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=now + timedelta(minutes=10),
        is_active=True,
    )
    ended_sched = _add_schedule(
        registry,
        agent_ok.id,
        one_time=False,
        interval=5,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=now - timedelta(hours=2),
        end_time_utc=now - timedelta(minutes=5),
        is_active=True,
    )
    inactive_sched = _add_schedule(
        registry,
        agent_ok.id,
        one_time=False,
        interval=5,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=now + timedelta(minutes=5),
        is_active=False,
    )
    past_one_time = _add_schedule(
        registry,
        agent_past.id,
        one_time=True,
        interval=0,
        start_time_utc=now - timedelta(minutes=1),
        is_active=True,
    )

    loop_thread = threading.get_ident()
    io_threads: dict[str, list[int]] = {"list": [], "load": [], "save": []}
    loop_calls: dict[str, list[int]] = {"add": [], "remove": [], "spawn": []}

    orig_list = registry.list_agents
    orig_load = registry.load_agent_state
    orig_save = registry.save_agent_state

    def _spy_list():
        io_threads["list"].append(threading.get_ident())
        return orig_list()

    def _spy_load(agent_id: str):
        io_threads["load"].append(threading.get_ident())
        if agent_id == agent_broken.id:
            raise RuntimeError("corrupt agent state")
        return orig_load(agent_id)

    def _spy_save(agent_id: str, state: Any):
        io_threads["save"].append(threading.get_ident())
        return orig_save(agent_id, state)

    monkeypatch.setattr(registry, "list_agents", _spy_list)
    monkeypatch.setattr(registry, "load_agent_state", _spy_load)
    monkeypatch.setattr(registry, "save_agent_state", _spy_save)

    orig_add = service.add_or_update_job
    orig_remove = service.remove_job
    orig_spawn = service._spawn_trigger

    def _spy_add(sched: Schedule) -> None:
        loop_calls["add"].append(threading.get_ident())
        orig_add(sched)

    def _spy_remove(schedule_id: uuid.UUID) -> None:
        loop_calls["remove"].append(threading.get_ident())
        orig_remove(schedule_id)

    def _spy_spawn(agent_id_str: str, schedule_id_str: str, prompt: str) -> None:
        loop_calls["spawn"].append(threading.get_ident())
        orig_spawn(agent_id_str, schedule_id_str, prompt)

    monkeypatch.setattr(service, "add_or_update_job", _spy_add)
    monkeypatch.setattr(service, "remove_job", _spy_remove)
    monkeypatch.setattr(service, "_spawn_trigger", _spy_spawn)

    with caplog.at_level(logging.ERROR, logger="local_operator.scheduler_service"):
        await service.start()
    try:
        # All registry disk I/O happened off the event loop thread.
        assert io_threads["list"] and all(tid != loop_thread for tid in io_threads["list"])
        assert len(io_threads["load"]) == 3 and all(
            tid != loop_thread for tid in io_threads["load"]
        )
        assert io_threads["save"] and all(tid != loop_thread for tid in io_threads["save"])

        # All APScheduler mutations & task spawns stayed on the event loop thread.
        assert loop_calls["add"] and all(tid == loop_thread for tid in loop_calls["add"])
        assert loop_calls["remove"] and all(tid == loop_thread for tid in loop_calls["remove"])
        assert loop_calls["spawn"] and all(tid == loop_thread for tid in loop_calls["spawn"])

        # Broken agent logged error without aborting the other agents.
        assert any(
            agent_broken.id in rec.getMessage() and "corrupt agent state" in rec.getMessage()
            for rec in caplog.records
        )
        assert service.scheduler.get_job(str(active_sched.id)) is not None
        assert service.scheduler.get_job(str(ended_sched.id)) is None
        assert service.scheduler.get_job(str(inactive_sched.id)) is None

        # Inactive and ended schedules were pruned from disk persistence.
        persisted = orig_load(agent_ok.id)
        assert [s.id for s in persisted.schedules] == [active_sched.id]

        # Past-due one-time schedule on the third agent still replayed cleanly.
        await _wait_for(
            lambda: str(past_one_time.id) in service.job_manager.jobs
            and service.job_manager.jobs[str(past_one_time.id)].status == JobStatus.COMPLETED,
            timeout=10.0,
        )
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_load_all_agent_schedules_finishes_pruned_save_before_spawning_replay_trigger(
    registry, monkeypatch
):
    """MAJOR-1 regression: pruned save finishes BEFORE past-due replay triggers spawn.

    A single agent with one inactive schedule and one past-due one-time schedule
    must persist the pruned ``schedules.jsonl`` before ``_spawn_trigger`` fires
    so ``_trigger_agent_task_inner`` never races a truncated ``write_jsonl`` file.
    """
    factory = FakeSessionFactory()
    monkeypatch.setattr(session_factory, "create_session", factory)
    job_manager = JobManager()
    service = _make_service(registry, job_manager)
    agent = _make_agent(registry, name="single-agent-race")

    now = datetime.now(timezone.utc)
    inactive_sched = _add_schedule(
        registry,
        agent.id,
        one_time=False,
        interval=10,
        unit=ScheduleUnit.MINUTES,
        start_time_utc=now + timedelta(minutes=10),
        is_active=False,
    )
    past_due_sched = _add_schedule(
        registry,
        agent.id,
        one_time=True,
        interval=0,
        start_time_utc=now - timedelta(minutes=2),
        is_active=True,
    )

    events: list[str] = []
    orig_save = registry.save_agent_state
    orig_load = registry.load_agent_state
    orig_spawn = service._spawn_trigger
    spawned = False

    def _spy_save(agent_id: str, state: Any) -> None:
        if agent_id == agent.id and not spawned:
            events.append("save_start")
            time.sleep(0.05)  # widen race window deterministically
            orig_save(agent_id, state)
            events.append("save_end")
            return
        orig_save(agent_id, state)

    def _spy_load(agent_id: str) -> Any:
        if agent_id == agent.id and spawned:
            events.append("trigger_load")
        return orig_load(agent_id)

    def _spy_spawn(agent_id_str: str, schedule_id_str: str, prompt: str) -> None:
        nonlocal spawned
        spawned = True
        events.append("spawn_trigger")
        orig_spawn(agent_id_str, schedule_id_str, prompt)

    monkeypatch.setattr(registry, "save_agent_state", _spy_save)
    monkeypatch.setattr(registry, "load_agent_state", _spy_load)
    monkeypatch.setattr(service, "_spawn_trigger", _spy_spawn)

    await service.start()
    try:
        await _wait_for(
            lambda: str(past_due_sched.id) in job_manager.jobs
            and job_manager.jobs[str(past_due_sched.id)].status == JobStatus.COMPLETED,
            timeout=10.0,
        )
        assert events[:4] == ["save_start", "save_end", "spawn_trigger", "trigger_load"]
        assert len(factory.sessions) == 1
        final_state = orig_load(agent.id)
        assert all(s.id != inactive_sched.id for s in final_state.schedules)
        assert all(s.id != past_due_sched.id for s in final_state.schedules)
    finally:
        await service.shutdown()
