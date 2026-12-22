"""Only fresh fixtures: socket responses prove liveness; EOF proves teardown.

No process-table walks, PID probes or fallback kills. Even a worker that left
its original group exits cooperatively when the test closes its connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import sys
from types import SimpleNamespace

import pytest

from local_operator import memory_guard
from local_operator.harness import jobs as jobs_module
from local_operator.harness.jobs import AsyncJob, AsyncJobManager, BashScopeReceipt
from local_operator.harness.types import AbortSignal, ModelSpec, ToolContext, ToolResult
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin, group_reaper, scoped_bash

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="POSIX service groups"),
]

_WORKER = """import os, socket, stat, sys
if sys.argv[1] == 'escape':
    os.setsid()
# No private socket inherited by the payload, even when a heavy FD was passed.
for entry in os.listdir('/dev/fd'):
    try:
        mode = os.fstat(int(entry)).st_mode
    except OSError:
        continue
    assert not stat.S_ISSOCK(mode)
s = socket.socket(socket.AF_UNIX)
s.connect('test.sock')
s.sendall(('%d %d\\n' % (os.getpgrp(), os.getsid(0))).encode())
while data := s.recv(1):
    s.sendall(data)
"""


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # short, private AF_UNIX address even on macOS
    (tmp_path / "worker.py").write_text(_WORKER)
    (tmp_path / "socket.py").write_text("raise RuntimeError('project import')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    # The scope must never hand a numeric target to either reaper.
    attempts = []
    for module, name in (
        (group_reaper, "register_group"),
        (group_reaper, "settle_group"),
        (builtin, "terminate_process_tree"),
    ):
        monkeypatch.setattr(module, name, lambda *a, **kw: attempts.append(a))
    yield ToolContext(cwd=str(tmp_path), session_id="scope-test", jobs=AsyncJobManager())
    assert not attempts


def _details(result: ToolResult):
    assert result.details is not None, result.text
    return result.details


async def _start(ctx, command, **options):
    args = {"command": command, "background": True, "scoped": True, "memory_mb": 0, **options}
    result = await builtin.execute_bash("launch", args, None, None, ctx)
    assert not result.is_error, result.text
    return _details(result)["job_id"]


async def _cancel(ctx, target):
    return await builtin.execute_jobs("stop", {"op": "cancel", "job_id": target}, None, None, ctx)


async def _shell_exit(ctx, job_id):
    changed = asyncio.Event()
    unsubscribe = ctx.jobs.subscribe_changes(changed.set)
    try:
        while True:
            result = await builtin.execute_jobs(
                "check", {"op": "peek", "job_id": job_id}, None, None, ctx
            )
            assert _details(result)["status"] == "running", result.text
            if _details(result)["shell_exit"] is not None:
                return result
            await changed.wait()
            changed.clear()
    finally:
        unsubscribe()


async def _pulse(reader, writer):
    writer.write(b"!")
    await writer.drain()
    assert await reader.readexactly(1) == b"!"


@contextlib.asynccontextmanager
async def _workers(ctx):
    queue = asyncio.Queue()
    writers = []

    def connected(reader, writer):
        writers.append(writer)
        queue.put_nowait((reader, writer))

    async def accept():
        reader, writer = await queue.get()
        identity = tuple(map(int, (await reader.readline()).split()))
        await _pulse(reader, writer)
        return identity, reader, writer

    server = await asyncio.start_unix_server(connected, path="test.sock")
    async with server, asyncio.timeout(10):
        try:
            yield accept
        finally:
            for writer in writers:
                writer.close()
            await ctx.jobs.dispose()


_PYTHON = shlex.join([sys.executable, "-I", "-S", "worker.py"])


async def test_redirected_survivor_is_stoppable_only_by_its_exact_session_job(ctx):
    async with _workers(ctx) as accept:
        independent = await _start(ctx, f"exec {_PYTHON} independent")
        other, other_reader, other_writer = await accept()
        target = await _start(ctx, f"{_PYTHON} qa >/dev/null 2>&1 & echo ready; exit 7")
        identity, reader, writer = await accept()
        assert identity[0] == identity[1] > 1 and other != identity
        peek = await _shell_exit(ctx, target)
        assert _details(peek)["shell_exit"] == 7 and "ready" in peek.text
        row = ctx.jobs.get(target)
        ctx.jobs._aliases["alias"] = target
        for bad in (row.label, "alias", target[:5], f" {target}", [target], [target, independent]):
            assert (await _cancel(ctx, bad)).is_error
        assert not await ctx.jobs.cancel("alias")
        for updates in ({"session_id": "sibling"}, {"jobs": AsyncJobManager()}):
            assert (await _cancel(ctx.model_copy(update=updates), target)).is_error
        # A copied row and an apparent ID match do not transfer the runner.
        foreign = AsyncJobManager()
        foreign._jobs[target] = row
        assert not await foreign.cancel(target)
        assert row.status == "running"
        await _pulse(reader, writer)
        stopped = await _cancel(ctx, target)
        assert not stopped.is_error and _details(stopped)["scope_stop"] == "group signalled"
        assert await reader.read() == b""
        assert not _details(await _cancel(ctx, target))["cancelled"]
        await _pulse(other_reader, other_writer)
        await ctx.jobs.dispose()
        assert await other_reader.read() == b""


async def test_leftover_in_another_session_is_not_chased(ctx):
    async with _workers(ctx) as accept:
        target = await _start(ctx, f"{_PYTHON} escape >/dev/null 2>&1 & exit 0")
        _, reader, writer = await accept()
        await _shell_exit(ctx, target)
        assert _details(await _cancel(ctx, target))["scope_stop"] == "group signalled"
        await _pulse(reader, writer)
        writer.write_eof()
        assert await reader.read() == b""


async def test_wall_clock_budget_stops_the_group_after_wrapper_exit(ctx, monkeypatch):
    async with _workers(ctx) as accept:
        target = await _start(ctx, f"{_PYTHON} qa >/dev/null 2>&1 & exit 0", timeout=30)
        _, reader, _ = await accept()
        await _shell_exit(ctx, target)
        # Advance the job clock past its actual deadline, not the test's deadman.
        clock = asyncio.get_running_loop().time
        late = SimpleNamespace(time=lambda: clock() + 31)
        api = SimpleNamespace(**{**vars(asyncio), "get_running_loop": lambda: late})
        with monkeypatch.context() as patch:
            patch.setattr(builtin, "asyncio", api)
            await ctx.jobs.settled_event(target).wait()
        assert await reader.read() == b""
        text = ctx.jobs.get(target).result_text
        assert "TIMEOUT" in text and "group signalled" in text and "shell exit code: 0" in text


async def test_missing_acknowledgement_is_not_signal_proof(ctx, monkeypatch):
    # An interrupted evidence channel can leave exactly the expected return
    # code, but the job's cancellation alone must not claim a group signal.
    monkeypatch.setattr(scoped_bash.Lease, "poll", lambda self: None)
    async with _workers(ctx) as accept:
        target = await _start(ctx, f"exec {_PYTHON} qa")
        _, reader, _ = await accept()
        result = await _cancel(ctx, target)
        assert result.is_error and _details(result)["scope_stop"] == "unverified"
        assert await reader.read() == b""


def _owner(tmp_path, name):
    return Session(
        model=ModelSpec(provider="test", model_id="m", context_window=100_000),
        stream_fn=lambda *_: pytest.fail("unexpected model request"),
        tools=[],
        cwd=str(tmp_path),
        transcript=Transcript(tmp_path / name),
        system_blocks_provider=lambda: [],
    )


def _expire(jobs, target, monkeypatch):
    late = jobs.get(target).settled_at + jobs_module.DEFAULT_RETENTION_MS / 1000 + 1
    with monkeypatch.context() as patch:
        patch.setattr(jobs_module, "time", SimpleNamespace(time=lambda: late))
        jobs.list()
    assert jobs.get(target) is None


@pytest.fixture
def keepers(monkeypatch):
    processes = []
    spawn = scoped_bash.Lease.spawn

    async def capture(*args):
        proc = await spawn(*args)
        processes.append(proc)
        return proc

    monkeypatch.setattr(scoped_bash.Lease, "spawn", capture)
    return processes


@pytest.mark.parametrize("case", ["verified", "missing", "swept", "unstarted"])
async def test_owned_shutdown_requires_scope_proof(ctx, tmp_path, monkeypatch, keepers, case):
    owner = _owner(tmp_path, "owner")
    ctx = ctx.model_copy(update={"session_id": owner.session_id, "jobs": owner.jobs})
    if case in {"missing", "swept"}:
        monkeypatch.setattr(scoped_bash.Lease, "poll", lambda self: None)
    try:
        async with _workers(ctx) as accept:
            target = await _start(ctx, f"exec {_PYTHON} qa")
            row = owner.jobs.get(target)
            assert row is not None and row._bash_scope is not None
            reader = None
            if case == "unstarted":
                assert _details(await _cancel(ctx, target))["scope_stop"] == "not started"
            else:
                _, reader, _ = await accept()
            if case == "swept":
                assert (await _cancel(ctx, target)).is_error
                await owner.dispose()
                _expire(owner.jobs, target, monkeypatch)
            receipt = await owner.shutdown_owned_work("fixture")
            (keeper,) = keepers
            if case == "unstarted":
                assert await keeper.wait() == 0
            else:
                assert reader is not None and await reader.read() == b""
            assert row.status == "cancelled"
            if case in {"verified", "unstarted"}:
                assert receipt.complete and not receipt.errors
                assert not owner._cleanup_verdict_errors()
                assert await owner.shutdown_owned_work("again") is receipt
                return
            assert row._bash_scope.stop == "unverified"
            assert not receipt.complete and owner._owned_shutdown_result is None
            assert any(target in e and "unverified" in e for e in receipt.errors)
            assert owner._cleanup_verdict_errors() == receipt.errors
            assert not (await owner.shutdown_owned_work("again")).complete
            if case == "swept":
                # Same handoff as the child finalizer, after disposal and eviction.
                parent = _owner(tmp_path, "parent")
                parent._record_descendant_cleanup_failures(
                    owner.session_id, owner._cleanup_verdict_errors()
                )
                ancestor = await parent.shutdown_owned_work("tree")
                assert not ancestor.complete and parent._owned_shutdown_result is None
                assert any(owner.session_id in e and target in e for e in ancestor.errors)
    finally:
        await owner.dispose()


@pytest.mark.parametrize("interrupt", [True, False])
async def test_shutdown_during_scoped_cancel_waits_for_proof(tmp_path, interrupt):
    owner = _owner(tmp_path, "owner")
    scope = BashScopeReceipt(owner.session_id)
    launched, stopping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def run(*_):
        scope.stop = "unverified"
        launched.set()
        try:
            await asyncio.Future()
        finally:
            stopping.set()
            await release.wait()
            scope.stop = "group signalled"

    target = owner.jobs.register("bash", "fixture", run, bash_scope=scope)
    await launched.wait()
    cancel = asyncio.create_task(owner.jobs.cancel(target))
    try:
        await stopping.wait()
        row = owner.jobs.get(target)
        assert row is not None and row.status == "cancelled"
        first = await owner.shutdown_owned_work("pending")
        assert not first.complete and owner._owned_shutdown_result is None
        assert any(target in e and "unverified" in e for e in first.errors)
        if interrupt:
            cancel.cancel()
    finally:
        release.set()
        await asyncio.gather(cancel, return_exceptions=True)
        await owner.dispose()
    final = await owner.shutdown_owned_work("rejoin")
    assert final.complete is not interrupt
    assert bool(owner._cleanup_verdict_errors()) is interrupt


async def test_expired_scope_cannot_retarget_a_new_launch(ctx, monkeypatch, keepers):
    async with _workers(ctx) as accept:
        stale = await _start(ctx, f"exec {_PYTHON} original")
        _, original, _ = await accept()
        assert not (await _cancel(ctx, stale)).is_error
        assert await original.read() == b""
        _expire(ctx.jobs, stale, monkeypatch)

        with monkeypatch.context() as patch:
            duplicate = SimpleNamespace(hex=stale + "0" * 20)
            patch.setattr(jobs_module, "uuid", SimpleNamespace(uuid4=lambda: duplicate))
            args = {"command": f"exec {_PYTHON} rejected", "background": True, "scoped": True}
            result = await builtin.execute_bash("launch", args, None, None, ctx)
            assert result.is_error and "collision" in result.text
            _, keeper = keepers
            assert await keeper.wait() == 0  # no launch frame, no orphan
            with pytest.raises(RuntimeError, match="collision"):
                ctx.jobs.register("bash", "ordinary", lambda *_: asyncio.sleep(0))
        assert not ctx.jobs.list()
        fresh = await _start(ctx, f"exec {_PYTHON} replacement")
        _, reader, writer = await accept()
        assert fresh != stale and len(fresh) == len(stale) == 12
        assert (await _cancel(ctx, stale)).is_error
        await _pulse(reader, writer)
        assert not (await _cancel(ctx, fresh)).is_error
        assert await reader.read() == b""


async def test_retired_scope_cannot_be_rebound_as_task_id_alias_or_label(ctx, monkeypatch):
    jobs = ctx.jobs

    async def pending(*_):
        await asyncio.Future()

    stale = jobs.register("bash", "scope", pending, bash_scope=BashScopeReceipt(ctx.session_id))
    assert await jobs.cancel(stale)
    _expire(jobs, stale, monkeypatch)
    older = "fedcba987654"
    previous = AsyncJob(
        id="previous",
        type="task",
        label="task",
        start_time=1,
        status="completed",
        logical_id="child",
        attempt_aliases=[older, stale],
    )
    jobs.restore([previous, previous.model_copy(update={"id": stale, "logical_id": None})])
    assert jobs.get(stale) is None
    try:
        current = jobs.register("task", stale, pending)
        jobs.bind_logical_identity(current, "child")
        assert jobs.get(older) is jobs.get(current)
        assert not await jobs.cancel(stale)
        assert (await _cancel(ctx, stale)).is_error
        assert jobs.get(current).status == "running"
        assert not (await _cancel(ctx, older)).is_error
        _expire(jobs, current, monkeypatch)
        # A new scoped runner must not inherit an expired ordinary id or alias.
        for reserved in (current, older):
            duplicate = SimpleNamespace(hex=reserved + "0" * 20)
            monkeypatch.setattr(jobs_module, "uuid", SimpleNamespace(uuid4=lambda: duplicate))
            with pytest.raises(RuntimeError, match="collision"):
                jobs.register("bash", "scope", pending, bash_scope=BashScopeReceipt(ctx.session_id))
    finally:
        await jobs.dispose()


async def test_owner_eof_stops_worker_without_a_cancel_claim(ctx):
    async with _workers(ctx) as accept:
        lease = scoped_bash.Lease(BashScopeReceipt(ctx.session_id))
        proc = await lease.spawn(ctx.cwd, {"start_new_session": True})
        try:
            await lease.launch(shlex.split(f"{_PYTHON} qa"), {}, ())
            _, reader, _ = await accept()
        finally:
            lease.close()  # owner loss, not stop()
            await proc.wait()
        assert await reader.read() == b""
        assert proc.returncode == -9 and lease.receipt.stop == "unverified"


@pytest.mark.parametrize("action", ["cancel", "dispose", "full", "aborted"])
async def test_no_payload_or_orphan_before_runner_entry(ctx, monkeypatch, tmp_path, action):
    keepers = []
    spawn = scoped_bash.Lease.spawn
    signal = AbortSignal()

    async def start(*args):
        proc = await spawn(*args)
        keepers.append(proc)
        if action == "aborted":
            signal.abort()
        return proc

    monkeypatch.setattr(scoped_bash.Lease, "spawn", start)
    args = {"command": "echo bad > ran", "background": True, "scoped": True, "memory_mb": 0}
    try:
        if action == "full":
            monkeypatch.setattr(ctx.jobs, "at_capacity", lambda: True)
            result = await builtin.execute_bash("launch", args, None, None, ctx)
            assert result.is_error and "background jobs" in result.text
        else:
            result = await builtin.execute_bash("launch", args, signal, None, ctx)
            if action == "cancel":
                stop = await _cancel(ctx, _details(result)["job_id"])
                assert _details(stop)["scope_stop"] == "not started"
            elif action == "aborted":
                assert result.is_error
    finally:
        await ctx.jobs.dispose()
    (keeper,) = keepers
    assert await asyncio.wait_for(keeper.wait(), 10) == 0
    assert not (tmp_path / "ran").exists()


async def test_requires_explicit_native_background_session_and_detachment(ctx, monkeypatch):
    def no_spawn(*args, **kwargs):
        pytest.fail("invalid scoped job reached spawn")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_spawn)
    args = {"command": "true", "scoped": True, "background": True}
    for change in ({"background": "true"}, {"background": False}, {"scoped": "true"}, {"pid": 123}):
        assert (await builtin.execute_bash("bad", args | change, None, None, ctx)).is_error
    for change in ({"jobs": None}, {"session_id": " "}, {"allow_background_jobs": False}):
        other = ctx.model_copy(update=change)
        assert (await builtin.execute_bash("bad", args, None, None, other)).is_error
    monkeypatch.setattr(builtin, "detached_popen_kwargs", lambda: {})
    assert (await builtin.execute_bash("bad", args, None, None, ctx)).is_error
    hidden = builtin.build_bash_tool(ToolContext(allow_background_jobs=False)).parameters
    assert "scoped" not in hidden["properties"]
    assert "scoped" in builtin.build_bash_tool(ctx).parameters["properties"]


@pytest.mark.parametrize("kernel_scope", [True, False])
async def test_high_budget_keeps_lease_fd_and_memory_guard_or_refuses(
    ctx, monkeypatch, tmp_path, kernel_scope
):
    released = asyncio.Event()
    groups = []
    guards = []
    with (tmp_path / "slot").open("wb") as fd:
        slot = SimpleNamespace(
            fileno=fd.fileno,
            marker=lambda: f"0:{fd.fileno()}",
            note_pgid=groups.append,
            release=lambda **kw: released.set(),
        )

        async def acquire(call_id, params, context, signal, on_update, heavy, budget, **wait):
            assert heavy is not None and budget.ceiling_mb == 2048
            return slot

        async def plan(*args):
            return (object(), object()) if kernel_scope else (None, None)

        def guard(pgid, budget):
            guards.append((pgid, budget.ceiling_mb))
            return SimpleNamespace(tick_s=float("inf"))

        monkeypatch.setattr(builtin, "_acquire_heavy_lease", acquire)
        monkeypatch.setattr(builtin, "_plan_bash_scope", plan)
        monkeypatch.setattr(memory_guard, "Guard", guard)
        command = (
            'echo "$LOCAL_OPERATOR_HEAVY_LEASE:$LOCAL_OPERATOR_RESOLVED_MEMORY_MB"; '
            f"echo inherited >&{fd.fileno()}"
        )
        args = {"command": command, "background": True, "scoped": True, "memory_mb": 2048}
        try:
            async with asyncio.timeout(10):
                result = await builtin.execute_bash("budget", args, None, None, ctx)
                if kernel_scope:
                    assert result.is_error and not groups and not guards
                else:
                    target = _details(result)["job_id"]
                    peek = await _shell_exit(ctx, target)
                    assert _details(peek)["shell_exit"] == 0
                    assert f"0:{fd.fileno()}:2048" in peek.text
                    assert (tmp_path / "slot").read_text() == "inherited\n"
                    assert guards == [(groups[0], 2048)] and not released.is_set()
                    assert not (await _cancel(ctx, target)).is_error
                await released.wait()
        finally:
            await ctx.jobs.dispose()
