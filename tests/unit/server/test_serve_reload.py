"""A serve daemon replacing its own process image onto the current build.

What is asserted here is the CONTRACT the rest of the machine leans on, and each
assertion names the failure it prevents:

* a refusal (never a guess) when there is no socket to carry, no pointer to
  follow, or nothing to move onto — because a reload that guessed would either
  drop the listener or cut work for no gain;
* the drain is NARROW — it waits for a runtime being started and does NOT wait
  for the standing app relays, which never end while the app is open, so gating
  on them would be a reload that never fires where it is needed;
* ``execve`` is handed the fd as INHERITABLE and the new generation's
  interpreter, with ``-P`` — three ways to lose the port silently, all of them
  cheap to get wrong and invisible from outside the process.

The end-to-end proof — a real daemon adopting a real socket and coming back on a
new build with its runtimes still up — is not a unit test and is recorded on the
pull request, not here.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.server import registry as serve_registry
from local_operator.server import reload as serve_reload

#: Narrowed for the type checker. `RELOAD_SIGNAL` is optional because the module must
#: IMPORT where there is no SIGUSR1 (serve-reload review round 7, R7-1), and `cast` is
#: a no-op at runtime — which is safe because the tests that actually use it are the
#: two marked `NEEDS_SIGUSR1` below. Skipping the WHOLE module was the first attempt
#: and threw away 19 of 21 tests that pass unchanged without the signal (serve-reload
#: review round 8, R8-2).
RELOAD_SIGNAL = cast("signal.Signals", serve_reload.RELOAD_SIGNAL)

#: For the two tests that genuinely exercise POSIX-signal delivery.
NEEDS_SIGUSR1 = pytest.mark.skipif(
    serve_reload.RELOAD_SIGNAL is None, reason="this platform has no SIGUSR1"
)


class FakeApp:
    """What the reload touches: ``state``, and nothing else.

    A stand-in rather than the module-level singleton, for the reason
    ``test_serve_retire`` gives for its own: the flag and the announcement are
    per-boot, and a shared app would leak them between tests.
    """

    def __init__(self, **state: Any) -> None:
        self.state = SimpleNamespace(**state)


class FakePool:
    """A desktop pool that reports one fixed reason, or raises when asked."""

    def __init__(self, reason: str | None = None, *, raises: bool = False) -> None:
        self.reason = reason
        self.raises = raises
        self.reads = 0

    def reload_blocker(self) -> str | None:
        self.reads += 1
        if self.raises:
            raise RuntimeError("the probe could not be read")
        return self.reason


class FakeHubSync:
    """The three hooks ``rolling_contract`` and ``blocker`` require of ``hub_sync``.

    The rolling contract is published only when EVERY real hook exists, and the
    inventory read treats an absent/unsupported hub as "handoff deferred". A
    capability test therefore needs a hub that carries the three hooks, so the
    assertion lands on the reload's own decision rather than on the contract gate.
    """

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason
        self.begun = 0
        self.ended = 0

    def begin_reload(self) -> None:
        self.begun += 1

    def end_reload(self) -> None:
        self.ended += 1

    def reload_blocker(self) -> str | None:
        return self.reason


def _app(
    *,
    fd: int | None = 7,
    announced: tuple[str, int] | None = ("127.0.0.1", 53421),
    pool: Any = None,
) -> FakeApp:
    return FakeApp(
        **{
            serve_reload.LISTENER_FD_ATTR: fd,
            serve_registry.ANNOUNCED_STATE_ATTR: announced,
            "desktop_sessions": pool,
        }
    )


def _capable_app(
    *,
    fd: int | None = 7,
    announced: tuple[str, int] | None = ("127.0.0.1", 53421),
    pool: Any = None,
    hub: Any = None,
) -> FakeApp:
    """An app whose state satisfies the rolling contract that ``perform`` gates on.

    The branch added the loop-local admission fence and the local-work inventory
    as a PREREQUISITE of a reload: ``perform`` refuses unless ``rolling_contract``
    names the loaded API, and ``blocker`` reads the fence and the counter. A test
    that drives ``perform`` or ``drain`` over a bare ``_app`` is therefore testing
    the contract's refusal, not the drain — this provides the cells those readers
    expect (fence armed, counter zero, a hub with the three hooks and, unless
    supplied, no scheduler).
    """
    app = _app(fd=fd, announced=announced, pool=pool)
    setattr(app.state, serve_reload.FENCE_ATTR, True)
    setattr(app.state, serve_reload.REQUESTS_ATTR, 0)
    setattr(app.state, "hub_sync", hub if hub is not None else FakeHubSync())
    return app


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Control what the pointer says, without touching a real install.

    The three ``update`` readers the reload uses are patched together on purpose:
    a test that patched only the interpreter would pass while the refusal
    comparison read the developer's own ``sys.prefix`` and answered "you are
    already there" on a machine where the two happened to agree.
    """
    state: dict[str, Any] = {
        "interpreter": Path("/opt/gen/20260918T124715Z-0.59.0/tools/local-operator/bin/python3"),
        "current": Path("/opt/gen/20260918T124715Z-0.59.0/tools/local-operator"),
        "loaded": "/opt/gen/20260918T000828Z-0.56.14/tools/local-operator",
    }

    def _interpreter() -> Path | None:
        return state["interpreter"]

    def _current() -> Path | None:
        return state["current"]

    def _loaded() -> str:
        return state["loaded"]

    monkeypatch.setattr("local_operator.update.current_interpreter", _interpreter)
    monkeypatch.setattr("local_operator.update.current_install_root", _current)
    monkeypatch.setattr("local_operator.update.process_install_root", _loaded)
    return state


def _watch(app: FakeApp, **kwargs: Any) -> serve_reload.ReloadWatch:
    return serve_reload.ReloadWatch(app, **kwargs)  # type: ignore[arg-type]


def test_plan_refuses_a_boot_with_no_listener_of_its_own(install: dict[str, Any]) -> None:
    """A ``--reload`` child's port is its supervisor's, so there is nothing to carry.

    Signalling one would exec a successor that then cannot bind — the reload
    would turn a working dev server into a dead port.
    """
    with pytest.raises(serve_reload.ReloadRefusal, match="no listening socket"):
        _watch(_app(fd=None)).plan()


def test_plan_refuses_a_daemon_that_was_never_announced(install: dict[str, Any]) -> None:
    """No announced address means nothing to put in the record or the banner."""
    with pytest.raises(serve_reload.ReloadRefusal, match="never told which address"):
        _watch(_app(announced=None)).plan()


def test_plan_refuses_when_the_pointer_resolves_to_nothing(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No pointer, no build to move onto — ``lop update`` has not run yet."""
    monkeypatch.setattr("local_operator.update.current_interpreter", lambda: None)
    with pytest.raises(serve_reload.ReloadRefusal, match="pointer resolves to nothing"):
        _watch(_app()).plan()


def test_plan_refuses_to_move_a_daemon_onto_the_build_it_is_running(
    install: dict[str, Any],
) -> None:
    """The no-op that would cut every client's stream for no gain at all.

    The comparison is through symlinks because the two answers genuinely differ in
    shape: a daemon's ``sys.prefix`` is the concrete generation and the pointer is
    a symlink to it.
    """
    install["current"] = Path(install["loaded"])
    with pytest.raises(serve_reload.ReloadRefusal, match="already running the build"):
        _watch(_app()).plan()


def test_plan_names_the_new_interpreter_and_keeps_the_socket(install: dict[str, Any]) -> None:
    plan = _watch(_app(fd=11)).plan()
    assert plan.interpreter == install["interpreter"]
    assert plan.target_root == install["current"]
    assert plan.loaded_root == Path(install["loaded"])
    assert plan.listener_fd == 11
    assert (plan.host, plan.port) == ("127.0.0.1", 53421)


@pytest.mark.asyncio
async def test_drain_returns_immediately_when_no_runtime_is_being_started(
    install: dict[str, Any],
) -> None:
    """The ordinary case, and the one the feature lives or dies on.

    A loaded app holds a relay and a watch lease for as long as a window is open,
    so a drain that waited for those would never return on the machine this
    exists for. ``reload_blocker`` reports neither, which is what this asserts.

    Driven over ``_capable_app``: the branch made the drain read the loop-local
    admission inventory (fence armed, counter zero, a hub carrying the contract
    hooks) BEFORE it consults the pool, so a bare app drains into a refusal
    instead of the pool read this test is about. The inventory cells are the
    fixture for the drain, not the subject of it.
    """
    pool = FakePool(None)
    await _watch(_capable_app(pool=pool)).drain()
    assert pool.reads == 1


@pytest.mark.asyncio
async def test_an_unreadable_desktop_probe_defers_rather_than_execs(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that answers with something that is not a string is UNREADABLE.

    This is the direction serve-reload review round 7, R7-4 wrote the `isinstance`
    arm for, but the INVENTORY contract the branch added REVERSES its verdict: an
    unreadable probe is now a reason to DEFER, not a None that lets the reload
    proceed. ``blocker`` reports "desktop reload safety probe is unreadable" and
    the reload stays on the loaded build, matching the module's fail-closed rule —
    the daemon cannot prove no runtime is spawning, so it may not exec.

    (The old assertion — "not a blocker" — was correct while the drain's whole
    predicate was the pool. It is stale now that the pool read shares the module
    with an admission inventory whose unknown must not authorize a cut.)
    """
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    pool = FakePool(None)
    pool.reason = 7  # type: ignore[assignment]  # the whole point: not a string
    with pytest.raises(serve_reload.ReloadRefusal, match="probe is unreadable"):
        await _watch(_capable_app(pool=pool)).drain()
    assert pool.reads == 1


@pytest.mark.asyncio
async def test_drain_refuses_after_the_budget_and_names_the_term(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reload that cannot drain keeps serving, and says why.

    The alternative — exec anyway — is the one outcome the fail-closed rule
    exists to prevent: it would cut the spawn handshake the budget was sized for.
    """
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.05)
    monkeypatch.setattr(serve_reload, "DRAIN_POLL_S", 0.01)
    pool = FakePool("a runtime being started for session abc")
    with pytest.raises(serve_reload.ReloadRefusal, match="a runtime being started"):
        await _watch(_capable_app(pool=pool)).drain()


@pytest.mark.asyncio
async def test_a_raising_drain_probe_defers_rather_than_execs(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that raises is unreadable inventory, and unreadable always defers.

    ``retire.in_flight`` treats a raising probe as "not evidence about work" and
    lets its drain pass; the branch's inventory contract is the OTHER fail-closed
    direction for the reload: an unreadable inventory cannot prove no daemon-owned
    request is in flight, so the reload stays on the loaded build instead of
    exec'ing over work it cannot see. The outer ``except`` in ``blocker`` reports
    "unreadable inventory" and the drain refuses on the budget.
    """
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    with pytest.raises(serve_reload.ReloadRefusal, match="inventory is unreadable"):
        await _watch(_capable_app(pool=FakePool(raises=True))).drain()


@pytest.mark.asyncio
async def test_a_refused_reload_clears_the_pending_flag_and_keeps_serving(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag is intent, and an intent that was refused must not linger.

    A flag left set would make every later check re-attempt a reload that cannot
    happen, and the daemon's record would advertise a capability it cannot use.
    """
    app = _app(fd=None)
    watch = _watch(app)
    watch.request()
    assert watch.pending is True
    task = asyncio.create_task(watch.run())
    await asyncio.sleep(0.05)
    assert watch.pending is False
    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_exec_hands_over_the_fd_the_new_interpreter_and_a_safe_path(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three silent ways to lose the port, asserted in one place.

    A non-inheritable fd, an ``execve`` onto this process's own interpreter, or a
    missing ``-P`` each produces a daemon that looks healthy from the outside and
    either serves the old code or has no listener at all.
    """
    seen: dict[str, Any] = {"inherit": []}
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: seen["inherit"].append((fd, flag)))
    monkeypatch.setattr(
        os, "execve", lambda path, argv, env: seen.update(path=path, argv=argv, env=env)
    )
    plan = _watch(_app(fd=13)).plan()
    serve_reload._exec(plan)
    # The fd is made inheritable for the exec and put BACK afterwards, because a
    # stubbed exec leaves this process serving (serve-reload review round 1's
    # `set_inheritable` nit).
    assert seen["inherit"] == [(13, True), (13, False)]
    assert seen["path"] == str(plan.interpreter)
    assert seen["argv"] == [
        str(plan.interpreter),
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.cli",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "53421",
        "--listener-fd",
        "13",
    ]
    assert seen["env"]["PATH"] == os.environ["PATH"]


def test_exec_hands_the_desktop_bearer_on_by_pipe_never_by_environment(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator ask a-772b: a reload keeps the app's bearer without re-exporting it.

    The successor adopts it from the descriptor (``desktop.adopt_spawn_bearer``), so the
    plane survives the reload; the environment it is exec'd with never names the value.
    """
    from local_operator.server import desktop

    monkeypatch.setattr(desktop, "_SPAWN_BEARER", "synthetic-reload-bearer")
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    seen: dict[str, Any] = {}

    def capture(path: str, argv: list[str], env: dict[str, str]) -> None:
        seen["env"] = env
        seen["delivered"] = os.read(int(env[desktop.TOKEN_FD_ENV]), 4096)

    monkeypatch.setattr(os, "execve", capture)
    serve_reload._exec(_watch(_app(fd=13)).plan())
    assert desktop.TOKEN_ENV not in seen["env"]
    assert "synthetic-reload-bearer" not in "".join(seen["env"].values())
    assert seen["delivered"] == b"synthetic-reload-bearer\n"


@NEEDS_SIGUSR1
@pytest.mark.asyncio
async def test_install_arms_the_handler_and_the_signal_sets_the_flag(
    install: dict[str, Any],
) -> None:
    """The capability is a SIGNAL, so its whole contract is that one arrives."""
    app = _app()
    watch = serve_reload.install(app)  # type: ignore[arg-type]
    assert watch is not None
    assert serve_reload.is_reloadable(app) is True
    os.kill(os.getpid(), RELOAD_SIGNAL)
    await asyncio.sleep(0.05)
    assert watch.pending is True


@NEEDS_SIGUSR1
def test_exec_ignores_the_signal_across_the_replace(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve-reload R1-1: the successor must be DEAF until it is ready to listen.

    For the successor's whole boot the last published record is still live and
    still advertising ``reloadable``, while the process it names has not reached
    ``add_signal_handler`` — so SIGUSR1 is still at its default disposition of
    terminate. Review reproduced the consequence end to end: a second request
    1.45 s after the first left the pid gone and the port dead, with nothing
    logged. ``SIG_IGN`` survives ``execve``, which is what closes the window.
    """
    import signal as signal_mod

    seen: dict[str, Any] = {}

    def _capture(path: str, argv: list[str], env: dict[str, str]) -> None:
        # Read INSIDE the exec call: this is the disposition the successor
        # inherits, which is the only place the claim can be checked.
        seen["disposition"] = signal_mod.getsignal(RELOAD_SIGNAL)

    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    monkeypatch.setattr(os, "execve", _capture)
    before = signal_mod.getsignal(RELOAD_SIGNAL)
    serve_reload._exec(_watch(_app(fd=17)).plan())
    assert seen["disposition"] == signal_mod.SIG_IGN
    # And this process is NOT left deaf: the exec was stubbed, so it kept
    # serving, and a daemon that ignored the signal forever could never be
    # asked to reload again.
    assert signal_mod.getsignal(RELOAD_SIGNAL) == before


def test_a_build_that_cannot_import_refuses_the_reload(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve-reload R1-5: the one refusal that has to happen BEFORE the exec to be worth anything.

    Every other refusal keeps the daemon serving what it loaded. An exec into a
    build that cannot start leaves a dead daemon, a dead port and no process left
    to log it, so the target is asked to import its own CLI first.
    """
    import subprocess as subprocess_mod

    def _broke(argv: list[str], **kwargs: Any) -> Any:
        return subprocess_mod.CompletedProcess(
            argv, 1, stdout="", stderr="ModuleNotFoundError: no module named 'local_operator'"
        )

    monkeypatch.setattr(subprocess_mod, "run", _broke)
    with pytest.raises(serve_reload.ReloadRefusal, match="cannot import its own CLI"):
        serve_reload._smoke(Path("/opt/gen/new/bin/python3"))


def test_a_smoke_check_that_could_not_run_proceeds(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "We could not ask" is not "the build is bad".

    The same rule ``retire`` applies to its own probes: a machine where the probe
    cannot run is a machine where refusing would strand the daemon on the old
    build for that reason alone.
    """
    import subprocess as subprocess_mod

    def _cannot_run(argv: list[str], **kwargs: Any) -> Any:
        raise OSError("no such file or directory")

    monkeypatch.setattr(subprocess_mod, "run", _cannot_run)
    serve_reload._smoke(Path("/opt/gen/new/bin/python3"))


def test_an_adopted_listener_keeps_its_address_family() -> None:
    """serve-reload R1-3: ``fromfd`` needs the right family or it misreads the address bytes.

    A hardcoded ``AF_INET`` reinterprets an IPv6 listener's bytes as IPv4 — the
    daemon still serves, which is exactly why review found it by reading log
    lines (`::24:b503:100:0:61963` for a peer that an ordinary bind reports as
    `::1:62246`) rather than by a failure. This asserts the family the reload
    would have used against a REAL bound IPv6 socket.
    """
    import socket as socket_mod

    from local_operator.cli import adopt_serve_socket

    try:
        donor = socket_mod.socket(socket_mod.AF_INET6, socket_mod.SOCK_STREAM)
        donor.bind(("::1", 0))
    except OSError:  # pragma: no cover - no IPv6 on this host
        pytest.skip("this host has no usable IPv6 loopback")
    try:
        donor.set_inheritable(True)
        # ``detach`` rather than handing over `.fileno()`: the helper CLOSES the fd
        # it is given (it is the inherited one, and the dup it makes is what
        # survives), so a Python socket object still tracking that fd would close
        # it a second time. Detaching says "the helper owns this now".
        adopted = adopt_serve_socket(donor.detach(), "::1")
        try:
            assert adopted.family == socket_mod.AF_INET6
            assert adopted.getsockname()[0] == "::1"
        finally:
            adopted.close()
    finally:
        donor.close()


def test_a_spawn_that_arrives_during_the_smoke_is_still_waited_for(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """serve-reload R3-1: the drain does not cover the off-loop smoke, so it is re-asked.

    Moving the smoke to a thread made the pre-exec phase longer than the wait that
    guards it, and the term the wait exists for — a runtime being SPAWNED, whose
    ~1.2 s handshake is the one cut this module calls unrecoverable — can begin in
    that window. A first drain that returned at t=0 says nothing about t=0.3.

    The blocker answers "clear" once and "busy" thereafter, which is exactly a
    spawn arriving during the smoke: with only the first drain, this test's
    `_exec` would be reached and would fail.
    """
    reloader = _watch(_capable_app(fd=19))
    answers = {"n": 0}

    def blocker(*, count_requests: bool = True) -> str | None:
        answers["n"] += 1
        return None if answers["n"] == 1 else "a runtime is being spawned"

    monkeypatch.setattr(reloader, "blocker", blocker)
    # Zero budgets so the single-poll refusal is immediate instead of ten seconds.
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    monkeypatch.setattr(
        serve_reload, "_exec", lambda plan: pytest.fail("exec'd with a spawn in flight")
    )
    with pytest.raises(serve_reload.ReloadRefusal, match="being spawned"):
        asyncio.run(reloader.perform())
    assert answers["n"] >= 2


def test_the_admission_fence_closes_only_after_the_drain_and_the_smoke(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fence covers the final verdict, not the wait.

    Measured live: an operator move whose drain waited 8.3 s for a runtime spawn
    held the admission fence for all 8.3 s, so every request in the window was
    answered 503. The preparation (drain, smoke, drain) must run with admission
    OPEN — the old image keeps serving — and the fence closes only once the
    inventory is clear, immediately before the final verdict and the exec.
    """
    hub = FakeHubSync()
    app = _capable_app(fd=19, hub=hub)
    reloader = _watch(app)
    events: list[tuple[str, bool]] = []

    def closed() -> bool:
        return bool(getattr(app.state, serve_reload.ADMISSION_ATTR, False))

    def blocker(*, count_requests: bool = True) -> str | None:
        events.append((f"blocker(count_requests={count_requests})", closed()))
        return None

    def smoke(interpreter: Path) -> None:
        events.append(("smoke", closed()))

    def begin_hub() -> None:
        events.append(("hub.begin_reload", closed()))
        hub.begun += 1

    def fake_exec(plan: Any) -> None:
        events.append(("exec", closed()))

    monkeypatch.setattr(reloader, "blocker", blocker)
    monkeypatch.setattr(hub, "begin_reload", begin_hub)
    monkeypatch.setattr(serve_reload, "_smoke", smoke)
    monkeypatch.setattr(serve_reload, "_exec", fake_exec)
    asyncio.run(reloader.perform())

    assert events == [
        ("blocker(count_requests=False)", False),
        ("smoke", False),
        ("blocker(count_requests=False)", False),
        ("blocker(count_requests=True)", True),
        ("hub.begin_reload", True),
        ("blocker(count_requests=True)", True),
        ("exec", True),
    ], "drain, smoke and the second drain run with admission open; the fence closes first"
    assert hub.begun == 1
    assert hub.ended == 1
    assert not closed(), "a returning exec reopens admission for the still-serving daemon"


def test_the_final_verdict_is_read_with_no_await_before_the_exec(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The anti-race guarantee survives a late fence: predicate to exec, no loop turn.

    While the fence used to close first, the gap it had to cover was closed by
    ordering alone. Now the fence closes last, so the gap between the FINAL
    inventory read and ``_exec`` is the one that must not yield: a ``call_soon``
    scheduled from that read is the earliest a task on this loop could run, and
    it must not have run when exec is reached.
    """
    app = _capable_app(fd=19)
    reloader = _watch(app)
    events: list[str] = []
    verdicts = {"read": 0}

    def blocker(*, count_requests: bool = True) -> str | None:
        if count_requests and getattr(app.state, serve_reload.ADMISSION_ATTR, False):
            verdicts["read"] += 1
            asyncio.get_running_loop().call_soon(events.append, "loop turn")
        return None

    def fake_exec(plan: Any) -> None:
        events.append("exec")
        assert verdicts["read"] >= 1, "exec was reached without a verdict after the fence"
        assert "loop turn" not in events, "the loop ran between the final verdict and exec"

    monkeypatch.setattr(reloader, "blocker", blocker)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    monkeypatch.setattr(serve_reload, "_exec", fake_exec)
    asyncio.run(reloader.perform())
    assert "exec" in events, "the stubbed exec ran; its own assertions are the proof"
    if "loop turn" in events:
        assert events.index("exec") < events.index("loop turn"), "no loop turn before exec"


def test_a_blocked_drain_refuses_before_admission_ever_closes(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drain that cannot clear is still fail-closed — and never fenced at all.

    The blocker never clears, so the reload aborts without exec'ing, as before. The
    late fence means it also aborts with admission never closed: a refused reload
    leaves no 503 window behind.
    """
    app = _capable_app(fd=19, pool=FakePool("a runtime being started for session abc"))
    reloader = _watch(app)
    seen: list[bool] = []

    def blocker(*, count_requests: bool = True) -> str | None:
        seen.append(bool(getattr(app.state, serve_reload.ADMISSION_ATTR, False)))
        return "a runtime being started for session abc"

    monkeypatch.setattr(reloader, "blocker", blocker)
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    monkeypatch.setattr(serve_reload, "_exec", lambda plan: pytest.fail("exec'd while blocked"))
    with pytest.raises(serve_reload.ReloadRefusal, match="a runtime being started"):
        asyncio.run(reloader.perform())
    assert seen and not any(seen), "admission closed across a reload that was refused"
    assert not getattr(app.state, serve_reload.ADMISSION_ATTR)


def test_a_request_admitted_before_the_fence_is_still_waited_for(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late fence moves the request count AFTER the fence, it does not drop it.

    The serving-phase drains ignore in-flight requests on purpose (steady traffic
    would otherwise starve them). The count is still checked, once, with the fence
    closed — where nothing new can join the requests already admitted: one that
    does not finish inside the budget still refuses the reload, and the refusal
    reopens admission for the still-serving daemon.
    """
    app = _capable_app(fd=19)
    reloader = _watch(app)
    reads: list[tuple[bool, bool]] = []

    def blocker(*, count_requests: bool = True) -> str | None:
        closed = bool(getattr(app.state, serve_reload.ADMISSION_ATTR, False))
        reads.append((count_requests, closed))
        return "1 daemon-owned request(s)" if closed else None

    monkeypatch.setattr(reloader, "blocker", blocker)
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    monkeypatch.setattr(serve_reload, "_exec", lambda plan: pytest.fail("exec'd over a request"))
    with pytest.raises(serve_reload.ReloadRefusal, match="1 daemon-owned request"):
        asyncio.run(reloader.perform())
    assert (True, True) in reads, "the request count is checked with the fence closed"
    assert not getattr(app.state, serve_reload.ADMISSION_ATTR), "the refusal reopens admission"


@pytest.mark.asyncio
async def test_the_serving_phase_drain_ignores_requests_but_the_settle_drain_does_not(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``count_requests`` reaches the real inventory, in both directions."""
    app = _capable_app(fd=19)
    setattr(app.state, serve_reload.REQUESTS_ATTR, 3)
    watch = _watch(app)
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    await watch.drain(count_requests=False)
    with pytest.raises(serve_reload.ReloadRefusal, match="3 daemon-owned request"):
        await watch.drain()


@pytest.mark.asyncio
async def test_a_drain_waiting_past_the_threshold_names_its_blocker_at_warning(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A multi-second blocker must leave a trace at WARNING, not only at INFO.

    The 8.3 s window was logged at INFO — below the desktop log's WARNING floor —
    so the operator log showed nothing while every request was being refused.
    """
    app = _capable_app(fd=19)
    reloader = _watch(app)
    calls = {"n": 0}

    def blocker(*, count_requests: bool = True) -> str | None:
        calls["n"] += 1
        return "a runtime being started for session abc" if calls["n"] <= 8 else None

    monkeypatch.setattr(reloader, "blocker", blocker)
    monkeypatch.setattr(serve_reload, "DRAIN_WARN_S", 0.02)
    monkeypatch.setattr(serve_reload, "DRAIN_POLL_S", 0.01)
    with caplog.at_level("WARNING", logger="local_operator.server.reload"):
        await reloader.drain()
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, "one line per drain, not one per poll"
    message = warnings[0].getMessage()
    assert "drain" in message and "a runtime being started for session abc" in message

    caplog.clear()
    monkeypatch.setattr(reloader, "blocker", lambda **_: None)
    with caplog.at_level("WARNING", logger="local_operator.server.reload"):
        await reloader.drain()
    assert not [r for r in caplog.records if r.levelname == "WARNING"], "a prompt drain is silent"


def test_a_slow_reload_names_its_phases_at_warning(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A slow reload must leave its phase timings in the desktop log (WARNING floor).

    Measured 0.136.11 move: the click during the move waited 10,221 ms and the
    daemon log showed none of the phases before the exec — the drains, the
    smoke and the fence hold every open admitted after the fence was answered
    503 behind (gate_delay_ms 655.5). Slow phases are named once; a quick
    reload stays silent; a fast fence window is not listed as slow.

    The clock is injected (``serve_reload.time``) so the named durations are
    exact: a real sleep of 0.05 s measured 0.11 s on a loaded host, which made
    a fixed-duration assertion flake.
    """
    clock = {"now": 1000.0}
    monkeypatch.setattr(serve_reload, "time", SimpleNamespace(monotonic=lambda: clock["now"]))

    app = _capable_app(fd=19)
    reloader = _watch(app)
    monkeypatch.setattr(reloader, "blocker", lambda **_: None)
    monkeypatch.setattr(serve_reload, "RELOAD_PHASE_WARN_S", 0.5)

    def slow_smoke(interpreter: Any) -> None:
        clock["now"] += 0.6

    monkeypatch.setattr(serve_reload, "_smoke", slow_smoke)
    monkeypatch.setattr(serve_reload, "_exec", lambda plan: None)
    with caplog.at_level("WARNING", logger="local_operator.server.reload"):
        asyncio.run(reloader.perform())
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "serve reload timing" in r.getMessage()
    ]
    assert len(warnings) == 1, f"one line per reload, not one per phase: {warnings}"
    assert "fence closed -> exec" in warnings[0]
    assert "smoke 0.60s" in warnings[0], "the slow phase is named with its measured duration"
    assert "fence close -> exec" not in warnings[0], "a 0.00 s fence window is not 'slow'"

    caplog.clear()
    # Now the fence itself is slow: each post-fence inventory read costs 0.3 s
    # (the settle drain's and the final verdict's), so no single named phase
    # crosses 0.5 s — only the fence-close window the blocked opens wait out
    # does, and it is named on its own.

    def slow_verdict(*, count_requests: bool = True) -> str | None:
        if count_requests:
            clock["now"] += 0.3
        return None

    monkeypatch.setattr(reloader, "blocker", slow_verdict)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    with caplog.at_level("WARNING", logger="local_operator.server.reload"):
        asyncio.run(reloader.perform())
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "serve reload timing" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "fence close -> exec 0.60s" in warnings[0], warnings[0]
    assert "fence settle" not in warnings[0] and "verdict + handoff" not in warnings[0]

    caplog.clear()
    monkeypatch.setattr(serve_reload, "RELOAD_PHASE_WARN_S", 3600.0)
    monkeypatch.setattr(reloader, "blocker", lambda **_: None)
    with caplog.at_level("WARNING", logger="local_operator.server.reload"):
        asyncio.run(reloader.perform())
    assert not [
        r for r in caplog.records if "serve reload timing" in r.getMessage()
    ], "a quick reload is silent"


def test_install_refuses_a_boot_with_no_listener(install: dict[str, Any]) -> None:
    """``None`` is a refusal the record then publishes, not a failure to report."""
    assert serve_reload.install(_app(fd=None)) is None  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_install_refuses_a_uvicorn_reload_child(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dev-mode child must not advertise a capability it will not honour.

    Its port belongs to uvicorn's supervisor, so a reload there would leave the
    parent accepting on a socket with nothing behind it.
    """
    monkeypatch.setattr(serve_registry, "is_reload_child", lambda app=None: True)
    assert serve_reload.install(_app()) is None  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_the_watch_returns_when_the_daemon_is_stopping(install: dict[str, Any]) -> None:
    """A teardown must not wait for a request that will never come."""
    stop = asyncio.Event()
    watch = _watch(_app(), stop=stop)
    task = asyncio.create_task(watch.run())
    stop.set()
    await asyncio.wait_for(task, timeout=1.0)


def test_a_dead_reload_task_is_reported_and_a_cancelled_one_is_not(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A task that died leaves a record advertising a capability nothing serves.

    Cancellation is the ordinary teardown and must stay silent, or every ordinary
    exit of every daemon logs an error.
    """

    async def _die() -> None:
        raise RuntimeError("boom")

    async def _drive() -> None:
        dead = asyncio.create_task(_die())
        cancelled = asyncio.create_task(asyncio.sleep(30))
        cancelled.cancel()
        await asyncio.gather(dead, return_exceptions=True)
        await asyncio.gather(cancelled, return_exceptions=True)
        with caplog.at_level("ERROR", logger="local_operator.server.reload"):
            serve_reload.observe_reload(dead)
            serve_reload.observe_reload(cancelled)

    asyncio.run(_drive())
    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "reload task died" in messages[0]


# --- the loop watchdog's emergency restart (serve wedges 11196/9633, 2026-11-11) ---


def test_emergency_restart_reexecs_onto_the_loaded_build(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restart is not a move: "already running it" is not a refusal here."""
    install["current"] = Path(install["loaded"])
    seen: dict[str, Any] = {}
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    monkeypatch.setattr(os, "execve", lambda path, argv, env: seen.update(argv=argv))
    reason = serve_reload.emergency_restart(_app(fd=13))
    assert reason == "re-exec returned without replacing the process"  # stubbed exec
    assert seen["argv"][-2:] == ["--listener-fd", "13"]


def test_emergency_restart_without_a_pointer_uses_this_interpreter(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    install["interpreter"] = None
    install["current"] = None
    seen: dict[str, Any] = {}
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    monkeypatch.setattr(os, "execve", lambda path, argv, env: seen.update(path=path))
    serve_reload.emergency_restart(_app(fd=13))
    assert seen["path"] == sys.executable


def test_emergency_restart_refuses_without_a_listener(install: dict[str, Any]) -> None:
    assert "listening socket" in (serve_reload.emergency_restart(_app(fd=None)) or "")


def test_restart_blocker_ignores_in_flight_requests_but_not_spawns() -> None:
    """The wedged loop's own requests cannot finish; a runtime mid-spawn still blocks."""
    app = _capable_app()
    setattr(app.state, serve_reload.REQUESTS_ATTR, 4)
    assert serve_reload.work_blocker(app) == "4 daemon-owned request(s)"
    assert serve_reload.restart_blocker(app) is None
    app = _capable_app(pool=FakePool("a runtime is being started"))
    assert serve_reload.restart_blocker(app) == "a runtime is being started"
    setattr(app.state, serve_reload.ADMISSION_ATTR, True)
    assert "reload" in (serve_reload.restart_blocker(app) or "")


@NEEDS_SIGUSR1
def test_exec_off_the_main_thread_ignores_the_reload_signal_and_restores_it(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``signal.signal`` raises off the main thread; the watchdog execs from one."""
    import ctypes
    import threading

    libc = ctypes.CDLL(None)
    libc.signal.restype = ctypes.c_void_p
    libc.signal.argtypes = (ctypes.c_int, ctypes.c_void_p)

    def os_disposition() -> int | None:
        # ``signal.getsignal`` reads Python's own table, not the kernel's; swap
        # and swap back is the portable query (sigaction's struct layout is not).
        raw = libc.signal(int(RELOAD_SIGNAL), 1)
        libc.signal(int(RELOAD_SIGNAL), raw)
        return raw

    sentinel = os_disposition()
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    during: list[Any] = []
    monkeypatch.setattr(os, "execve", lambda path, argv, env: during.append(os_disposition()))
    errors: list[BaseException] = []

    def run() -> None:
        try:
            serve_reload.emergency_restart(_app(fd=13))
        except BaseException as error:  # noqa: BLE001 - surfaced below
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(10)
    assert errors == []
    assert during == [1]  # SIG_IGN at the moment of the exec
    assert os_disposition() == sentinel  # the failed (stubbed) exec put it back


# --- inherited inotify fds across the in-place exec -------------------------------------
#
# A serve that re-exec'd across releases was measured holding 21 inotify fds and 176,515
# watches its image did not own (node2, 2026-11-18): instances opened without
# ``IN_CLOEXEC`` survive ``execve``. ``_exec`` now marks them close-on-exec first.

_linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="inotify and /proc/self/fd are Linux-only"
)


def _plain_inotify_fd() -> int:
    """An inotify fd opened the way watchdog does: ``inotify_init()``, no ``IN_CLOEXEC``."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init()
    if fd < 0:
        pytest.skip(f"inotify_init failed: errno {ctypes.get_errno()}")
    return int(fd)


def _cloexec(fd: int) -> bool:
    import fcntl

    return bool(fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC)


@_linux_only
def test_close_inotify_on_exec_marks_inotify_and_leaves_other_fds_alone() -> None:
    """The plain inotify fd gains FD_CLOEXEC; an inheritable pipe and socket do not.

    The pipe and socket stand in for the listener and bearer pipe the exec deliberately
    passes: they must come out of the hook exactly as they went in.
    """
    import socket

    ino = _plain_inotify_fd()
    read_end, write_end = os.pipe()
    sock = socket.socket()
    try:
        os.set_inheritable(read_end, True)
        os.set_inheritable(sock.fileno(), True)
        assert not _cloexec(ino)

        marked = serve_reload.close_inotify_on_exec()

        assert ino in marked
        assert _cloexec(ino)
        assert not _cloexec(read_end)
        assert not _cloexec(sock.fileno())
        assert _cloexec(write_end)  # PEP 446 default, untouched either way
        assert read_end not in marked and sock.fileno() not in marked
    finally:
        os.close(ino)
        os.close(read_end)
        os.close(write_end)
        sock.close()


def test_close_inotify_on_exec_is_a_no_op_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "listdir", lambda path: pytest.fail("walked /proc off Linux"))
    assert serve_reload.close_inotify_on_exec() == []


def test_exec_marks_inotify_close_on_exec_before_execve(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hook runs on the real exec path, ahead of ``execve``."""
    order: list[str] = []
    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    monkeypatch.setattr(
        serve_reload, "close_inotify_on_exec", lambda: order.append("cloexec") or []
    )
    monkeypatch.setattr(os, "execve", lambda path, argv, env: order.append("execve"))
    serve_reload._exec(_watch(_app(fd=19)).plan())
    assert order == ["cloexec", "execve"]


_EXEC_PROBE = """
import ctypes, os, sys
if len(sys.argv) > 1 and sys.argv[1] == "after":
    fds = os.listdir("/proc/self/fd")
    count = 0
    for name in fds:
        try:
            count += os.readlink("/proc/self/fd/" + name) == "anon_inode:inotify"
        except OSError:
            pass
    print(count)
    sys.exit(0)
libc = ctypes.CDLL(None, use_errno=True)
for _ in range(3):
    assert libc.inotify_init() >= 0
if sys.argv[1] == "hook":
    from local_operator.server import reload
    assert len(reload.close_inotify_on_exec()) == 3
os.execv(sys.executable, [sys.executable, "-c", sys.argv[-1], "after"])
"""


@_linux_only
@pytest.mark.parametrize(("mode", "survivors"), [("plain", "3"), ("hook", "0")])
def test_inotify_fds_cross_a_real_exec_only_without_the_hook(mode: str, survivors: str) -> None:
    """Real ``execv`` in a throwaway child: 3 plain inotify fds survive, unless hooked."""
    import subprocess
    from pathlib import Path as _Path

    repo = str(_Path(serve_reload.__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": repo}
    result = subprocess.run(
        [sys.executable, "-c", _EXEC_PROBE, mode, _EXEC_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    assert result.stdout.strip() == survivors, result.stderr


def test_an_operator_move_hands_the_pools_hot_set_to_the_next_image(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The move writes the warm/focus order right before exec; a returning exec cleans up."""
    from local_operator.server.utils.desktop_sessions import prewarm_handoff_path

    class HandoffPool(FakePool):
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return ("c977b809dbfe", "1375449bf925")

    app = _capable_app(fd=19, pool=HandoffPool())
    setattr(app.state, "config_manager", SimpleNamespace(config_dir=tmp_path))
    monkeypatch.setattr(serve_reload, "DRAIN_BUDGET_S", 0.0)
    monkeypatch.setattr(serve_reload, "_smoke", lambda interpreter: None)
    seen: dict[str, Any] = {}

    def fake_exec(plan: Any) -> None:
        import json

        path = prewarm_handoff_path(tmp_path)
        seen["exists_at_exec"] = path.exists()
        if path.exists():
            seen["payload"] = json.loads(path.read_text(encoding="utf-8"))
        seen["exec"] = True

    monkeypatch.setattr(serve_reload, "_exec", fake_exec)
    asyncio.run(_watch(app).perform())
    assert seen["exec"] is True
    assert seen["exists_at_exec"] is True, "the handoff existed when exec ran"
    assert seen["payload"]["pid"] == os.getpid()
    assert seen["payload"]["ids"] == ["c977b809dbfe", "1375449bf925"]
    assert not prewarm_handoff_path(tmp_path).exists(), "a returning exec cleans its handoff up"


def test_emergency_restart_also_writes_the_hot_set(
    install: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.server.utils.desktop_sessions import prewarm_handoff_path

    class HandoffPool(FakePool):
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return ("c977b809dbfe",)

    install["current"] = Path(install["loaded"])
    app = _app(fd=13, pool=HandoffPool())
    setattr(app.state, "config_manager", SimpleNamespace(config_dir=tmp_path))
    seen: dict[str, Any] = {}

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        seen["exists_at_exec"] = prewarm_handoff_path(tmp_path).exists()

    monkeypatch.setattr(os, "set_inheritable", lambda fd, flag: None)
    monkeypatch.setattr(os, "execve", fake_execve)
    reason = serve_reload.emergency_restart(app)
    assert reason == "re-exec returned without replacing the process"  # stubbed exec
    assert seen["exists_at_exec"] is True, "the watchdog restart carries the hot set too"
    assert not prewarm_handoff_path(tmp_path).exists()


def test_a_move_with_an_empty_hot_set_records_the_skip(tmp_path: Path) -> None:
    """A move that had nothing to hand off still leaves a durable skipped record."""
    import json

    from local_operator.server.utils.desktop_sessions import prewarm_handoff_record_path

    class EmptyPool:
        def prewarm_handoff_ids(self) -> tuple[str, ...]:
            return ()

    app = SimpleNamespace(
        state=SimpleNamespace(
            desktop_sessions=EmptyPool(),
            config_manager=SimpleNamespace(config_dir=tmp_path),
        )
    )
    assert serve_reload.capture_move_handoff(app) is None
    record = json.loads(prewarm_handoff_record_path(tmp_path).read_text(encoding="utf-8"))
    assert record["written"] is None and record["consumed"] is None
    assert record["skipped"]["pid"] == os.getpid()
    assert record["skipped"]["reason"] == "pool hot set is empty"
