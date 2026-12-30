"""Install-on-demand for the wake supervisor.

**These tests must never install a real LaunchAgent.** ``launchctl`` has no
sandbox: it addresses the calling user's live session whatever ``Path.home()``
says, so the obvious installer test — patch home, call the installer — wrote a
plist under a pytest tmpdir and then bootstrapped a REAL supervised unit into
the developer's session pointed at that tmpdir. It was observed here:
``launchctl print gui/501/com.local-operator.wakes`` reported a live unit whose
plist lived under ``/private/var/folders/…/pytest-of-damian/``.

TWO GUARDS now, and they answer different questions:

* ``shared_label_refusal`` — MAY this process write or bootstrap the SHARED unit
  for this store? One unit per user, so only the real user's DEFAULT config root
  may be served (2026-10-08: a scratch store under the real home took the
  operator's own plist and its launchd domain for ~8 minutes).
* ``_launchd_is_addressable`` — may launchd be ADDRESSED from this process's own
  home? A redirected home writes only into itself and never loads.

Every test below runs under a redirected home, so the file half is exercised in
full and the process half refuses. A test that wants to reach the WRITE half
takes the ``shared_label_allowed`` fixture, which patches the ownership DECISION
only — a store that is not the operator's default one can never be written for
in reality, and a test must not write into the default one. A test that needs to
assert on ``launchctl`` behaviour must fake the subprocess, never call it.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator import launchd
from local_operator.wakes import install
from local_operator.wakes.install import (
    LABEL,
    SELF_HEAL_INTERVAL_S,
    UNSUPPORTED_REASON,
    ensure_supervisor_installed,
    plist_path,
    render_plist,
)
from tests.unit.schtasks_fake import FakeWindowsHost

#: Taken before ``tests/unit/conftest.py`` replaces it for each test.
_START_RELOAD_GUARD = install._start_reload_guard


def _supervisor_kind() -> str | None:
    """Which supervisor THIS machine would be addressed on.

    The launchd-shaped tests below used to gate on ``is_supported()``, which
    was true on darwin only — so on a Linux runner they fell into the
    "unsupported" branch and asserted nothing. Now that ``is_supported()`` is
    true on all three platforms, the honest gate is the supervisor's IDENTITY:
    these tests fake ``launchctl``, so they are only meaningful where launchctl
    is what the installer would call.
    """
    from local_operator import supervisors

    return supervisors.supervisor()


@pytest.fixture
def redirected_home(tmp_path: Path, monkeypatch) -> Path:  # noqa: ANN001
    """Point ``Path.home()`` at a tmpdir. The launchd guard does the rest."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


@pytest.fixture
def shared_label_allowed(monkeypatch) -> None:  # noqa: ANN001
    """Let a sandbox store reach the shared unit's writer, for tests about the writer.

    ``shared_label_refusal`` answers "may the SHARED unit serve this store", and
    in reality the answer is yes for exactly one store: the operator's own
    default config root. A test cannot use that root (it must not write into the
    live config), so the DECISION is patched here and nothing else: the plist
    writer, the content comparison, the load refusal and the systemd/systemctl
    plumbing all stay real, which is what these tests are about. The guard's own
    behaviour is tested WITHOUT this fixture — see the refusal tests.
    """
    from local_operator.wakes import install

    monkeypatch.setattr(install, "_shared_label_refusal", lambda config_dir: None)


def test_the_installer_never_touches_the_real_launch_agents_directory(
    redirected_home: Path,
) -> None:
    """The guard itself, asserted rather than assumed.

    This is the test that would have caught the stray unit: under a redirected
    home the installer must decline to reach launchd, whatever else it does.
    """
    from local_operator.wakes.install import _launchd_is_addressable

    assert _launchd_is_addressable() is False


def test_install_writes_a_plist_but_declines_to_load_it(
    redirected_home: Path, tmp_path: Path, shared_label_allowed: None
) -> None:
    """The file half runs; the half that reaches a live supervisor refuses.

    On macOS that means a plist and a launchd call that declines because the
    path is not the one the real passwd home owns. On Linux the same two halves
    are a systemd unit and a ``systemctl`` call that declines for the same
    reason, and the unit file it wrote is the real thing a user would get — so
    this asserts the CONTENT per supervisor rather than assuming a plist.
    """
    outcome = ensure_supervisor_installed(tmp_path / "config")
    kind = _supervisor_kind()

    if kind == "launchctl":
        # The file half runs in full: this is what launchd WOULD be handed.
        assert plist_path().exists()
        written = plistlib.loads(plist_path().read_bytes())
        assert written == render_plist(tmp_path / "config")
    elif kind == "systemctl":
        # The unit, not a plist: same guard, same refusal, different file.
        from local_operator.wakes.install import SYSTEMD_TIMER, SYSTEMD_UNIT

        unit = plist_path()
        assert unit.name == SYSTEMD_UNIT
        text = unit.read_text(encoding="utf-8")
        assert "ExecStart=" in text and "local_operator.wakes.supervisor" in text
        # The store travels in the unit, or a second profile would be supervised
        # by a unit watching the default one.
        assert f"LOCAL_OPERATOR_CONFIG_DIR={tmp_path / 'config'}" in text
        # Restart=on-failure and NOT Restart=always: the supervisor exits 0 when
        # the index empties and that exit has to stick.
        assert "Restart=on-failure" in text
        timer = unit.with_name(SYSTEMD_TIMER)
        assert timer.exists()
        assert f"OnUnitInactiveSec={SELF_HEAL_INTERVAL_S}s" in timer.read_text(encoding="utf-8")
    else:
        assert outcome.installed is False
        assert outcome.reason == UNSUPPORTED_REASON
        return

    # The process half refuses under a redirected home on every platform.
    assert outcome.installed is False
    assert "not addressable" in outcome.reason or "not the one the real home owns" in outcome.reason


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
def test_the_unsupported_reason_names_a_supervisor_and_a_remedy() -> None:
    """D6: the text said "no supervisor installer for this platform".

    That was the pre-PR fact. After this branch all three platforms HAVE an
    installer, so what is missing on such a host is a SUPERVISOR — and the three
    sibling daemons already say it that way
    (``supervisors.no_supervisor_error``), so a user reading four refusals must
    not get two different stories. Asserted on the copy itself: a test that only
    compares the outcome to the constant passes whatever the constant says.
    """
    assert "no supervisor installer" not in UNSUPPORTED_REASON
    for named in ("launchctl", "systemctl --user", "schtasks"):
        assert named in UNSUPPORTED_REASON, UNSUPPORTED_REASON


def test_the_plist_lets_a_finished_supervisor_stay_down(tmp_path: Path) -> None:
    """``KeepAlive: {SuccessfulExit: False}`` is load-bearing, not decoration.

    The supervisor exits 0 when the wake index empties. This key is what makes
    that exit stick — a plain ``KeepAlive: true`` would restart it forever
    against an empty index, which is exactly the always-on cost the design set
    out to avoid.
    """
    plan = render_plist(tmp_path)
    assert plan["KeepAlive"] == {"SuccessfulExit": False}
    assert plan["Label"] == LABEL
    argv = cast(list[str], plan["ProgramArguments"])
    assert argv[1:] == ["-m", "local_operator.wakes.supervisor"]
    # The config dir travels in the environment: a second profile (or a test)
    # must be able to supervise its own store rather than the default one.
    env = cast(dict[str, str], plan["EnvironmentVariables"])
    assert env["LOCAL_OPERATOR_CONFIG_DIR"] == str(tmp_path)


def test_the_plist_opts_out_of_background_throttling(tmp_path: Path) -> None:
    """Every session runtime the supervisor spawns inherits its throttle, so
    without the key a woken session could take over half an hour to boot."""
    assert render_plist(tmp_path)["ProcessType"] == "Interactive"


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
def test_a_stale_plist_is_rewritten_rather_than_trusted(
    redirected_home: Path, tmp_path: Path, shared_label_allowed: None
) -> None:
    """Idempotent by CONTENT, not by existence.

    A plist from an older release names a different interpreter or a different
    config dir. Treating "a file is there" as "installed" would leave that
    stale unit supervising the wrong store forever.
    """
    plist_path().parent.mkdir(parents=True, exist_ok=True)
    plist_path().write_bytes(plistlib.dumps({"Label": LABEL, "ProgramArguments": ["/bin/false"]}))

    ensure_supervisor_installed(tmp_path / "config")

    rewritten = plistlib.loads(plist_path().read_bytes())
    assert rewritten == render_plist(tmp_path / "config")


def test_install_never_raises_even_on_an_unwritable_target(
    redirected_home: Path, tmp_path: Path, monkeypatch
) -> None:
    """The caller is the wake persist path, which has already succeeded.

    An installer failure must be reported through the outcome and never
    propagate: the schedule is durable, and a wake the user asked for must not
    turn into an exception because a plist could not be written.
    """

    def _boom(*_args, **_kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(Path, "write_bytes", _boom)

    outcome = ensure_supervisor_installed(tmp_path / "config")
    assert outcome.installed is False
    assert outcome.reason


def test_the_guard_holds_when_the_redirected_home_is_inside_the_real_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure mode the other guard test structurally cannot reach.

    Round 1 (R4): the guard asked whether the plist path was *under* the real
    passwd home, which is a LOCATION test. Set `TMPDIR` inside `$HOME` — not
    exotic; it is how you avoid `/var/folders` cleanup races — and pytest's
    `tmp_path`, and so a patched `Path.home()`, lands inside the real home and
    satisfies containment. The guard would then wave a real launchd bootstrap
    through against a directory about to be deleted, which is the exact
    incident it exists to prevent.

    Every existing test uses `tmp_path`, whose location follows `TMPDIR`, so
    none of them can express this. This one builds the pathological home
    explicitly under the REAL passwd home and asserts the guard still refuses.
    """
    import pwd

    from local_operator.wakes.install import _launchd_is_addressable

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    # A path shaped like the dangerous case. Never created: the guard is a
    # pure path comparison, and this test must not write into the real home.
    pathological = real_home / "tmp-pytest-sandbox" / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: pathological))

    assert _launchd_is_addressable() is False, (
        "a redirected home INSIDE the real home was accepted as addressable; "
        "the guard has regressed from an identity test to a location test"
    )


def test_the_guard_accepts_only_the_genuine_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """The positive half: the guard is not vacuously False.

    Without this, replacing the body with `return False` would pass every
    other test in this file while silently disabling install-on-demand for
    every real user.
    """
    import pwd

    from local_operator.wakes.install import _launchd_is_addressable

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd guard is only meaningful on darwin with launchctl")

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: real_home))

    assert _launchd_is_addressable() is True


def test_the_write_guard_refuses_every_store_but_the_default_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 2026-10-08 escape: a scratch store INSIDE the real home.

    Two guards have now fallen to this same corner, and the table below is both
    of them at once:

    * containment (``config_lives_in_real_home``) refused a store OUTSIDE the
      real home, and that is still the right answer for a store that dies with a
      sandbox;
    * it did NOT refuse a store INSIDE it — ``~/local-operator-worktrees/qa-x/
      config`` passes containment — so a desktop-managed backend with the
      operator's real HOME and a QA run's ``LOCAL_OPERATOR_CONFIG_DIR`` wrote the
      operator's own plist and bootstrapped the shared label into the real
      ``gui/<uid>`` domain, leaving the live supervisor serving a store that was
      deleted minutes later.

    The shared unit serves ONE store, so the rule is identity, not containment:
    the real user's default config root and nothing else. Asserted on the
    decision predicate rather than by running the installer against the real
    home: a test that exercised the escape end to end would REPRODUCE the
    incident on the machine it guards if the guard ever regressed.
    """
    import pwd

    import local_operator.launchd as launchd
    from local_operator.wakes.install import _shared_label_refusal

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    # Outside the home: refused (the old containment case).
    assert _shared_label_refusal(tmp_path / "sandbox-cfg") is not None
    # INSIDE the home but not the default root: refused (the new case).
    scratch = real_home / "local-operator-worktrees" / "qa-x" / "config"
    refusal = _shared_label_refusal(scratch)
    assert refusal is not None, "a scratch store inside the real home took the shared unit"
    assert "not the default one" in refusal
    # A redirected home serving the real store is refused too: the plist this
    # process would write belongs to the sandbox, so loading it would load a
    # unit pointing at a file that vanishes with the sandbox.
    passwd_home = launchd.real_home()
    assert passwd_home is not None
    # The default root is the ONE store that is allowed — the concrete claim.
    # It needs this process to present BOTH halves of the identity (the passwd
    # home and its own ``$HOME``), because a redirected home serving the real
    # store would write a unit into the sandbox and then load it for the real
    # domain. Patched here rather than assumed: the suite's own HOME isolation
    # would otherwise make the allowed case unreachable.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: passwd_home))
    assert _shared_label_refusal(passwd_home / ".local-operator") is None


# --- The running probe, and the permanent miss it closes ----------------------
#
# These never call `launchctl`: `_launchctl` is patched, which is also what
# keeps them inside this file's safety contract (see the module docstring).
# `_parse_supervisor_state` is pure, so the recorded launchd output below is
# verbatim from this machine rather than invented.

#: Real `launchctl print` output for a RUNNING job, trimmed to the lines the
#: parse reads. Kept verbatim so a launchd format change fails this test
#: rather than silently changing what "running" means.
_PRINT_RUNNING = """\
gui/501/com.local-operator.wakes = {
\tactive count = 1
\tpath = /Users/x/Library/LaunchAgents/com.local-operator.wakes.plist
\tstate = running

\tdomain = gui/501 [100023]
\truns = 3
\tpid = 47545
}
"""

#: Real output for a job that has EXITED. This is the whole defect: launchd
#: still prints it, still exits 0, and reports no pid.
_PRINT_EXITED = """\
gui/501/com.local-operator.waketest = {
\tactive count = 0
\tpath = /Users/x/Library/LaunchAgents/com.local-operator.waketest.plist
\tstate = not running

\truns = 1
\tlast exit code = 0
}
"""


def _reachable(mod, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """Let the probe reach its (faked) launchctl.

    `supervisor_state` applies both installer guards before probing, so that
    an isolated store can never be told about the REAL user's supervisor.
    Tests about the PARSE have to step past them; the guards themselves are
    asserted directly, above and below.
    """
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)


class _FakeLaunchctl:
    """Records every ``launchctl`` argv and replays canned results."""

    def __init__(self, results: dict[str, tuple[int, str]]) -> None:
        self._results = results
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str):  # noqa: ANN204
        import subprocess

        self.calls.append(args)
        code, stdout = self._results.get(args[0], (0, ""))
        return subprocess.CompletedProcess(list(args), code, stdout, "")


def test_a_loaded_but_exited_job_is_not_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """THE REGRESSION TEST for the permanent miss.

    `launchctl print` returns 0 for a job that has exited, so the old
    `_is_loaded()` check ("print returned 0") reported an armed wake as
    supervised while nothing was running to fire it. The probe must read the
    OUTPUT, not the exit code.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd probe is only meaningful on darwin with launchctl")

    fake = _FakeLaunchctl({"print": (0, _PRINT_EXITED)})
    monkeypatch.setattr(mod, "_launchctl", fake)
    _reachable(mod, monkeypatch)

    state = mod.supervisor_state(Path("/anywhere"))

    assert state.loaded is True, "launchd does still know the label"
    assert state.running is False, (
        "a loaded-but-exited job was reported as running; the probe has regressed to "
        "trusting launchctl's exit code, which is how an armed wake was left with no "
        "live supervisor"
    )
    assert state.pid is None


def test_a_running_job_is_reported_with_its_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """The positive half: the probe is not vacuously False.

    Without this, `return SupervisorState(loaded=True, running=False, ...)`
    would pass the regression test above while making every persist kickstart
    a perfectly healthy supervisor.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd probe is only meaningful on darwin with launchctl")

    monkeypatch.setattr(mod, "_launchctl", _FakeLaunchctl({"print": (0, _PRINT_RUNNING)}))
    _reachable(mod, monkeypatch)

    state = mod.supervisor_state(Path("/anywhere"))

    assert (state.loaded, state.running, state.pid) == (True, True, 47545)


def test_an_absent_job_is_neither_loaded_nor_running(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd probe is only meaningful on darwin with launchctl")

    monkeypatch.setattr(mod, "_launchctl", _FakeLaunchctl({"print": (113, "")}))
    _reachable(mod, monkeypatch)

    state = mod.supervisor_state(Path("/anywhere"))
    assert (state.loaded, state.running, state.verifiable) == (False, False, True)


def test_unparseable_output_fails_safe_as_running() -> None:
    """Fail SAFE, because the two errors do not cost the same.

    Reading an unknown state as stopped would kickstart a healthy supervisor
    on every persist, forever. Reading it as running only forgoes a repair.
    """
    from local_operator.wakes.install import _parse_supervisor_state

    running, pid, _detail = _parse_supervisor_state("gui/501/x = {\n\tsomething = else\n}\n")

    assert running is True
    assert pid is None


def test_a_stopped_supervisor_is_kickstarted_rather_than_called_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repair-on-demand: the hook must FIX a loaded-but-dead supervisor.

    Reaching this state used to end in "already installed" with nothing
    running. The plist here is already correct, so the only thing that can
    make the wake fire again is the restart.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd repair is only meaningful on darwin with launchctl")

    config = tmp_path / "config"
    # Stand in for the real home so both guards pass; `_launchctl` is faked, so
    # nothing reaches a real launchd domain.
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)
    plist = tmp_path / "agents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(render_plist(config)))
    monkeypatch.setattr(mod, "plist_path", lambda: plist)
    fake = _FakeLaunchctl({"print": (0, _PRINT_EXITED), "kickstart": (0, "")})
    monkeypatch.setattr(mod, "_launchctl", fake)

    outcome = mod.ensure_supervisor_installed(config)

    assert outcome.installed is True
    assert "restarted" in outcome.reason
    assert any(
        call[0] == "kickstart" for call in fake.calls
    ), f"the stopped supervisor was not restarted; launchctl calls were {fake.calls}"


def test_a_running_supervisor_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idempotence still holds: the hook runs on EVERY persist.

    Kickstarting a healthy supervisor on every wake write would restart it
    constantly and interrupt the very sweeps it is meant to run.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd repair is only meaningful on darwin with launchctl")

    config = tmp_path / "config"
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)
    plist = tmp_path / "agents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(render_plist(config)))
    monkeypatch.setattr(mod, "plist_path", lambda: plist)
    fake = _FakeLaunchctl({"print": (0, _PRINT_RUNNING)})
    monkeypatch.setattr(mod, "_launchctl", fake)

    outcome = mod.ensure_supervisor_installed(config)

    assert outcome.reason == "already installed"
    assert [call[0] for call in fake.calls] == [
        "print"
    ], f"a healthy supervisor was disturbed; launchctl calls were {fake.calls}"


@pytest.mark.parametrize("only_the_process_type_differs", [True, False])
def test_a_wake_persist_leaves_a_missing_process_type_to_the_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, only_the_process_type_differs: bool
) -> None:
    """Sessions on older builds rewrite the plist WITHOUT the key on every persist.

    Answering each of those with a rewrite of our own would reload the
    supervisor on every persist of either side. Any other difference is still
    repaired here, and the repair writes the key.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd repair is only meaningful on darwin with launchctl")

    config = tmp_path / "config"
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)
    older = {k: v for k, v in render_plist(config).items() if k != "ProcessType"}
    if not only_the_process_type_differs:
        older["StartInterval"] = 1
    plist = tmp_path / "agents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(older))
    monkeypatch.setattr(mod, "plist_path", lambda: plist)
    fake = _FakeLaunchctl({"print": (0, _PRINT_RUNNING)})
    monkeypatch.setattr(mod, "_launchctl", fake)
    reloads: list[Path] = []

    def reload_job(*, label: str, path: Path, runner: object) -> object:
        reloads.append(path)
        return mod.launchd.JobReload(label=label, outcome="reloaded")

    monkeypatch.setattr(mod.launchd, "reload_job", reload_job)

    outcome = mod.ensure_supervisor_installed(config)

    written = plistlib.loads(plist.read_bytes())
    if only_the_process_type_differs:
        assert outcome.reason == "already installed"
        assert written == older
        assert reloads == []
    else:
        assert outcome.reason == "installed"
        assert written == render_plist(config)
        assert reloads == [plist]


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
def test_a_wake_persist_restores_a_process_type_an_older_session_stripped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key comes back without waiting for an update, at most once per interval.

    A session on a build that predates the key strips it whenever it saves a wake.
    Until something restores it, launchd throttles every session the supervisor
    wakes.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd repair is only meaningful on darwin with launchctl")

    config = tmp_path / "config"
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)
    would_end_sessions = False
    monkeypatch.setattr(mod, "_reload_would_end_sessions", lambda *_: would_end_sessions)
    monkeypatch.setattr(mod, "_launchctl", _FakeLaunchctl({"print": (0, _PRINT_RUNNING)}))
    plist = tmp_path / "agents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(mod, "plist_path", lambda: plist)
    reloads: list[Path] = []

    def reload_job(*, label: str, path: Path, runner: object) -> object:
        reloads.append(path)
        return mod.launchd.JobReload(label=label, outcome="reloaded")

    monkeypatch.setattr(mod.launchd, "reload_job", reload_job)

    def strip(age_s: float) -> None:
        older = {k: v for k, v in render_plist(config).items() if k != "ProcessType"}
        plist.write_bytes(plistlib.dumps(older))
        stamp = time.time() - age_s
        os.utime(plist, (stamp, stamp))

    def persist() -> bool:
        assert mod.ensure_supervisor_installed(config).installed
        return "ProcessType" in plistlib.loads(plist.read_bytes())

    # An old strip is repaired, once; the next persist finds nothing to do.
    strip(mod.PROCESS_TYPE_RESTORE_S + 1)
    assert persist()
    assert persist()
    assert reloads == [plist]

    # The older session strips it again: no answer until the interval has passed.
    strip(0)
    assert not persist()
    assert reloads == [plist]

    # Never at the price of the sessions the running supervisor would sweep.
    would_end_sessions = True
    strip(mod.PROCESS_TYPE_RESTORE_S + 1)
    assert not persist()
    assert reloads == [plist]


#: The stripped file's mtime in the tests below: late in its second, so either side
#: of it can be reached without leaving that second.
_STRIPPED_AT = 1_700_000_000.75


def _live(pid: int) -> launchd.JobObservation:
    return launchd.JobObservation(launchd.JobState.LIVE, pid, "")


def _stripped_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    moved: bool | None,
    started: float | None,
    owned: list[int | None],
    version: str = "0.130.7",
) -> tuple[Callable[[], bool], Path]:
    """A running supervisor under a plist stripped long ago.

    ``owned`` holds the census answers in order; its length left over is how many
    censuses were NOT taken. Returns ``persist`` (did the key come back?) and the
    store.
    """
    from local_operator import procstate, update
    from local_operator.wakes import install as mod
    from local_operator.wakes import owned_runtimes

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd repair is only meaningful on darwin with launchctl")

    config = tmp_path / "config"
    plist = tmp_path / "agents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    older = {k: v for k, v in render_plist(config).items() if k != "ProcessType"}
    plist.write_bytes(plistlib.dumps(older))
    os.utime(plist, (_STRIPPED_AT, _STRIPPED_AT))
    monkeypatch.setattr(mod, "plist_path", lambda: plist)
    monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)
    monkeypatch.setattr(mod, "_launchctl", _FakeLaunchctl({"print": (0, _PRINT_RUNNING)}))
    monkeypatch.setattr(mod.launchd, "observe_job", lambda **_: _live(4242))
    monkeypatch.setattr(update, "generation_of_process", lambda _pid: tmp_path / "generation")
    monkeypatch.setattr(update, "generation_version", lambda _generation: version)
    monkeypatch.setattr(
        mod.launchd,
        "reload_job",
        lambda *, label, path, runner: mod.launchd.JobReload(label=label, outcome="reloaded"),
    )
    monkeypatch.setattr(update, "generation_staleness_of_process", lambda _pid: moved)
    sample = procstate.ProcessSample(
        zombie=False,
        birth="any",
        started_us=None if started is None else round(started * 1_000_000),
    )
    monkeypatch.setattr(procstate, "process_sample", lambda _pid: sample)
    monkeypatch.setattr(owned_runtimes, "count_owned", lambda _store: owned.pop(0))

    def persist() -> bool:
        assert mod.ensure_supervisor_installed(config).installed
        return "ProcessType" in plistlib.loads(plist.read_bytes())

    return persist, config


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize(
    ("moved", "started", "owned", "restored"),
    [
        # Dates from the file WITH the key: restoring it would read as a real stop.
        (False, _STRIPPED_AT - 60, 2, False),
        (False, _STRIPPED_AT - 0.001, 2, False),
        # A tie, or a start only `ps` could answer, is not proof of the newer file.
        (False, _STRIPPED_AT, 2, False),
        (False, None, 2, False),
        (False, None, None, False),  # could not count is not zero
        # Held off, but not for ever: nothing owned is nothing to sweep.
        (False, _STRIPPED_AT - 60, 0, True),
        # Started from the stripped file, or spared by the build move.
        (False, _STRIPPED_AT + 0.001, 2, True),
        (True, _STRIPPED_AT - 60, 2, True),
    ],
)
def test_a_restore_waits_for_a_supervisor_that_predates_the_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    moved: bool | None,
    started: float | None,
    owned: int | None,
    restored: bool,
) -> None:
    """A strip whose reload never took effect must not cost the woken sessions.

    The supervisor tells a reload from a stop by the plist's bytes having changed
    since it started. One that started before the strip would see its own bytes.
    """
    persist, _ = _stripped_supervisor(
        tmp_path, monkeypatch, moved=moved, started=started, owned=[owned]
    )

    assert persist() is restored


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize("strip_first", [True, False])
def test_a_restart_in_the_same_second_as_the_strip_is_ordered_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strip_first: bool
) -> None:
    """A real process and a real file, written and started within one second.

    An ordinary strip restarts the supervisor at once. Reading that start as older
    than the file left new sessions throttled for as long as any woken one was open.
    """
    from local_operator import procstate
    from local_operator.wakes import install as mod

    real_sample = procstate.process_sample
    owned: list[int | None] = [2]
    persist, _ = _stripped_supervisor(tmp_path, monkeypatch, moved=False, started=None, owned=owned)
    monkeypatch.setattr(procstate, "process_sample", real_sample)
    monkeypatch.setattr(mod, "PROCESS_TYPE_RESTORE_S", 0)
    plist = mod.plist_path()

    for _attempt in range(20):
        # Start each try just inside a second, so both events usually fit in it.
        time.sleep(1 - time.time() % 1 + 0.02)
        second = int(time.time())
        if strip_first:
            os.utime(plist)
            time.sleep(0.01)
        child = subprocess.Popen(["/bin/sleep", "60"])
        try:
            if not strip_first:
                time.sleep(0.01)
                os.utime(plist)
            if int(time.time()) != second:
                continue  # a loaded host crossed the second: not the case under test
            monkeypatch.setattr(mod.launchd, "observe_job", lambda **_: _live(child.pid))
            assert persist() is strip_first
            assert owned == ([2] if strip_first else []), "a census decided it, or none did"
            return
        finally:
            child.kill()
            child.wait()
    pytest.skip("could not write and start within one second on this host")


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize("moved", [None, False])
def test_a_held_restore_does_not_repeat_the_census_on_every_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved: bool | None
) -> None:
    """The census walks every process, on the saving session's event loop."""
    from local_operator.wakes import install as mod

    owned: list[int | None] = [2, 0]
    persist, store = _stripped_supervisor(
        tmp_path, monkeypatch, moved=moved, started=None, owned=owned
    )

    assert not persist()
    assert not persist()
    assert owned == [0], "the second save took a census of its own"

    # The answer expires, and by then the supervisor owns nothing.
    past = time.time() - mod.PROCESS_TYPE_RESTORE_S - 1
    os.utime(mod._restore_held_marker(store), (past, past))
    assert persist()
    assert owned == []


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize(
    ("version", "restored"),
    [
        ("0.130.7", True),
        ("0.131.0", True),
        ("0.130.6", False),
        ("0.99.10", False),
        ("", False),  # a tree that names no version proves nothing
        ("0.130.7rc1", False),
    ],
)
def test_a_supervisor_that_reads_every_reload_as_a_stop_is_not_reloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, restored: bool
) -> None:
    """After a rollback, ``current`` is older than the session saving the wake.

    Before 0.130.7 the supervisor ended every session it woke on any reload. It
    started from the stripped file here, which is the case a newer one recognises.
    Nothing is owned either: a wake can start a session after the count.
    """
    persist, _ = _stripped_supervisor(
        tmp_path,
        monkeypatch,
        moved=False,
        started=_STRIPPED_AT + 60,
        owned=[0],
        version=version,
    )

    assert persist() is restored


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize(("state", "restored"), [("UNKNOWN", False), ("ABSENT", True)])
def test_a_launchd_that_does_not_answer_is_not_an_absent_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, restored: bool
) -> None:
    from local_operator.wakes import install as mod

    persist, _ = _stripped_supervisor(tmp_path, monkeypatch, moved=False, started=None, owned=[])
    seen = mod.launchd.JobObservation(mod.launchd.JobState[state], None, "")
    monkeypatch.setattr(mod.launchd, "observe_job", lambda **_: seen)

    assert persist() is restored


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize("stripped", [True, False])
@pytest.mark.parametrize(("code", "reloaded"), [(1, False), (113, True)])
def test_only_a_job_launchd_says_is_absent_is_reloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stripped: bool, code: int, reloaded: bool
) -> None:
    """Both probes of one save get the same exit code from ``launchctl print``.

    The restore check held off on an error, and then the state probe read the same
    error as "not loaded" and the save booted the supervisor out anyway.
    """
    from local_operator.wakes import install as mod

    observe_job = mod.launchd.observe_job
    _, store = _stripped_supervisor(tmp_path, monkeypatch, moved=False, started=None, owned=[])
    monkeypatch.setattr(mod.launchd, "observe_job", observe_job)
    monkeypatch.setattr(mod.launchd, "is_own_plist", lambda *_: True)
    fake = _FakeLaunchctl({"print": (code, "")})
    monkeypatch.setattr(mod, "_launchctl", fake)
    reloads: list[Path] = []

    def reload_job(*, label: str, path: Path, runner: object) -> object:
        reloads.append(path)
        return mod.launchd.JobReload(label=label, outcome="reloaded")

    monkeypatch.setattr(mod.launchd, "reload_job", reload_job)
    if not stripped:
        mod.plist_path().write_bytes(plistlib.dumps(render_plist(store)))

    outcome = mod.ensure_supervisor_installed(store)

    assert outcome.installed is reloaded, outcome
    assert reloads == ([mod.plist_path()] if reloaded else [])
    assert {call[0] for call in fake.calls} == {"print"}
    if not reloaded:
        assert "exit 1" in outcome.reason
        assert len(fake.calls) == (2 if stripped else 1)


class _Launchd:
    """``launchctl`` for one label, with a clock that only sleeping moves."""

    def __init__(self, *, loaded: bool, refusals: int = 0, unanswered: int = 0) -> None:
        self.loaded = loaded
        self.unanswered = unanswered
        self.refusals = refusals
        self.now = 0.0
        self.changes: list[str] = []
        self.on_sleep: Callable[[], None] = lambda: None

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        verb = args[0]
        if verb == "print":
            if self.unanswered:
                self.unanswered -= 1
                return subprocess.CompletedProcess(args, 1, "", "")
            code, out = (0, _PRINT_RUNNING) if self.loaded else (113, "")
            return subprocess.CompletedProcess(args, code, out, "")
        self.changes.append(verb)
        if verb == "bootout":
            self.loaded = False
        elif self.refusals:
            self.refusals -= 1
            return subprocess.CompletedProcess(args, 5, "", "Bootstrap failed: 5")
        else:
            self.loaded = True
        return subprocess.CompletedProcess(args, 0, "", "")

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.on_sleep()


@pytest.fixture
def guarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[_Launchd], Path]:
    """Point the installer at one fake launchd; answers with the store."""
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    def use(fake: _Launchd) -> Path:
        store = tmp_path / "config"
        store.mkdir()
        plist = tmp_path / f"{LABEL}.plist"
        plist.write_bytes(b"installed")
        monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
        monkeypatch.setattr(mod, "_launchd_is_addressable", lambda: True)
        monkeypatch.setattr(mod, "_shared_label_refusal", lambda _store: None)
        monkeypatch.setattr(mod, "plist_path", lambda: plist)
        monkeypatch.setattr(mod, "_domain", lambda: "gui/1")
        monkeypatch.setattr(mod, "_launchctl", fake)
        monkeypatch.setattr(mod.time, "sleep", fake.sleep)
        monkeypatch.setattr(mod.time, "monotonic", lambda: fake.now)
        return store

    return use


@pytest.mark.parametrize("refusals", [0, 3])
def test_a_reload_that_left_nothing_loaded_is_finished(
    guarded: Callable[[_Launchd], Path], caplog: pytest.LogCaptureFixture, refusals: int
) -> None:
    from local_operator.wakes import install as mod

    fake = _Launchd(loaded=False, refusals=refusals)
    assert mod.finish_reload(guarded(fake)) == 0

    assert fake.loaded
    assert fake.changes == ["bootstrap"] * (refusals + 1), "it must never boot a job out"
    messages = [record.getMessage() for record in caplog.records]
    assert "left no supervisor loaded" in messages[0]
    assert "loaded again" in messages[-1]


def test_the_guard_waits_out_the_job_the_reload_was_replacing(
    guarded: Callable[[_Launchd], Path],
) -> None:
    """A label still resolving just after ``bootout`` is the OLD job, on its way out."""
    from local_operator.wakes import install as mod

    fake = _Launchd(loaded=True)

    def old_job_ends() -> None:
        fake.loaded, fake.on_sleep = False, lambda: None

    fake.on_sleep = old_job_ends
    assert mod.finish_reload(guarded(fake)) == 0
    assert fake.loaded


def test_the_guard_touches_nothing_after_a_good_reload_or_an_uninstall(
    guarded: Callable[[_Launchd], Path], caplog: pytest.LogCaptureFixture
) -> None:
    from local_operator.wakes import install as mod

    fake = _Launchd(loaded=True)
    store = guarded(fake)
    assert mod.finish_reload(store) == 0

    fake.loaded = False
    mod._uninstalled_marker(store).touch()
    assert mod.finish_reload(store) == 0
    mod._uninstalled_marker(store).unlink()
    mod.plist_path().unlink()
    assert mod.finish_reload(store) == 0

    assert fake.changes == []
    assert caplog.records == []


@pytest.mark.parametrize("loaded", [True, False])
def test_the_guard_asks_again_when_launchd_does_not_answer(
    guarded: Callable[[_Launchd], Path], caplog: pytest.LogCaptureFixture, loaded: bool
) -> None:
    from local_operator.wakes import install as mod

    fake = _Launchd(loaded=loaded, unanswered=2)
    assert mod.finish_reload(guarded(fake)) == 0

    assert fake.loaded
    assert fake.changes == ([] if loaded else ["bootstrap"])
    assert bool(caplog.records) is not loaded, "a healthy supervisor was reported missing"


#: ``launchctl`` as a shell script with no other command in it, because the test
#: below leaves nothing else on ``PATH``. Its state is one file: loaded or not.
_LAUNCHCTL_SCRIPT = """#!/bin/sh
echo "$PPID $*" >> "$FAKE_LAUNCHD/calls"
case "$1" in
print)
    [ -e "$FAKE_LAUNCHD/loaded" ] || exit 113
    echo "state = running"
    echo "pid = 1"
    ;;
bootstrap) : > "$FAKE_LAUNCHD/loaded" ;;
*) exit 64 ;;
esac
"""

#: Runs in the helper before anything else: the installer's guards accept only the
#: passwd home, and the waits are real there.
_HELPER_SITE = """
import os, pwd, time
entry = list(pwd.getpwuid(os.getuid()))
entry[5] = os.environ["HOME"]
pwd.getpwuid = lambda _uid: pwd.struct_passwd(entry)
sleep = time.sleep
time.sleep = lambda seconds: sleep(min(seconds, 0.05))
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
@pytest.mark.parametrize("trouble", ["", "stray module", "no log"])
def test_the_real_guard_process_loads_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trouble: str
) -> None:
    """The one test that starts the process, so its module name and arguments count.

    It must also get there when the store holds a file named like a module it
    imports, and when its log cannot be opened.
    """
    from local_operator.wakes import install as mod

    home = tmp_path.resolve() / "home"
    store = home / ".local-operator"
    log = mod.log_path(store)
    log.parent.mkdir(parents=True)
    plist = home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"installed")
    fake = tmp_path / "launchd"
    fake.mkdir()
    (fake / "launchctl").write_text(_LAUNCHCTL_SCRIPT)
    (fake / "launchctl").chmod(0o755)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_HELPER_SITE)
    if trouble == "stray module":
        (store / "logging.py").write_text("raise RuntimeError('imported from the store')")
    elif trouble == "no log":
        log.mkdir()

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(fake))
    monkeypatch.setenv("FAKE_LAUNCHD", str(fake))
    monkeypatch.setenv("PYTHONPATH", f"{site}{os.pathsep}{Path(mod.__file__).parents[2]}")
    children: list[subprocess.Popen[bytes]] = []
    popen: Any = subprocess.Popen

    def recording(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        children.append(popen(*args, **kwargs))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", recording)

    _START_RELOAD_GUARD(store)

    assert len(children) == 1
    try:
        code = children[0].wait(timeout=60)
    finally:
        children[0].kill()
    calls = [line.split() for line in (fake / "calls").read_text().splitlines()]
    assert {pid for pid, *_ in calls} == {str(children[0].pid)}
    assert [verb for _, verb, *_ in calls] == ["print", "bootstrap", "print"]
    assert calls[1][-1] == str(plist)
    assert code == 0
    if trouble != "no log":
        assert "loaded again" in log.read_text()


def test_a_launchd_that_keeps_refusing_is_given_up_on_out_loud(
    guarded: Callable[[_Launchd], Path], caplog: pytest.LogCaptureFixture
) -> None:
    from local_operator.wakes import install as mod

    fake = _Launchd(loaded=False, refusals=10_000)
    assert mod.finish_reload(guarded(fake)) == 1

    assert fake.now <= mod.RELOAD_SETTLE_S + mod.SELF_HEAL_INTERVAL_S + mod.RELOAD_RETRY_S[1]
    assert "lop wake install" in caplog.records[-1].getMessage()


@pytest.mark.skipif(sys.platform != "darwin", reason="LaunchAgent plist is macOS-only")
def test_the_guard_is_running_before_the_supervisor_is_booted_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started afterwards, it would miss a saver killed in the gap it covers."""
    from local_operator.wakes import install as mod

    persist, store = _stripped_supervisor(
        tmp_path, monkeypatch, moved=False, started=_STRIPPED_AT + 60, owned=[]
    )
    order: list[object] = []
    monkeypatch.setattr(mod, "_start_reload_guard", order.append)

    def reload_job(*, label: str, path: Path, runner: object) -> object:
        order.append("reload")
        return mod.launchd.JobReload(label=label, outcome="reloaded")

    monkeypatch.setattr(mod.launchd, "reload_job", reload_job)

    assert persist()
    assert order == [store, "reload"], "and a save with nothing to reload starts none"


def test_the_plist_carries_the_bounded_self_heal(tmp_path: Path) -> None:
    """``StartInterval`` SOFTENS the self-retirement invariant, deliberately.

    "A machine with no wakes left runs no supervisor at all" is now "runs it
    briefly every 15 minutes, where it reads an empty index and exits again".
    That is bought knowingly: every other repair path needs something to call
    it, and the failure being fixed is exactly the one where nothing is left
    running to make that call.

    Measured on a scratch label (20 s job, 5 s interval): launchd started runs
    at +0/+25/+51 s — it does NOT start a second instance while one runs, and
    it DOES re-run a job that exited 0.
    """
    from local_operator.wakes.install import SELF_HEAL_INTERVAL_S

    plan = render_plist(tmp_path)

    assert plan["StartInterval"] == SELF_HEAL_INTERVAL_S
    # Must stay under the shortest realistic wake cadence, or a resurrected
    # supervisor misses the occurrence it was resurrected for.
    assert SELF_HEAL_INTERVAL_S <= 900
    # The retirement key stays: the self-heal bounds the outage, it does not
    # replace "a finished supervisor stays down".
    assert plan["KeepAlive"] == {"SuccessfulExit": False}


def test_a_store_launchd_cannot_supervise_is_reported_as_unverifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE ISOLATED-RUN LIE, closed at the probe.

    `launchctl` has no sandbox: it answers about the calling user's live
    session whatever store was asked about. During validation an isolated run
    (redirected HOME, config dir in a tmpdir) reported
    `running (pid 47545)` — the operator's REAL LaunchAgent, supervising the
    operator's REAL store. That is the same class of wrong answer this module
    exists to remove, so the probe applies the installer's own two guards and
    reports a distinct third state rather than someone else's process.
    """
    from local_operator.wakes import install as mod

    if _supervisor_kind() != "launchctl":
        pytest.skip("launchd scoping is only meaningful on darwin with launchctl")

    fake = _FakeLaunchctl({"print": (0, _PRINT_RUNNING)})
    monkeypatch.setattr(mod, "_launchctl", fake)

    # A config dir outside the real home: the sandbox shape exactly.
    state = mod.supervisor_state(tmp_path / "sandbox-cfg")

    assert state.verifiable is False
    assert state.running is False, "an isolated store was told about another store's supervisor"
    assert state.pid is None
    assert fake.calls == [], "launchd was addressed on behalf of a store it cannot supervise"


def test_a_repeat_install_in_a_foreign_store_does_not_claim_to_be_installed(
    redirected_home: Path, tmp_path: Path
) -> None:
    """Round 1 (Q1): three surfaces must not disagree about one store.

    Under a redirected home the FIRST `wake create` says "plist written;
    launchd not addressable from here" and `wake status` says "cannot be
    verified for this store" — but the second create said "already installed",
    which reads as "a supervisor is in place" for a store nothing supervises.
    The reason string is the only feedback `wake create` gives, and this PR's
    whole thesis is that "installed" stops meaning "a file exists".
    """
    config = tmp_path / "config"

    first = ensure_supervisor_installed(config)
    second = ensure_supervisor_installed(config)  # same store, plist now matches

    if _supervisor_kind() is None:
        # Neither macOS nor Linux-with-systemctl: the only honest answer left.
        assert second.installed is False
        assert second.reason == UNSUPPORTED_REASON
        return

    # The gate is the supervisor's IDENTITY, not "is it launchctl". Before the
    # Linux arm existed this branch was ``!= "launchctl"`` and asserted the
    # unsupported reason, which was true then because nothing else was ever
    # installed. Now a Linux host with a user manager takes the SAME shape as
    # macOS — a unit is written, the manager refuses to be addressed from a
    # foreign home — so the assertion that matters ("a store nothing supervises
    # must not report as installed, and must say which manager cannot reach
    # it") is asserted for both, instead of one arm asserting nothing.
    assert second.installed is False, "a store the supervisor cannot reach reported as installed"
    # Both calls answer in the same vocabulary, and since 2026-10-08 that is the
    # OWNERSHIP rule rather than the addressability one: a store the shared unit
    # does not own is refused before anything is written, so the first and the
    # second call give the same sentence for the same reason.
    assert "not the default one" in second.reason, second.reason
    assert "not the default one" in first.reason, first.reason


# ---------------------------------------------------------------------------
# The Linux and Windows arms (A9/A1/A8)
#
# The defect these exist for is not a crash but a SILENCE: on Linux and Windows
# `ensure_supervisor_installed` returned
# ``installed=False, "no supervisor installer for this platform"``, the wake
# persisted, and it then fired only when a human next opened that session — the
# exact case `lop wake` exists for. macOS was unaffected, so nothing caught it.
#
# The fakes below stand in for `systemctl --user` and `schtasks`. Whether a REAL
# systemd accepts these units was settled separately, on systemd 255 in an
# Ubuntu 24.04 container: the unit is written, `systemctl --user enable --now`
# starts it, and the timer re-runs it (see the PR's evidence section).
# ---------------------------------------------------------------------------


class _FakeSystemctl:
    """Records every ``systemctl --user`` argv and replays canned results."""

    def __init__(self, results: dict[str, tuple[int, str]] | None = None) -> None:
        self._results = results or {}
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str, **kwargs: object):  # noqa: ANN204
        import subprocess

        self.calls.append(args)
        code, stdout = self._results.get(args[0], (0, ""))
        return subprocess.CompletedProcess(list(args), code, stdout, "")

    @property
    def verbs(self) -> list[str]:
        return [call[0] for call in self.calls]


def _systemd(
    monkeypatch: pytest.MonkeyPatch,
    *,
    unit_addressable: bool = True,
    store_owned: bool = True,
) -> _FakeSystemctl:
    """Point the installer at Linux/systemd with fakes for every process reach.

    ``unit_addressable`` (does a ``systemctl --user`` call here address the REAL
    user manager?) and ``store_owned`` (is this the store the SHARED unit serves
    — the real user's default config root?) are the two INDEPENDENT inputs the
    write guard decides on, and they are separate parameters because the defect
    they guard against lives in the mixed corner: a real HOME with a store that
    the shared unit does not own. This fixture used to set both from ONE
    ``addressable`` argument, so only ``True/True`` and ``False/False`` could be
    expressed and the mixed case — the one that overwrote an operator's live
    systemd unit — was untestable by construction.
    """
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    fake = _FakeSystemctl()
    monkeypatch.setattr(supervisors, "supervisor", lambda: "systemctl")
    monkeypatch.setattr(supervisors, "systemctl_user", fake)
    monkeypatch.setattr(supervisors, "enable_linger", lambda: True)
    monkeypatch.setattr(supervisors, "systemd_unit_is_addressable", lambda _unit: unit_addressable)
    monkeypatch.setattr(
        mod,
        "_shared_label_refusal",
        lambda _config: None if store_owned else "not the store the shared unit serves",
    )
    monkeypatch.setattr(supervisors, "systemd_version", lambda: 255)
    return fake


def test_the_linux_arm_installs_a_unit_a_timer_and_enables_the_timer(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The deliverable: a wake armed on Linux is supervised when no TUI is open."""
    from local_operator.wakes import install as mod

    fake = _systemd(monkeypatch)
    store = tmp_path / "config"

    outcome = mod.ensure_supervisor_installed(store)

    assert outcome.installed is True, outcome.reason
    unit = mod.plist_path()
    assert unit.name == mod.SYSTEMD_UNIT
    text = unit.read_text(encoding="utf-8")
    assert "ExecStart=" in text and "local_operator.wakes.supervisor" in text
    assert f"LOCAL_OPERATOR_CONFIG_DIR={store}" in text
    assert "Restart=on-failure" in text
    # The log the other two platforms' supervisors create, which systemd only
    # creates when it is new enough to understand `append:`.
    assert "StandardOutput=append:" in text
    timer = unit.with_name(mod.SYSTEMD_TIMER)
    assert timer.exists()
    assert f"OnUnitInactiveSec={mod.SELF_HEAL_INTERVAL_S}s" in timer.read_text(encoding="utf-8")
    # The TIMER is enabled so the supervisor re-runs itself, and the SERVICE is
    # enabled for start-at-login — enabling a timer does not enable the unit it
    # activates, so both are needed for the launchd pair being reproduced
    # (`RunAtLoad` + `StartInterval`).
    assert ("enable", "--now", mod.SYSTEMD_TIMER) in fake.calls
    assert ("enable", mod.SYSTEMD_UNIT) in fake.calls
    # And started NOW: the wake that triggered this install is already due.
    assert ("start", mod.SYSTEMD_UNIT) in fake.calls
    assert ("daemon-reload",) in fake.calls


def test_the_linux_arm_refuses_to_load_a_unit_from_a_redirected_home(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A redirected home writes nothing at all, and never reaches the manager.

    ``systemctl --user`` addresses the calling user's instance whatever ``$HOME``
    says, so an isolated run must not enable a unit. Since 2026-10-08 the guard
    is upstream of the WRITE as well (a store the shared unit does not own gets
    no unit file either), so there is nothing on disk to load in the first
    place — asserted here rather than assumed, because "the file half still ran"
    was the old contract and it is exactly what let a sandbox store into the
    operator's live manager.
    """
    from local_operator.wakes import install as mod

    fake = _systemd(monkeypatch, unit_addressable=False, store_owned=False)

    outcome = mod.ensure_supervisor_installed(tmp_path / "config")

    assert outcome.installed is False
    assert "not the store the shared unit serves" in outcome.reason
    assert not mod.plist_path().exists(), "a store the shared unit does not own got a unit file"
    assert fake.calls == [], "the user manager was addressed from a redirected home"


def test_the_linux_arm_refuses_a_real_unit_path_with_a_store_outside_the_home(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The mix the old fixture could not express: real manager, sandbox store.

    ``_systemd``'s two flags are independent on purpose, and this is the corner
    they were collapsed over: ``unit_addressable`` True (the unit path is the
    real ``~/.config/systemd/user``) with ``store_owned`` False. The write guard
    used to fold the store test into ``addressable``, which made its own refusal
    unsatisfiable, so this exact input overwrote an operator's live unit with
    one pointed at a store that dies with the sandbox (reviewer A A1); the
    ownership rule now refuses it before anything is written.

    Asserted on the outcome and on the file NOT being written, which is the
    damage; the predicate alone would pass either way.
    """
    from local_operator.wakes import install as mod

    fake = _systemd(monkeypatch, unit_addressable=True, store_owned=False)

    outcome = mod.ensure_supervisor_installed(tmp_path / "sandbox-store")

    assert outcome.installed is False
    assert "not the store the shared unit serves" in outcome.reason
    unit = mod.plist_path()
    assert not unit.exists(), "a sandbox store was written into the real systemd user dir"
    assert not unit.with_name(mod.SYSTEMD_TIMER).exists()
    assert fake.calls == [], "the real user manager was addressed for a sandbox store"


def test_a_repeat_install_is_idempotent_by_content(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A second write of the same unit must not bounce a healthy supervisor."""
    from local_operator.wakes import install as mod

    store = tmp_path / "config"
    fake = _systemd(monkeypatch)
    monkeypatch.setattr(
        mod,
        "_systemd_supervisor_state",
        lambda _config: mod.SupervisorState(loaded=True, running=True, pid=4321, detail="active"),
    )

    mod.ensure_supervisor_installed(store)
    fake.calls.clear()
    second = mod.ensure_supervisor_installed(store)

    assert second.installed is True
    assert second.reason == "already installed"
    assert fake.calls == [], "an unchanged, running unit was restarted"


def test_arms_from_sessions_with_different_paths_never_rewrite_the_unit(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The unit PATH must not depend on which session's arm rendered it.

    Review/QA round 1 (M1/Q1): a render that copied the caller's PATH made two
    sessions with different PATHs trade the unit back and forth — a rewrite plus
    ``daemon-reload``/``enable``/``start`` on every alternation, the restart loop
    ``wakes/supervisor.py`` names for the LaunchAgent. Alternating a sparse
    manager PATH with a venv-and-scratchpad PATH must now be content-idempotent.
    """
    from local_operator.wakes import install as mod

    store = tmp_path / "config"
    fake = _systemd(monkeypatch)
    monkeypatch.setattr(
        mod,
        "_systemd_supervisor_state",
        lambda _config: mod.SupervisorState(loaded=True, running=True, pid=4321, detail="active"),
    )
    sparse = "/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin"
    shim = tmp_path / "scratchpad" / ".lop-shim"
    session = f"{shim}:{tmp_path / 'proj' / '.venv' / 'bin'}:.:/usr/bin"

    monkeypatch.setenv("PATH", sparse)
    mod.ensure_supervisor_installed(store)
    installed = mod.plist_path().read_text(encoding="utf-8")
    fake.calls.clear()

    outcomes = []
    for caller_path in (session, sparse, session):
        monkeypatch.setenv("PATH", caller_path)
        outcomes.append(mod.ensure_supervisor_installed(store).reason)

    assert outcomes == ["already installed"] * 3
    assert fake.calls == [], "a caller's PATH change rewrote and reloaded the unit"
    assert mod.plist_path().read_text(encoding="utf-8") == installed


def test_a_loaded_but_dead_supervisor_is_started_again(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The self-retirement shape: unit correct, systemd knows it, nothing runs.

    This is the Linux half of the permanent-miss bug — the supervisor exits 0 on
    an empty index, so "already installed" on a dead unit is exactly the state
    that let armed wakes sit unfired.
    """
    from local_operator.wakes import install as mod

    store = tmp_path / "config"
    fake = _systemd(monkeypatch)
    monkeypatch.setattr(
        mod,
        "_systemd_supervisor_state",
        lambda _config: mod.SupervisorState(loaded=True, running=False, detail="inactive/dead"),
    )

    mod.ensure_supervisor_installed(store)
    fake.calls.clear()
    outcome = mod.ensure_supervisor_installed(store)

    assert outcome.installed is True
    assert outcome.reason == "restarted a stopped supervisor"
    assert ("start", mod.SYSTEMD_UNIT) in fake.calls


def test_systemctl_refusing_to_enable_is_reported_with_its_own_words(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Not a traceback, and not a claimed success either."""
    from local_operator.wakes import install as mod

    fake = _systemd(monkeypatch)

    def failing(*args: str, **kwargs: object):  # noqa: ANN202
        if args[0] == "enable":
            import subprocess

            return subprocess.CompletedProcess(
                list(args), 1, "", "Failed to connect to bus: No medium found"
            )
        return fake(*args, **kwargs)  # type: ignore[arg-type]

    from local_operator import supervisors

    monkeypatch.setattr(supervisors, "systemctl_user", failing)

    outcome = mod.ensure_supervisor_installed(tmp_path / "config")

    assert outcome.installed is False
    assert "loginctl enable-linger" in outcome.reason, "the remedy must be named"


def test_uninstall_disables_the_timer_before_the_service(
    redirected_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabling the service alone leaves a timer that starts it again."""
    from local_operator.wakes import install as mod

    fake = _systemd(monkeypatch)

    mod.uninstall()

    assert fake.calls.index(("disable", "--now", mod.SYSTEMD_TIMER)) < fake.calls.index(
        ("disable", "--now", mod.SYSTEMD_UNIT)
    )


def test_the_windows_uninstall_ends_the_task_before_deleting_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shared_label_allowed: None
) -> None:
    """A2: the delete deregisters without stopping the supervisor.

    ``lop wake uninstall`` on Windows used to leave a supervisor still firing
    wakes from a store the caller believed it had removed — the other two
    platforms stop the job as part of the uninstall (``bootout``,
    ``disable --now``) and Windows needs its own ``/End``.
    """
    import subprocess

    from local_operator import supervisors
    from local_operator.wakes import install as mod

    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(mod, "ambient_config_dir", lambda: tmp_path)
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kw: calls.append(args)
        or subprocess.CompletedProcess(list(args), 0, "", ""),
    )
    monkeypatch.setattr(
        supervisors,
        "delete_task",
        lambda name: calls.append(("/Delete", "/TN", name)) or (True, "deleted"),
    )
    record = mod.task_record_path(tmp_path)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("<Task/>", encoding="utf-8")

    outcome = mod.uninstall()

    assert outcome.installed is False and outcome.reason == "uninstalled", outcome
    assert [call[0] for call in calls] == ["/End", "/Delete"], calls
    assert calls[0] == tuple(supervisors.task_end_args(mod.TASK_NAME))
    assert not record.exists()


def test_a_refused_windows_uninstall_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shared_label_allowed: None
) -> None:
    """A refusal must not read as removed: the supervisor is still registered."""
    import subprocess

    from local_operator import supervisors
    from local_operator.wakes import install as mod

    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(mod, "ambient_config_dir", lambda: tmp_path)
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kw: subprocess.CompletedProcess(list(args), 0, "", ""),
    )
    monkeypatch.setattr(
        supervisors, "delete_task", lambda _name: (False, "ERROR: Access is denied.")
    )

    outcome = mod.uninstall()

    assert outcome.installed is False
    assert "Access is denied." in outcome.reason


def test_the_linux_unit_quotes_paths_systemd_would_otherwise_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A5, measured on systemd 255: unquoted values are silently truncated.

    ``Environment=LOCAL_OPERATOR_CONFIG_DIR=/home/a b/store`` made systemd log
    ``Invalid environment assignment, ignoring: b/store`` and keep the variable
    at its first word — so the supervisor supervised a DIFFERENT store than the
    one the wake was armed in, with nothing on screen saying so. A space in the
    interpreter path was worse: ``Command /home/a is not executable``, a unit
    that can never start.
    """
    from local_operator.wakes import install as mod

    monkeypatch.setattr(mod.sys, "executable", "/home/a b/python3")
    monkeypatch.setattr(mod.procname, "supervised_image", lambda: None)
    store = tmp_path / "a b" / "100%" / "store"

    text = mod.render_systemd(store)

    # ``%`` is doubled because systemd expands unit specifiers even inside a
    # quoted string; ``%%`` is the escape, and a single ``%`` here would be the
    # silent-mangling half of the same defect.
    assert f'Environment="LOCAL_OPERATOR_CONFIG_DIR={store}"'.replace("100%", "100%%") in text
    assert 'ExecStart="/home/a b/python3" -m local_operator.wakes.supervisor' in text


def test_the_wakes_unit_stops_only_the_supervisor_never_its_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``KillMode=process`` (M2 on #3028): a unit stop must not take wake-spawned runtimes.

    Under systemd's default ``control-group`` every detached runtime left in the
    unit's cgroup was SIGTERMed on stop/restart and SIGKILLed at 90 s. The
    relay's unit carries the same line for the same reason.
    """
    from local_operator.wakes import install as mod

    monkeypatch.setattr(mod.procname, "supervised_image", lambda: None)
    text = mod.render_systemd(tmp_path / "store")
    service = text.split("[Service]", 1)[1]
    assert "KillMode=process" in service.splitlines(), text


def test_the_systemd_probe_reads_state_rather_than_an_exit_code() -> None:
    """Pure parse, against recorded ``systemctl show`` output."""
    from local_operator.wakes.install import _parse_systemd_state

    exited = _parse_systemd_state(
        "LoadState=loaded\nActiveState=inactive\nSubState=dead\nMainPID=0"
    )
    assert exited.loaded is True and exited.running is False and exited.pid is None

    live = _parse_systemd_state(
        "LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=8123"
    )
    assert live.running is True and live.pid == 8123

    absent = _parse_systemd_state(
        "LoadState=not-found\nActiveState=inactive\nSubState=dead\nMainPID=0"
    )
    assert absent.loaded is False and absent.running is False
    assert "not loaded" in absent.detail


def test_an_auto_restarting_unit_is_not_a_running_supervisor() -> None:
    """A crash loop must not read as "running" on the status surface.

    MEASURED on real systemd 255 (Ubuntu 24.04 container): a unit whose process
    keeps exiting reports ``activating/auto-restart``. systemd is retrying, so
    nothing is serving the wakes — and a `start` on it is a no-op, which is why
    classifying it as stopped is safe as well as honest.
    """
    from local_operator.wakes.install import _parse_systemd_state

    crashing = _parse_systemd_state(
        "LoadState=loaded\nActiveState=activating\nSubState=auto-restart\nMainPID=162"
    )

    assert crashing.loaded is True
    assert crashing.running is False
    assert "auto-restart" in crashing.detail


def test_the_systemd_probe_fails_safe_on_vocabulary_it_does_not_know() -> None:
    """Unknown vocabulary is NOT read as stopped.

    Reading an unknown word as stopped would restart a healthy supervisor on
    every wake write; reading it as running only skips a repair the timer would
    have made anyway, so the asymmetry is deliberate.
    """
    from local_operator.wakes.install import _parse_systemd_state

    unknown = _parse_systemd_state(
        "LoadState=loaded\nActiveState=reloading\nSubState=reload\nMainPID=9"
    )
    assert unknown.running is True


def test_an_unreachable_user_manager_is_not_verifiable_rather_than_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ "Cannot ask" and "nothing installed" are different answers to the user."""
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    monkeypatch.setattr(supervisors, "systemd_unit_is_addressable", lambda _unit: True)
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _config: None)

    def no_bus(*args: str, **kwargs: object):  # noqa: ANN202
        import subprocess

        return subprocess.CompletedProcess(
            list(args), 1, "", "Failed to connect to bus: No medium found"
        )

    monkeypatch.setattr(supervisors, "systemctl_user", no_bus)
    monkeypatch.setattr(supervisors, "supervisor", lambda: "systemctl")

    state = mod.supervisor_state(tmp_path / "config")

    assert state.verifiable is False
    assert "loginctl enable-linger" in state.detail
    # And the isolated-store answer is unchanged: not verifiable, no pid.
    monkeypatch.setattr(supervisors, "systemd_unit_is_addressable", lambda _unit: False)
    assert mod.supervisor_state(tmp_path / "config").verifiable is False


def test_the_windows_arm_registers_and_starts_a_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A8: nothing in this repo attempted Windows task scheduling before this."""
    import subprocess

    from local_operator import supervisors
    from local_operator.wakes import install as mod

    created: list[tuple[str, str]] = []
    runs: list[tuple[str, ...]] = []

    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(supervisors, "task_scheduler_is_addressable", lambda _c: True)
    monkeypatch.setattr(supervisors, "task_state", lambda _name: (False, False, "not registered"))
    monkeypatch.setattr(mod, "_shared_label_refusal", lambda _c: None)

    def fake_create(name: str, xml: str) -> tuple[bool, str]:
        created.append((name, xml))
        return True, "registered"

    monkeypatch.setattr(supervisors, "create_task", fake_create)
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kwargs: runs.append(args)
        or subprocess.CompletedProcess(list(args), 0, "", ""),
    )

    store = tmp_path / "config"
    outcome = mod.ensure_supervisor_installed(store)

    assert outcome.installed is True, outcome.reason
    name, xml = created[0]
    assert name == mod.TASK_NAME
    assert "local_operator.wakes.supervisor" in xml
    assert "PT15M" in xml, "the self-heal interval is what makes an unattended wake fire"
    assert str(store) in xml, "the supervised store is part of the contract"
    assert ("/Run", "/TN", mod.TASK_NAME) in runs
    assert mod.task_record_path(store).exists()


def test_the_windows_arm_reports_schtasks_refusal_verbatim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shared_label_allowed: None
) -> None:
    """No Windows host here, so a wrong guess must fail LOUDLY with its own words."""
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(supervisors, "task_scheduler_is_addressable", lambda _c: True)
    monkeypatch.setattr(
        supervisors, "create_task", lambda _n, _x: (False, "ERROR: Access is denied.")
    )

    outcome = mod.ensure_supervisor_installed(tmp_path / "config")

    assert outcome.installed is False
    assert "Access is denied." in outcome.reason


def test_the_windows_arm_refuses_a_store_outside_the_real_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(supervisors, "task_scheduler_is_addressable", lambda _c: False)
    called: list[str] = []
    monkeypatch.setattr(supervisors, "create_task", lambda n, x: called.append(n) or (True, ""))

    outcome = mod.ensure_supervisor_installed(tmp_path / "config")

    assert outcome.installed is False
    assert "outside the real profile" in outcome.reason
    assert called == [], "a task was registered for a sandbox store"


def test_a_server_spool_write_never_reaches_the_shared_unit_for_a_scratch_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ENTRY POINT the incident came through, driven end to end.

    `spooled.note_spooled_turn` is what a server-run session calls when it spools
    an obligation for a successor, and it raises the supervisor on that path —
    which is how a desktop-managed backend with a scratch store rewrote the
    operator's own plist (QA round 2). The guard is what has to refuse, so the
    test drives the real call with an isolated HOME and a scratch store INSIDE
    that home, and asserts two things: the operator's real plist is untouched
    (compared by stat, never read), and no unit file appears for the scratch
    store either — refusal means no write at all, not a write nobody loads.
    """
    from local_operator import launchd
    from local_operator.wakes import spooled

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    store = home / "worktrees" / "qa-x" / "config"
    store.mkdir(parents=True)

    passwd_home = launchd.real_home()
    assert passwd_home is not None
    real_plist = passwd_home / "Library" / "LaunchAgents" / f"{LABEL}.plist"

    def _stat_key(path: Path) -> tuple[int, int] | None:
        try:
            info = path.stat()
        except OSError:
            return None
        return (info.st_size, info.st_mtime_ns)

    before = _stat_key(real_plist)

    assert spooled.note_spooled_turn(store, "abcdef123456") is True

    assert _stat_key(real_plist) == before, "the operator's real plist was touched"
    sandbox_plist = home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    assert not sandbox_plist.exists(), "a store the shared unit does not own got a unit file"


def test_the_windows_arm_obeys_the_one_task_per_user_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A store INSIDE the real profile must not take the operator's own task.

    Review round 2, M1. ``task_scheduler_is_addressable`` is a CONTAINMENT test
    — "is this store under the real profile" — which is exactly the predicate
    the launchd incident ran through: the QA store was inside the home, so
    containment passed and the operator's own unit was repointed at it. The
    Windows task name is shared the same way, so the ownership rule has to
    reach this arm too, on both the install path and the status read.

    Nothing here calls ``schtasks``: the refusal fires before any of it, and a
    test that let the arm through would be registering a real task name.
    """
    import subprocess

    from local_operator import supervisors
    from local_operator.wakes import install as mod

    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(supervisors, "supervisor", lambda: "schtasks")
    monkeypatch.setattr(supervisors, "task_scheduler_is_addressable", lambda _c: True)
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kw: calls.append(args)
        or subprocess.CompletedProcess(list(args), 0, "", ""),
    )
    # ``tmp_path`` is not the default config root, which is what the rule asks
    # about; the home half is irrelevant to the refusal's REASON here, and the
    # sentence is the module wrapper's own.
    store = tmp_path / "config"

    state = mod._task_supervisor_state(store)
    assert state.verifiable is False and state.loaded is False, state
    assert "not the one the shared task serves" in state.detail, state.detail

    outcome = mod.ensure_supervisor_installed(store)
    assert outcome.installed is False, outcome
    assert "not the default one the shared unit serves" in outcome.reason, outcome.reason
    assert calls == [], f"a refused arm must not reach schtasks: {calls}"


def test_the_uninstall_refuses_a_store_the_shared_unit_does_not_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The removal path is gated by the same rule as the install path (M4).

    A non-default store could still ``bootout`` the operator's REAL
    ``gui/<uid>`` job and unlink the plist her own store installed — the same
    one-label blast radius the install half was fixed for, on the verb that
    takes the supervisor away rather than puts it there. Asserted on the
    DECISION (no ``launchctl``, no unlink) so a regression cannot delete the
    operator's live plist while proving itself.
    """
    from local_operator import supervisors
    from local_operator.wakes import install as mod

    monkeypatch.setattr(supervisors, "supervisor", lambda: "launchd")
    monkeypatch.setattr(mod, "ambient_config_dir", lambda: tmp_path / "config")
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(mod, "_launchctl", lambda *args: calls.append(args))

    outcome = mod.uninstall()

    assert outcome.installed is False, outcome
    assert "not the default one the shared unit serves" in outcome.reason, outcome.reason
    assert calls == [], f"a refused uninstall must not reach launchctl: {calls}"


@pytest.mark.parametrize("entrypoint", ["startup", "refresh", "outer"])
@pytest.mark.parametrize("unit", ["absent", "retired", "uninstalled", "uninstalled-after-startup"])
@pytest.mark.parametrize("goal", ["eligible", "held", "cleared", "absent"])
def test_goal_recovery_bootstraps_a_missing_or_retired_supervisor(
    redirected_home: Path,
    tmp_path: Path,
    shared_label_allowed: None,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    unit: str,
    goal: str,
) -> None:
    import subprocess
    from subprocess import CompletedProcess

    from local_operator import launchd, supervisors, update
    from local_operator.config_migrations import run_startup_migrations
    from local_operator.resume import (
        GOAL_SIDECAR_NAME,
        TRANSCRIPT_NAME,
        write_goal_record,
    )
    from local_operator.wakes import install
    from local_operator.wakes.store import write_entry

    root = tmp_path / "config"
    directory = root / "sessions" / "syntheticgoal"
    directory.mkdir(parents=True)
    (directory / TRANSCRIPT_NAME).touch()
    if goal != "absent":
        write_goal_record(
            directory,
            {
                "status": "active",
                "goal": "Finish fixture",
                "token": "goal-1",
                "judge": {"state": "waiting"},
            },
        )
    if goal == "cleared":
        (directory / GOAL_SIDECAR_NAME).unlink()
    if goal == "held":
        write_entry(
            root,
            directory.name,
            cwd="",
            schedules=[],
            preserve={"goal_only": True, "stopped_at": 1},
        )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    # Resolve the registration under the same backend the recovery calls use.
    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    path = plist_path()
    if unit != "absent":
        path.parent.mkdir(parents=True)
        path.write_bytes(plistlib.dumps(render_plist(root)))
    monkeypatch.setattr(install, "_launchd_is_addressable", lambda: True)
    monkeypatch.setattr(
        launchd, "is_own_plist", lambda candidate, label: candidate == path and label == LABEL
    )
    calls: list[str] = []

    def launchctl(*args: str) -> CompletedProcess[str]:
        calls.append(args[0])
        if args[0] == "print":
            loaded = path.exists() and (
                (unit != "absent" and "bootout" not in calls) or "bootstrap" in calls
            )
            return CompletedProcess(args, 0 if loaded else 1, "state = not running", "")
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install, "_launchctl", launchctl)
    uninstalled = unit.startswith("uninstalled")
    if uninstalled:
        if unit == "uninstalled-after-startup":
            run_startup_migrations(root)
        assert install.uninstall().reason == "uninstalled"
        assert not path.exists()
        calls.clear()
    retired = unit == "retired"
    should_arm = goal == "eligible" and not uninstalled
    expected = "revived" if should_arm else "current" if retired else "not-installed"
    if entrypoint == "refresh":
        assert install.refresh_plist_if_stale().kind == expected
    elif entrypoint == "outer":
        # Use the real discovery/dispatch decision and child's wake repair,
        # intercepting the process boundary before any live daemon is reached.
        dispatches: list[list[str]] = []
        monkeypatch.setattr(update, "_DAEMONS_ARE_LAUNCHD_AGENTS", True)
        monkeypatch.setattr(update, "_secret_broker_socket_present", lambda: False)
        argv = [
            sys.executable,
            "-m",
            "local_operator",
            "update",
            "--refresh-daemons",
            "--services-only",
        ]
        monkeypatch.setattr(update, "_daemon_refresh_invocation", lambda: (argv, sys.executable))

        def run(child_argv: list[str], **kwargs: object) -> CompletedProcess[str]:
            dispatches.append(child_argv)
            assert install.refresh_plist_if_stale().kind == expected
            return CompletedProcess(child_argv, 0, "", "")

        monkeypatch.setattr(subprocess, "run", run)
        outcome = update.refresh_service_daemons_after_upgrade()
        assert not outcome.warnings
        assert dispatches == ([argv] if retired or should_arm else [])
    else:
        run_startup_migrations(root)
        first = calls.copy()
        run_startup_migrations(root)
        assert calls == first
    assert ("kickstart" in calls) == (retired and should_arm)
    assert ("bootstrap" in calls) == (not retired and should_arm)
    assert path.exists() == (retired or should_arm)
    if uninstalled:
        assert calls == []
        assert install.ensure_supervisor_installed(root).installed
        assert not install._uninstalled_marker(root).exists()
        assert path.exists()


@pytest.mark.parametrize("entrypoint", ["startup", "refresh"])
def test_uninstall_cannot_pass_inflight_automatic_supervisor_mutation(
    redirected_home: Path,
    tmp_path: Path,
    shared_label_allowed: None,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from subprocess import CompletedProcess
    from threading import Event

    from local_operator import launchd, supervisors
    from local_operator.config_migrations import run_startup_migrations
    from local_operator.resume import TRANSCRIPT_NAME, write_goal_record
    from local_operator.wakes import install
    from local_operator.wakes.lock import WakeWriteLock

    root = tmp_path / "config"
    directory = root / "sessions" / "syntheticoverlap"
    directory.mkdir(parents=True)
    (directory / TRANSCRIPT_NAME).touch()
    write_goal_record(
        directory,
        {
            "status": "active",
            "goal": "Finish overlap fixture",
            "token": "goal-overlap",
            "judge": {"state": "waiting"},
        },
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    monkeypatch.setattr(install, "_launchd_is_addressable", lambda: True)
    path = plist_path()
    monkeypatch.setattr(
        launchd, "is_own_plist", lambda candidate, label: candidate == path and label == LABEL
    )

    at_install, resume_install = Event(), Event()
    original_install = install._ensure_supervisor_installed
    calls: list[str] = []

    def pause_install(store: Path) -> install.InstallOutcome:
        at_install.set()
        assert resume_install.wait(15), "fixture stranded automatic install"
        return original_install(store)

    loaded = False

    def launchctl(*args: str) -> CompletedProcess[str]:
        nonlocal loaded
        calls.append(args[0])
        if args[0] == "print":
            return CompletedProcess(args, 0 if loaded else 1, "state = running", "")
        if args[0] in {"bootstrap", "bootout"}:
            loaded = args[0] == "bootstrap"
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(install, "_ensure_supervisor_installed", pause_install)
    monkeypatch.setattr(install, "_launchctl", launchctl)
    acquire = WakeWriteLock.acquire

    def try_lock(lock: WakeWriteLock) -> None:
        # One real kernel attempt distinguishes contention from no shared
        # lock; waiting out the production deadline would prove nothing more.
        if at_install.is_set():
            lock.timeout_s = 0
        acquire(lock)

    monkeypatch.setattr(WakeWriteLock, "acquire", try_lock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if entrypoint == "startup":
            recovery = pool.submit(run_startup_migrations, root)
        else:
            recovery = pool.submit(install.refresh_plist_if_stale)
        try:
            assert at_install.wait(15), "automatic recovery did not reach the mutation boundary"
            overlapping = install.uninstall()
        finally:
            resume_install.set()
        recovery.result(timeout=15)
    assert overlapping.reason != "uninstalled", "uninstall returned before automatic mutation"
    assert "bootstrap" in calls and path.is_file()
    assert install.uninstall().reason == "uninstalled"
    assert install._uninstalled_marker(root).is_file()
    calls.clear()
    run_startup_migrations(root)
    assert install.refresh_plist_if_stale().kind == "not-installed"
    assert not path.exists() and not loaded and not calls


# ---------------------------------------------------------------------------
# Windows Task Scheduler verified stop on uninstall / start (#6084 sibling audit)
# ---------------------------------------------------------------------------


def _win_wakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeWindowsHost:
    from local_operator import supervisors

    root = tmp_path / "store"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.SCHTASKS)
    host = FakeWindowsHost(
        module="local_operator.wakes.supervisor",
        task_name=install.TASK_NAME,
        port=None,
        log_path=str(tmp_path / "wakes.log"),
    )
    host.install(monkeypatch)
    return host


def test_wakes_windows_uninstall_kills_supervisor_child_without_tree_kill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shared_label_allowed: None,
) -> None:
    host = _win_wakes(monkeypatch, tmp_path)
    host.add_running_daemon(pid=500, cmd_pid=490, session_child=600)

    outcome = install.uninstall()

    assert outcome.reason == "uninstalled", outcome.reason
    assert 500 not in host.processes, "wake supervisor child survived uninstall"
    assert 600 in host.processes, "KillMode=process parity: runtime children not tree-killed"
    assert host.task_registered is False
    assert host.old_alive_at_delete == [False]


def test_wakes_windows_ensure_supervisor_start_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shared_label_allowed: None,
) -> None:
    from local_operator import supervisors

    host = _win_wakes(monkeypatch, tmp_path)
    monkeypatch.setattr(supervisors, "task_scheduler_is_addressable", lambda _c: True)
    monkeypatch.setattr(supervisors, "task_state", lambda _n: (True, False, "Ready"))
    monkeypatch.setattr(supervisors, "create_task", lambda _n, _x: (True, "registered"))
    host.run_mode = "exit_one"

    outcome = install.ensure_supervisor_installed(tmp_path / "store")

    assert outcome.installed is False
    assert "LastTaskResult" in outcome.reason
