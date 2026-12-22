"""The stale-LaunchAgent repair: the supervised daemons ``lop-update`` never touched.

WHY THIS EXISTS. Three of the four installers wrote their plist at install time
and never read it again, and ``lop-update`` bounced only the mobile daemon — so a
daemon installed by a build that predates branding kept running ``python3.x``
forever. The measured instance is the reported symptom: a
``com.local-operator.mobile.plist`` (mtime Sep 5) running
``python3.14 -m local_operator.mobile.service --port 4098``, on a machine whose
*current* installer renders a branded link.

WHAT IS PINNED, per daemon:

- **stale -> rewritten AND restarted.** Restarted by ``bootout`` + ``bootstrap``,
  never ``kickstart -k``: measured on macOS, a kickstart after a rewrite restarts
  the job from launchd's in-memory definition and keeps running the OLD argv, so
  a kickstart-only repair silently repairs nothing.
- **current -> untouched**, with no ``launchctl`` call at all. A repair that
  bounces a healthy daemon on every upgrade is a different (and unpriced) change.
- **a current plist is not a current BUILD.** Under the generation layout the
  rendered plist is byte-identical across builds (``Program`` is the stable shim),
  so a daemon that is still serving a generation the pointer has left is only
  visible in its OWN argv — and the repair for it is a ``kickstart``, not a
  rewrite. The last section of this file pins that, including the unreadable-probe
  answers that must mean "no reload".
- **not installed -> untouched.** Nothing to repair is not a failure.
- **not addressable -> untouched.** ``launchctl`` always addresses the REAL
  user's session, whatever ``HOME`` says, so a sandboxed run must decline before
  it reaches launchd.
- **bootstrap failure -> reported, never raised.** The upgrade already succeeded.

The real end-to-end behaviour is on the PR as live ``ps``/``plutil`` captures.
"""

from __future__ import annotations

import os
import plistlib
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from local_operator import launchd, procname, supervisors
from local_operator import update as update_mod
from local_operator.browser_bridge import install as browser_install
from local_operator.mobile import install as mobile_install
from local_operator.network import relay as relay_install
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.team_bridge.connector import install as connector_install
from local_operator.tunnels import config as tunnel_config
from local_operator.tunnels import install as tunnel_install
from local_operator.tunnels import state as tunnel_state
from local_operator.update import InstallKind
from local_operator.vpn import install as vpn_install
from local_operator.wakes import install as wakes_install

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="LaunchAgents are macOS-only; Linux units are re-read on every start",
)

#: ``(module, plist path, renderer, launchd label)`` for one daemon. Named
#: because the tuple is heterogeneous and would otherwise be spelled out in
#: every test signature.
Target = tuple[ModuleType, Path, Callable[[], dict[str, object]], str]

#: The pre-branding plist shape, byte-for-byte what an older build wrote: a bare
#: interpreter as element 0 and no ``Program`` key at all.
LEGACY_ARGV = ["-m"]


def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace ``launchd``'s clock, so a bounded wait becomes an assertion.

    ``reload_job`` waits for launchd to release a label and retries the
    bootstrap until a real deadline. Against a stubbed launchctl that never
    releases the label, the honest implementation spends that deadline in wall
    clock — seconds per test — so the tests advance it instead. Returned so a
    test can assert the retries were spaced rather than spun.
    """
    sleeps: list[float] = []
    now = [0.0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(launchd, "_monotonic", lambda: now[0])
    monkeypatch.setattr(launchd, "_sleep", sleep)
    return sleeps


def _patch_launcher(
    monkeypatch: pytest.MonkeyPatch,
    module,
    calls: list[tuple[str, ...]],
    *,
    fail: bool = False,
    pid: int | None = None,
    stopped_pid: int | None = None,
    kickstart_fails: bool = False,
    kickstart_comes_back: bool = True,
) -> None:
    """Install a launchd-shaped stand-in for one module's ``launchctl`` call.

    Three modules have a ``_launchctl(*args)`` helper and the tunnel has its
    own copy of one; the stand-in covers all four the same way.

    It answers like launchd rather than like a stub where every call succeeds,
    because that is the whole difference this change is about: ``print``
    resolves only while the label is loaded, ``bootout`` unloads it, and
    ``bootstrap`` loads it back unless the test is asking for the failure. The
    old "everything returns 0" fake is what let an un-sequenced pair look
    correct — and it would make the release wait look like a permanent stall.

    ``pid`` adds the other half of what ``print`` really answers: a RUNNING job
    prints a ``pid = <n>`` line (:func:`local_operator.launchd.job_pid`), which is
    the only handle the build probe has on the process. ``stopped_pid`` is the
    THIRD answer — the label is registered and NOT running (exit 0, no ``pid =``
    line, the shape the 2026-09-27 incident was found in), and it is also the pid
    a successful ``kickstart`` brings up for that job. With neither, ``print``
    answers NOT REGISTERED (exit non-zero), which is a third decline on purpose:
    the stopped arm owns only a job launchd still HAS.

    TWO KICKSTART ANSWERS, because launchd has two: ``kickstart_fails`` is launchctl
    REFUSING the request (non-zero, nothing asked to happen), and
    ``kickstart_comes_back=False`` is the request ACCEPTED — exit 0 — with no new
    process behind the label afterwards, which is a daemon that died on start. The
    accepted case gives the job a NEW pid, as ``kickstart -k`` really does; a
    stand-in that kept the old pid would make
    :func:`local_operator.launchd._await_new_pid` reject every successful restart.
    """
    _freeze_clock(monkeypatch)

    class _Completed:
        def __init__(self, args: list[str], returncode: int) -> None:
            self.args = args
            self.returncode = returncode
            self.stdout = ""
            self.stderr = "" if returncode == 0 else "Bootstrap failed: 5: Input/output error"

    # TWO AXES, because launchd has two: `loaded` is whether the label is registered
    # at all, and `live` is the pid behind it (None for a registered-but-stopped job).
    # Collapsing them makes the bootstrap's own verification read as a failure.
    loaded = [pid is not None or stopped_pid is not None]
    live = [pid]

    def fake(*args: str):
        calls.append(args)
        verb = args[0]
        if verb == "print":
            if not loaded[0]:
                return _Completed(list(args), 1)
            completed = _Completed(list(args), 0)
            if live[0] is not None:
                completed.stdout = f"\tpid = {live[0]}\n"
            return completed
        if verb == "bootout":
            loaded[0] = False
            live[0] = None
            return _Completed(list(args), 0)
        if verb == "kickstart":
            if kickstart_fails:
                return _Completed(list(args), 1)
            # Accepted: launchd kills the process and starts another one — a pid that
            # differs from the one the repair recorded, or the FIRST pid when there
            # was none (``stopped_pid``). ``kickstart_comes_back=False`` models the
            # daemon that exits immediately: the kick succeeded and the label keeps
            # no process.
            if not kickstart_comes_back:
                live[0] = None
            elif live[0] is None:
                live[0] = stopped_pid
            else:
                live[0] = live[0] + 1
            return _Completed(list(args), 0)
        if verb == "bootstrap" and fail:
            return _Completed(list(args), 1)
        if verb == "bootstrap":
            loaded[0] = True
            live[0] = pid
        return _Completed(list(args), 0)

    monkeypatch.setattr(module, "_launchctl", fake)


def _modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Target]:
    """``name -> (module, plist path, render, label)`` for the six daemons.

    ``plist_path`` is patched to ``tmp_path`` on every one of them: the repair's
    job is to touch the file launchd resolves, and these tests care about which
    file that is, not about ``~/Library/LaunchAgents``.
    """
    sentinel = tmp_path / "bin" / procname.BRAND
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()
    monkeypatch.setattr(procname, "ensure_branded_interpreter", lambda: sentinel)
    monkeypatch.setattr(launchd, "is_own_plist", lambda path, label: True)
    # The isolated test HOME is not the passwd home, and its config root is not
    # the one the shared unit serves, so the real ownership guards would
    # (correctly) refuse the daemons that record a config dir. Their own guards
    # are pinned in `test_launchd.py` and `tests/unit/wakes/test_install.py`;
    # here it is the repair under test, so both seams are opened explicitly.
    monkeypatch.setattr(launchd, "config_lives_in_real_home", lambda config: True)
    monkeypatch.setattr(launchd, "shared_label_refusal", lambda config: None)
    monkeypatch.setattr(wakes_install, "_shared_label_refusal", lambda config: None)
    # The supervisor IDENTITY is what the six repairs branch on now (a repair is
    # launchd's, and the other two platforms' units are handled elsewhere), so
    # the seam is `supervisors.supervisor` — one patch covering mobile, wakes, the
    # browser bridge and the network relay, whose own
    # `_supervisor()`/`is_supported()` delegate to it.
    monkeypatch.setattr(supervisors, "supervisor", lambda: "launchctl")
    monkeypatch.setattr(browser_install, "_supervisor", lambda: "launchctl")

    store = tmp_path / "config-root"
    store.mkdir(parents=True, exist_ok=True)
    # VPN supervisor refresh checks desired state in ``config.yml`` (M3) so a
    # disabled VPN store never repairs/reloads a stale plist; seed an enabled
    # VPN config here so the shared refresh contract matrix exercises the
    # active supervisor path.
    (store / "config.yml").write_text(
        "values:\n  vpn:\n    enabled: true\n    profiles: Corp Prod\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_DIR_ENV, str(store))

    targets = {}
    for name, module, path_attr, render, label in (
        (
            "mobile",
            mobile_install,
            "plist_path",
            lambda: mobile_install.render_plist(4098),
            mobile_install.LABEL,
        ),
        (
            "browser bridge",
            browser_install,
            "plist_path",
            lambda: browser_install.render_plist(4099),
            # `label()`, not the `LABEL` constant: this root's registration is
            # addressed under its own suffixed label, which is the label the
            # reload must name. Using the bare constant here would assert the
            # wrong name and, worse, hand the fixture a plist whose Label
            # disagrees with what the installer renders.
            browser_install.label(),
        ),
        (
            "tunnel",
            tunnel_install,
            "service_path",
            lambda: tunnel_install.render_plist(),
            tunnel_install.LABEL,
        ),
        (
            "wakes supervisor",
            wakes_install,
            "plist_path",
            lambda: wakes_install.render_plist(store),
            wakes_install.LABEL,
        ),
        (
            "network relay",
            relay_install,
            "plist_path",
            lambda: relay_install.render_plist(),
            relay_install.LABEL,
        ),
        (
            # The connector's own plist records NO config env (only the
            # `LOCAL_OPERATOR_CONNECTOR` marker), so its repair reads the store off
            # `--config-dir` in ProgramArguments — which is exactly what these cells
            # exercise through a legacy plist written with that argument.
            "bridge connector",
            connector_install,
            "plist_path",
            lambda: connector_install.render_plist(store),
            connector_install.LABEL,
        ),
        (
            "vpn supervisor",
            vpn_install,
            "plist_path",
            lambda: vpn_install.render_plist(store),
            vpn_install.LABEL,
        ),
    ):
        path = tmp_path / f"{label}.plist"
        monkeypatch.setattr(module, path_attr, lambda path=path: path)
        targets[name] = (module, path, render, label)
    return targets


@pytest.fixture
def targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Target]:
    return _modules(tmp_path, monkeypatch)


def _write_legacy(path: Path, label: str, module: str, config: Path) -> None:
    """The pre-branding shape: a bare interpreter, no ``Program`` key.

    ``--config-dir`` is carried because every render here has one: the connector's
    repair reads the store off that argument (its plist records no config env), and
    a daemon repaired onto a store other than the one it serves is the defect the
    ownership guard exists for. The other five ignore the extra argument.
    """
    path.write_bytes(
        plistlib.dumps(
            {
                "Label": label,
                "ProgramArguments": [
                    sys.executable,
                    "-m",
                    module,
                    "--config-dir",
                    str(config),
                ],
                "RunAtLoad": True,
            }
        )
    )


def _module_for(name: str) -> str:
    return {
        "mobile": "local_operator.mobile.service",
        "browser bridge": "local_operator.browser_bridge.daemon",
        "tunnel": "local_operator.tunnels.service",
        "wakes supervisor": "local_operator.wakes.supervisor",
        "network relay": "local_operator.network.relay",
        "bridge connector": "local_operator.team_bridge.connector",
        "vpn supervisor": "local_operator.vpn.service",
    }[name]


#: The recovery command each daemon's repair must name when it leaves the job
#: stopped. Spelled out here rather than imported so a change to one of the
#: installer's strings has to be a decision in this file too. A SECOND surface now
#: names the same command — the upgrade summary's killed-refresh report, which
#: carries it in the refresh child's own announcement — and
#: `test_the_killed_refresh_reports_the_vocabulary_this_file_pins` holds the two
#: together, because a summary that sends the operator to a command that no longer
#: exists is the same defect this file was written about.
_RECOVERY = {
    "mobile": "lop mobile install",
    "browser bridge": "lop browser install",
    "tunnel": "lop tunnel install",
    "wakes supervisor": "lop wake install",
    "network relay": "lop network install",
    "bridge connector": "lop team-bridge receiver install",
    "vpn supervisor": "lop vpn install",
}


def test_the_killed_refresh_reports_the_vocabulary_this_file_pins() -> None:
    """One recovery command per daemon, whichever surface is doing the naming.

    ``update._refresh_steps`` is the refresh CHILD's table: the child announces the
    daemon it is about to repair, and the parent reads that announcement out of a
    child its bound has just killed, so the daemon's name and its installer are
    printed by code that a second spelling could drift away from.

    THE MOBILE DAEMON IS NOT IN THIS TABLE ANY MORE (2026-09-30 design): its own
    unit (``update.mobile_refresh_command``) owns that daemon's plist and its
    bounce, so a second writer here would race it. Its recovery spelling is
    still pinned — by this file's per-daemon failure sentences and by the mobile
    unit's own failure copy in ``tests/unit/test_update.py`` — so the guarantee
    that a summary sends the operator to a command that exists survives the move.
    """
    from local_operator import update as update_mod

    pinned = {name: recovery for name, recovery, _repair in update_mod._refresh_steps()}
    assert pinned == {name: recovery for name, recovery in _RECOVERY.items() if name != "mobile"}


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_a_stale_plist_is_rewritten_and_the_daemon_restarted(
    name: str, targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module, path, render, label = targets[name]
    _write_legacy(path, label, _module_for(name), tmp_path / "config-root")
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "repaired", (name, outcome)
    assert name in outcome.summary()
    written = plistlib.loads(path.read_bytes())
    assert written == render(), name
    assert written["ProgramArguments"][0].startswith(procname.BRAND), name
    # Bootout, then wait for the label to be released, then bootstrap, then
    # verify: a kickstart would restart the OLD in-memory definition and the
    # rewrite would have been pointless, and a bare bootout+bootstrap pair races
    # launchd's teardown (the defect this sequence exists to fix).
    assert [call[0] for call in calls] == ["bootout", "print", "bootstrap", "print"], calls
    # Addressed by DOMAIN and LABEL, never by plist path: `launchctl print` on a
    # path is not a thing, and the bootout must name the job launchd knows.
    assert calls[0] == ("bootout", f"gui/{os.getuid()}/{label}"), calls
    # The bootstrap hands launchd the FILE it re-reads.
    assert calls[2] == ("bootstrap", f"gui/{os.getuid()}", str(path)), calls
    assert calls[1] == ("print", f"gui/{os.getuid()}/{label}"), calls
    assert calls[3] == ("print", f"gui/{os.getuid()}/{label}"), calls


@pytest.mark.parametrize(
    ("on_a_generation", "owned", "deferred"),
    [
        (True, 3, False),  # the older supervisor sees ``current`` moved and spares them
        (None, 0, False),  # pip or pipx: nothing to lose
        (None, 3, True),  # pip or pipx: that supervisor would stop all three
        (None, None, True),  # could not count is not zero
    ],
)
def test_an_update_gives_an_installed_wakes_plist_its_process_type(
    targets: dict[str, Target],
    monkeypatch: pytest.MonkeyPatch,
    on_a_generation: bool | None,
    owned: int | None,
    deferred: bool,
) -> None:
    """The key's absence is the ONLY difference, as on every install before it.

    The update is the one path that adds it: a wake persist deliberately leaves
    such a plist alone (``wakes/install._ensure_supervisor_installed``). The
    reload stops a supervisor from the PREVIOUS build, so it happens only where
    that build spares the sessions it woke, or has none.
    """
    from local_operator import update
    from local_operator.wakes import owned_runtimes

    module, path, render, _label = targets["wakes supervisor"]
    older = {key: value for key, value in render().items() if key != "ProcessType"}
    path.write_bytes(plistlib.dumps(older))
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls, pid=4242)
    monkeypatch.setattr(update, "generation_staleness_of_process", lambda _pid: on_a_generation)
    monkeypatch.setattr(owned_runtimes, "count_owned", lambda _store: owned)

    outcome = module.refresh_plist_if_stale()

    written = plistlib.loads(path.read_bytes())
    verbs = [call[0] for call in calls]
    if deferred:
        assert outcome.kind == "current", outcome
        assert written == older
        assert "bootout" not in verbs, calls
    else:
        # launchd reads the key at bootstrap, so the reload is part of the claim.
        assert outcome.kind == "repaired", outcome
        assert written["ProcessType"] == "Interactive"
        assert verbs == ["print", "bootout", "print", "bootstrap", "print"], calls


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_a_current_plist_is_not_touched_at_all(
    name: str, targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No rewrite, no restart: a healthy daemon is not bounced on every upgrade.

    The zero-call property holds here for a reason worth stating, because the
    repair now asks a SECOND question after this one: a machine with no generation
    layout has no build question to ask, so the reading is not made and
    ``launchctl`` is never reached — see
    ``test_a_machine_without_the_generation_layout_is_not_probed_at_all``, which
    injects a probe that says "moved" and shows nothing happens. On a machine WITH
    the layout the same repair reads (one ``print``, no write, no reload): see
    ``test_a_current_plist_on_a_current_build_is_only_read_not_bounced``.
    """
    module, path, render, _label = targets[name]
    path.write_bytes(plistlib.dumps(render()))
    before = path.read_bytes()
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "current", (name, outcome)
    assert outcome.summary() == ""
    assert path.read_bytes() == before
    assert calls == []


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_an_absent_plist_is_left_alone(
    name: str, targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module, path, _render, _label = targets[name]
    assert not path.exists()
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "not-installed", (name, outcome)
    assert calls == []


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_a_sandbox_never_reaches_launchd(
    name: str, targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The guard that has already cost the operator one live daemon once."""
    module, path, render, label = targets[name]
    _write_legacy(path, label, _module_for(name), tmp_path / "config-root")
    before = path.read_bytes()
    monkeypatch.setattr(launchd, "is_own_plist", lambda path, label: False)
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "not-addressable", (name, outcome)
    assert path.read_bytes() == before
    assert calls == []
    assert render() is not None  # the renderer is never even needed


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_a_failed_bootstrap_is_reported_not_raised(
    name: str, targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module, path, _render, label = targets[name]
    _write_legacy(path, label, _module_for(name), tmp_path / "config-root")
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls, fail=True)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "failed", (name, outcome)
    assert "launchctl could not load it" in outcome.detail, outcome
    # The job is DOWN at this point — bootout already succeeded — so the detail
    # must name the command that brings it back, and the warning the upgrade
    # prints must carry the same sentence rather than swallowing it.
    recovery = _RECOVERY[name]
    assert f"run `{recovery}` to reinstall it" in outcome.detail, outcome
    assert "STOPPED" in outcome.detail, outcome
    assert recovery in outcome.warning(), outcome
    assert outcome.warning().startswith("warning: "), outcome


@pytest.mark.parametrize(
    "name",
    [
        "mobile",
        "browser bridge",
        "tunnel",
        "wakes supervisor",
        "network relay",
        "bridge connector",
        "vpn supervisor",
    ],
)
def test_a_raising_repair_never_escapes(
    name: str, targets: dict[str, Target], monkeypatch, tmp_path: Path
) -> None:
    """``lop-update`` has already succeeded; nothing here may roll that back."""
    module, path, _render, label = targets[name]
    # A plist is WRITTEN first: a repair with nothing to read answers
    # ``not-installed`` before it calls anything, so a cell that wants the reader
    # to raise has to give it a reader.
    _write_legacy(path, label, _module_for(name), tmp_path / "config-root")

    def explode(*args: object, **kwargs: object):
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "_launchctl", explode, raising=False)
    monkeypatch.setattr(module.subprocess, "run", explode, raising=False)
    monkeypatch.setattr(launchd, "load", explode)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "failed", (name, outcome)
    assert "boom" in outcome.detail


def test_the_tunnel_repairs_the_store_its_own_plist_names(
    targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A repair brings a unit up to date IN PLACE; it does not migrate it.

    The config dir comes off the plist being replaced, so a daemon supervising a
    non-default store is not silently pointed at this process's own.
    """
    module, path, _render, label = targets["tunnel"]
    recorded = tmp_path / "some-other-store"
    path.write_bytes(
        plistlib.dumps(
            {
                "Label": label,
                "ProgramArguments": [sys.executable, "-m", "local_operator.tunnels.service"],
                "EnvironmentVariables": {CONFIG_DIR_ENV: str(recorded)},
            }
        )
    )
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    assert module.refresh_plist_if_stale().kind == "repaired"
    written = plistlib.loads(path.read_bytes())
    assert written["EnvironmentVariables"][CONFIG_DIR_ENV] == str(recorded)
    assert str(recorded) in written["StandardOutPath"]
    assert tunnel_config.directory(recorded) == recorded / "tunnel"


def test_the_port_is_taken_from_the_plist_being_replaced(
    targets: dict[str, Target], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon installed on a non-default port is repaired on THAT port."""
    module, path, _render, label = targets["browser bridge"]
    path.write_bytes(
        plistlib.dumps(
            {
                "Label": label,
                "ProgramArguments": [
                    sys.executable,
                    "-m",
                    "local_operator.browser_bridge.daemon",
                    "--port",
                    "4199",
                ],
            }
        )
    )
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls)

    assert module.refresh_plist_if_stale().kind == "repaired"
    written = plistlib.loads(path.read_bytes())
    assert written["ProgramArguments"][-1] == "4199"


# ---------------------------------------------------------------------------
# THE SECOND STALENESS QUESTION: a current plist can still be a stale BUILD.
#
# WHY, MEASURED. Every supervised unit names the stable shim
# (`~/.local/share/lop/bin/python3`), and the shim resolves `current` ONCE at exec,
# so the rendered plist is byte-identical across builds and `rewrite_if_stale`
# answers "current" for all of them. Live on the operator's machine 2026-09-24:
# four byte-identical plists, the tunnel and mobile daemons on the current
# generation, and the wakes supervisor and browser bridge two and three generations
# behind (`ps -o pid=,ppid=,args=` against their own launchd pids). The consequence
# is why this exists at all: a RELEASED fix (PR #1509, v0.62.22) could not reach the
# tunnel connector until an explicit `lop tunnel restart` moved pid 1206 to pid
# 59435 — and the generation pid 1206 had been serving was by then pruned, so it
# had been importing from a deleted tree for three days.
#
# WHAT IS PINNED. The repair asks launchd for the running pid and the PROCESS for
# the generation it was started from (`update.stale_generation_of_process`, whose own
# answers are pinned in tests/unit/test_daemon_build_probe.py), then kicks at most
# ONCE — and only when the build provably moved. The child under test is the shipped
# `daemons_refresh_command()`, so the announce/report plumbing the upgrade summary
# reads is exercised too, not just the one function.
# ---------------------------------------------------------------------------

#: One pid per daemon, as `launchctl print` would report one. Distinct on purpose: a
#: repair that probed the wrong daemon's pid would still "work" with one shared value.
_PIDS = {
    "mobile": 111,
    "browser bridge": 222,
    "tunnel": 333,
    "wakes supervisor": 444,
    "network relay": 555,
    "bridge connector": 666,
    "vpn supervisor": 777,
}

#: The pid a successful REVIVAL brings up for a loaded-but-stopped job. Distinct
#: from every ``_PIDS`` value, so a cell that revived the wrong daemon — or a
#: confirmation that read an old pid as a new one — fails loudly.
_REVIVED_PID = 999


def _layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    running: str,
    current: str,
    pointer: bool = True,
) -> Path:
    """A real generation layout under this test's stable root, and its running tree.

    ``_STABLE_ROOT`` is patched rather than ``current_generation``, so the question
    the repair asks FIRST is the real one — a ``readlink`` and a ``stat`` — and only
    the process probe is injected. ``running`` and ``current`` are separate
    generations, which is the situation being repaired (pass the same name for both
    to model a daemon that is already where it should be). ``pointer=False`` models
    a machine with no layout at all, which is a different answer from a daemon that
    is current.
    """
    root = tmp_path / "lop"
    for name in {running, current}:
        (root / "generations" / name).mkdir(parents=True, exist_ok=True)
    if pointer:
        (root / "current").symlink_to(root / "generations" / current)
    monkeypatch.setattr(update_mod, "_STABLE_ROOT", str(root))
    return root / "generations" / running


def _rig(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    running: str,
    current: str,
    moved_pid: int | None = None,
    pointer: bool = True,
    probe_none: bool = False,
    probe_raises: bool = False,
    kickstart_fails: bool = False,
    kickstart_comes_back: bool = True,
    daemon_pids: bool = True,
    stopped_pids: dict[str, int] | None = None,
) -> dict[str, list[tuple[str, ...]]]:
    """The shipped refresh step with the runner and the build probe injected.

    Every plist is written CURRENT (``render()`` is what this build would write), so
    any reload seen here is the second question's answer rather than a rewrite's.
    ``moved_pid`` is the one daemon whose probe answers "a generation other than
    ``current``"; every other pid answers ``None``, which is what the shipped probe
    answers for a daemon that is current AND for one it could not read.

    ``stopped_pids`` marks daemons that are REGISTERED AND NOT RUNNING — the
    loaded-but-stopped state, each with the pid its revival brings up. Only the
    tunnel has an arm for that state (2026-09-27); the other daemons are handed
    it too where a story needs them, because "the arm must not fire for them" is
    part of what the revival cells pin.

    THE MOBILE DAEMON IS NEVER ASKED (review round 1, R4): its own step bounces it
    unconditionally right after this one, so ``refresh_plist_if_stale`` returns before
    touching launchd. Every test here therefore expects NO call at all for
    ``mobile`` — which is also what makes the "nothing moved" case below a statement
    about five daemons rather than six.
    """
    _layout(tmp_path, monkeypatch, running=running, current=current, pointer=pointer)
    # Model the pre-upgrade installation before recording CURRENT plists. The
    # old installer already plants its shim; leaving it out here makes the new
    # repair child's reconciliation introduce a Program change, testing a plist
    # rewrite instead of the build-only restart this rig is meant to isolate.
    monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.UV_TOOL)
    if pointer:
        shim = update_mod.daemon_image_path()
        shim.parent.mkdir(parents=True)
        shim.write_text(update_mod._DAEMON_SHIM)
        shim.chmod(0o755)
    for _name, (_module, path, render, _label) in targets.items():
        path.write_bytes(plistlib.dumps(render()))

    calls: dict[str, list[tuple[str, ...]]] = {name: [] for name in targets}
    for name, (module, _path, _render, _label) in targets.items():
        stopped_pid = (stopped_pids or {}).get(name)
        _patch_launcher(
            monkeypatch,
            module,
            calls[name],
            pid=_PIDS[name] if daemon_pids and stopped_pid is None else None,
            stopped_pid=stopped_pid,
            kickstart_fails=kickstart_fails,
            kickstart_comes_back=kickstart_comes_back,
        )

    def probe(pid: int):
        if probe_raises:
            raise RuntimeError("ps exploded")
        if probe_none or pid != moved_pid:
            return None
        return tmp_path / "lop" / "generations" / running

    monkeypatch.setattr(update_mod, "stale_generation_of_process", probe)
    return calls


def test_mobile_skips_the_build_question_its_own_step_already_answers(
    targets: dict[str, Target], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 at the unit level: the mobile daemon is not probed, let alone kicked.

    ``update.refresh_mobile_after_upgrade`` bounces this daemon unconditionally right
    after the refresh child, so the build question is already answered for it on the
    same upgrade — and asking here would restart the phone relay twice. The probe in
    this test INSISTS the build moved, so a repair that asked the question would
    produce a kickstart and fail this.
    """
    module, path, render, _label = targets["mobile"]
    _layout(
        tmp_path,
        monkeypatch,
        running="20260921T125352Z-0.61.12",
        current="20260924T103058Z-509c7450dbf6",
    )
    path.write_bytes(plistlib.dumps(render()))
    before = path.read_bytes()
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls, pid=_PIDS["mobile"])
    monkeypatch.setattr(
        update_mod,
        "stale_generation_of_process",
        lambda pid: tmp_path / "lop" / "generations" / "20260921T125352Z-0.61.12",
    )

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "current", outcome
    assert outcome.summary() == ""
    assert calls == [], calls
    assert path.read_bytes() == before


def test_a_current_plist_on_a_moved_build_is_restarted_exactly_once(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """THE DEFECT, AND THE MUTATION THIS TEST EXISTS TO CATCH.

    Delete the ``if outcome.kind == "current"`` branch from any of the four
    installers and this fails: the plist is already current, the build is one
    generation behind, and the daemon is never restarted — which is exactly the
    state the operator's tunnel connector was found in, serving a pruned tree three
    days after a released fix for it.

    It also pins what must NOT happen: ONE `kickstart`, for the daemon that moved
    only; a read-only `print` for the three that did not; and not a byte written.
    """
    running = "20260921T125352Z-0.61.12"
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running=running,
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["tunnel"],
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    assert calls["tunnel"] == [
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
        # THE CONFIRMATION (R3): the new pid has to come back before the line claims
        # a move, so a successful restart costs one more read of the same question.
        ("print", f"{domain}/{label}"),
    ], calls["tunnel"]
    for name in ("browser bridge", "wakes supervisor", "network relay"):
        assert calls[name] == [("print", f"{domain}/{targets[name][3]}")], (name, calls[name])
    # MOBILE IS NOT EVEN READ: its own step bounces it unconditionally on the same
    # upgrade, so asking here would restart the phone relay twice (R4).
    assert calls["mobile"] == [], calls["mobile"]
    for name, (_module, path, render, _label) in targets.items():
        assert plistlib.loads(path.read_bytes()) == render(), name
    captured = capsys.readouterr()
    assert captured.err == ""
    assert [line for line in captured.out.splitlines() if "daemon:" in line] == [
        "tunnel daemon: restarted onto the new build " "— expect a brief remote-access blip"
    ], captured.out


def test_the_network_relay_a_generation_behind_is_restarted_onto_the_new_build(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """F6: the relay is IN the roll, and this is the state the roll exists to move.

    The drill (2026-10-04) found three relays serving superseded generations in
    one night — ``lop update`` moved every other daemon and left the relay, the one
    process whose protocol must match its peer's, which is how run 10's
    ``LinkCryptoError`` looked before the skew was found. This cell fails two ways
    off the diff: a ``_refresh_steps`` without the relay never announces it, and a
    relay refresh that stops at ``current`` (no build question) never kicks.
    """
    running = "20260921T125352Z-0.61.12"
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running=running,
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["network relay"],
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["network relay"][3]
    assert calls["network relay"] == [
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
        # The confirmation, the same one the tunnel's climb-out pinned: a new pid
        # has to come back before the line claims a move.
        ("print", f"{domain}/{label}"),
    ], calls["network relay"]
    for name in ("browser bridge", "tunnel", "wakes supervisor"):
        assert all(call[0] != "kickstart" for call in calls[name]), (name, calls[name])
    assert calls["mobile"] == [], calls["mobile"]
    captured = capsys.readouterr()
    assert captured.err == ""
    (line,) = [entry for entry in captured.out.splitlines() if "daemon:" in entry]
    assert line == (
        "network relay daemon: restarted onto the new build — expect a brief mesh blip"
    ), captured.out
    # The clause displaced the id (round 2 ruling) and the line is one row at 80:
    # the operator watching the update is where the mesh blip must land (D1).
    assert len(line) <= 80, line


def test_a_current_plist_on_a_current_build_is_only_read_not_bounced(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """The control case, and the one this repair could most easily break.

    The reading IS made — one ``launchctl print`` per daemon (two for the tunnel,
    which also asks the stopped question) — and nothing else: no write, no
    ``kickstart``, no summary line. The probe answering ``None`` here is what the
    shipped probe answers for a daemon that IS current (pinned in
    tests/unit/test_daemon_build_probe.py).
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="20260924T103058Z-509c7450dbf6",
        current="20260924T103058Z-509c7450dbf6",
        probe_none=True,
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    for name in ("browser bridge", "wakes supervisor", "network relay"):
        assert calls[name] == [("print", f"{domain}/{targets[name][3]}")], (name, calls[name])
    # THE TUNNEL READS TWICE, and that is the stopped question's cost on a healthy
    # machine: the build question reads the pid and finds the build current, and
    # the stopped arm — which cannot see that reading and must establish "not
    # running" itself — reads once more and declines. One extra bounded ``print``
    # per upgrade, no write, no kick.
    assert calls["tunnel"] == [
        ("print", f"{domain}/{targets['tunnel'][3]}"),
        ("print", f"{domain}/{targets['tunnel'][3]}"),
    ], calls["tunnel"]
    assert calls["mobile"] == [], calls["mobile"]
    captured = capsys.readouterr()
    assert "restarted onto the new build" not in captured.out
    assert "restarted after stopping silently" not in captured.out
    assert captured.err == ""


def test_a_machine_without_the_generation_layout_is_not_probed_at_all(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No layout, no question — and launchd is not consulted for one.

    A pip/pipx install or a host before its first migration cannot have this
    failure: its unit names an interpreter path, and a rewrite is what repairs it.
    So the layout gate is asked FIRST, before the pid. The probe here insists the
    build moved, which proves the GATE is what stops the reload and not the probe's
    own caution.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="20260921T125352Z-0.61.12",
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["tunnel"],
        pointer=False,
    )

    assert update_mod.daemons_refresh_command() == 0

    for name in targets:
        assert calls[name] == [], (name, calls[name])


def test_a_stale_plist_is_repaired_the_same_way_when_the_build_also_moved(
    targets: dict[str, Target], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Today's repair, unchanged, and never doubled up with the new one.

    A stale plist is rewritten AND reloaded through ``bootout`` + ``bootstrap``
    (never ``kickstart``, which would restart launchd's in-memory definition and keep
    the old argv). The second question is not asked on top of that: the rewrite's
    reload already brings the new build, so asking again could interrupt the daemon
    twice for one repair.
    """
    module, path, _render, label = targets["tunnel"]
    _layout(
        tmp_path,
        monkeypatch,
        running="20260921T125352Z-0.61.12",
        current="20260924T103058Z-509c7450dbf6",
    )
    _write_legacy(path, label, _module_for("tunnel"), tmp_path / "config-root")
    calls: list[tuple[str, ...]] = []
    _patch_launcher(monkeypatch, module, calls, pid=_PIDS["tunnel"])
    monkeypatch.setattr(
        update_mod,
        "stale_generation_of_process",
        lambda pid: tmp_path / "lop" / "generations" / "20260921T125352Z-0.61.12",
    )

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "repaired", outcome
    assert [call[0] for call in calls] == ["bootout", "print", "bootstrap", "print"], calls


def test_a_daemon_that_is_not_running_is_never_kicked(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label launchd does not have is never kicked, by anyone.

    ``daemon_pids=False`` models the job NOT BEING REGISTERED (``print`` exits
    non-zero) — the booted-out shape, whose repair is the installers' reload.
    The build question declines for it, and so does the tunnel's stopped arm: a
    kickstart needs a label launchd still HAS, and the arm's own read is the one
    extra ``print`` the tunnel pays for asking. The REGISTERED-but-stopped
    shape, where the new arm does act, is
    ``test_a_silently_stopped_tunnel_is_started_again_by_the_refresh``.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="20260921T125352Z-0.61.12",
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["tunnel"],
        daemon_pids=False,
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    for name in ("browser bridge", "wakes supervisor", "network relay"):
        assert calls[name] == [("print", f"{domain}/{targets[name][3]}")], (name, calls[name])
    # THE TUNNEL READS TWICE and no kick: the build question reads and declines
    # (no pid), then the stopped arm reads again — finding the label gone, which
    # is not a state it owns — and the refresh walks on.
    assert calls["tunnel"] == [
        ("print", f"{domain}/{targets['tunnel'][3]}"),
        ("print", f"{domain}/{targets['tunnel'][3]}"),
    ], calls["tunnel"]
    assert calls["mobile"] == [], calls["mobile"]


def test_a_restart_launchd_accepted_but_that_brought_nothing_up_is_not_a_move(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """THE EXIT CODE IS NOT EVIDENCE (review round 1, R3).

    ``kickstart -k`` answers 0 when launchd ACCEPTS the request, and a daemon that dies
    immediately afterwards — a generation that cannot start, a port already taken, a
    shim that cannot resolve the pointer it names — still answers 0. Reporting "restarted
    onto the new build" from that, which this did, would announce a daemon that is not
    there, in the one line the operator has about the tunnel. The restart is confirmed
    by a pid that actually CHANGED, and the shape that fails to produce one reports the
    truth without claiming either a move or a stop.
    """
    moved = "20260921T125352Z-0.61.12"
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running=moved,
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["tunnel"],
        kickstart_comes_back=False,
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    # ONE kick, then a bounded wait that keeps reading until its deadline: the confirm
    # loop is not a retry (no second ``kickstart`` appears here).
    assert calls["tunnel"][0] == ("print", f"{domain}/{label}")
    assert calls["tunnel"][1] == ("kickstart", "-k", f"{domain}/{label}")
    assert [call[0] for call in calls["tunnel"][2:]] == ["print"] * len(calls["tunnel"][2:])
    captured = capsys.readouterr()
    assert "restarted onto the new build" not in captured.out
    assert "warning: tunnel daemon was not refreshed:" in captured.err
    assert "did not report a new process within" in captured.err
    assert moved in captured.err
    assert _RECOVERY["tunnel"] in captured.err, captured.err
    assert "STOPPED" not in captured.err, captured.err


def test_a_refused_restart_is_reported_with_the_daemons_own_recovery_command(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """A restart launchd refuses is reported, once, in the two words that fix it.

    Nothing was rewritten here, so the sentence must NOT be
    ``launchd.reload_failure``'s (which says the daemon is STOPPED because its
    ``bootout`` already landed). What is true either way is that the job was running
    an install that is not ``current`` — and the command that restores it, which is
    the same string this file pins for the other failure path
    (``_RECOVERY``), so a moved verb has to be a decision in both.
    """
    moved = "20260921T125352Z-0.61.12"
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running=moved,
        current="20260924T103058Z-509c7450dbf6",
        moved_pid=_PIDS["tunnel"],
        kickstart_fails=True,
    )

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    # ONE attempt: a repair that retried here would be the reload loop the
    # constraint forbids, and the daemon is still serving traffic meanwhile.
    assert calls["tunnel"] == [
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
    ], calls["tunnel"]
    captured = capsys.readouterr()
    assert "warning: tunnel daemon was not refreshed:" in captured.err
    assert moved in captured.err
    assert _RECOVERY["tunnel"] in captured.err, captured.err
    assert "STOPPED" not in captured.err, captured.err
    # THE DESIGNER'S WORDING (design review round 1, D3): the distinguishing fact
    # leads — this failure is not the pre-existing "the plist was rewritten and the
    # daemon is STOPPED" one — and the purpose clause is the same verb the other
    # build-move failure uses.
    assert (
        f"it was still on an older install ({moved}) and launchctl would not restart "
        f"it — run `{_RECOVERY['tunnel']}` to move it onto this build"
    ) in captured.err, captured.err


def test_a_probe_that_raises_is_reported_and_never_escapes(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """The installers' own contract, held for the NEW question: a repair never
    fails an upgrade that has already succeeded.

    The shipped probe catches its own documented failures and answers ``None`` (see
    tests/unit/test_daemon_build_probe.py); this drives the case it does not
    document — an unexpected raise — through the repair, which reports it as a failed
    refresh and carries on to the next daemon.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="20260921T125352Z-0.61.12",
        current="20260924T103058Z-509c7450dbf6",
        probe_raises=True,
    )

    assert update_mod.daemons_refresh_command() == 0

    for name in ("browser bridge", "tunnel", "wakes supervisor", "network relay"):
        assert [call[0] for call in calls[name]] == ["print"], (name, calls[name])
    assert calls["mobile"] == [], calls["mobile"]
    captured = capsys.readouterr()
    assert "warning: tunnel daemon was not refreshed: ps exploded" in captured.err
    assert "warning: network relay daemon was not refreshed: ps exploded" in captured.err


# ---------------------------------------------------------------------------
# THE STRANDED STATE: the job launchd has, and is not running.
#
# WHY, MEASURED. A daemon that exits CLEANLY is not retried by launchd
# (`KeepAlive{SuccessfulExit: false}` is deliberate: a park, and a deliberate
# stop, must not be re-run), and BOTH questions the refresh already had decline
# for it — the plist rewrite cannot see it (content-identical), and the build
# question has no pid to read. Measured on the operator's machine 2026-09-27:
# the Radient tunnel connector was found loaded and stopped at 14:47 local,
# ~12 hours down, with no park record (`state.json` absent) and
# `config.stopped: false` — and five `lop update` installs in the window had
# walked the refresh path and printed nothing for it. What brought it back was
# the manual `lop tunnel install`, whose own `install()` has always had a
# kickstart arm for a dead job; that arm was simply unreachable from the
# refresh (`launchd.start_if_stopped` is it, wired in
# `tunnels/install.refresh_plist_if_stale`).
#
# WHAT IS PINNED. The tunnel is the one daemon with a caller that can state the
# stop policy — a park and `config.stopped` are people's decisions; a silent
# stop is nobody's — so it is the one daemon whose refresh now STARTS a
# loaded-but-stopped job (once, confirmed by a new pid, with its own summary
# line), and its gates are pinned because the wrong answer in either direction
# is expensive: reviving a deliberate stop restores remote access against the
# operator, and leaving a silent stop down is the incident. The other daemons
# are observed walking past the same state, which is the sibling check in test
# form: a second daemon growing the arm has to move a cell here.
# ---------------------------------------------------------------------------


def _stopped_tunnel(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, ...]],
) -> tuple[ModuleType, Path, str]:
    """The tunnel with a CURRENT plist and a LOADED-BUT-STOPPED job.

    The incident's exact shape: the generation layout exists (so the stopped arm
    is reachable), the plist is byte-identical (so the rewrite has nothing to
    do), and ``print`` answers the registered-no-pid shape — with the pid a
    successful revival brings up. Only the tunnel's launcher is replaced; the
    other daemons are the wider cells' business, not this helper's.
    """
    module, path, render, label = targets["tunnel"]
    _layout(tmp_path, monkeypatch, running="g1", current="g1")
    path.write_bytes(plistlib.dumps(render()))
    _patch_launcher(monkeypatch, module, calls, stopped_pid=_REVIVED_PID)
    return module, path, label


def test_a_silently_stopped_tunnel_is_started_again_by_the_refresh(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """THE INCIDENT, and the cell this change exists to make pass.

    A connector that had stopped silently — no park, no ``config.stopped`` —
    must be kickstarted by the refresh, once, and only after a pid that had not
    been there before proves the start, and the upgrade summary must say so:
    until that line, the stop was invisible (twelve hours of one). Also pinned
    here: the sibling daemons read and walk past the same state, and the next
    refresh sees the revived connector RUNNING and does not kick it again.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="g1",
        current="g1",
        stopped_pids={"tunnel": _REVIVED_PID},
    )
    tunnel_config.save({"stopped": False})

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    # THE SHAPE, in order: the build question reads and declines (no pid to
    # compare), the stopped question reads and finds the state it owns, the ONE
    # kick, and the confirmation read that sees the new pid.
    assert calls["tunnel"] == [
        ("print", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
    ], calls["tunnel"]
    for name in ("browser bridge", "wakes supervisor", "network relay"):
        assert calls[name] == [("print", f"{domain}/{targets[name][3]}")], (name, calls[name])
    assert calls["mobile"] == [], calls["mobile"]
    captured = capsys.readouterr()
    assert captured.err == ""
    assert [line for line in captured.out.splitlines() if "daemon:" in line] == [
        "tunnel daemon: restarted after stopping silently — remote access should return"
    ], captured.out

    # IDEMPOTENT: the second refresh sees it running — two reads, no kick, no line.
    for recorded in calls.values():
        recorded.clear()
    assert update_mod.daemons_refresh_command() == 0
    assert [call[0] for call in calls["tunnel"]] == ["print", "print"], calls["tunnel"]
    assert "restarted after stopping silently" not in capsys.readouterr().out


def test_a_parked_tunnel_is_left_stopped(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A park waits on a PERSON — ``rearm_if_parked`` owns the start.

    It fires off the credential write when the login is fixed. A refresh that
    kickstarted a parked connector would re-run the failed login before the
    person has done anything, park it again, and put that noise in the log
    whose whole design is to stay quiet until the person acts.
    """
    calls: list[tuple[str, ...]] = []
    module, _path, label = _stopped_tunnel(targets, tmp_path, monkeypatch, calls)
    tunnel_config.save({"stopped": False})
    tunnel_state.mark_parked(reason="login_required", detail="sign-in expired")

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "left-stopped", outcome
    assert outcome.summary() == "" and outcome.warning() == ""
    assert calls == [
        ("print", f"{launchd.job_domain()}/{label}"),
        ("print", f"{launchd.job_domain()}/{label}"),
    ], calls


def _replaced_pin_park() -> None:
    """The 2026-11-06 v0.101.6 state: parked on a pin whose row a same-account
    sign-in replaced while no heal ran, so the connector's start-time reconcile
    WOULD heal it — if anything started the connector."""
    from contextlib import closing

    from local_operator.providers.auth_store import AuthStore
    from local_operator.tunnels import api

    with closing(AuthStore()) as store:
        gone = store.upsert_credential(
            "radient", {"type": "oauth", "account_id": "acct-a", "access": "x", "refresh": "y"}
        ).id
        store._conn.execute("DELETE FROM auth_credentials WHERE id = ?", (gone,))
        store._conn.commit()
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": "acct-a",
                "api_endpoint": api.TUNNEL_HUB,
                "access": "a",
                "refresh": "r",
            },
        )
    tunnel_config.save(
        {"stopped": False, "credential_id": gone, "record": {"owner_account_id": "acct-a"}}
    )
    tunnel_state.mark_parked(reason="login_required", detail="old build's sentence")


def test_a_park_the_start_time_heal_resolves_is_started_by_the_refresh(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE UPDATE PATH for the start-time heal (2026-11-06, v0.101.6).

    A parked connector exited 0, launchd will not retry it, and the gate used
    to refuse every park — so the update that shipped the heal never ran it and
    the tunnel stayed parked on the old build's sentence. A ``login_required``
    park whose pin heal is already provable is no longer waiting on a person:
    the refresh starts it once, and the connector heals itself in-process.
    """
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    calls: list[tuple[str, ...]] = []
    module, _path, label = _stopped_tunnel(targets, tmp_path, monkeypatch, calls)
    _replaced_pin_park()

    outcome = module.refresh_plist_if_stale()

    domain = launchd.job_domain()
    assert calls == [
        ("print", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
    ], calls
    assert outcome.summary() == (
        "tunnel daemon: restarted after stopping silently — remote access should return"
    ), outcome


@pytest.mark.parametrize("why", ["no_rearm", "different_account", "not_login"])
def test_a_park_the_heal_cannot_resolve_is_still_left_stopped(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    """Every guard holds: the re-arm opt-out, a proof that declines, another park."""
    monkeypatch.delenv("LOP_TUNNEL_NO_REARM", raising=False)
    calls: list[tuple[str, ...]] = []
    module, _path, label = _stopped_tunnel(targets, tmp_path, monkeypatch, calls)
    _replaced_pin_park()
    if why == "no_rearm":
        monkeypatch.setenv("LOP_TUNNEL_NO_REARM", "1")
    elif why == "different_account":
        value = tunnel_config.load()
        tunnel_config.save({**value, "record": {"owner_account_id": "acct-b"}})
    else:
        tunnel_state.mark_parked(reason="local_prerequisite", detail="install cloudflared")

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "left-stopped", outcome
    assert "kickstart" not in [call[0] for call in calls], calls


def test_a_deliberately_stopped_tunnel_is_left_stopped(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lop tunnel stop`` is a decision, and a refresh may not undo it.

    ``stopped: true`` is written by ``stop``, ``revoke`` and ``uninstall``.
    Starting the connector would restore remote access the operator turned off
    — the one outcome an automatic repair must never produce.
    """
    calls: list[tuple[str, ...]] = []
    module, _path, label = _stopped_tunnel(targets, tmp_path, monkeypatch, calls)
    tunnel_config.save({"stopped": True})

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "left-stopped", outcome
    assert outcome.summary() == "" and outcome.warning() == ""
    assert calls == [
        ("print", f"{launchd.job_domain()}/{label}"),
        ("print", f"{launchd.job_domain()}/{label}"),
    ], calls


def test_a_stopped_tunnel_with_no_readable_configuration_is_left_stopped(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unverifiable is not the same as stopped, and takes the same answer.

    No ``config.json`` (or an unreadable one) means ``stopped`` cannot be
    checked — the same direction ``rearm_if_parked`` takes on its own
    ``ValueError``: the conservative answer is the one that cannot undo a
    decision the operator may have made by deleting the file (which is what
    ``revoke`` does, and its intent was removal, not revival).
    """
    calls: list[tuple[str, ...]] = []
    module, _path, label = _stopped_tunnel(targets, tmp_path, monkeypatch, calls)

    outcome = module.refresh_plist_if_stale()

    assert outcome.kind == "left-stopped", outcome
    assert "kickstart" not in [call[0] for call in calls], calls
    assert calls == [
        ("print", f"{launchd.job_domain()}/{label}"),
        ("print", f"{launchd.job_domain()}/{label}"),
    ], calls


def test_a_stopped_tunnel_is_not_read_on_a_machine_without_the_layout(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """No layout, no question — held for the stopped arm too.

    The arm must not become a second refresh contract with different guards: a
    machine the generation layout has not reached gets no ``launchctl`` call
    from this refresh at all, exactly as the build question already promised.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="g1",
        current="g2",
        moved_pid=_PIDS["tunnel"],
        pointer=False,
        stopped_pids={"tunnel": _REVIVED_PID},
    )

    assert update_mod.daemons_refresh_command() == 0

    for name in targets:
        assert calls[name] == [], (name, calls[name])
    captured = capsys.readouterr()
    assert [line for line in captured.out.splitlines() if "daemon:" in line] == []
    assert captured.err == ""


def test_a_refused_revival_is_reported_with_the_recovery_command(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """A kickstart launchd refuses leaves the connector down — say so, and how to fix it.

    The daemon was already stopped, so nothing this refresh did put it there;
    what the operator needs is the truth (it is still down) and the command that
    brings it back. ONE attempt: a retry loop against a refusing launchd is the
    reload-loop the refresh contract forbids.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="g1",
        current="g1",
        stopped_pids={"tunnel": _REVIVED_PID},
        kickstart_fails=True,
    )
    tunnel_config.save({"stopped": False})

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    assert calls["tunnel"] == [
        ("print", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
    ], calls["tunnel"]
    captured = capsys.readouterr()
    assert [line for line in captured.out.splitlines() if "daemon:" in line] == []
    assert "warning: tunnel daemon was not refreshed:" in captured.err
    assert "it had stopped and launchctl would not restart it" in captured.err
    assert "`lop tunnel install`" in captured.err


def test_a_revival_that_brought_nothing_up_is_not_announced(
    targets: dict[str, Target],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """THE EXIT CODE IS NOT EVIDENCE, held for the revival too (R3's rule).

    ``kickstart`` exits 0 when launchd ACCEPTS the request, and a daemon that
    dies instantly (a bad build, the port already taken, a shim that cannot
    resolve the pointer) still answers 0. Claiming "restarted after stopping
    silently" from that would tell the operator their remote access was back
    when it is not. No confirmed start, no announcement — and no "STOPPED"
    either: the arm cannot see a state change it did not produce.
    """
    calls = _rig(
        targets,
        tmp_path,
        monkeypatch,
        running="g1",
        current="g1",
        stopped_pids={"tunnel": _REVIVED_PID},
        kickstart_comes_back=False,
    )
    tunnel_config.save({"stopped": False})

    assert update_mod.daemons_refresh_command() == 0

    domain = launchd.job_domain()
    label = targets["tunnel"][3]
    assert calls["tunnel"][:3] == [
        ("print", f"{domain}/{label}"),
        ("print", f"{domain}/{label}"),
        ("kickstart", "-k", f"{domain}/{label}"),
    ], calls["tunnel"]
    # BOUNDED WAIT, not a retry: every call after the kick is the confirmation
    # loop reading for a pid that never appears, and there is no second kick.
    tail = [call[0] for call in calls["tunnel"][3:]]
    assert tail and tail == ["print"] * len(tail), calls["tunnel"]
    captured = capsys.readouterr()
    assert "restarted after stopping silently" not in captured.out
    assert "warning: tunnel daemon was not refreshed:" in captured.err
    assert "did not report a new process within" in captured.err
    assert "`lop tunnel install`" in captured.err
    assert "STOPPED" not in captured.err, captured.err


def test_the_relay_job_teaches_the_same_gh_directories_find_gh_probes() -> None:
    """B2 (review round 2): the relay's job PATH leads with the probed gh dirs.

    launchd hands a job PATH=/usr/bin:/bin:/usr/sbin:/sbin (measured), so the
    job itself must carry the directories the forge ladder probes for gh —
    user-local bin first, then the two standard install prefixes — or the arm
    cannot serve a Homebrew gh even though one is installed. ``_launchd_path``
    hardcodes its list while the probe reads ``GH_FALLBACK_BIN_DIRS``; this cell
    CROSS-PINS the two spellings (expected entries read from the constant,
    compared against the rendered PATH), so a drift in either direction fails
    here rather than at a relay that cannot find gh.
    """
    from local_operator.network import relay as relay_install
    from local_operator.network.credentials import github as github_mod

    plan = relay_install.render_plist()
    env = plan["EnvironmentVariables"]
    assert isinstance(env, dict)
    entries = str(env["PATH"]).split(os.pathsep)
    expected = [str(Path.home() / ".local" / "bin"), *github_mod.GH_FALLBACK_BIN_DIRS]
    assert entries[: len(expected)] == expected, entries
    # The system directories launchd would have provided follow, so the job's
    # PATH is a superset of the default rather than a replacement for it.
    assert "/usr/bin" in entries and "/bin" in entries
