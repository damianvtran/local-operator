"""Supervisor-layer guards for the browser bridge installer.

There was no coverage for ``browser_bridge/install.py`` at all before this
file, which is how four separate defects survived in the Linux path: a log
destination the product could not read, an uncaught ``FileNotFoundError`` on
every systemd-less machine, an uninstall that reported success it had not
achieved, and a supervisor label that collided across config roots.

The systemd branch is exercised on macOS by monkeypatching ``sys.platform``
and ``shutil.which`` — the same technique ``tests/unit/mcp/test_manager.py``
already uses — because the code under test dispatches on exactly those two
things. Those patches are GLOBAL (``install.sys`` IS the ``sys`` module), which
is what lets them reach :mod:`local_operator.supervisors`, where the
supervisor discovery lives now. Where a claim can only be settled by a real service manager (whether
``append:`` actually redirects, whether a non-lingering user has a manager at
all) it was verified by hand against systemd 255 in a container and is cited
in the docstrings; those are deliberately NOT asserted here, since a test that
mocks systemd cannot prove what systemd does.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import pytest

from local_operator import supervisors
from local_operator.browser_bridge import install
from tests.unit.schtasks_fake import FakeWindowsHost


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """Present as Linux WITH systemd available."""
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")


@pytest.fixture
def linux_without_systemd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Devuan/Alpine/Void/OpenRC/WSL2-without-systemd, and every container."""
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: None)


@pytest.fixture
def isolated_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A config root that is NOT the uid's default — i.e. an isolated run."""
    root = tmp_path / "isolated-config"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


# --------------------------------------------------------------------------
# L1 — the generated unit has to send output somewhere the product reads.
# --------------------------------------------------------------------------


def test_systemd_unit_redirects_output_to_the_log_file_on_modern_systemd() -> None:
    """Without this, output goes to the journal while three surfaces cite a file.

    Reproduced on real systemd 255 before the fix: the unit produced output,
    ``tail`` of ``log_path()`` reported "No such file or directory", and the
    lines were in ``journalctl`` instead.
    """
    unit = install.render_systemd(4099, version=255)
    assert f"StandardOutput=append:{install.log_path()}" in unit
    assert f"StandardError=append:{install.log_path()}" in unit


def test_systemd_unit_omits_append_on_systemd_too_old_for_it() -> None:
    """``append:`` is a 240+ value, and an older systemd drops it SILENTLY.

    Measured on systemd 255 with a deliberately invalid specifier: the unit
    still starts and logs "Failed to parse output specifier, ignoring". So
    emitting it blindly would not break the daemon — it would leave the output
    in the journal while the product kept citing a file nothing writes, which
    is the defect being fixed. The gate is what keeps the unit and
    ``log_location()`` agreeing on every systemd.
    """
    unit = install.render_systemd(4099, version=239)
    assert "append:" not in unit
    # Still a well-formed unit that would start.
    assert "ExecStart=" in unit
    assert "WantedBy=default.target" in unit


def test_systemd_unit_omits_append_when_the_version_cannot_be_read() -> None:
    """Unknown degrades to "assume old": keep the unit loadable."""
    assert "append:" not in install.render_systemd(4099, version=None)


def test_logs_command_reads_the_journal_when_the_log_file_is_not_written(
    linux: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lop browser logs`` must not tail a path nothing writes."""
    monkeypatch.setattr(install, "systemd_version", lambda: 239)
    command = install.logs_command(50)
    assert command[:2] == ["journalctl", "--user"]
    assert install.systemd_unit() in command
    assert "-f" not in command
    # And the CLI's question gets the same answer as the argv: this command
    # reads the journal, so an absent log FILE says nothing about the daemon.
    assert install.logs_read_the_log_file() is False


def test_logs_command_follows_the_journal_when_asked(
    linux: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(install, "systemd_version", lambda: 239)
    assert install.logs_command(50, follow=True)[-1] == "-f"


def test_logs_command_tails_the_file_when_systemd_does_redirect(
    linux: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(install, "systemd_version", lambda: 255)
    command = install.logs_command(50)
    assert command[0] == "tail"
    assert command[-1] == str(install.log_path())
    assert install.logs_read_the_log_file() is True


def test_logs_command_reads_the_file_without_tail_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows has no ``tail``, and ``lop browser logs`` RUNS this argv (C9).

    The defect was not a cosmetic one: ``subprocess.call(["tail", ...])`` on
    Windows raises ``FileNotFoundError``, i.e. the product's own instruction for
    reading the daemon's log was a command that cannot run there. The platform's
    equivalent is ``Get-Content`` — a PowerShell CMDLET, so the argv names the
    host that can run it rather than the cmdlet alone, which would fail one
    layer down. ``-Wait`` is the ``-f``.
    """
    monkeypatch.setattr(install, "_IS_WINDOWS", True)
    # Stated rather than inherited from the runner's OS: this is the arm that
    # decides the command reads a FILE, and ``_supervisor`` is what
    # ``logs_read_the_log_file`` asks.
    monkeypatch.setattr(install, "_supervisor", lambda: "schtasks")

    command = install.logs_command(50)
    assert command[0] == "powershell"
    assert command[1] == "-NoProfile"
    assert "Get-Content -Tail 50" in command[-1]
    assert str(install.log_path()) in command[-1]
    assert "-Wait" not in command[-1], "no follow unless it was asked for"
    # ``Get-Content`` READS ``log_path`` (the scheduled task redirects into it),
    # so the CLI's "no daemon log yet" sentence must fire here — the case a
    # ``command_line[0] == "tail"`` check could never see.
    assert install.logs_read_the_log_file() is True

    followed = install.logs_command(7, follow=True)
    assert "Get-Content -Tail 7 -Wait" in followed[-1]


def test_logs_command_is_unchanged_where_tail_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The POSIX spelling is byte-for-byte what it was (macOS and Linux)."""
    monkeypatch.setattr(install, "_IS_WINDOWS", False)
    assert install.logs_command(50) == ["tail", "-n", "50", str(install.log_path())]
    assert install.logs_command(50, follow=True) == [
        "tail",
        "-n",
        "50",
        "-f",
        str(install.log_path()),
    ]
    assert install.logs_read_the_log_file() is True


def test_the_cli_names_the_missing_log_file_on_the_windows_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``lop browser logs`` on a Windows whose daemon never ran must say WHY.

    THE OLD CHECK FIRED NOWHERE HERE: it asked ``command_line[0] == "tail"``,
    and the Windows argv starts with ``powershell`` — so the operator got
    PowerShell's own "cannot find the path" instead of the sentence naming the
    supervisor that writes the file. Asked of the install, the same machine
    gets the answer the macOS arm gets.
    """
    from argparse import Namespace

    from local_operator.cli import browser_command

    monkeypatch.setattr(install, "_IS_WINDOWS", True)
    monkeypatch.setattr(install, "_supervisor", lambda: "schtasks")
    missing = tmp_path / "bridge.log"
    monkeypatch.setattr(install, "log_path", lambda: missing)

    code = browser_command(Namespace(browser_command="logs", lines=100, follow=False))

    assert code == 1
    assert f"no daemon log at {missing}" in capsys.readouterr().out


def test_the_cli_stays_quiet_where_the_command_reads_the_journal(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other half: no log file is NORMAL on a journal platform.

    Asserting the absence is what keeps the Windows fix from turning the
    journal arm's ordinary state into a refusal.
    """
    from argparse import Namespace

    from local_operator.cli import browser_command

    monkeypatch.setattr(install, "systemd_version", lambda: 239)
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "never-written.log")
    ran: list[list[str]] = []
    monkeypatch.setattr(subprocess, "call", lambda argv: ran.append(list(argv)) or 0)

    code = browser_command(Namespace(browser_command="logs", lines=100, follow=False))

    assert code == 0
    assert "no daemon log at" not in capsys.readouterr().out
    assert ran and ran[0][0] == "journalctl"


def test_status_reports_the_journal_as_the_log_location_on_old_systemd(
    linux: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``log:`` line users are told to look at must be true.

    This is the surface that made the empty directory read as "the daemon
    produced no output".
    """
    monkeypatch.setattr(install, "systemd_version", lambda: 239)
    assert install.log_location() == f"journalctl --user -u {install.systemd_unit()}"


# --------------------------------------------------------------------------
# L2 — no entry point may raise on a machine without a supervisor.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["start", "stop", "restart"])
def test_service_action_returns_an_error_instead_of_raising(
    action: str, linux_without_systemd: None
) -> None:
    """Pre-fix this raised ``FileNotFoundError: 'systemctl'`` out of the CLI.

    ``check=False`` suppresses a non-zero exit status, not a missing binary —
    the distinction the original code was relying on and did not have.
    """
    result = install.service_action(action)
    assert result["ok"] is False
    assert "no supported user service supervisor" in str(result["error"])


def test_uninstall_returns_an_error_instead_of_raising(linux_without_systemd: None) -> None:
    result = install.uninstall()
    assert result["ok"] is False
    assert "no supported user service supervisor" in str(result["error"])


def test_install_refuses_without_a_supervisor_using_the_same_message(
    linux_without_systemd: None,
) -> None:
    """One shared string: the entry points cannot describe one machine differently."""
    result = install.install()
    assert result["ok"] is False
    assert result["error"] == install.NO_SUPERVISOR_ERROR


def test_service_action_never_shells_out_when_there_is_no_supervisor(
    linux_without_systemd: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard must come BEFORE the subprocess call, not wrap it."""

    def explode(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not invoke a subprocess without a supervisor")

    monkeypatch.setattr(install.subprocess, "run", explode)
    assert install.service_action("start")["ok"] is False


# --------------------------------------------------------------------------
# L2 (recovery) — Linux gains the reload-and-retry macOS already had.
# --------------------------------------------------------------------------


def test_start_reloads_and_retries_when_the_unit_is_not_yet_known(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A unit on disk the manager has not read fails until something reloads it."""
    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "unit.service")
    (tmp_path / "unit.service").write_text("[Service]\n", encoding="utf-8")
    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(cmd[2:]))
        failed = cmd[2] == "start" and ("daemon-reload",) not in calls
        return subprocess.CompletedProcess(
            cmd, 1 if failed else 0, "", "Unit not found." if failed else ""
        )

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    result = install.service_action("start")
    assert result["ok"] is True, "a reload-then-retry should recover this"
    assert ("daemon-reload",) in calls


def test_stop_does_not_reload_and_retry(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Recovery is for start/restart; a failed stop is not fixed by a reload."""
    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "unit.service")
    (tmp_path / "unit.service").write_text("[Service]\n", encoding="utf-8")
    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(cmd[2:]))
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    assert install.service_action("stop")["ok"] is False
    assert ("daemon-reload",) not in calls


# --------------------------------------------------------------------------
# L3 — uninstall must not claim a removal it did not perform.
# --------------------------------------------------------------------------


def test_uninstall_reports_failure_when_disable_fails(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pre-fix this returned ``ok: True`` and the CLI exited 0.

    Reproduced with a real ``systemctl`` stub exiting 1: the result was
    ``{'ok': True, 'steps': ['removed the systemd user service']}``.
    """
    unit = tmp_path / "unit.service"
    unit.write_text("[Service]\n", encoding="utf-8")
    monkeypatch.setattr(install, "systemd_path", lambda: unit)
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "Failed to disable"),
    )
    result = install.uninstall()
    assert result["ok"] is False
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("failed" in str(step) for step in steps)


def test_uninstall_says_nothing_was_installed_rather_than_claiming_removal(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "absent.service")
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "Unit not loaded"),
    )
    result = install.uninstall()
    assert result["ok"] is True
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("no systemd user service" in str(step) for step in steps)


# --------------------------------------------------------------------------
# L4 — lingering, and the bus error that names its remedy.
# --------------------------------------------------------------------------


def test_install_enables_lingering_before_enabling_the_unit(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Order matters: without a user manager the enable itself fails."""
    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "unit.service")
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "bridge.log")
    monkeypatch.setattr(install, "health", lambda *a, **k: {"ok": True})
    order: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        order.append("linger" if "enable-linger" in cmd else " ".join(cmd[2:3]))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    result = install.install(4099)
    assert result["ok"] is True
    assert "linger" in order, "install must attempt loginctl enable-linger"
    assert order.index("linger") < order.index("enable")


def test_a_refused_linger_does_not_fail_the_install(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It can legitimately be refused; the install otherwise succeeded."""
    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "unit.service")
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "bridge.log")
    monkeypatch.setattr(install, "health", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(install, "enable_linger", lambda: False)
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    result = install.install(4099)
    assert result["ok"] is True
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("lingering" in str(step) for step in steps)


def test_the_bus_error_is_translated_into_the_linger_remedy() -> None:
    """Surfacing systemd's stderr verbatim was truthful but not actionable.

    Nothing in the product named ``loginctl enable-linger`` before this.
    """
    translated = install._translate_systemctl_error("Failed to connect to bus: No medium found")
    assert "loginctl enable-linger" in translated
    assert "No medium found" in translated, "keep the original cause too"


def test_an_unrelated_systemctl_error_is_passed_through_unchanged() -> None:
    """Do not attach the linger advice to failures it does not explain."""
    translated = install._translate_systemctl_error("Job for x.service failed")
    assert "loginctl enable-linger" not in translated


def test_enable_linger_is_absent_rather_than_raising_without_loginctl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert install.enable_linger() is False


# --------------------------------------------------------------------------
# L11 — the supervisor name is global per-uid, so it must follow the root.
# --------------------------------------------------------------------------


def test_the_default_config_root_keeps_the_historical_label_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BACKWARD COMPATIBILITY, and the sharp edge of this change.

    Every already-installed user's daemon is registered under exactly these
    names. If they moved, that daemon becomes an orphan: a running process the
    CLI can no longer stop, start or uninstall, with no way back short of
    hand-editing launchd/systemd. The default root must therefore be
    indistinguishable from the pre-change build.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
    # Point the config root at the uid's REAL default location. The suite's
    # autouse isolation redirects HOME to a tmp dir, which is itself a
    # non-default root — so without this the fixture, not the code, is what
    # makes the label differ, and the compatibility claim goes untested.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(install._default_config_root()))
    assert install.label() == "com.local-operator.browser"
    assert install.systemd_unit() == "local-operator-browser.service"


def test_the_default_label_is_anchored_on_the_uid_not_on_HOME(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The collision namespace is ``gui/<uid>``, which does not move with $HOME.

    Deriving "is this the default install?" from ``Path.home()`` would let an
    isolated ``HOME=/tmp/... lop browser install`` compare its root against its
    own home, conclude it IS the default, and reuse the real daemon's label —
    the exact collision this fixes.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert install.label() != "com.local-operator.browser"


def test_an_isolated_config_root_gets_its_own_label(isolated_root: Path) -> None:
    """Verified against launchd: bootout resolves a plist to the Label INSIDE it,
    so a same-label plist at another path evicts the incumbent. An isolated run
    killed the operator's live daemon on this machine before this fix."""
    assert install.label().startswith("com.local-operator.browser.")
    assert install.label() != "com.local-operator.browser"
    assert install.systemd_unit() != "local-operator-browser.service"
    assert install.systemd_unit().endswith(".service")


def test_two_different_isolated_roots_do_not_collide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "a"))
    (tmp_path / "a").mkdir()
    first = install.label()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "b"))
    (tmp_path / "b").mkdir()
    assert install.label() != first


def test_the_label_is_stable_across_equivalent_spellings_of_one_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two paths naming ONE directory must produce one daemon, not two.

    Through a real SYMLINK, which is what makes this a test of ``.resolve()``.
    An earlier version compared ``/tmp/x`` against ``/tmp/x/./`` and passed with
    ``.resolve()`` deleted, because ``pathlib`` collapses ``./`` in its own
    constructor (``str(Path("/tmp/x/./")) == "/tmp/x"``) — it named symlink
    canonicalisation and measured string normalisation ``Path`` did for free.
    A symlink survives that constructor, so only a real ``resolve()`` collapses
    it.
    """
    root = tmp_path / "root"
    root.mkdir()
    link = tmp_path / "link-to-root"
    link.symlink_to(root, target_is_directory=True)
    # Guard the guard: if these were already equal as strings the assertion
    # below would hold with no canonicalisation at all.
    assert str(link) != str(root)

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    through_real_path = install.label()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(link))
    assert install.label() == through_real_path


def test_the_digest_is_stable_across_processes(tmp_path: Path) -> None:
    """The label must survive a restart, so its digest cannot be salted.

    ``hash()`` is randomised per process by ``PYTHONHASHSEED``, so swapping
    sha256 for it would give the SAME process one stable label — passing every
    in-process assertion — while the next ``lop`` invocation computed a
    different one and lost track of the daemon it installed. Nothing else in
    the suite would catch that, so this pins the value across a real
    interpreter boundary rather than within one.
    """
    root = tmp_path / "stable-root"
    root.mkdir()
    program = (
        "import os, sys;"
        "sys.path.insert(0, os.environ['LO_REPO']);"
        "from local_operator.browser_bridge import install;"
        "print(install.label())"
    )
    env = {
        **os.environ,
        "LOCAL_OPERATOR_CONFIG_DIR": str(root),
        "LO_REPO": str(Path(install.__file__).resolve().parents[2]),
    }
    seen = set()
    for seed in ("0", "1", "12345"):
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            env={**env, "PYTHONHASHSEED": seed},
        )
        assert result.returncode == 0, result.stderr
        seen.add(result.stdout.strip())
    assert len(seen) == 1, f"label changed across PYTHONHASHSEED values: {seen}"
    assert seen.pop().startswith("com.local-operator.browser.")


def test_the_plist_and_unit_paths_follow_the_label(isolated_root: Path) -> None:
    assert install.plist_path().name == f"{install.label()}.plist"
    assert install.systemd_path().name == install.systemd_unit()


def test_the_rendered_plist_carries_this_roots_label(isolated_root: Path) -> None:
    """The Label INSIDE the plist is what launchd registers, so it is the one
    that must be per-root — the filename alone is not enough."""
    assert install.render_plist(4099)["Label"] == install.label()


def test_a_default_install_reports_no_orphan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default root's name did not change, so its install is adopted, not orphaned."""
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(install._default_config_root()))
    assert install.legacy_registration() is None


def test_an_isolated_root_names_an_older_builds_shared_registration(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MIGRATION: a pre-change build under this root wrote the shared name.

    An evidence-free file is NAMED, never claimed. It is not addressable by this
    build, so leaving it silent would present a running daemon nobody can stop
    as "nothing installed" — but claiming it on location alone is how a
    non-default root came to delete the default root's live LaunchAgent.
    """
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    (home / "Library" / "LaunchAgents" / f"{install.LABEL}.plist").write_text("x")
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    assert install.legacy_registration() is None, "no evidence means not ours to claim"
    reported = install.legacy_ambiguity()
    assert reported is not None and str(install.LABEL) in reported


def test_status_names_the_supervisor_and_root_it_reports_on(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two isolated daemons otherwise produce identical status output."""
    monkeypatch.setattr(install, "health", lambda *a, **k: None)
    result = install.status()
    assert result["supervisor"] == install.label() or result["supervisor"] == (
        install.systemd_unit()
    )
    assert result["config_root"] == str(isolated_root)


# --------------------------------------------------------------------------
# CLI edges: a non-zero exit must never be silent.
# --------------------------------------------------------------------------


def test_the_reported_supervisor_follows_the_capability_not_the_platform(
    monkeypatch: pytest.MonkeyPatch, isolated_root: Path
) -> None:
    """A8: the ``status`` field keyed on ``sys.platform`` while the rest of the
    module asks the binary — so a darwin with no ``launchctl`` reported a launchd
    label and a systemd-less Linux reported a unit, both registrations that
    cannot exist.

    Driven through ``status()``, the consumer, and not through the helper: a
    test of the helper alone stays green when the payload keeps its own
    platform branch, which is the defect.
    """
    monkeypatch.setattr(install, "health", lambda *a, **k: None)

    monkeypatch.setattr(install, "_supervisor", lambda: None)
    assert (
        install.status()["supervisor"] == "none"
    ), "a launchd label was named for a host with no launchctl"

    monkeypatch.setattr(install, "_supervisor", lambda: install.supervisors.SCHTASKS)
    assert install.status()["supervisor"] == install.task_name()

    monkeypatch.setattr(install, "_supervisor", lambda: install.supervisors.SYSTEMCTL)
    assert install.status()["supervisor"] == install.systemd_unit()


def test_uninstall_carries_an_error_string_for_the_cli_to_print(
    linux_without_systemd: None,
) -> None:
    """The no-supervisor case produces no steps, so without this the CLI
    exited 1 having printed nothing at all."""
    result = install.uninstall()
    assert result["ok"] is False
    assert str(result.get("error", "")).strip(), "a failed uninstall must say why"


# --------------------------------------------------------------------------
# A1 — a config root that INHERITS a pre-per-root build's registration.
#
# `LOCAL_OPERATOR_CONFIG_DIR` is a documented setting, and a `$HOME` that
# differs from the passwd home suffixes the label too. For those users the
# released build registered the DEFAULT name while this build looks for a
# suffixed one, so every entry point has to resolve the inherited one or it
# reports a success it did not achieve.
# --------------------------------------------------------------------------


@pytest.fixture
def inherited_darwin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path) -> Path:
    """A CLAIMABLE legacy plist: written as a released build writes it, carrying
    the evidence that makes it provably this root's.

    ``StandardOutPath`` is what the released ``render_plist`` records
    (``str(log_path())`` — verified against v0.51.14) and it is the ownership
    evidence, because it derives from the CONFIG ROOT: a plist written under a
    different root records a different path. The default root's directory is
    deliberately absent, since while it exists the shared-name registration may
    be the default install's and is refused. Both conditions have their own
    negative tests below.
    """
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    # THIS TMPDIR IS THE REAL HOME for this fixture, and the launchd-level view
    # has to agree with the installer's own: the verbs now apply
    # `launchd.is_own_plist` to the pair they address (round 2, R-8), and a
    # fixture whose `HOME` is a tmpdir would otherwise be refused before any
    # call — which would make adoption untestable rather than guarded.
    monkeypatch.setattr(install.launchd, "real_home", lambda: home)
    legacy = home / "Library" / "LaunchAgents" / f"{install.LABEL}.plist"
    legacy.write_bytes(
        plistlib.dumps({"Label": install.LABEL, "StandardOutPath": str(install.log_path())})
    )
    return legacy


def test_uninstall_removes_the_registration_an_older_build_left(
    inherited_darwin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduced before this fix: ``{'ok': True, 'steps': ['no LaunchAgent was
    installed']}`` while the plist stayed on disk and its daemon kept running —
    the same false success ``uninstall`` exists to prevent."""
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *a: calls.append(a) or subprocess.CompletedProcess(list(a), 0, "", ""),
    )
    result = install.uninstall()
    assert result["ok"] is True
    assert not inherited_darwin.exists(), "the inherited plist must actually be removed"
    assert any(a[0] == "bootout" and str(inherited_darwin) in a[-1] for a in calls)
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("older build" in str(step) for step in steps)


def test_uninstall_does_not_claim_a_removal_it_did_not_make(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No own install and nothing inherited: still says so plainly."""
    home = tmp_path / "empty-home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )
    result = install.uninstall()
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("no LaunchAgent was installed" in str(step) for step in steps)
    assert not any("older build" in str(step) for step in steps)


def test_status_counts_an_inherited_registration_as_installed(
    inherited_darwin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "installed: no" beside a running daemon sends the user to reinstall on
    top of what they already have."""
    monkeypatch.setattr(install, "health", lambda *a, **k: None)
    result = install.status()
    assert result["installed"] is True
    assert result["legacy_registration"] == str(inherited_darwin)


def test_status_reports_no_legacy_registration_for_a_default_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default root is adopted, never orphaned, so nothing to report."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(install._default_config_root()))
    monkeypatch.setattr(install, "health", lambda *a, **k: None)
    assert install.status()["legacy_registration"] is None


@pytest.mark.parametrize("action", ["start", "stop", "restart"])
def test_service_action_targets_the_inherited_label(
    action: str, inherited_darwin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise start/stop/restart address a service that was never registered
    while the real daemon keeps running."""
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *a: calls.append(a) or subprocess.CompletedProcess(list(a), 0, "", ""),
    )
    install.service_action(action)
    targets = [a[-1] for a in calls]
    assert any(t.endswith(f"/{install.LABEL}") or t == str(inherited_darwin) for t in targets)
    assert not any(install.label() in t for t in targets), "must not use the suffixed name"


def test_an_own_registration_wins_over_an_inherited_one(
    inherited_darwin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adoption is only for a root with no install of its own."""
    install.plist_path().write_bytes(b"<plist>this root</plist>")
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *a: calls.append(a) or subprocess.CompletedProcess(list(a), 0, "", ""),
    )
    install.service_action("start")
    assert any(install.label() in a[-1] for a in calls)


def test_a_redirected_home_never_adopts_the_passwd_homes_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """THE A3 GUARD. An isolated root must not claim another root's supervisor.

    ``HOME=/tmp/... LOCAL_OPERATOR_CONFIG_DIR=...`` is the isolation AGENTS.md
    prescribes for any bridge work. An earlier version of this fix also searched
    the passwd home, so that pattern resolved the OPERATOR's live plist; the
    isolated root has no install of its own, so it was ADOPTED and would then be
    booted out, unlinked and SIGTERM'd. The fake passwd-home plist must satisfy
    the other ownership checks: valid matching-log evidence and no default-root
    directory. A malformed or no-log fixture is rejected by the evidence guard
    even if HOME discovery widens, so it cannot test this boundary.

    The lookup is HOME-keyed on purpose ("did MY predecessor write this?"),
    unlike ``_default_config_root``, which is UID-keyed ("does this root own the
    default NAME?"). A registration under a different ``$HOME`` belongs to a
    different run.

    Uses a FAKE passwd home: this must never depend on, or touch, the real one.
    """
    passwd_home = tmp_path / "passwd-home"
    (passwd_home / "Library" / "LaunchAgents").mkdir(parents=True)
    other_root_plist = passwd_home / "Library" / "LaunchAgents" / f"{install.LABEL}.plist"
    other_root_plist.write_bytes(
        plistlib.dumps({"Label": install.LABEL, "StandardOutPath": str(install.log_path())})
    )
    original_plist = other_root_plist.read_bytes()
    redirected = tmp_path / "redirected-home"
    (redirected / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: redirected))
    monkeypatch.setattr(install, "_passwd_home", lambda: passwd_home)

    # Isolate the discovery boundary: none of the later checks may reject this
    # candidate and conceal a passwd-home fallback regression.
    assert not install._default_config_root().exists()
    assert not install._own_registration_exists()
    recorded = install._recorded_log_path(other_root_plist)
    assert recorded is not None
    assert install._canonical(recorded) == install._canonical(install.log_path())
    assert install.legacy_registration() is None, "must not resolve another HOME's plist"

    # And the consequences, not merely the lookup: nothing may target or delete
    # a registration this root does not own.
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *a: calls.append(a) or subprocess.CompletedProcess(list(a), 0, "", ""),
    )
    install.uninstall()
    assert (
        other_root_plist.read_bytes() == original_plist
    ), "uninstall must preserve another root's plist byte-for-byte"
    install.service_action("stop")
    assert not any(str(other_root_plist) in c[-1] for c in calls)
    assert not any(
        c[-1].endswith(f"/{install.LABEL}") for c in calls
    ), "must not address the default label it does not own"


def test_the_legacy_unit_is_resolved_on_linux_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """A JOURNAL-ONLY legacy unit is never auto-adopted, on name alone.

    This is the Linux case that has no macOS twin. The released
    ``render_systemd`` emitted ``ExecStart`` only — no ``StandardOutput=`` —
    so every unit written before this build carries NO ownership evidence at
    all, and its output went to the journal. Adopting one because its NAME
    matches is precisely the reasoning that let a root claim another root's
    supervisor, so it is refused and reported instead.
    """
    home = tmp_path / "linux-home"
    unit_dir = home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    legacy = unit_dir / install.SYSTEMD_UNIT
    # Exactly what v0.51.14's render_systemd produced.
    legacy.write_text(
        "[Unit]\nDescription=Local Operator browser bridge\n\n"
        "[Service]\nExecStart=/usr/bin/python -m local_operator.browser_bridge.daemon\n"
        "Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)

    assert install.legacy_registration() is None, "journal-only unit carries no evidence"
    reported = install.legacy_ambiguity()
    assert reported is not None and "journal" in reported

    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    install.service_action("start")
    # Never addresses the legacy unit name it cannot prove is its own.
    assert not any(install.SYSTEMD_UNIT in c and install.systemd_unit() not in c for c in calls)
    install.uninstall()
    assert legacy.exists(), "an unattributable unit must not be deleted"


# --------------------------------------------------------------------------
# A4 — the systemd half of the inherited-registration handling.
#
# On a PR whose whole purpose is the Linux path, this branch was unguarded:
# deleting it entirely, and separately swapping its by-unit-name disable for
# the suffixed name, both left 187 tests green.
# --------------------------------------------------------------------------


@pytest.fixture
def inherited_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path) -> Path:
    """A CLAIMABLE legacy unit: carrying the ``StandardOutput=append:`` line that
    is the only ownership evidence a unit can hold.

    Note what this fixture implies about the Linux upgrade path, which is
    covered by its own test below: the RELEASED ``render_systemd`` emitted
    ``ExecStart`` only, so a unit from any build before this one is journal-only
    and carries NO evidence. Those are never auto-adopted; this fixture
    represents a unit written by a build new enough to record the destination
    (systemd >= 240).
    """
    home = tmp_path / "linux-home"
    (home / ".config" / "systemd" / "user").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    legacy = home / ".config" / "systemd" / "user" / install.SYSTEMD_UNIT
    legacy.write_text(
        "[Service]\nExecStart=/bin/true\n" f"StandardOutput=append:{install.log_path()}\n",
        encoding="utf-8",
    )
    return legacy


def _systemctl_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Record every ``systemctl`` argv without running one."""
    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", fake_run)
    return calls


def test_uninstall_removes_the_systemd_unit_an_older_build_left(
    inherited_linux: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Linux twin of the launchd case: the file must actually go, and the
    step must say so, or `uninstall` reports a success it did not achieve."""
    _systemctl_spy(monkeypatch)
    result = install.uninstall()
    assert not inherited_linux.exists(), "the inherited unit file must be removed"
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("older build" in str(step) for step in steps)


def test_uninstall_disables_the_legacy_unit_by_its_own_name(
    inherited_linux: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """systemd addresses units by NAME, so disabling the suffixed name leaves the
    legacy unit enabled and its daemon running — deleting the file alone does not
    stop it. Swapping this for ``systemd_unit()`` previously passed every test."""
    calls = _systemctl_spy(monkeypatch)
    install.uninstall()
    disables = [c for c in calls if "disable" in c]
    assert any(
        install.SYSTEMD_UNIT in c for c in disables
    ), f"no disable targeted the legacy unit name; saw {disables}"


def test_uninstall_leaves_no_systemd_unit_untouched_when_nothing_was_inherited(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The mirror of the above: with nothing inherited, the legacy name is never
    disabled — otherwise this would disable a unit belonging to someone else."""
    home = tmp_path / "bare-home"
    (home / ".config" / "systemd" / "user").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    calls = _systemctl_spy(monkeypatch)
    install.uninstall()
    assert not any(install.SYSTEMD_UNIT in c and install.systemd_unit() not in c for c in calls)


# --------------------------------------------------------------------------
# Q1/Q2 — ownership must be PROVEN before a legacy registration is claimed.
#
# QA hit Q1 for real: from a non-default config root, `uninstall` deleted the
# operator's live default-root LaunchAgent (restored byte-for-byte). On a user's
# machine that takes RunAtLoad/KeepAlive with it, so the bridge never returns
# after a reboot — while `uninstall` reports success.
# --------------------------------------------------------------------------


def _plant(home: Path, *, log_path: str | None) -> Path:
    """A default-named plist, optionally carrying ownership evidence."""
    (home / "Library" / "LaunchAgents").mkdir(parents=True, exist_ok=True)
    body: dict[str, object] = {"Label": install.LABEL}
    if log_path is not None:
        body["StandardOutPath"] = log_path
    target = home / "Library" / "LaunchAgents" / f"{install.LABEL}.plist"
    target.write_bytes(plistlib.dumps(body))
    return target


def test_a_non_default_root_never_claims_the_default_roots_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """Q1. While the default root exists, the shared-name file may be its live
    install, so no other root may claim — or delete — it."""
    home = tmp_path / "home"
    (home / ".local-operator").mkdir(parents=True)  # the default root, present
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    # Evidence that would otherwise satisfy ownership: still refused.
    live = _plant(home, log_path=str(install.log_path()))
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )

    assert install.legacy_registration() is None
    result = install.uninstall()
    assert live.exists(), "must never delete the default root's registration"
    assert result.get("warning"), "and must say what it found and left"


def test_a_registration_written_by_another_root_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """Ownership is decided by recorded evidence, not by location."""
    home = tmp_path / "home"
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    other = _plant(home, log_path="/some/other/root/logs/browser-bridge.log")
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )

    assert install.legacy_registration() is None
    install.uninstall()
    assert other.exists()
    reported = install.legacy_ambiguity()
    assert reported is not None and "different config root" in reported


def test_ownership_evidence_is_compared_canonically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """A symlinked or dot-segmented spelling of ONE path is the same path.

    Without canonicalisation a genuine owner is refused on macOS, where
    ``/tmp`` is a symlink to ``/private/tmp`` — the recorded string and the
    computed one then differ while naming one file.
    """
    home = tmp_path / "home"
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    # A real symlink, since `Path` collapses `./` in its own constructor and
    # would make this pass without any canonicalisation at all.
    real_logs = install.log_path().parent
    real_logs.mkdir(parents=True, exist_ok=True)
    link = tmp_path / "logs-via-symlink"
    link.symlink_to(real_logs, target_is_directory=True)
    through_link = str(link / install.log_path().name)
    assert through_link != str(install.log_path())
    _plant(home, log_path=through_link)
    assert install.legacy_registration() is not None


def test_this_roots_own_registration_takes_precedence(
    inherited_darwin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q2. With an own install present, uninstall removes ITS registration and
    leaves the other one alone — uninstalling root A must not take down root B."""
    install.plist_path().write_bytes(plistlib.dumps({"Label": install.label()}))
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )
    result = install.uninstall()
    assert inherited_darwin.exists(), "must not remove a registration it does not own"
    assert not install.plist_path().exists(), "must remove its own"
    assert result.get("warning"), "and must name what it left"


def test_an_unclaimable_registration_is_reported_not_silently_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """Unknown ownership must reach the user, never collapse into the
    'no LaunchAgent was installed' success that hides it."""
    home = tmp_path / "home"
    (home / ".local-operator").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(install, "_passwd_home", lambda: home)
    _plant(home, log_path=str(install.log_path()))
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )
    monkeypatch.setattr(install, "health", lambda *a, **k: None)

    warning = install.uninstall().get("warning")
    assert warning is not None and str(install.LABEL) in str(warning)
    assert install.status()["legacy_ambiguity"] is not None


def test_ambiguous_uninstall_advice_preserves_configuration_and_sessions(
    inherited_darwin: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A5: removing persistent user data is not a remedy for an ambiguous job.

    Exercise the printed CLI warning, not only the helper's return value. The
    ownership heuristic must still refuse, but its advice must concern only the
    named supervisor registration, never the retained config/session root.
    """
    from argparse import Namespace

    from local_operator.cli import browser_command

    default_root = install._default_config_root()
    default_root.mkdir()
    transcript = default_root / "sessions" / "synthetic" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text('{"synthetic": true}\n', encoding="utf-8")
    original = inherited_darwin.read_bytes()
    monkeypatch.setattr(
        install, "_launchctl", lambda *a: subprocess.CompletedProcess(list(a), 0, "", "")
    )

    # Preserve the previously approved return contract; this change is advice
    # only, not a redesign of ambiguity handling.
    assert browser_command(Namespace(browser_command="uninstall", purge=False)) == 0
    output = capsys.readouterr().out
    assert str(inherited_darwin) in output
    assert "remove that config root" not in output
    assert "confirm ownership" in output
    assert "Keep all configuration and session data" in output
    assert inherited_darwin.read_bytes() == original
    assert transcript.read_text(encoding="utf-8") == '{"synthetic": true}\n'


# ---------------------------------------------------------------------------
# The Windows arm (A1/A8)
#
# This module was the ONLY daemon with platform-correct supervisor discovery,
# and it still had no Windows arm: `install()` returned NO_SUPERVISOR_ERROR and
# nothing anywhere in the repo attempted task scheduling. The task is registered
# through fakes here; whether a real Task Scheduler accepts the XML is stated as
# unproven in the PR rather than implied.
# ---------------------------------------------------------------------------


class _Recorded(TypedDict):
    """What ``_task_arm``'s fakes saw, typed so the assertions can read it.

    A plain ``dict`` left the two lists opaque, so every ``recorded[...]``
    below indexed an ``object``; the tuple shapes are what these tests unpack
    and compare, so they are stated here rather than re-narrowed per assertion.
    """

    created: list[tuple[str, str]]
    runs: list[tuple[str, ...]]


def _task_arm(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    create: tuple[bool, str] = (True, "ok"),
) -> _Recorded:
    """Drive the Windows arm with fakes; `root` is this install's config root.

    The root comes through ``LOCAL_OPERATOR_CONFIG_DIR`` rather than through a
    patched ``config_dir``, because the TASK NAME is derived from the same root
    (see ``task_name``) and that derivation reads ``paths.config_dir()``.
    """
    recorded: _Recorded = {"created": [], "runs": []}
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(install, "_supervisor", lambda: "schtasks")

    def fake_create(name: str, xml: str) -> tuple[bool, str]:
        recorded["created"].append((name, xml))
        return create

    monkeypatch.setattr(supervisors, "create_task", fake_create)
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kw: recorded["runs"].append(args)
        or subprocess.CompletedProcess(list(args), 0, "", ""),
    )
    monkeypatch.setattr(supervisors, "task_state", lambda _name: (True, True, "Running"))
    return recorded


def test_install_registers_a_task_with_the_root_in_its_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Per-root NAMING, because the user's task folder is a global namespace."""
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "bridge.log")
    monkeypatch.setattr(install, "health", lambda port=None, timeout=3.0: {"ok": True})
    recorded = _task_arm(monkeypatch, tmp_path / "isolated")

    result = install.install(4099)

    assert result["ok"] is True, result
    name, xml = recorded["created"][0]
    assert name.startswith(install.TASK_NAME)
    assert name != install.TASK_NAME, "an isolated root took the default root's task name"
    assert "local_operator.browser_bridge.daemon" in xml
    assert "4099" in xml
    assert ("/Run", "/TN", name) in recorded["runs"]


def test_a_refused_registration_is_reported_verbatim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "bridge.log")
    _task_arm(monkeypatch, tmp_path / "isolated", create=(False, "ERROR: Access is denied."))

    result = install.install(4099)

    assert result["ok"] is False
    assert "Access is denied." in str(result["error"])


def test_service_action_maps_onto_schtasks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(supervisors, "_on_windows", lambda: False, raising=False)
    recorded = _task_arm(monkeypatch, tmp_path / "isolated")

    assert install.service_action("restart")["ok"] is True
    assert [call[0] for call in recorded["runs"]] == ["/End", "/Run"]
    assert install.service_action("stop")["ok"] is True


def test_the_registration_question_is_asked_of_the_task_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _task_arm(monkeypatch, tmp_path / "isolated")
    assert install._own_registration_exists() is True
    monkeypatch.setattr(supervisors, "task_state", lambda _name: (False, False, "not found"))
    assert install._own_registration_exists() is False


def test_the_legacy_registration_is_empty_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There was no pre-per-root Windows build, so there is nothing to adopt."""
    monkeypatch.setattr(install.sys, "platform", "win32")

    assert install._legacy_path() is None


# --------------------------------------------------------------------------
# An install that would change nothing must do nothing.
#
# See the mobile installer's twin cells for the full rationale: an
# unconditional plist rewrite plus a bootout/bootstrap is exactly the pair of
# signals an EDR reads as "Persistence: launchd job / plist file modification"
# (MITRE T1543.001), and the bridge's plist path is stable, so a re-run usually
# renders identical bytes.
# --------------------------------------------------------------------------


class _LaunchctlRig:
    """`install()` with everything outside itself faked, and the calls recorded.

    ``job_running`` is faked rather than exercised because the browser derives
    its label PER CONFIG ROOT (a sandbox gets a suffixed label, so this arm can
    never address the operator's bridge — unlike the mobile and tunnel arms,
    whose labels are fixed constants). The identity guard those two need is
    pinned at the launchd level and by the mobile installer's own sandbox cell.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.plist = tmp_path / "com.local-operator.browser.plist"
        self.calls: list[list[str]] = []
        self.running = True
        self.answering = True
        monkeypatch.setattr(install, "plist_path", lambda: self.plist)
        monkeypatch.setattr(install, "log_path", lambda: tmp_path / "log" / "browser.log")
        monkeypatch.setattr(install, "_supervisor", lambda: "launchctl")
        monkeypatch.setattr(install, "legacy_registration", lambda: None)
        # ANSWERING is part of the skip decision (round 1, R-5/Q-1): a job
        # launchd holds a live pid for but that no longer answers must not be
        # left as it is, which is what liveness alone did.
        monkeypatch.setattr(
            install, "health", lambda *a, **k: {"ok": True} if self.answering else None
        )
        monkeypatch.setattr(install, "_launchctl", self._launchctl)
        # The pid launchd publishes (`None` = not running); a kickstart respawns
        # the job under a new one, which is what confirms a build restart.
        self.pid = 4242
        monkeypatch.setattr(
            install.launchd, "job_pid", lambda **kwargs: self.pid if self.running else None
        )
        monkeypatch.setattr(install.launchd, "kickstart", self._kickstart)

    def _launchctl(self, *cmd: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        return subprocess.CompletedProcess(list(cmd), 0, "pid = 4242", "")

    def _kickstart(self, **kwargs: object) -> bool:
        self.calls.append(["kickstart", "-k", str(kwargs.get("label"))])
        self.answering = True  # the restart brought it back
        self.pid += 1
        return True

    def write_current_plist(self, port: int) -> None:
        self.plist.parent.mkdir(parents=True, exist_ok=True)
        self.plist.write_bytes(plistlib.dumps(install.render_plist(port)))


def test_a_loaded_but_wedged_bridge_is_repaired_not_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R-5/Q-1: a pid that no longer answers is not a reason to leave it alone.

    Liveness alone skipped this state, and the install then failed its own
    health check — the wedged bridge the old unconditional reload used to repair
    as a side effect. The gate is now liveness AND serving, the mobile twin's
    shape; the plist is still not rewritten, because the file is correct.
    """
    rig = _LaunchctlRig(monkeypatch, tmp_path)
    rig.write_current_plist(4099)
    rig.answering = False
    before = rig.plist.stat().st_mtime_ns

    result = install.install(4099)

    assert result["ok"] is True, result
    assert rig.plist.stat().st_mtime_ns == before, "the plist was already correct"
    assert [call[:2] for call in rig.calls] == [["kickstart", "-k"]], rig.calls
    steps = result["steps"]
    assert isinstance(steps, list)
    assert not any("left it loaded" in step for step in steps), steps


def test_install_skips_a_plist_that_already_says_what_it_would_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Equal content and a live job: no write, NO launchctl call, no false claim."""
    rig = _LaunchctlRig(monkeypatch, tmp_path)
    rig.write_current_plist(4099)
    before = rig.plist.stat().st_mtime_ns
    _running_build(monkeypatch, stale=None, verdict=False)

    result = install.install(4099)

    assert result["ok"] is True
    assert rig.plist.stat().st_mtime_ns == before, "the plist was rewritten"
    assert rig.calls == [], f"install reached launchctl for no reason: {rig.calls}"
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("already current" in step for step in steps), steps
    assert not any(
        "loaded the LaunchAgent" in step for step in steps
    ), "an install that skipped the load must not report one"


def _running_build(
    monkeypatch: pytest.MonkeyPatch, *, stale: Path | None, verdict: bool | None
) -> None:
    """Pin the running pid's build: the repair's reader and the tri-state together."""
    from local_operator import update

    monkeypatch.setattr(update, "stale_generation_of_process", lambda pid: stale)
    monkeypatch.setattr(update, "generation_staleness_of_process", lambda pid: verdict)


def test_a_current_plist_over_a_stale_build_restarts_the_bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The mobile/tunnel field finding (2026-11-18), on the bridge's twin branch.

    A byte-identical plist (it names the shim) over a bridge still running the
    OLD build used to read "already current". A PROVEN stale build is kicked
    and confirmed by a new pid.
    """
    rig = _LaunchctlRig(monkeypatch, tmp_path)
    rig.write_current_plist(4099)
    _running_build(monkeypatch, stale=Path("/gen/20261113T090000Z-oldbuild"), verdict=True)

    result = install.install(4099)

    assert result["ok"] is True, result
    assert [call[:2] for call in rig.calls] == [["kickstart", "-k"]], rig.calls
    assert rig.pid == 4243
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("20261113T090000Z-oldbuild" in step for step in steps), steps
    assert not any("already current and running" in step for step in steps), steps


def test_an_unconfirmed_bridge_build_is_named_not_bounced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unreadable build: no restart on a guess, and no "already current" either."""
    rig = _LaunchctlRig(monkeypatch, tmp_path)
    rig.write_current_plist(4099)
    _running_build(monkeypatch, stale=None, verdict=None)

    result = install.install(4099)

    assert result["ok"] is True, result
    assert rig.calls == [], rig.calls
    steps = result["steps"]
    assert isinstance(steps, list)
    assert any("lop browser restart" in step for step in steps), steps
    assert not any("already current and running" in step for step in steps), steps


def test_install_still_writes_and_reloads_a_changed_plist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A plist from an older build is still replaced and reloaded."""
    rig = _LaunchctlRig(monkeypatch, tmp_path)
    rig.write_current_plist(4098)
    reloads: list[Path] = []

    def fake_reload(**kwargs: object) -> install.launchd.JobReload:
        reloads.append(kwargs["path"])  # type: ignore[arg-type]
        return install.launchd.JobReload(label=str(kwargs["label"]), outcome="reloaded")

    monkeypatch.setattr(install.launchd, "reload_job", fake_reload)

    result = install.install(4099)

    assert result["ok"] is True
    assert plistlib.loads(rig.plist.read_bytes()) == install.render_plist(4099)
    assert reloads == [rig.plist], "a changed plist must still be reloaded"
    steps = result["steps"]
    assert isinstance(steps, list)
    assert not any("already current" in step for step in steps), steps


@pytest.mark.parametrize("action", ["start", "stop", "restart"])
def test_the_verbs_refuse_a_redirected_home(
    action: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_root: Path
) -> None:
    """R-8: every launchd verb is guarded, not only the adopted branch.

    ``label()`` already carries a per-root digest, so a redirected ``HOME``
    cannot NAME the operator's bridge; this pins the half that matters when the
    name is right anyway — an adopted registration addresses the unsuffixed
    ``LABEL`` — by leaving the launchd-level passwd home at the operator's while
    ``Path.home`` is a tmpdir. Nothing may be addressed at all.
    """
    home = tmp_path / "redirected"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    monkeypatch.setattr(install.sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        install,
        "_launchctl",
        lambda *a: calls.append(a) or subprocess.CompletedProcess(list(a), 0, "", ""),
    )

    result = install.service_action(action)

    assert result["ok"] is False, result
    assert calls == [], f"a redirected home reached launchd: {calls}"
    assert "not the LaunchAgent the real home owns" in str(result["error"])


# --------------------------------------------------------------------------
# Running build on Linux (review R1-1/R1-2, 2026-11-18): `enable --now` does
# not restart a running unit, so the install asks the running build.
# --------------------------------------------------------------------------


def _linux_build_rig(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, check: object
) -> list[dict[str, object]]:
    from local_operator import update

    monkeypatch.setattr(install, "systemd_path", lambda: tmp_path / "unit.service")
    monkeypatch.setattr(install, "log_path", lambda: tmp_path / "bridge.log")
    monkeypatch.setattr(install, "health", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(install, "enable_linger", lambda: True)
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    asked: list[dict[str, object]] = []

    def build_line(**kwargs: object) -> object:
        asked.append(kwargs)
        return check

    monkeypatch.setattr(update, "systemd_install_build_line", build_line)
    return asked


def test_linux_unknown_build_is_named_not_bounced(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator import launchd

    check = launchd.InstallBuildCheck(kind="unconfirmed", recovery="lop browser restart")
    asked = _linux_build_rig(monkeypatch, tmp_path, check)

    result = install.install(4099)

    assert result["ok"] is True, result
    assert asked[0]["restart_when_unproven"] is False
    assert asked[0]["recovery"] == "lop browser restart"
    steps = result["steps"]
    assert isinstance(steps, list)
    assert check.step() in steps
    assert "lop browser restart" in check.step()


def test_linux_failed_build_restart_fails_the_install(
    linux: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator import launchd

    check = launchd.InstallBuildCheck(kind="failed", recovery="lop browser restart")
    _linux_build_rig(monkeypatch, tmp_path, check)

    result = install.install(4099)

    assert result["ok"] is False
    assert result["error"] == check.step()


# ---------------------------------------------------------------------------
# Windows Task Scheduler verified restart / stop / uninstall (#6084)
# ---------------------------------------------------------------------------


@pytest.fixture
def win_bridge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeWindowsHost:
    root = tmp_path / "isolated"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(install, "_supervisor", lambda: "schtasks")
    log_file = tmp_path / "browser-bridge.log"
    record = tmp_path / "browser-bridge-task.xml"
    record.write_text(
        f"<Arguments>-m local_operator.browser_bridge.daemon --port {install.DEFAULT_PORT}"
        "</Arguments>",
        encoding="utf-8",
    )
    monkeypatch.setattr(install, "log_path", lambda: log_file)
    monkeypatch.setattr(install, "task_record_path", lambda: record)

    host = FakeWindowsHost(
        module="local_operator.browser_bridge.daemon",
        task_name=install.task_name(),
        port=install.DEFAULT_PORT,
        log_path=str(log_file),
    )
    host.install(monkeypatch)
    return host


def test_bridge_windows_restart_replaces_orphaned_child(win_bridge: FakeWindowsHost) -> None:
    win_bridge.add_running_daemon(pid=500, cmd_pid=490)

    result = install.service_action("restart")

    assert result["ok"] is True, result
    assert 500 not in win_bridge.processes
    assert win_bridge.live_daemon_pids() and 500 not in win_bridge.live_daemon_pids()
    assert win_bridge.old_alive_at_run == [False]
    assert win_bridge.last_task_result != 1


def test_bridge_windows_restart_failure_is_not_reported_ok(win_bridge: FakeWindowsHost) -> None:
    win_bridge.add_running_daemon(pid=500, cmd_pid=490)
    win_bridge.run_mode = "exit_one"

    result = install.service_action("restart")

    assert result["ok"] is False
    assert "LastTaskResult=1" in str(result["error"])


def test_bridge_windows_restart_fails_when_child_survives(win_bridge: FakeWindowsHost) -> None:
    win_bridge.add_running_daemon(pid=500, cmd_pid=490)
    win_bridge.unkillable_pids.add(500)

    result = install.service_action("restart")

    assert result["ok"] is False
    assert "/Run" not in win_bridge.schtasks_verbs


def test_bridge_windows_uninstall_stops_child_before_deleting_task(
    win_bridge: FakeWindowsHost,
) -> None:
    win_bridge.add_running_daemon(pid=500, cmd_pid=490)

    result = install.uninstall()

    assert result["ok"] is True, result
    assert 500 not in win_bridge.processes, "uninstall left an orphaned bridge daemon running"
    assert win_bridge.task_registered is False
    assert win_bridge.old_alive_at_delete == [False]


def test_bridge_windows_uninstall_fails_cleanly_when_child_will_not_die(
    win_bridge: FakeWindowsHost,
) -> None:
    win_bridge.add_running_daemon(pid=500, cmd_pid=490)
    win_bridge.unkillable_pids.add(500)

    result = install.uninstall()

    assert result["ok"] is False
    assert win_bridge.task_registered is True
    assert "/Delete" not in win_bridge.schtasks_verbs
