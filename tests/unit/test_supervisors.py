"""The shared supervisor layer: what it discovers, what it renders, what it refuses.

Every one of these defects was a CRASH or a SILENT no-op on a platform other
than macOS, so the tests are written to fail on the unfixed code:
``supervisors`` did not exist, ``browser_bridge`` discovered its supervisor with
its own copy, and ``mobile``/``wakes``/``tunnels`` had none at all — a Linux
without systemd raised ``FileNotFoundError: 'launchctl'``/``'systemctl'`` out of
the CLI and Windows raised ``AttributeError: module 'os' has no attribute
'getuid'``.

The Windows arm is the one thing here that CANNOT be settled on this host: there
is no Task Scheduler to register against. What is asserted is everything that is
decidable — the XML is well formed, carries the right triggers, restarts on
failure, records the store, and redirects the daemon's output — while the
PLACEMENT (``schtasks /Create /XML``) is exercised through a fake runner and
reported as unproven-on-Windows rather than implied.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from local_operator import supervisors
from tests.unit.schtasks_fake import FakeWindowsHost

_NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"


def _completed(args: list[str], code: int = 0, stdout: str = "", stderr: str = "") -> object:
    return subprocess.CompletedProcess(args, code, stdout, stderr)


# ---------------------------------------------------------------------------
# Discovery: a platform is not a capability
# ---------------------------------------------------------------------------


def test_no_supervisor_is_reported_rather_than_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux without systemd is a machine with no supervisor, not a crash.

    The failure this prevents, reproduced before the fix: ``subprocess.run``
    suppresses a non-zero exit but NOT ``FileNotFoundError`` for an absent
    executable, so every unguarded entry point raised out of the CLI.
    """
    monkeypatch.setattr(supervisors.shutil, "which", lambda _name: None)

    assert supervisors.supervisor() is None


def test_the_supervisor_is_chosen_by_binary_not_by_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(supervisors.sys, "platform", "linux")
    monkeypatch.setattr(supervisors.os, "name", "nt")
    # A Windows with schtasks present, whatever sys.platform says.
    monkeypatch.setattr(
        supervisors.shutil,
        "which",
        lambda name: "/usr/bin/schtasks" if name == "schtasks" else None,
    )

    assert supervisors.supervisor() == "schtasks"


def test_linux_with_a_systemctl_is_systemctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisors.sys, "platform", "linux")
    monkeypatch.setattr(supervisors.shutil, "which", lambda name: f"/usr/bin/{name}")

    assert supervisors.supervisor() == "systemctl"


def test_the_refusal_names_every_supervisor_and_the_foreground_command() -> None:
    """The message is the deliverable on a platform with no supervisor."""
    message = supervisors.no_supervisor_error("lop mobile serve")

    assert "launchctl" in message
    assert "systemctl --user" in message
    assert "schtasks" in message
    assert "`lop mobile serve`" in message


# ---------------------------------------------------------------------------
# The addressability guards: the guard is what keeps a test off a live session
# ---------------------------------------------------------------------------


def test_a_redirected_home_is_not_addressable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Identity, not location: the live user manager is keyed by uid.

    ``systemctl --user`` reaches the CALLING user's instance whatever ``$HOME``
    says, so the file half of an install may run under a redirected home while
    the half that loads a unit must refuse. Same guard, same incident, as the
    LaunchAgent plist (a stray unit pointed at a pytest tmpdir).
    """
    import pwd

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    assert supervisors.systemd_unit_is_addressable("local-operator-mobile.service") is False
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: real_home))
    assert supervisors.systemd_unit_is_addressable("local-operator-mobile.service") is True


def test_a_path_inside_the_real_home_is_still_not_the_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The round-1 escape: a redirected home INSIDE the real one.

    A containment test accepts ``$HOME/tmp-pytest-sandbox/home``; the identity
    test this is must not, or the guard fails open on exactly the sandbox shape
    AGENTS.md prescribes.
    """
    import pwd

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setattr(
        Path, "home", classmethod(lambda cls: real_home / "tmp-pytest-sandbox" / "h")
    )

    assert supervisors.systemd_unit_is_addressable("local-operator-wakes.service") is False


def test_a_config_dir_outside_the_real_home_never_gets_a_unit(
    tmp_path: Path,
) -> None:
    assert supervisors.config_lives_in_real_home(tmp_path / "sandbox") is False


def test_the_windows_task_guard_refuses_off_windows() -> None:
    """False elsewhere is the answer that keeps ``schtasks`` unreachable there."""
    assert supervisors.task_scheduler_is_addressable(Path("/tmp/x")) is False


# ---------------------------------------------------------------------------
# systemd rendering
# ---------------------------------------------------------------------------


def test_a_unit_finds_user_local_uv_under_the_managers_sparse_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """systemd's sparse default PATH must not hide a uv installed for the user.

    The measured clean-node incident: the relay unit inherited
    ``/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin`` and the update could
    not find ``~/.local/bin/uv``. The fixture is a real executable under a
    HOME with a space, so quoting and resolution are both exercised.
    """
    home = tmp_path / "home with spaces"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin")
    uv = home / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("#!/bin/sh\nprintf 'uv-fixture-ok\\n'\n", encoding="utf-8")
    uv.chmod(0o755)

    unit = supervisors.render_systemd_unit(description="x", exec_start="/bin/true")
    path = supervisors.systemd_path().split(os.pathsep)

    assert path == [
        str(home / ".local" / "bin"),
        "/usr/local/bin",
        "/usr/local/sbin",
        "/usr/bin",
        "/usr/sbin",
        "/bin",
        "/sbin",
    ]
    path_assignment = next(line for line in unit.splitlines() if "PATH=" in line)
    assert path_assignment == f'Environment="PATH={supervisors.systemd_path()}"'
    assert " " in path_assignment
    assert path_assignment.count('"') == 2
    sparse_path = "/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin"
    assert shutil.which("uv", path=sparse_path) is None
    discovered_uv = shutil.which("uv", path=supervisors.systemd_path())
    assert discovered_uv is not None, "the unit PATH did not resolve the user-local uv"
    assert discovered_uv == str(uv)
    assert subprocess.run([discovered_uv], capture_output=True, text=True, check=True).stdout == (
        "uv-fixture-ok\n"
    )


def test_the_unit_render_does_not_depend_on_the_callers_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Same build, same machine, same unit bytes — whoever renders it.

    Review/QA round 1 (M1/Q1): installers compare the installed unit with a
    fresh render by content, so a caller-dependent PATH is a rewrite loop and
    freezes one caller's venv, scratchpad shim or relative entry into a
    long-lived unit.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")

    def render(caller_path: str) -> str:
        monkeypatch.setenv("PATH", caller_path)
        return supervisors.render_systemd_unit(description="x", exec_start="/bin/true")

    sparse = render("/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin")
    session = render(f"{tmp_path / 'proj' / '.venv' / 'bin'}:.:bin:~/tools:/opt/company/bin")

    assert sparse == session
    for leaked in (".venv", "~/tools", "/opt/company/bin", ":.:", ":bin:"):
        assert leaked not in sparse, leaked


def test_a_unit_restarts_on_failure_and_not_always() -> None:
    """``on-failure`` is load-bearing: the wake supervisor exits 0 to retire."""
    unit = supervisors.render_systemd_unit(
        description="Local Operator wake supervisor", exec_start="/usr/bin/python3 -m x"
    )

    assert "Restart=on-failure" in unit
    assert "Restart=always" not in unit
    assert "WantedBy=default.target" in unit
    assert unit.endswith("\n")


def test_restart_prevent_exit_status_is_opt_in_and_paired_with_success() -> None:
    """Only a unit that names the status gains the lines; it is also a clean exit."""
    base = supervisors.render_systemd_unit(description="d", exec_start="/bin/true")
    assert "RestartPreventExitStatus" not in base and "SuccessExitStatus" not in base

    unit = supervisors.render_systemd_unit(
        description="d", exec_start="/bin/true", restart="always", restart_prevent_exit_status=75
    )
    lines = unit.splitlines()
    assert "Restart=always" in lines
    assert lines.index("RestartPreventExitStatus=75") > lines.index("RestartSec=5")
    assert "SuccessExitStatus=75" in lines


def test_the_browser_unit_retains_its_hoisted_shape() -> None:
    """The browser's explicit log redirects keep their established placement."""
    expected = (
        "[Unit]\n"
        "Description=Local Operator browser bridge\n"
        "\n"
        "[Service]\n"
        "ExecStart=/usr/bin/python3 -m local_operator.browser_bridge.daemon --port 4099\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        f'Environment="PATH={supervisors.systemd_path()}"\n'
        "StandardOutput=append:/tmp/bridge.log\n"
        "StandardError=append:/tmp/bridge.log\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    assert (
        supervisors.render_systemd_unit(
            description="Local Operator browser bridge",
            exec_start="/usr/bin/python3 -m local_operator.browser_bridge.daemon --port 4099",
            post_lines=[
                "StandardOutput=append:/tmp/bridge.log",
                "StandardError=append:/tmp/bridge.log",
            ],
        )
        == expected
    )
    # And with no redirect at all, which is the old-systemd branch: one blank
    # line where the redirect used to be, exactly as before.
    assert (
        supervisors.render_systemd_unit(
            description="Local Operator browser bridge",
            exec_start="/usr/bin/python3 -m x",
        )
        == "[Unit]\nDescription=Local Operator browser bridge\n\n[Service]\n"
        "ExecStart=/usr/bin/python3 -m x\nRestart=on-failure\nRestartSec=5\n"
        f'Environment="PATH={supervisors.systemd_path()}"\n\n'
        "[Install]\nWantedBy=default.target\n"
    )


def test_a_timer_re_runs_the_unit_only_when_it_is_inactive() -> None:
    """``OnUnitInactiveSec`` is the launchd ``StartInterval`` semantic.

    ``OnCalendar`` would fire on a clock whether or not an instance is already
    running, which is the double-instance shape launchd does not have.
    """
    timer = supervisors.render_systemd_timer(
        description="self-heal", unit="local-operator-wakes.service", interval_seconds=900
    )

    assert "OnUnitInactiveSec=900s" in timer
    assert "Unit=local-operator-wakes.service" in timer
    assert "WantedBy=timers.target" in timer
    assert "OnCalendar" not in timer


def test_the_bus_failure_is_distinguished_from_a_missing_unit() -> None:
    """One is "nothing is installed"; the other is "cannot ask from here"."""
    assert supervisors.is_bus_failure("Failed to connect to bus: No medium found")
    assert not supervisors.is_bus_failure("Unit foo.service could not be found.")
    # With no remedy supplied the shared sentence names the actual command;
    # with one supplied it is used verbatim, because each daemon's recovery is
    # its own installer and the browser bridge's remedy already carries the
    # linger sentence.
    assert "loginctl enable-linger" in supervisors.translate_systemctl_error(
        "Failed to connect to bus: No medium found"
    )
    translated = supervisors.translate_systemctl_error(
        "Failed to connect to bus: No medium found", remedy="remedy: re-run lop x install."
    )
    assert translated.endswith("remedy: re-run lop x install.")
    assert supervisors.translate_systemctl_error("Job for x.service failed") == (
        "Job for x.service failed"
    )


# ---------------------------------------------------------------------------
# Windows task rendering (decidable here) and placement (faked here)
# ---------------------------------------------------------------------------


def test_the_task_xml_is_well_formed_and_carries_the_launchd_contract() -> None:
    """Start at logon, restart on failure, never run a second instance.

    ``RestartOnFailure`` is the ``KeepAlive`` analogue and is reachable ONLY
    through the XML — ``schtasks``' switch form has no option for it.
    """
    xml = supervisors.render_task_xml(
        description="Local Operator wake supervisor",
        image=r"C:\Program Files\Local Operator\python.exe",
        argv=["-m", "local_operator.wakes.supervisor"],
        user_id=r"DOMAIN\user",
    )
    root = ET.fromstring(xml)

    assert root.tag == f"{_NS}Task"
    assert root.find(f"{_NS}Triggers/{_NS}LogonTrigger") is not None
    assert root.find(f"{_NS}Triggers/{_NS}CalendarTrigger") is None
    settings = root.find(f"{_NS}Settings")
    assert settings is not None
    assert (
        settings.findtext(f"{_NS}RestartOnFailure/{_NS}Count") == "255"
    ), "<Count> is xs:unsignedByte (max 255); a larger value is outside the schema"
    assert settings.findtext(f"{_NS}MultipleInstancesPolicy") == "IgnoreNew"
    assert settings.findtext(f"{_NS}ExecutionTimeLimit") == "PT0S"
    exec_node = root.find(f"{_NS}Actions/{_NS}Exec")
    assert exec_node is not None
    # Least privilege and no password: a Windows Service would need admin and
    # could not reach the user's session.
    assert root.findtext(f"{_NS}Principals/{_NS}Principal/{_NS}RunLevel") == "LeastPrivilege"
    assert root.findtext(f"{_NS}Principals/{_NS}Principal/{_NS}LogonType") == "InteractiveToken"
    # A program path with spaces must still be one argument.
    assert exec_node.findtext(f"{_NS}Command") == r"C:\Program Files\Local Operator\python.exe"


def test_a_self_healing_task_carries_its_interval_trigger() -> None:
    xml = supervisors.render_task_xml(
        description="wakes",
        image="python.exe",
        argv=["-m", "x"],
        interval_minutes=15,
    )
    root = ET.fromstring(xml)

    trigger = root.find(f"{_NS}Triggers/{_NS}CalendarTrigger")
    assert trigger is not None
    assert trigger.findtext(f"{_NS}Repetition/{_NS}Interval") == "PT15M"


def test_a_recorded_store_travels_through_cmd_and_the_redirect_joins_stderr() -> None:
    """Task Scheduler has neither an environment element nor output redirection.

    Both are properties of the daemon's contract on the other two platforms
    (the unit and the plist record the store; launchd and systemd create the
    log file), so the Windows arm has to reach them through ``cmd.exe``.
    """
    command, arguments = supervisors.task_command_line(
        r"C:\Program Files\Local Operator\python.exe",
        ["-m", "local_operator.wakes.supervisor"],
        {"LOCAL_OPERATOR_CONFIG_DIR": r"C:\Users\x\.local-operator"},
        Path(r"C:\Users\x\.local-operator\logs\wakes.log"),
    )

    assert command.endswith("cmd.exe")
    assert arguments.startswith("/c set ")
    assert 'set "LOCAL_OPERATOR_CONFIG_DIR=' in arguments
    assert arguments.count("&&") == 1
    assert '>> "C:\\Users\\x\\.local-operator\\logs\\wakes.log" 2>&1' in arguments
    # The whole line is wrapped ONCE for `cmd /c`, whose legacy quote-stripping
    # would otherwise eat the opening quote of the program path.
    assert arguments == arguments.rstrip('"') or not arguments.startswith('""')
    assert '"' in arguments


def test_cmd_line_wrapping_only_when_the_line_starts_with_a_quote() -> None:
    wrapped = supervisors._for_cmd_c('"C:\\Program Files\\p.exe" -m x')
    assert wrapped.startswith('""') and wrapped.endswith('"')
    plain = 'set "A=B" && "C:\\p.exe" -m x'
    assert supervisors._for_cmd_c(plain) == plain


def test_a_task_with_neither_store_nor_log_runs_the_image_directly() -> None:
    """No wrapper when there is nothing to wrap: the shortest command that works."""
    command, arguments = supervisors.task_command_line("/usr/bin/python3", ["-m", "x"])

    assert command == "/usr/bin/python3"
    assert arguments == "-m x"


def test_the_task_xml_escapes_what_windows_paths_can_contain() -> None:
    xml = supervisors.render_task_xml(
        description="a & b <c>", image="/bin/python", argv=["-m", "x"]
    )
    ET.fromstring(xml)

    assert "a &amp; b &lt;c&gt;" in xml


def test_create_task_writes_utf16_and_reports_schtasks_own_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The XML must be UTF-16 (Task Scheduler refuses anything else) and a
    failure must be schtasks' message, not a generic sentence."""
    seen: dict[str, object] = {}

    def fake(*args: str, timeout: float = 30) -> object:
        path = Path(args[args.index("/XML") + 1])
        seen["raw"] = path.read_bytes()
        seen["args"] = list(args)
        return _completed(list(args), 1, "", "ERROR: The task XML is malformed.")

    monkeypatch.setattr(supervisors, "schtasks", fake)
    ok, detail = supervisors.create_task("Local Operator test", "<Task/>")

    assert ok is False
    assert "malformed" in detail
    raw = seen["raw"]
    assert isinstance(raw, bytes)
    assert raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"), "not UTF-16 with a BOM"
    assert seen["args"] == [
        "/Create",
        "/TN",
        "Local Operator test",
        "/XML",
        str(seen["args"][4]),  # type: ignore[index]
        "/F",
    ]


def test_an_absent_task_is_not_an_error_on_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uninstall idempotence: "no such task" is the state the caller asked for."""
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *args, **kwargs: _completed(
            list(args), 1, "", "ERROR: The system cannot find the file specified."
        ),
    )

    ok, detail = supervisors.delete_task("Local Operator test")

    assert ok is True
    assert detail == "no such task"


def test_quoted_is_systemds_own_grammar_not_shell_escaping() -> None:
    """The one quoting rule the four daemons share, pinned in one place.

    Percent is doubled because systemd expands unit specifiers even inside a
    quoted string; the quotes are its own, not the shell's. This lived in
    ``tunnels.install`` and was missing from the wakes and mobile units until
    A5 measured what an unquoted value does on real systemd 255.
    """
    assert supervisors.quoted("plain") == '"plain"'
    assert supervisors.quoted("/home/a b/store") == '"/home/a b/store"'
    assert supervisors.quoted("100%") == '"100%%"'
    assert supervisors.quoted('a"b') == '"a\\"b"'


def test_task_state_reads_status_out_of_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """``/FO CSV``: the data row is found by SHAPE, the status by POSITION."""
    body = '"TaskName","Next Run Time","Status"\n"\\Local Operator test","N/A","Running"\n'
    monkeypatch.setattr(supervisors, "schtasks", lambda *a, **k: _completed(list(a), 0, body))

    assert supervisors.task_state("Local Operator test") == (True, True, "Running")

    idle = '"TaskName","Next Run Time","Status"\n"\\Local Operator test","N/A","Ready"\n'
    monkeypatch.setattr(supervisors, "schtasks", lambda *a, **k: _completed(list(a), 0, idle))
    assert supervisors.task_state("Local Operator test") == (True, False, "Ready")

    monkeypatch.setattr(supervisors, "schtasks", lambda *a, **k: _completed(list(a), 1, "", "no"))
    assert supervisors.task_state("Local Operator test")[0] is False


def test_a_localized_status_word_is_never_read_as_not_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The defect: a definite "not running" for a task that is running.

    ``Status`` is localized, so on a German or Japanese Windows the old
    ``"status:"`` label match found nothing at all and ``mobile.install``'s
    verification loop could never pass — a working daemon reported as "daemon
    did not come up healthy". The CSV column order is fixed by the format, so
    the field is STILL found here; the word is reported with no verdict rather
    than as a confident ``False``.
    """
    localized = (
        '"Aufgabenname","Nächste Ausführungszeit","Status"\n'
        '"\\Local Operator test","N/V","Wird ausgeführt"\n'
    )
    monkeypatch.setattr(supervisors, "schtasks", lambda *a, **k: _completed(list(a), 0, localized))

    registered, running, detail = supervisors.task_state("Local Operator test")

    assert registered is True
    assert running is None, "a status word we cannot read is not a verdict"
    assert detail == "Wird ausgeführt"


def test_an_unparseable_query_body_is_not_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    """No status field at all: registered, with ``running`` unstated."""
    monkeypatch.setattr(
        supervisors, "schtasks", lambda *a, **k: _completed(list(a), 0, "something else\n")
    )

    assert supervisors.task_state("Local Operator test") == (
        True,
        None,
        "registered; the status field could not be read",
    )


# --------------------------------------------------------------------------
# Specifier escaping (QA finding Q4 on PR #3069): a ``%`` in a home, config or
# log path must reach systemd as ``%%``, or systemd expands it as a specifier.
# --------------------------------------------------------------------------

#: A path segment carrying both hazards: ``%h`` is a REAL specifier (it would
#: silently become the home directory) and the space splits unquoted values.
_HOSTILE = "ho%h me"


def _lone_percent(value: str) -> bool:
    """Whether ``value`` still holds a ``%`` systemd would read as a specifier."""
    return "%" in value.replace("%%", "")


def test_escape_specifiers_doubles_every_percent_and_round_trips() -> None:
    raw = "/home/a%b/%h/100%"
    escaped = supervisors.escape_specifiers(raw)
    assert escaped == "/home/a%%b/%%h/100%%"
    assert not _lone_percent(escaped)
    assert supervisors.unescape_specifiers(escaped) == raw


def test_append_lines_escape_the_percent_and_leave_the_space_bare(tmp_path: Path) -> None:
    """``append:`` takes the rest of the line verbatim: no quotes, only ``%%``.

    systemd.exec(5) parses ``StandardOutput=append:path`` as one path with
    specifier expansion and no quote removal, so quoting would put a literal
    ``"`` in the filename while a space is already safe.
    """
    log = tmp_path / _HOSTILE / "logs" / "network.log"
    lines = supervisors.append_redirect_lines(log)
    escaped = str(log).replace("%", "%%")
    assert lines == [f"StandardOutput=append:{escaped}", f"StandardError=append:{escaped}"]
    for line in lines:
        value = line.split("append:", 1)[1]
        assert not _lone_percent(value) and '"' not in value
        assert supervisors.unescape_specifiers(value) == str(log)


def test_relay_unit_for_a_hostile_config_root_escapes_every_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Q4 reproduction: the relay unit for a root containing ``%h``.

    Before the fix ``StandardOutput=append:…/ho%h me/…`` was emitted raw;
    systemd expanded ``%h`` and the relay died at spawn with ``209/STDOUT``.
    Every line that carries a path must now hold no lone ``%``.
    """
    from local_operator.network import relay

    root = tmp_path / _HOSTILE / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(supervisors, "systemd_version", lambda: 255)
    unit = relay.render_systemd(4099)
    for line in unit.splitlines():
        assert not _lone_percent(line), line
    redirects = [line for line in unit.splitlines() if "append:" in line]
    assert len(redirects) == 2
    for line in redirects:
        assert supervisors.unescape_specifiers(line.split("append:", 1)[1]) == str(relay.log_path())
    assert f'Environment="LOCAL_OPERATOR_CONFIG_DIR={str(root).replace("%", "%%")}"' in unit


def test_browser_unit_quotes_its_interpreter_and_escapes_its_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The one renderer that built ``ExecStart`` and ``append:`` by hand."""
    from local_operator import procname
    from local_operator.browser_bridge import install

    image = tmp_path / _HOSTILE / "bin" / "python3"
    log = tmp_path / _HOSTILE / "logs" / "browser.log"
    monkeypatch.setattr(procname, "supervised_image", lambda: image)
    monkeypatch.setattr(install, "log_path", lambda: log)
    unit = install.render_systemd(4099, version=255)
    lines = unit.splitlines()
    escaped_image = str(image).replace("%", "%%")
    assert (
        f'ExecStart="{escaped_image}" -m local_operator.browser_bridge.daemon --port 4099' in lines
    )
    assert f"StandardOutput=append:{str(log).replace('%', '%%')}" in lines
    for line in lines:
        assert not _lone_percent(line), line


@pytest.mark.skipif(
    shutil.which("systemd-analyze") is None, reason="needs systemd-analyze (Linux CI)"
)
def test_systemd_analyze_accepts_the_escaped_unit_and_rejects_the_raw_one(tmp_path: Path) -> None:
    """Real-systemd proof, on the Linux CI runner where ``systemd-analyze`` exists.

    The interpreter sits under a directory literally named ``ho%h me``. The
    escaped, quoted ``ExecStart`` must verify; the raw spelling this replaced is
    the negative control — systemd splits it at the space and expands ``%h``, so
    ``verify`` reports a non-executable command. Without the control a verify
    that never checked executability would pass vacuously.
    """
    home = tmp_path / _HOSTILE
    (home / "bin").mkdir(parents=True)
    image = home / "bin" / "python3"
    image.symlink_to(os.path.realpath(shutil.which("python3") or "/usr/bin/python3"))
    log = home / "logs" / "x.log"

    def verify(exec_start: str, redirects: list[str]) -> subprocess.CompletedProcess[str]:
        unit = tmp_path / "lop-escape-probe.service"
        unit.write_text(
            supervisors.render_systemd_unit(
                description="probe", exec_start=exec_start, post_lines=redirects
            ),
            encoding="utf-8",
        )
        return subprocess.run(  # noqa: S603 — fixed argv, no shell
            ["systemd-analyze", "verify", str(unit)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    good = verify(f"{supervisors.quoted(str(image))} -V", supervisors.append_redirect_lines(log))
    assert "not executable" not in good.stderr, good.stderr
    assert "specifier" not in good.stderr.lower(), good.stderr
    bad = verify(f"{image} -V", [f"StandardOutput=append:{log}"])
    assert "not executable" in bad.stderr or bad.returncode != 0, bad.stderr


# ---------------------------------------------------------------------------
# Windows scheduled-task stop/start/restart verification (#6084)
# ---------------------------------------------------------------------------


def _win_host(**kwargs: object) -> FakeWindowsHost:
    opts: dict[str, object] = {
        "module": "local_operator.mobile.service",
        "task_name": "Local Operator Mobile",
        "port": 4098,
    }
    opts.update(kwargs)
    return FakeWindowsHost(**opts)  # type: ignore[arg-type]


def test_shared_stop_task_kills_child_after_end_and_waits_for_real_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)
    host.exit_delay_s = 0.6  # process needs several polls to disappear

    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098, kill_tree=True),
        timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert 500 not in host.processes
    assert 490 not in host.processes
    # `/End` was still issued, and no poll returned before the child exited.
    assert host.schtasks_verbs[0] == "/End"
    assert host.clock.now() >= 10_000.0 + 0.6
    killed_pids = [c[c.index("/PID") + 1] for c in host.taskkill_calls]
    assert "500" in killed_pids
    for call in host.taskkill_calls:
        assert "/F" in call and "/T" in call


def test_shared_stop_task_kill_tree_false_leaves_session_child_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host(module="local_operator.team_bridge.connector", port=None, uses_log=False)
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=0, session_child=600)

    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, kill_tree=False),
        timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert 500 not in host.processes
    assert 600 in host.processes, "session runtime child must survive a non-tree stop"
    assert all("/T" not in call for call in host.taskkill_calls)


def test_shared_stop_task_fails_at_bounded_timeout_when_child_wont_die(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)
    host.unkillable_pids.add(500)

    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        log_hint="C:/logs/mobile.log",
        timeout=2.0,
        interval=0.25,
    )

    assert outcome.ok is False
    assert "500" in outcome.detail and "mobile.log" in outcome.detail
    assert host.clock.now() - 10_000.0 <= 3.0, "timeout must be bounded on the fake clock"
    assert "/Run" not in host.schtasks_verbs


@pytest.mark.parametrize(
    "candidate",
    [
        (777, "notepad.exe", r'"C:\Windows\notepad.exe" "C:\notes.txt"'),
        (778, "python.exe", r'"C:\Python312\python.exe" -m some.unrelated.module'),
        # Module text as a filename in another program's argv still is not it.
        (779, "notepad.exe", r'"C:\Windows\notepad.exe" "C:\local_operator.mobile.service.txt"'),
        # Right module, WRONG port: a different instance is not ours to kill.
        (
            780,
            "python.exe",
            r'"C:\Python312\python.exe" -m local_operator.mobile.service --port 9999',
        ),
    ],
)
def test_shared_helpers_never_kill_unrelated_or_reused_pids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate: tuple[int, str, str],
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    pid_file = tmp_path / "daemon-limits.json"
    pid_file.write_text('{"pid": %d}' % candidate[0], encoding="utf-8")
    host.add_process(*candidate)
    host.add_running_daemon(pid=500, cmd_pid=490)

    outcome = supervisors.restart_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(
            module=host.module, port=4098, kill_tree=True, pid_file=pid_file
        ),
        stop_timeout=5.0,
        start_timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert candidate[0] in host.processes, "unrelated / reused-pid process must never die"
    assert 500 not in host.processes
    assert host.live_daemon_pids() and 500 not in host.live_daemon_pids()
    killed = {int(c[c.index("/PID") + 1]) for c in host.taskkill_calls}
    assert candidate[0] not in killed


@pytest.mark.parametrize("pidfile_body", [None, "not json", '{"pid": "bad"}'])
def test_shared_stop_task_handles_missing_or_corrupt_pidfile_by_cmdline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pidfile_body: str | None,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    pid_file = tmp_path / "daemon-limits.json"
    if pidfile_body is not None:
        pid_file.write_text(pidfile_body, encoding="utf-8")
    host.add_running_daemon(pid=500, cmd_pid=490)

    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098, pid_file=pid_file),
        timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert 500 not in host.processes


def test_shared_start_task_fails_fast_on_last_task_result_1_despite_run_rc_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.run_mode = "exit_one"

    outcome = supervisors.start_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        log_hint="C:/logs/mobile.log",
        timeout=10.0,
        interval=0.2,
    )

    assert outcome.ok is False
    assert "LastTaskResult=1" in outcome.detail
    assert "mobile.log" in outcome.detail
    assert "/Run" in host.schtasks_verbs
    # Failed fast rather than sitting out the whole timeout.
    assert host.clock.now() - 10_000.0 < 2.0


def test_shared_start_task_does_not_accept_cmd_wrapper_as_running_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    # Only cmd.exe present after /Run (e.g. child never launched yet or died):
    # start_task must not treat the wrapper's command line as the daemon.
    host.run_mode = "never_starts"
    original_schtasks = host.schtasks

    def run_then_add_wrapper(*args: str, **kw: object) -> subprocess.CompletedProcess[str]:
        result = original_schtasks(*args, **kw)
        if args[0] == "/Run":
            host.add_process(300, "cmd.exe", host.wrapper_cmdline())
        return result

    monkeypatch.setattr(supervisors, "schtasks", run_then_add_wrapper)
    outcome = supervisors.start_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        timeout=2.0,
        interval=0.25,
    )

    assert outcome.ok is False
    assert "LastTaskResult" in outcome.detail


def test_shared_start_task_accepts_scheduler_success_codes_and_new_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)

    outcome = supervisors.restart_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        stop_timeout=5.0,
        start_timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert outcome.pids and outcome.pids != (500,)
    # While a daemon runs, LastTaskResult is SCHED_S_TASK_RUNNING (0x41301),
    # which must never be misread as a failure.
    assert host.last_task_result == 0x41301


def test_shared_helpers_off_windows_do_not_invoke_windows_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(supervisors, "_on_windows", lambda: False, raising=False)

    def forbidden(*args: object, **kw: object) -> object:
        pytest.fail("Windows tool invoked off Windows")

    monkeypatch.setattr(supervisors, "_run_windows_command", forbidden, raising=False)
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        supervisors,
        "schtasks",
        lambda *a: calls.append(a) or _completed(list(a), 0, "", ""),
    )

    outcome = supervisors.restart_task(
        "Some task",
        identity=supervisors.TaskDaemonIdentity(module="local_operator.mobile.service"),
    )
    assert outcome.ok is True
    assert calls == [("/End", "/TN", "Some task"), ("/Run", "/TN", "Some task")]


def test_windows_listening_pids_uses_locale_invariant_get_net_tcp_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.listener_pids = {501, 500}
    assert supervisors.windows_listening_pids(4098) == {"500", "501"}
    # Must query via PowerShell Get-NetTCPConnection -State Listen (no netstat,
    # so German ABHOEREN state labels cannot zero out results).
    assert len(host.windows_commands) >= 1
    cmd = host.windows_commands[-1]
    assert "powershell" in cmd[0].lower() and "Get-NetTCPConnection" in cmd[-1]
    assert "-State Listen" in cmd[-1]
    assert not any("netstat" in c[0].lower() for c in host.windows_commands)


def test_windows_listening_pids_returns_none_on_query_failure_never_empty_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.listener_pids = {500}
    host.listener_query_fails = True
    assert supervisors.windows_listening_pids(4098) is None
    # Empty listener result (genuine free port) is still set(), distinct from None.
    host.listener_query_fails = False
    host.listener_pids = set()
    assert supervisors.windows_listening_pids(4098) == set()


def test_shared_helpers_accept_utf8_bom_from_powershell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows PowerShell 5.1 may emit a UTF-8 BOM on redirected stdout."""
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)
    inner = host.run_windows_command

    def with_bom(
        argv: list[str], timeout: float = 20.0, *, runner: object = None
    ) -> subprocess.CompletedProcess[str]:
        result = inner(argv, timeout)
        if "powershell" in argv[0].lower() and result.returncode == 0:
            return subprocess.CompletedProcess(
                result.args, 0, "\ufeff" + result.stdout, result.stderr
            )
        return result

    monkeypatch.setattr(supervisors, "_run_windows_command", with_bom, raising=False)
    outcome = supervisors.restart_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        stop_timeout=5.0,
        start_timeout=5.0,
        interval=0.2,
    )
    assert outcome.ok is True, outcome.detail
    assert outcome.pids and outcome.pids != (500,)


def test_shared_stop_task_fails_closed_when_cim_process_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: CIM returning None must never be treated as an empty process table."""
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)
    host.fail_process_query = True

    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        timeout=2.0,
        interval=0.25,
    )

    assert outcome.ok is False
    assert "could not read Windows process table to verify daemon exit" in outcome.detail
    assert 500 in host.processes, "must not kill from guesswork when CIM is unreadable"
    assert host.taskkill_calls == []


@pytest.mark.parametrize("status_words", [("Wird ausgeführt", "Bereit"), ("実行中", "スタンバイ")])
def test_shared_restart_waits_for_numeric_state_despite_localized_csv_status(
    monkeypatch: pytest.MonkeyPatch,
    status_words: tuple[str, str],
) -> None:
    """M2: German/Japanese CSV Status returns running=None in task_state; numeric
    State=4 lag (1.5s) + IgnoreNew must NOT cause /Run to be swallowed."""
    host = _win_host()
    host.install(monkeypatch)
    host.add_running_daemon(pid=500, cmd_pid=490)
    host.status_words = status_words
    host.state_lag_s = 1.5

    outcome = supervisors.restart_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        stop_timeout=10.0,
        start_timeout=10.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert outcome.pids and 500 not in outcome.pids
    assert 500 not in host.processes
    assert host.swallowed_runs == 0, "IgnoreNew must not swallow /Run after stop_task"
    assert outcome.pids == tuple(host.last_spawned_worker_pids)
    assert host.last_task_result == 0x41301


def test_shared_stop_task_fails_when_task_info_unreadable_while_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    # No daemon process exists, task registered, task-info query fails: state
    # unproven -> fail closed at deadline. Once unregistered -> stop succeeds.
    host.fail_task_info = True
    outcome = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        timeout=1.5,
        interval=0.25,
    )
    assert outcome.ok is False
    assert "could not verify Task Scheduler state" in outcome.detail

    host.task_registered = False
    outcome_unreg = supervisors.stop_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        timeout=1.5,
        interval=0.25,
    )
    assert outcome_unreg.ok is True, outcome_unreg.detail


def test_shared_start_task_retries_a_swallowed_run_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.last_task_result = 0x41306  # previous /End termination result
    host.swallow_once = True

    outcome = supervisors.start_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        timeout=10.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    assert host.swallowed_runs == 1
    assert outcome.pids == tuple(host.last_spawned_worker_pids)


def test_windows_listening_pids_ignores_localized_netstat_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _win_host()
    host.install(monkeypatch)
    host.listener_pids = {500, 501}
    # host.netstat_stdout holds German ABHOEREN rows: netstat must never be used.
    assert supervisors.windows_listening_pids(4098) == {"500", "501"}


def test_patched_schtasks_runner_alone_intercepts_every_os_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patching only supervisors.schtasks must prevent real PowerShell/taskkill."""
    host = _win_host()
    host.add_running_daemon(pid=500, cmd_pid=490)
    monkeypatch.setattr(supervisors, "_on_windows", lambda: True, raising=False)
    monkeypatch.setattr(supervisors, "schtasks", host.schtasks)
    monkeypatch.setattr(time, "sleep", host.clock.sleep)
    monkeypatch.setattr(time, "monotonic", host.clock.now)

    def forbidden_subprocess(*args: object, **kw: object) -> object:
        raise AssertionError(f"real subprocess.run reached during faked test: {args}")

    monkeypatch.setattr(subprocess, "run", forbidden_subprocess)

    outcome = supervisors.restart_task(
        host.task_name,
        identity=supervisors.TaskDaemonIdentity(module=host.module, port=4098),
        stop_timeout=5.0,
        start_timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, outcome.detail
    # Fake saw both schtasks switches and PowerShell/taskkill argv through `runner`.
    assert host.schtasks_verbs == ["/End", "/Run"]
    assert any("powershell" in c[0].lower() for c in host.windows_commands)
    assert len(host.taskkill_calls) >= 1


@pytest.mark.parametrize("kind", ["mobile", "tunnels", "browser", "connector", "wakes"])
def test_identity_matches_real_rendered_task_command_lines(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each daemon's TaskDaemonIdentity matches the exact XML task command line,
    including direct pythonw.exe (no cmd.exe) for connector."""
    from collections.abc import Callable
    from functools import partial

    from local_operator.browser_bridge import install as bridge_install
    from local_operator.mobile import install as mobile_install
    from local_operator.team_bridge.connector import install as connector_install
    from local_operator.tunnels import install as tunnel_install
    from local_operator.wakes import install as wakes_install

    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    port = 4098
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))

    identity_factory: Callable[[], supervisors.TaskDaemonIdentity]
    if kind == "mobile":
        monkeypatch.setattr(mobile_install, "log_path", lambda: tmp_path / "logs" / "mobile.log")
        monkeypatch.setattr(
            mobile_install, "task_record_path", lambda: tmp_path / "mobile-task.xml"
        )
        xml_text = mobile_install.render_task_xml(port)
        identity_factory = partial(mobile_install._task_identity, port)
        host = _win_host(module="local_operator.mobile.service", port=port)
    elif kind == "tunnels":
        monkeypatch.setattr(tunnel_install.config, "directory", lambda base=None: tmp_path / "t")
        xml_text = tunnel_install.render_task_xml(config_dir)
        identity_factory = tunnel_install._task_identity
        host = _win_host(module="local_operator.tunnels.service", port=None, uses_log=True)
    elif kind == "browser":
        monkeypatch.setattr(bridge_install, "log_path", lambda: tmp_path / "logs" / "b.log")
        monkeypatch.setattr(bridge_install, "task_record_path", lambda: tmp_path / "b-task.xml")
        xml_text = bridge_install.render_task_xml(port)
        identity_factory = partial(bridge_install._task_identity, port)
        host = _win_host(module="local_operator.browser_bridge.daemon", port=port)
    elif kind == "connector":
        image_dir = tmp_path / "bin"
        image_dir.mkdir()
        (image_dir / "python.exe").write_bytes(b"")
        (image_dir / "pythonw.exe").write_bytes(b"")
        monkeypatch.setattr(connector_install, "_image", lambda: str(image_dir / "python.exe"))
        xml_text = connector_install.render_task_xml(config_dir)
        identity_factory = partial(connector_install._task_identity, config_dir)
        host = _win_host(
            module="local_operator.team_bridge.connector",
            port=None,
            config_dir=config_dir,
            uses_log=False,
            windowless=True,
        )
    else:
        xml_text = wakes_install.render_task_xml(config_dir)
        identity_factory = wakes_install._task_identity
        host = _win_host(module="local_operator.wakes.supervisor", port=None)

    root = ET.fromstring(xml_text)
    exec_el = root.find("t:Actions/t:Exec", ns)
    assert exec_el is not None
    command = (exec_el.findtext("t:Command", default="", namespaces=ns) or "").strip()
    arguments = (exec_el.findtext("t:Arguments", default="", namespaces=ns) or "").strip()

    host.install(monkeypatch)
    custom: list[tuple[str, str, bool]] = []
    if command.lower().endswith("cmd.exe"):
        # cmd.exe /c <body>: wrapper holds log too; child python command line is
        # the segment after the last `&& ` without the `>> "log" 2>&1` redirect.
        body = arguments[3:].strip()
        python_segment = body.split(" && ")[-1].split(" >> ")[0].strip()
        if python_segment.startswith('"'):
            image_name = python_segment[1:].split('"', 1)[0]
        else:
            image_name = python_segment.split()[0]
        image_name = image_name.replace("/", "\\").rsplit("\\", 1)[-1]
        custom.append(("cmd.exe", f"{command} {arguments}", True))
        custom.append((image_name, python_segment, True))
    else:
        # Direct interpreter action (connector): <Command> is pythonw.exe.
        exe_name = command.replace("/", "\\").rsplit("\\", 1)[-1]
        custom.append((exe_name, f'"{command}" {arguments}', False))

    host.custom_spawn = custom
    outcome = supervisors.start_task(
        host.task_name,
        identity=identity_factory(),
        timeout=5.0,
        interval=0.2,
    )

    assert outcome.ok is True, f"{kind}: {outcome.detail}"
    assert outcome.pids == tuple(host.last_spawned_worker_pids)
    assert len(outcome.pids) == 1
    assert outcome.pids[0] not in {
        pid for pid, row in host.processes.items() if row["Name"] == "cmd.exe"
    }


def test_task_port_from_record_reads_custom_port_or_default(tmp_path: Path) -> None:
    record = tmp_path / "task.xml"
    record.write_text("<Arguments>-m x --port 4099</Arguments>", encoding="utf-8")
    assert supervisors.task_port_from_record(record, 4098) == 4099
    assert supervisors.task_port_from_record(tmp_path / "missing.xml", 4098) == 4098
    record.write_text("<Arguments>-m x</Arguments>", encoding="utf-8")
    assert supervisors.task_port_from_record(record, 4098) == 4098
